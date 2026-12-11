#!/usr/bin/env python3
"""Wave M10-N1 adversarial QA suite: QSA Direct-QG1 stop-loss + bound<=1024 token-invariant splits.

Target under audit:
  features/turboquant-kv/src/attention_overhaul.hip

Hardware-falsified rationale (2x MTT S80 Wave M10-M -> Wave M10-N1):
  1. `bound` passed to `ov_musa_qsa_calc_splits` is aligned capacity `e->bound_` (including kv_ahead).
     `doc_288` lands in `(512, 1024]`; old `bound <= 512` misclassified it to `step=128`, costing
     `-8.07 tok/s` on `b2_288` (103.59 vs 111.66) and `-2.77 tok/s` on `g1_doc288` (53.99 vs 56.76).
  2. Old `target = ceil(32 / (kv_heads * tokens))` gave different `splits` for `tokens=1` (NoDraft)
     vs `tokens=2` (MTP), changing online-softmax reduction order -> 1-ULP argmax flips on
     `g1_doc288@45`, `g1_doc1024@35`, `g1_nl@10`, `b2_1280` AND `-2.87 tok/s` on `g1_doc1024`.
     Removing `target` truncation restores 100% bit-exact `MTP == NoDraft` invariance.

Ordered Requirement List (N = 6):
  R1  Direct-QG4 stop-loss: HERD_MUSA_QSA_DIRECT_QGROUPS defaults to 1 (unset/empty/invalid -> 1;
      "0" -> 0; "1" -> 1; "4" -> 4 opt-in for A/B only); ov_musa_qsa_direct_max_keys defaults to
      2048 clamped to [64, 4096]; direct_qg4 strictly requires
      (ov_musa_qsa_direct_qgroups() == 4) && (bound <= ov_musa_qsa_direct_max_keys()).
  R2  Explicit HERD_MUSA_QSA_SPLIT_STEP 100% backward compatibility & 0-sentinel safety:
      ov_musa_qsa_split_step() returns 0 on unset/empty/invalid/<=0, clamps positives to [64, 4096].
      When env_step > 0, returns max(1, min(max_splits, (bound - 1) / env_step + 1));
      env_step == 0 never divides by zero.
  R3  Wave M10-N1 branchless-equivalence adaptive split calculation & caller safety:
      - R3.1 (Adaptive piecewise step & early-exit guards, env_step == 0):
          if (max_splits <= 1) return 1;
          if (bound <= 64) return 1;   // short-context 0-merge direct path
          const int step = (bound <= 1024) ? 64 : 128;
          return max(1, min(max_splits, (bound - 1) / step + 1));
      - R3.2 (Core Invariant: Token-Count & KV-Head Invariance / MTP == NoDraft bit-exactness):
          For all (bound, kv_heads, env_step, max_splits), calc_splits(bound, tokens=1, ...)
          MUST strictly equal calc_splits(bound, tokens=2/3/4/8/16, ...) and be invariant to
          kv_heads; NO `target = ceil(32 / (kv_heads * tokens))` truncation permitted!
      - R3.3 (Window & Single caller safety):
          Window branch guards (max_win_splits >= 1) before calling calc_splits (0 -> fallback to
          Single, preventing score buffer overrun when max_win_splits == 0); Single loop calls
          calc_splits(bound, 1, ...); neither path hardcodes / 512 or unguarded / split_step.
  R4  Strict #if defined(__MUSA_BUILD__) / #ifdef __MUSA_BUILD__ isolation for all 5 MUSA QSA
      helpers/launchers (rejecting unguarded definitions and negated #else branches).
  R5  Behavioral Oracle + full 4D coordinate grid
      (bound in {1,64,65,288,512,513,768,1024,1025,1280,1536,2048,4096} x tokens in {1,2,4,8}
       x env_step in {0,64,128,512} x max_splits in {0,1,8,32})
      + Algorithm-G CCT table + 12 constructive adversarial counterexample witnesses.
  R6  Closed-loop Meta-QA: 3 heterogeneous legal C++ Golden styles (0% FP, incl. (void)param,
      unnamed params, [[maybe_unused]], std::clamp, permuted params) + 29 targeted single-point
      mutants (100% exact Rule-ID kill rate) + Live repo semantic audit.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import os
import re
import unittest
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
LIVE_HIP_PATH = os.path.join(
    REPO_ROOT, "features", "turboquant-kv", "src", "attention_overhaul.hip"
)

# Physical constants mirrored from attention_overhaul.hip
K_RECORD = 258
K_SKINNY_SPLITS = 256
K_MUSA_FUSE_MAX_SPLITS = 16
MTT_S80_MPS = 32

# Required R5 4D coordinate axes
R5_BOUNDS: Tuple[int, ...] = (1, 64, 65, 288, 512, 513, 768, 1024, 1025, 1280, 1536, 2048, 4096)
R5_TOKENS: Tuple[int, ...] = (1, 2, 4, 8)
R5_ENV_STEPS: Tuple[int, ...] = (0, 64, 128, 512)
R5_MAX_SPLITS: Tuple[int, ...] = (0, 1, 8, 32)


# =============================================================================
# 1. Behavioral Contract Oracle & MTT S80 (L2=0, 32-MP) Dispatch Model
# =============================================================================

@dataclass(frozen=True)
class DispatchOutcome:
    path: str                  # "window_qg4" | "window_direct1" | "window_fused" | "window_split"
                               # | "single_qg4" | "single_direct1" | "single_fused" | "single_split"
    splits: int                # splits per kernel launch (1 for qg4/direct1)
    launch_tokens: int         # tokens handled inside one kernel launch (tokens for window, 1 for single)
    launches: int              # number of attention kernel launches (excluding merge)
    active_ctas: int           # CTAs per launch = kv_heads * qgroups_or_splits * launch_tokens
    kv_read_mult: int          # 4 for qg4 on L2=0 S80, 1 for skinny_splits (8 Q-heads share 1 CTA)
    mp_util: float             # min(32, active_ctas) / 32.0
    uses_merge: bool           # True iff separate merge kernel is launched
    score_floats_needed: int   # worst-case float footprint per KV-head-group row stride check
    score_stride: int          # available score_stride


def parse_direct_qgroups_oracle(env_val: Optional[str]) -> int:
    if not env_val:
        return 1
    if env_val == "0":
        return 0
    if env_val == "1":
        return 1
    if env_val == "4":
        return 4
    return 1


def parse_direct_max_keys_oracle(env_val: Optional[str]) -> int:
    if not env_val:
        return 2048
    parsed = _c_strtol_exact(env_val)
    if parsed is None or parsed <= 0:
        return 2048
    return max(64, min(4096, parsed))


def parse_split_step_oracle(env_val: Optional[str]) -> int:
    if not env_val:
        return 0
    parsed = _c_strtol_exact(env_val)
    if parsed is None or parsed <= 0:
        return 0
    return max(64, min(4096, parsed))


def _c_strtol_exact(s: str) -> Optional[int]:
    """Exact base-10 strtol(s, &end, 10) with (end != s && *end == '\\0') contract."""
    m = re.match(r"^\s*([+-]?\d+)$", s)
    if not m:
        return None
    val = int(m.group(1), 10)
    long_max = (1 << 63) - 1
    long_min = -(1 << 63)
    if val > long_max:
        return long_max
    if val < long_min:
        return long_min
    return val


def cpp_div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError("C++ integer division by zero")
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def calc_splits_oracle(
    bound: int, launch_tokens: int, kv_heads: int, env_step: int, max_splits: int
) -> int:
    """Wave M10-N1 + M10-Q2 exact oracle: token- & kv_head-invariant 32-MP split schedule."""
    del launch_tokens, kv_heads  # R3.2: strictly invariant to tokens and kv_heads
    if max_splits <= 1:
        return 1
    if env_step > 0:
        raw_fixed = cpp_div(bound - 1, env_step) + 1
        return max(1, min(max_splits, raw_fixed))
    if bound <= 64:
        return 1
    if bound <= 1024:
        return max(1, min(max_splits, cpp_div(bound - 1, 64) + 1))
    if bound <= 2048:
        return min(max_splits, K_MUSA_FUSE_MAX_SPLITS)
    return max(1, min(max_splits, cpp_div(bound - 1, 128) + 1))


def simulate_dispatch_oracle(
    *,
    bound: int,
    tokens: int,
    kv_heads: int = 2,
    score_stride: int = 64 * K_RECORD,
    env_qg: Optional[str] = None,
    env_max_keys: Optional[str] = None,
    env_step: Optional[str] = None,
    fuse_on: bool = False,
    calc_fn: Callable[[int, int, int, int, int], int] = calc_splits_oracle,
    qg_fn: Callable[[Optional[str]], int] = parse_direct_qgroups_oracle,
    max_keys_fn: Callable[[Optional[str]], int] = parse_direct_max_keys_oracle,
    step_fn: Callable[[Optional[str]], int] = parse_split_step_oracle,
    check_max_keys_gate: bool = True,
    window_guard_max_splits: bool = True,
    single_uses_outer_tokens: bool = False,
) -> DispatchOutcome:
    assert tokens > 0 and kv_heads > 0 and score_stride >= K_RECORD
    eff_bound = max(1, bound)
    split_step = step_fn(env_step)
    qg = qg_fn(env_qg)
    max_keys = max_keys_fn(env_max_keys)
    direct_qg4 = (qg == 4) and (eff_bound <= max_keys if check_max_keys_gate else True)

    if 2 <= tokens <= 8:
        if direct_qg4:
            ctas = kv_heads * 4 * tokens
            return DispatchOutcome(
                path="window_qg4",
                splits=1,
                launch_tokens=tokens,
                launches=1,
                active_ctas=ctas,
                kv_read_mult=4,
                mp_util=min(MTT_S80_MPS, ctas) / float(MTT_S80_MPS),
                uses_merge=False,
                score_floats_needed=0,
                score_stride=score_stride,
            )
        max_win = min(K_SKINNY_SPLITS, score_stride // (tokens * K_RECORD))
        if window_guard_max_splits:
            splits = calc_fn(eff_bound, tokens, kv_heads, split_step, max_win) if max_win >= 1 else 0
        else:
            splits = calc_fn(eff_bound, tokens, kv_heads, split_step, max_win)
        if splits >= 1:
            ctas = kv_heads * splits * tokens
            needed = splits * tokens * K_RECORD
            if splits == 1:
                path, uses_merge = "window_direct1", False
            elif fuse_on and splits <= K_MUSA_FUSE_MAX_SPLITS:
                path, uses_merge = "window_fused", False
            else:
                path, uses_merge = "window_split", True
            return DispatchOutcome(
                path=path,
                splits=splits,
                launch_tokens=tokens,
                launches=1,
                active_ctas=ctas,
                kv_read_mult=1,
                mp_util=min(MTT_S80_MPS, ctas) / float(MTT_S80_MPS),
                uses_merge=uses_merge,
                score_floats_needed=needed,
                score_stride=score_stride,
            )

    # Single-token loop fallback (tokens == 1, tokens > 8, or tight score_stride fallback)
    if direct_qg4:
        ctas = kv_heads * 4
        return DispatchOutcome(
            path="single_qg4",
            splits=1,
            launch_tokens=1,
            launches=tokens,
            active_ctas=ctas,
            kv_read_mult=4,
            mp_util=min(MTT_S80_MPS, ctas) / float(MTT_S80_MPS),
            uses_merge=False,
            score_floats_needed=0,
            score_stride=score_stride,
        )

    max_s = max(1, min(K_SKINNY_SPLITS, score_stride // K_RECORD))
    tok_arg = tokens if single_uses_outer_tokens else 1
    splits = calc_fn(eff_bound, tok_arg, kv_heads, split_step, max_s)
    ctas = kv_heads * splits
    needed = splits * K_RECORD
    if splits == 1:
        path, uses_merge = "single_direct1", False
    elif fuse_on and splits <= K_MUSA_FUSE_MAX_SPLITS:
        path, uses_merge = "single_fused", False
    else:
        path, uses_merge = "single_split", True
    return DispatchOutcome(
        path=path,
        splits=splits,
        launch_tokens=1,
        launches=tokens,
        active_ctas=ctas,
        kv_read_mult=1,
        mp_util=min(MTT_S80_MPS, ctas) / float(MTT_S80_MPS),
        uses_merge=uses_merge,
        score_floats_needed=needed,
        score_stride=score_stride,
    )


# =============================================================================
# 2. C++/HIP Preprocessor & Semantic Contract Auditor (No Fragile Regex-Only)
# =============================================================================

@dataclass(frozen=True)
class Violation:
    rule_id: str
    detail: str
    line: int = 0


_CPP_TYPE_KEYWORDS = frozenset({
    "int", "long", "short", "char", "signed", "unsigned", "void", "bool",
    "float", "double", "const", "volatile", "constexpr", "int32_t", "int64_t",
    "uint32_t", "uint64_t", "size_t", "ssize_t", "ptrdiff_t", "auto",
})


def strip_cpp_comments_preserve_lines(src: str) -> str:
    """Strip // and /* */ comments while preserving string/char literals and exact line numbers."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == '"' or ch == "'":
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
        elif ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "*":
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    i += 2
                    break
                if src[i] == "\n":
                    out.append("\n")
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _eval_musa_cond(expr: str) -> Optional[bool]:
    """Return True if expr implies __MUSA_BUILD__ is defined, False if explicitly negated, else None."""
    e = re.sub(r"\s+", " ", expr).strip()
    if "__MUSA_BUILD__" not in e:
        return None
    if re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", e):
        return False
    if re.search(r"!\s*defined\s+__MUSA_BUILD__\b", e):
        return False
    if re.search(r"\bdefined\s*\(\s*__MUSA_BUILD__\s*\)", e) or re.search(
        r"\bdefined\s+__MUSA_BUILD__\b", e
    ):
        if "||" in e:
            return None
        return True
    return None


def compute_musa_guard_map(clean_src: str) -> List[bool]:
    """Return 1-indexed list `in_musa[line_no]` telling whether line_no is strictly guarded by __MUSA_BUILD__."""
    lines = clean_src.splitlines()
    stack: List[Optional[bool]] = []
    in_musa: List[bool] = [False] * (len(lines) + 2)

    i = 0
    while i < len(lines):
        start_line = i + 1
        raw = lines[i]
        full = raw
        end_idx = i
        if re.match(r"^\s*#", raw):
            while full.rstrip().endswith("\\") and end_idx + 1 < len(lines):
                full = full.rstrip()[:-1] + " " + lines[end_idx + 1]
                end_idx += 1

        m_dir = re.match(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", full)
        if m_dir:
            kw, rest = m_dir.group(1), m_dir.group(2).strip()
            if kw == "ifdef":
                tok = rest.split()[0] if rest.split() else ""
                stack.append(True if tok == "__MUSA_BUILD__" else None)
            elif kw == "ifndef":
                tok = rest.split()[0] if rest.split() else ""
                stack.append(False if tok == "__MUSA_BUILD__" else None)
            elif kw == "if":
                stack.append(_eval_musa_cond(rest))
            elif kw == "elif":
                if stack:
                    prev = stack.pop()
                    cur = _eval_musa_cond(rest)
                    if cur is not None:
                        stack.append(cur)
                    elif prev is True:
                        stack.append(False)
                    else:
                        stack.append(None)
            elif kw == "else":
                if stack:
                    prev = stack.pop()
                    if prev is True:
                        stack.append(False)
                    elif prev is False:
                        stack.append(True)
                    else:
                        stack.append(None)
            elif kw == "endif":
                if stack:
                    stack.pop()

        guarded = (True in stack) and (False not in stack)
        for ln in range(start_line, end_idx + 2):
            in_musa[ln] = guarded
        i = end_idx + 1

    return in_musa


@dataclass(frozen=True)
class ExtractedFunc:
    name: str
    params_raw: str
    param_names: Tuple[str, ...]
    body: str
    def_line: int
    end_line: int


def _find_matching_delim(s: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_pos
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == '"' or ch == "'":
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
    return -1


def _split_top_level_commas(s: str) -> List[str]:
    parts: List[str] = []
    depth_p = depth_b = depth_a = depth_k = 0
    cur: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == '"' or ch == "'":
            quote = ch
            cur.append(ch)
            i += 1
            while i < n:
                cur.append(s[i])
                if s[i] == "\\" and i + 1 < n:
                    cur.append(s[i + 1])
                    i += 2
                    continue
                if s[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p -= 1
        elif ch == "{":
            depth_b += 1
        elif ch == "}":
            depth_b -= 1
        elif ch == "[":
            depth_k += 1
        elif ch == "]":
            depth_k -= 1
        elif ch == "<":
            depth_a += 1
        elif ch == ">" and depth_a > 0:
            depth_a -= 1
        elif ch == "," and depth_p == 0 and depth_b == 0 and depth_a == 0 and depth_k == 0:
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


def _parse_param_name(param_decl: str, idx: int) -> str:
    """Extract parameter identifier, supporting unnamed params `int /*tok*/` and `[[maybe_unused]]`."""
    p = param_decl.split("=")[0].strip()
    p = re.sub(r"\[\[[^\]]*\]\]", " ", p).strip()
    p = re.sub(r"__attribute__\s*\(\([^)]*\)\)", " ", p).strip()
    tokens = re.findall(r"[A-Za-z_]\w*", p)
    if len(tokens) <= 1 or tokens[-1] in _CPP_TYPE_KEYWORDS:
        return f"__unnamed_{idx}"
    return tokens[-1]


def extract_function(clean_src: str, name: str) -> Optional[ExtractedFunc]:
    """Extract a top-level C++ function definition by name (ignoring forward declarations)."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean_src):
        line_start = clean_src.rfind("\n", 0, m.start()) + 1
        prefix = clean_src[line_start : m.start()].strip()
        if not prefix or prefix.endswith(("=", "return", "?", ":", "(", ",", "&&", "||", ".", "->")):
            continue
        if re.search(r"\b(if|while|for|switch|return)\b", prefix):
            continue
        lparen = m.end() - 1
        rparen = _find_matching_delim(clean_src, lparen, "(", ")")
        if rparen < 0:
            continue
        after = clean_src[rparen + 1 :]
        m_brace = re.match(r"^\s*(?:const\s*)?(?:noexcept\s*)?\{", after)
        if not m_brace:
            continue
        lbrace = rparen + 1 + m_brace.end() - 1
        rbrace = _find_matching_delim(clean_src, lbrace, "{", "}")
        if rbrace < 0:
            continue
        params_raw = clean_src[lparen + 1 : rparen].strip()
        param_names: List[str] = []
        if params_raw and params_raw != "void":
            for idx, p in enumerate(_split_top_level_commas(params_raw)):
                param_names.append(_parse_param_name(p, idx))
        def_line = clean_src.count("\n", 0, m.start()) + 1
        end_line = clean_src.count("\n", 0, rbrace) + 1
        return ExtractedFunc(
            name=name,
            params_raw=params_raw,
            param_names=tuple(param_names),
            body=clean_src[lbrace + 1 : rbrace],
            def_line=def_line,
            end_line=end_line,
        )
    return None


def _extract_lambda_or_body(body: str) -> str:
    """If function caches result in a static lambda `[]() -> int { ... }()`, return lambda body."""
    m = re.search(r"\[[^\]]*\]\s*(?:\([^)]*\))?\s*(?:->\s*[A-Za-z0-9_:\s]+)?\{", body)
    if not m:
        return body
    lbrace = m.end() - 1
    rbrace = _find_matching_delim(body, lbrace, "{", "}")
    if rbrace < 0:
        return body
    return body[lbrace + 1 : rbrace]


def _translate_ternary(expr: str) -> str:
    """Recursively translate C++ `cond ? a : b` into Python `(a) if (cond) else (b)`."""
    depth_p = depth_b = depth_k = 0
    q_pos = -1
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch in "\"'":
            q = ch
            i += 1
            while i < n:
                if expr[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if expr[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p -= 1
        elif ch == "{":
            depth_b += 1
        elif ch == "}":
            depth_b -= 1
        elif ch == "[":
            depth_k += 1
        elif ch == "]":
            depth_k -= 1
        elif ch == "?" and depth_p == 0 and depth_b == 0 and depth_k == 0:
            q_pos = i
            break
        i += 1
    if q_pos < 0:
        out: List[str] = []
        j = 0
        while j < n:
            if expr[j] == "(":
                end_p = _find_matching_delim(expr, j, "(", ")")
                if end_p > j:
                    inner = _translate_ternary(expr[j + 1 : end_p])
                    out.append("(" + inner + ")")
                    j = end_p + 1
                    continue
            out.append(expr[j])
            j += 1
        return "".join(out)

    nest_q = 0
    depth_p = depth_b = depth_k = 0
    c_pos = -1
    i = q_pos + 1
    while i < n:
        ch = expr[i]
        if ch in "\"'":
            q = ch
            i += 1
            while i < n:
                if expr[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if expr[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p -= 1
        elif ch == "{":
            depth_b += 1
        elif ch == "}":
            depth_b -= 1
        elif ch == "[":
            depth_k += 1
        elif ch == "]":
            depth_k -= 1
        elif depth_p == 0 and depth_b == 0 and depth_k == 0:
            if ch == "?":
                nest_q += 1
            elif ch == ":":
                if nest_q == 0:
                    c_pos = i
                    break
                nest_q -= 1
        i += 1
    if c_pos < 0:
        return expr
    cond = _translate_ternary(expr[:q_pos].strip())
    t_arm = _translate_ternary(expr[q_pos + 1 : c_pos].strip())
    f_arm = _translate_ternary(expr[c_pos + 1 :].strip())
    return f"(({t_arm}) if ({cond}) else ({f_arm}))"


class _CInt(int):
    """Integer subclass whose `/` matches C++ integer division (truncating toward zero; ZeroDivisionError on /0)."""

    def __new__(cls, val: Any) -> "_CInt":
        return super().__new__(cls, int(val))

    def __truediv__(self, other: Any) -> "_CInt":
        return _CInt(cpp_div(int(self), int(other)))

    def __rtruediv__(self, other: Any) -> "_CInt":
        return _CInt(cpp_div(int(other), int(self)))

    def __add__(self, other: Any) -> "_CInt":
        return _CInt(int(self) + int(other))

    def __radd__(self, other: Any) -> "_CInt":
        return _CInt(int(other) + int(self))

    def __sub__(self, other: Any) -> "_CInt":
        return _CInt(int(self) - int(other))

    def __rsub__(self, other: Any) -> "_CInt":
        return _CInt(int(other) - int(self))

    def __mul__(self, other: Any) -> "_CInt":
        return _CInt(int(self) * int(other))

    def __rmul__(self, other: Any) -> "_CInt":
        return _CInt(int(other) * int(self))

    def __neg__(self) -> "_CInt":
        return _CInt(-int(self))


class _CStrPtr:
    """Models a C `const char*` pointer (nullable) for evaluating getenv/strtol/strcmp helpers."""

    def __init__(self, data: Optional[str], offset: int = 0) -> None:
        self.data = data
        self.offset = offset

    def __bool__(self) -> bool:
        return self.data is not None

    def deref(self) -> int:
        if self.data is None:
            raise ValueError("Null pointer dereference")
        if self.offset >= len(self.data):
            return 0
        return ord(self.data[self.offset])

    def __getitem__(self, idx: int) -> int:
        if self.data is None:
            raise ValueError("Null pointer subscript")
        pos = self.offset + int(idx)
        if pos >= len(self.data):
            return 0
        return ord(self.data[pos])

    def __eq__(self, other: object) -> bool:
        if other is None:
            return self.data is None
        if isinstance(other, _CStrPtr):
            return self.data is other.data and self.offset == other.offset
        return False

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)


def _cpp_min(*args: Any) -> _CInt:
    if len(args) == 1 and isinstance(args[0], (list, tuple, set)):
        return _CInt(min(int(x) for x in args[0]))
    return _CInt(min(int(x) for x in args))


def _cpp_max(*args: Any) -> _CInt:
    if len(args) == 1 and isinstance(args[0], (list, tuple, set)):
        return _CInt(max(int(x) for x in args[0]))
    return _CInt(max(int(x) for x in args))


def _cpp_clamp(val: Any, lo: Any, hi: Any) -> _CInt:
    return _CInt(max(int(lo), min(int(hi), int(val))))


def _cpp_strcmp(ptr: _CStrPtr, lit: str) -> _CInt:
    if ptr.data is None:
        raise ValueError("strcmp on nullptr")
    s = ptr.data[ptr.offset :]
    if s == lit:
        return _CInt(0)
    return _CInt(-1 if s < lit else 1)


def _cpp_strtol(ptr: _CStrPtr, end_box: List[_CStrPtr], base: int) -> _CInt:
    assert base == 10
    if ptr.data is None:
        raise ValueError("strtol on nullptr")
    s = ptr.data[ptr.offset :]
    m = re.match(r"^\s*([+-]?\d+)", s)
    if not m:
        end_box[0] = _CStrPtr(ptr.data, ptr.offset)
        return _CInt(0)
    val = int(m.group(1), 10)
    long_max = (1 << 63) - 1
    long_min = -(1 << 63)
    val = max(long_min, min(long_max, val))
    end_box[0] = _CStrPtr(ptr.data, ptr.offset + m.end())
    return _CInt(val)


def _cpp_expr_to_py(expr: str, ptr_vars: Sequence[str] = ()) -> str:
    """Translate a restricted pure C++ scalar/pointer expression into Python for sandboxed eval."""
    s = expr.strip()
    s = re.sub(r"\bstd::(min|max|clamp)\s*<[^>]+>", r"__cpp_\1", s)
    s = re.sub(r"\bstd::(min|max|clamp)\b", r"__cpp_\1", s)
    s = re.sub(r"\bstd::strcmp\b", "__cpp_strcmp", s)
    s = re.sub(r"\bstrcmp\b", "__cpp_strcmp", s)
    s = re.sub(r"(__cpp_(?:min|max)\s*\()\s*\{([^}]*)\}\s*\)", r"\1[\2])", s)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    s = re.sub(r"'\\0'", "0", s)
    s = re.sub(r"'([^'\\])'", lambda m: str(ord(m.group(1))), s)
    s = re.sub(r"\bnullptr\b", "None", s)
    s = re.sub(r"\bstatic_cast\s*<[^>]+>\s*\(", "_CInt(", s)
    s = re.sub(r"\(\s*(?:int|long|int64_t|size_t)\s*\)", "", s)
    s = re.sub(r"\b(?:int|long|int64_t)\s*\(", "_CInt(", s)
    for pv in ptr_vars:
        s = re.sub(rf"\*\s*\b{re.escape(pv)}\b", f"({pv}.deref())", s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    s = _translate_ternary(s)
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in "\"'":
            q = ch
            out.append(ch)
            i += 1
            while i < n:
                out.append(s[i])
                if s[i] == "\\" and i + 1 < n:
                    out.append(s[i + 1])
                    i += 2
                    continue
                if s[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch.isdigit() and (i == 0 or not (s[i - 1].isalnum() or s[i - 1] == "_")):
            j = i
            while j < n and s[j].isdigit():
                j += 1
            out.append(f"_CInt({s[i:j]})")
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _consume_if_statement(block: str, start: int) -> int:
    """Return end index of a C++ `if (...) ... [else ...]` statement (including `else if` chains)."""
    n = len(block)
    lp = block.find("(", start + 2)
    if lp < 0:
        return n
    rp = _find_matching_delim(block, lp, "(", ")")
    if rp < 0:
        return n
    j = rp + 1
    while j < n and block[j].isspace():
        j += 1
    if j < n and block[j] == "{":
        rb = _find_matching_delim(block, j, "{", "}")
        if rb < 0:
            return n
        end = rb + 1
    elif block.startswith("if", j) and (j + 2 == n or not (block[j + 2].isalnum() or block[j + 2] == "_")):
        end = _consume_if_statement(block, j)
    else:
        semi = block.find(";", j)
        if semi < 0:
            return n
        end = semi + 1

    k = end
    while k < n and block[k].isspace():
        k += 1
    if block.startswith("else", k) and (k + 4 == n or not (block[k + 4].isalnum() or block[k + 4] == "_")):
        k += 4
        while k < n and block[k].isspace():
            k += 1
        if k < n and block[k] == "{":
            rb = _find_matching_delim(block, k, "{", "}")
            if rb >= 0:
                end = rb + 1
        elif block.startswith("if", k) and (k + 2 == n or not (block[k + 2].isalnum() or block[k + 2] == "_")):
            end = _consume_if_statement(block, k)
        else:
            semi = block.find(";", k)
            if semi >= 0:
                end = semi + 1
    return end


@functools.lru_cache(maxsize=4096)
def _compile_cpp_expr(expr: str, ptr_vars: Tuple[str, ...] = ()) -> Any:
    return compile(_cpp_expr_to_py(expr, ptr_vars).strip(), "<cpp_scalar_expr>", "eval")


@functools.lru_cache(maxsize=2048)
def _split_cpp_statements(block: str) -> Tuple[str, ...]:
    """Split a C++ scalar block (including `if/else if/else` chains) into ordered statements."""
    stmts: List[str] = []
    i = 0
    n = len(block)
    while i < n:
        while i < n and block[i].isspace():
            i += 1
        if i >= n:
            break
        if block.startswith("if", i) and (i + 2 == n or not (block[i + 2].isalnum() or block[i + 2] == "_")):
            end = _consume_if_statement(block, i)
            stmts.append(block[i:end].strip())
            i = end
            continue
        semi = block.find(";", i)
        if semi < 0:
            rem = block[i:].strip()
            if rem:
                stmts.append(rem)
            break
        stmts.append(block[i : semi + 1].strip())
        i = semi + 1
    return tuple(stmts)


def _is_void_discard_stmt(stmt_no_semi: str) -> bool:
    """True for `(void)x`, `static_cast<void>(x)`, or comma chains like `(void)tokens, (void)kv_heads`."""
    parts = _split_top_level_commas(stmt_no_semi)
    if not parts:
        return False
    for p in parts:
        p = p.strip()
        if re.fullmatch(r"\(\s*void\s*\)\s*\(?\s*[A-Za-z_]\w*\s*\)?", p):
            continue
        if re.fullmatch(r"static_cast\s*<\s*void\s*>\s*\(\s*[A-Za-z_]\w*\s*\)", p):
            continue
        return False
    return True


def eval_cpp_scalar_block(
    block: str,
    init_env: Dict[str, Any],
    env_map: Optional[Dict[str, Optional[str]]] = None,
) -> int:
    """Sandboxed deterministic evaluator for small pure-C++ integer/env-parser blocks."""
    env: Dict[str, Any] = {
        "_CInt": _CInt,
        "__cpp_min": _cpp_min,
        "__cpp_max": _cpp_max,
        "__cpp_clamp": _cpp_clamp,
        "__cpp_strcmp": _cpp_strcmp,
        "kMusaQsaFuseMaxSplits": _CInt(K_MUSA_FUSE_MAX_SPLITS),
    }
    for k, v in init_env.items():
        env[k] = _CInt(v) if isinstance(v, int) else v
    ptr_vars: List[str] = []

    class _ReturnSignal(Exception):
        def __init__(self, val: int) -> None:
            self.val = int(val)

    def _run_block(src_block: str) -> None:
        for stmt in _split_cpp_statements(src_block):
            s = stmt.strip()
            if not s or s == ";":
                continue

            # if (cond) then_part [else else_part]
            if re.match(r"^if\s*\(", s):
                lp = s.find("(")
                rp = _find_matching_delim(s, lp, "(", ")")
                cond_cpp = s[lp + 1 : rp]
                rest = s[rp + 1 :].strip()
                if rest.startswith("{"):
                    rb = _find_matching_delim(rest, 0, "{", "}")
                    then_blk = rest[1:rb]
                    after_then = rest[rb + 1 :].strip()
                elif re.match(r"^if\s*\(", rest):
                    end_inner = _consume_if_statement(rest, 0)
                    then_blk = rest[:end_inner]
                    after_then = rest[end_inner:].strip()
                else:
                    semi = rest.find(";")
                    then_blk = rest[: semi + 1]
                    after_then = rest[semi + 1 :].strip()
                else_blk = ""
                if after_then.startswith("else"):
                    rem = after_then[4:].strip()
                    if rem.startswith("{"):
                        rb = _find_matching_delim(rem, 0, "{", "}")
                        else_blk = rem[1:rb]
                    else:
                        else_blk = rem
                if eval(_compile_cpp_expr(cond_cpp, tuple(ptr_vars)), {"__builtins__": {}}, env):
                    _run_block(then_blk)
                elif else_blk:
                    _run_block(else_blk)
                continue

            if s.endswith(";"):
                s = s[:-1].strip()

            # (void)tokens; / static_cast<void>(kv_heads); / (void)tokens, (void)kv_heads;
            if _is_void_discard_stmt(s):
                continue

            # return expr
            m_ret = re.match(r"^return\s+(.+)$", s)
            if m_ret:
                val = eval(_compile_cpp_expr(m_ret.group(1), tuple(ptr_vars)), {"__builtins__": {}}, env)
                raise _ReturnSignal(int(val))

            # const char* v = std::getenv("NAME")
            m_env = re.match(
                r"^(?:const\s+)?char\s*\*\s*([A-Za-z_]\w*)\s*=\s*(?:std::)?getenv\s*\(\s*\"([^\"]+)\"\s*\)$",
                s,
            )
            if m_env:
                var, env_name = m_env.group(1), m_env.group(2)
                raw_val = env_map.get(env_name) if env_map else None
                env[var] = _CStrPtr(raw_val, 0)
                if var not in ptr_vars:
                    ptr_vars.append(var)
                continue

            # char* end = nullptr
            m_ptr_decl = re.match(r"^(?:const\s+)?char\s*\*\s*([A-Za-z_]\w*)\s*=\s*(?:nullptr|0|NULL)$", s)
            if m_ptr_decl:
                var = m_ptr_decl.group(1)
                env[var] = _CStrPtr(None, 0)
                if var not in ptr_vars:
                    ptr_vars.append(var)
                continue

            # [const] long/int parsed = std::strtol(v, &end, 10)
            m_strtol = re.match(
                r"^(?:const\s+)?(?:long|int|int64_t|auto)\s+([A-Za-z_]\w*)\s*=\s*"
                r"(?:std::)?strtol\s*\(\s*([A-Za-z_]\w*)\s*,\s*&\s*([A-Za-z_]\w*)\s*,\s*10\s*\)$",
                s,
            )
            if m_strtol:
                out_var, src_var, end_var = m_strtol.group(1), m_strtol.group(2), m_strtol.group(3)
                box = [env.get(end_var, _CStrPtr(None, 0))]
                env[out_var] = _cpp_strtol(env[src_var], box, 10)
                env[end_var] = box[0]
                if end_var not in ptr_vars:
                    ptr_vars.append(end_var)
                continue

            # [const|constexpr] int/long/auto x = expr
            m_decl = re.match(
                r"^(?:const(?:expr)?\s+)?(?:int|long|int64_t|size_t|auto)\s+([A-Za-z_]\w*)\s*=\s*(.+)$",
                s,
            )
            if m_decl:
                var, rhs = m_decl.group(1), m_decl.group(2)
                env[var] = _CInt(eval(_compile_cpp_expr(rhs, tuple(ptr_vars)), {"__builtins__": {}}, env))
                continue

            # Uninitialized scalar declaration: int step
            m_uninit = re.match(r"^(?:int|long|int64_t|size_t)\s+([A-Za-z_]\w*)$", s)
            if m_uninit:
                env[m_uninit.group(1)] = _CInt(0)
                continue

            # Plain assignment x = expr
            m_assign = re.match(r"^([A-Za-z_]\w*)\s*=\s*(.+)$", s)
            if m_assign:
                var, rhs = m_assign.group(1), m_assign.group(2)
                env[var] = _CInt(eval(_compile_cpp_expr(rhs, tuple(ptr_vars)), {"__builtins__": {}}, env))
                continue

            raise ValueError(f"Unsupported statement in C++ scalar block: {s!r}")

    try:
        _run_block(block)
    except _ReturnSignal as r:
        return r.val
    raise ValueError("C++ scalar block exited without returning a value")


def _extract_if_branch(body: str, header_regex: str) -> Optional[str]:
    m = re.search(header_regex, body)
    if not m:
        return None
    lbrace = body.find("{", m.end() - 1)
    if lbrace < 0:
        return None
    rbrace = _find_matching_delim(body, lbrace, "{", "}")
    if rbrace < 0:
        return None
    return body[lbrace + 1 : rbrace]


def _find_call_to_helper(block: str, var_name: str = "skinny_splits") -> Optional[Tuple[str, List[str]]]:
    """Locate any `skinny_splits = ... helper_fn(arg0..arg4)` assignment and return (helper_fn, args)."""
    for am in re.finditer(rf"\b{re.escape(var_name)}\s*=(?!=)", block):
        rhs_start = am.end()
        semi = block.find(";", rhs_start)
        if semi < 0:
            continue
        rhs = block[rhs_start:semi]
        for cm in re.finditer(r"(?:std::)?\b([A-Za-z_]\w*)\s*\(", rhs):
            fn = cm.group(1)
            if fn in ("min", "max", "clamp", "std"):
                continue
            lp = cm.end() - 1
            rp = _find_matching_delim(rhs, lp, "(", ")")
            if rp < 0:
                continue
            args = _split_top_level_commas(rhs[lp + 1 : rp])
            if len(args) == 5:
                return fn, args
    return None


def _classify_calc_arg_roles(
    args: Sequence[str], max_splits_hint_vars: Sequence[str]
) -> Optional[Dict[str, int]]:
    """Map semantic roles {'bound','launch_tokens','kv_heads','env_step','max_splits'} -> arg index."""
    if len(args) != 5:
        return None
    roles: Dict[str, int] = {}
    for idx, a in enumerate(args):
        tok = a.strip()
        if tok == "bound":
            roles["bound"] = idx
        elif tok == "kv_heads":
            roles["kv_heads"] = idx
        elif tok in ("split_step", "env_step", "step_env") or "split_step" in tok:
            roles["env_step"] = idx
        elif tok in ("tokens", "1") or re.fullmatch(r"1[uUlL]?", tok):
            roles["launch_tokens"] = idx
        elif any(h in tok for h in max_splits_hint_vars) or "max_" in tok or "cap" in tok:
            roles["max_splits"] = idx
    if len(roles) != 5 or len(set(roles.values())) != 5:
        return None
    return roles


def _has_early_return_one_guard(body: str, var: str, le_val: int) -> bool:
    """Check presence of `if (var <= le_val) return 1;` (allowing equivalent `var < le_val+1`, reversed cmp, braces)."""
    lt_val = le_val + 1
    v = re.escape(var)
    cond_pat = (
        rf"(?:\b{v}\s*<=\s*{le_val}\b|\b{le_val}\s*>=\s*{v}\b|"
        rf"\b{v}\s*<\s*{lt_val}\b|\b{lt_val}\s*>\s*{v}\b)"
    )
    return bool(
        re.search(
            rf"\bif\s*\(\s*{cond_pat}\s*\)\s*(?:\{{\s*)?return\s+1\s*;\s*(?:\}})?",
            body,
        )
    )


def audit_attention_overhaul_source(src: str) -> List[Violation]:
    """Audit Wave M10-N1 contract invariants (R1..R4) semantically on C++/HIP source text."""
    violations: List[Violation] = []
    clean = strip_cpp_comments_preserve_lines(src)
    in_musa = compute_musa_guard_map(clean)

    fn_qg = extract_function(clean, "ov_musa_qsa_direct_qgroups")
    fn_maxk = extract_function(clean, "ov_musa_qsa_direct_max_keys")
    fn_step = extract_function(clean, "ov_musa_qsa_split_step")
    fn_launch = extract_function(clean, "ov_launch_saw4_hot_tail_musa")

    # ---- R1.1: ov_musa_qsa_direct_qgroups semantic audit ----
    if fn_qg is None:
        violations.append(Violation("R1.1", "Missing ov_musa_qsa_direct_qgroups()"))
    else:
        if "HERD_MUSA_QSA_DIRECT_QGROUPS" not in fn_qg.body:
            violations.append(
                Violation("R1.1", "ov_musa_qsa_direct_qgroups must read HERD_MUSA_QSA_DIRECT_QGROUPS", fn_qg.def_line)
            )
        else:
            qbody = _extract_lambda_or_body(fn_qg.body)
            for env_v, expected in [
                (None, 1), ("", 1), ("0", 0), ("1", 1), ("4", 4), ("2", 1), ("40", 1), ("bad", 1),
            ]:
                try:
                    got = eval_cpp_scalar_block(qbody, {}, {"HERD_MUSA_QSA_DIRECT_QGROUPS": env_v})
                except Exception as exc:
                    violations.append(
                        Violation("R1.1", f"ov_musa_qsa_direct_qgroups eval failed on {env_v!r}: {exc}", fn_qg.def_line)
                    )
                    break
                if got != expected:
                    violations.append(
                        Violation(
                            "R1.1",
                            f"ov_musa_qsa_direct_qgroups({env_v!r}) returned {got}, expected {expected}",
                            fn_qg.def_line,
                        )
                    )
                    break

    # ---- R1.2: ov_musa_qsa_direct_max_keys + direct_qg4 gate ----
    if fn_maxk is None:
        violations.append(Violation("R1.2", "Missing ov_musa_qsa_direct_max_keys()"))
    else:
        mbody = _extract_lambda_or_body(fn_maxk.body)
        for env_v, expected in [
            (None, 2048), ("", 2048), ("0", 2048), ("bad", 2048), ("32", 64), ("2048", 2048), ("8192", 4096),
        ]:
            try:
                got = eval_cpp_scalar_block(mbody, {}, {"HERD_MUSA_QSA_DIRECT_MAX_KEYS": env_v})
            except Exception as exc:
                violations.append(
                    Violation("R1.2", f"ov_musa_qsa_direct_max_keys eval failed on {env_v!r}: {exc}", fn_maxk.def_line)
                )
                break
            if got != expected:
                violations.append(
                    Violation(
                        "R1.2",
                        f"ov_musa_qsa_direct_max_keys({env_v!r}) returned {got}, expected {expected}",
                        fn_maxk.def_line,
                    )
                )
                break

    if fn_launch is None:
        violations.append(Violation("R1.2", "Missing ov_launch_saw4_hot_tail_musa()"))
        return violations

    m_dqg = re.search(r"\bbool\s+direct_qg4\s*=\s*([^;]+);", fn_launch.body)
    if not m_dqg:
        violations.append(Violation("R1.2", "direct_qg4 gate variable missing in ov_launch_saw4_hot_tail_musa", fn_launch.def_line))
    else:
        gate_expr = m_dqg.group(1)
        has_eq4 = bool(
            re.search(r"ov_musa_qsa_direct_qgroups\s*\(\s*\)\s*==\s*4\b", gate_expr)
            or re.search(r"\b4\s*==\s*ov_musa_qsa_direct_qgroups\s*\(\s*\)", gate_expr)
        )
        has_bound_cap = bool(
            re.search(r"\bbound\s*<=\s*ov_musa_qsa_direct_max_keys\s*\(\s*\)", gate_expr)
            or re.search(r"ov_musa_qsa_direct_max_keys\s*\(\s*\)\s*>=\s*bound\b", gate_expr)
        )
        has_and = "&&" in gate_expr and "||" not in gate_expr
        if not (has_eq4 and has_bound_cap and has_and):
            violations.append(
                Violation(
                    "R1.2",
                    f"direct_qg4 gate must enforce (ov_musa_qsa_direct_qgroups()==4 && bound<=ov_musa_qsa_direct_max_keys()); got {gate_expr!r}",
                    fn_launch.def_line,
                )
            )

    # ---- R2.1: ov_musa_qsa_split_step semantic audit ----
    if fn_step is None:
        violations.append(Violation("R2.1", "Missing ov_musa_qsa_split_step()"))
    else:
        if "HERD_MUSA_QSA_SPLIT_STEP" not in fn_step.body:
            violations.append(
                Violation("R2.1", "ov_musa_qsa_split_step must read HERD_MUSA_QSA_SPLIT_STEP", fn_step.def_line)
            )
        else:
            sbody = _extract_lambda_or_body(fn_step.body)
            for env_v, expected in [
                (None, 0), ("", 0), ("0", 0), ("-1", 0), ("-128", 0), ("abc", 0), ("64x", 0),
                ("1", 64), ("32", 64), ("63", 64), ("64", 64), ("128", 128), ("512", 512),
                ("4096", 4096), ("4097", 4096), ("8192", 4096),
            ]:
                try:
                    got = eval_cpp_scalar_block(sbody, {}, {"HERD_MUSA_QSA_SPLIT_STEP": env_v})
                except Exception as exc:
                    violations.append(
                        Violation("R2.1", f"ov_musa_qsa_split_step eval failed on {env_v!r}: {exc}", fn_step.def_line)
                    )
                    break
                if got != expected:
                    violations.append(
                        Violation(
                            "R2.1",
                            f"ov_musa_qsa_split_step({env_v!r}) returned {got}, expected {expected}",
                            fn_step.def_line,
                        )
                    )
                    break

    # ---- R3.3: Extract & audit Window & Single branches from ov_launch_saw4_hot_tail_musa ----
    win_blk = _extract_if_branch(
        fn_launch.body, r"\bif\s*\(\s*tokens\s*>=\s*2\s*&&\s*tokens\s*<=\s*8\s*\)"
    )
    single_blk = _extract_if_branch(
        fn_launch.body, r"\bfor\s*\(\s*int\s+t\s*=\s*0\s*;\s*t\s*<\s*tokens\s*;\s*\+\+t\s*\)"
    )

    helper_name: Optional[str] = None
    active_roles: Optional[Dict[str, int]] = None
    win_roles: Optional[Dict[str, int]] = None

    if win_blk is None:
        violations.append(Violation("R3.3", "Missing window branch if (tokens >= 2 && tokens <= 8)", fn_launch.def_line))
    else:
        if "ov_saw_skinny_window_hot_qg4" not in win_blk:
            violations.append(Violation("R3.3", "Window branch lost direct_qg4 opt-in launch", fn_launch.def_line))
        if re.search(r"/\s*512\b", win_blk):
            violations.append(Violation("R3.3", "Window branch still hardcodes / 512", fn_launch.def_line))
        if re.search(r"/\s*split_step\b", win_blk):
            violations.append(Violation("R3.3", "Window branch divides directly by split_step (div-by-0 when 0!)", fn_launch.def_line))
        m_cap = re.search(
            r"\b(?:const\s+)?int\s+([A-Za-z_]\w*)\s*=\s*[^;]*score_stride\s*/\s*\(\s*tokens\s*\*\s*kRecord\s*\)",
            win_blk,
        )
        if not m_cap:
            violations.append(Violation("R3.3", "Window branch missing score_stride / (tokens * kRecord) cap", fn_launch.def_line))
            cap_var = "max_win_splits"
        else:
            cap_var = m_cap.group(1)
            guarded_cap = bool(
                re.search(rf"\b{re.escape(cap_var)}\s*>=\s*1\b", win_blk)
                or re.search(rf"\b{re.escape(cap_var)}\s*>\s*0\b", win_blk)
                or re.search(rf"\b1\s*<=\s*{re.escape(cap_var)}\b", win_blk)
                or re.search(rf"\b0\s*<\s*{re.escape(cap_var)}\b", win_blk)
            )
            if not guarded_cap:
                violations.append(
                    Violation(
                        "R3.3",
                        f"Window branch missing `{cap_var} >= 1` guard (score buffer overrun when max_win_splits==0!)",
                        fn_launch.def_line,
                    )
                )

        win_call = _find_call_to_helper(win_blk, "skinny_splits")
        if win_call is None:
            violations.append(
                Violation("R3.3", "Window branch does not compute skinny_splits via adaptive helper", fn_launch.def_line)
            )
        else:
            helper_name, win_args = win_call
            win_roles = _classify_calc_arg_roles(win_args, [cap_var])
            if win_roles is None:
                violations.append(
                    Violation(
                        "R3.3",
                        f"Window branch helper call {helper_name}({', '.join(win_args)}) missing expected arguments",
                        fn_launch.def_line,
                    )
                )
            else:
                active_roles = win_roles
                if win_args[win_roles["launch_tokens"]].strip() != "tokens":
                    violations.append(
                        Violation(
                            "R3.3",
                            f"Window branch must pass `tokens` as launch_tokens, got {win_args[win_roles['launch_tokens']]!r}",
                            fn_launch.def_line,
                        )
                    )

    if single_blk is None:
        violations.append(Violation("R3.3", "Missing single-token fallback loop", fn_launch.def_line))
    else:
        if "ov_saw_skinny_hot_qg4" not in single_blk:
            violations.append(Violation("R3.3", "Single loop lost direct_qg4 opt-in launch", fn_launch.def_line))
        if re.search(r"/\s*512\b", single_blk):
            violations.append(Violation("R3.3", "Single loop still hardcodes / 512", fn_launch.def_line))
        if re.search(r"/\s*split_step\b", single_blk):
            violations.append(Violation("R3.3", "Single loop divides directly by split_step (div-by-0 when 0!)", fn_launch.def_line))
        m_scap = re.search(
            r"\b(?:const\s+)?int\s+([A-Za-z_]\w*)\s*=\s*[^;]*score_stride\s*/\s*kRecord\b",
            single_blk,
        )
        scap_var = m_scap.group(1) if m_scap else "max_s_splits"
        if not m_scap:
            violations.append(Violation("R3.3", "Single loop missing score_stride / kRecord cap", fn_launch.def_line))
        single_call = _find_call_to_helper(single_blk, "skinny_splits")
        if single_call is None:
            violations.append(
                Violation("R3.3", "Single loop does not compute skinny_splits via adaptive helper", fn_launch.def_line)
            )
        else:
            s_helper, s_args = single_call
            if helper_name is not None and s_helper != helper_name:
                violations.append(
                    Violation("R3.3", f"Single loop calls {s_helper} != window helper {helper_name}", fn_launch.def_line)
                )
            elif helper_name is None:
                helper_name = s_helper
            s_roles = _classify_calc_arg_roles(s_args, [scap_var])
            if s_roles is None:
                violations.append(
                    Violation("R3.3", f"Single loop helper call {s_helper}({', '.join(s_args)}) invalid args", fn_launch.def_line)
                )
            else:
                if active_roles is None:
                    active_roles = s_roles
                if win_roles is not None and s_roles != win_roles:
                    violations.append(
                        Violation("R3.3", f"Single loop argument ordering {s_roles} != window {win_roles}", fn_launch.def_line)
                    )
                tok_expr = s_args[s_roles["launch_tokens"]].strip()
                if not re.fullmatch(r"1[uUlL]?", tok_expr):
                    violations.append(
                        Violation(
                            "R3.3",
                            f"Single loop MUST pass launch_tokens=1 (not outer `tokens`!), got {tok_expr!r}",
                            fn_launch.def_line,
                        )
                    )

    # ---- R2.2, R3.1 & R3.2: Execute adaptive split helper semantically across probe grids ----
    fn_calc: Optional[ExtractedFunc] = None
    if helper_name is not None:
        fn_calc = extract_function(clean, helper_name)
    if fn_calc is None:
        violations.append(Violation("R3.1", f"Adaptive split helper {helper_name!r} not found"))
    elif active_roles is not None and len(fn_calc.param_names) == 5:
        pnames = fn_calc.param_names
        p_bound = pnames[active_roles["bound"]]
        p_tok = pnames[active_roles["launch_tokens"]]
        p_kv = pnames[active_roles["kv_heads"]]
        p_step = pnames[active_roles["env_step"]]
        p_max = pnames[active_roles["max_splits"]]

        def _invoke_calc(b: int, t: int, kv: int, es: int, ms: int) -> int:
            return eval_cpp_scalar_block(
                fn_calc.body,
                {p_bound: b, p_tok: t, p_kv: kv, p_step: es, p_max: ms},
            )

        # R2.2 probes: explicit env_step > 0 compatibility (NO target truncation!) + env_step==0 div0 check
        r22_probes = [
            (288, 2, 2, 512, 64, "explicit 512 restores old 1-split on b2_288"),
            (1024, 8, 2, 64, 64, "explicit 64 on b8 MUST NOT be truncated by 32-MP target=2"),
            (1280, 2, 2, 512, 64, "explicit 512 gives 3 splits on b2_1280"),
            (1024, 1, 2, 128, 4, "explicit 128 respects max_splits=4 cap"),
            (64, 1, 2, 64, 64, "explicit 64 on bound=64 -> 1"),
            (65, 1, 2, 64, 64, "explicit 64 on bound=65 -> 2"),
            (-64, 1, 2, 64, 8, "degenerate negative bound with explicit env_step still clamps to >= 1"),
            (288, 2, 2, 0, 64, "env_step=0 must not divide by zero"),
        ]
        div0_hit = False
        for b, t, kv, es, ms, desc in r22_probes:
            exp = calc_splits_oracle(b, t, kv, es, ms)
            try:
                got = _invoke_calc(b, t, kv, es, ms)
            except ZeroDivisionError:
                div0_hit = True
                violations.append(Violation("R2.2", f"Division by zero in {helper_name} ({desc})", fn_calc.def_line))
                break
            except Exception as exc:
                violations.append(Violation("R2.2", f"Eval error in {helper_name} ({desc}): {exc}", fn_calc.def_line))
                break
            if es > 0 and got != exp:
                violations.append(
                    Violation(
                        "R2.2",
                        f"{helper_name}(b={b},t={t},kv={kv},step={es},max={ms})={got} != {exp} ({desc})",
                        fn_calc.def_line,
                    )
                )
                break

        # R3.1 explicit early-exit guard checks (closes equivalent-mutant gap on max_splits<=1 & bound<=64)
        if not _has_early_return_one_guard(fn_calc.body, p_max, 1):
            violations.append(
                Violation(
                    "R3.1",
                    f"{helper_name} missing explicit `if ({p_max} <= 1) return 1;` early-exit guard",
                    fn_calc.def_line,
                )
            )
        if not _has_early_return_one_guard(fn_calc.body, p_bound, 64):
            violations.append(
                Violation(
                    "R3.1",
                    f"{helper_name} missing explicit `if ({p_bound} <= 64) return 1;` short-context 0-merge guard",
                    fn_calc.def_line,
                )
            )

        # R3.1 semantic probes across all 13 bounds x 4 max_splits (env_step == 0)
        if not div0_hit:
            r31_failed = False
            for ms in R5_MAX_SPLITS:
                if r31_failed:
                    break
                for b in R5_BOUNDS:
                    exp = calc_splits_oracle(b, 1, 2, 0, ms)
                    try:
                        got = _invoke_calc(b, 1, 2, 0, ms)
                    except ZeroDivisionError:
                        div0_hit = True
                        r31_failed = True
                        break
                    except Exception as exc:
                        violations.append(Violation("R3.1", f"Eval error in {helper_name}: {exc}", fn_calc.def_line))
                        r31_failed = True
                        break
                    if got != exp:
                        violations.append(
                            Violation(
                                "R3.1",
                                f"Wave M10-N1 {helper_name}(b={b},t=1,kv=2,step=0,max={ms})={got} != expected {exp}",
                                fn_calc.def_line,
                            )
                        )
                        r31_failed = True
                        break

        # R3.2 semantic probes: Token-Count & KV-Head Invariance (MTP == NoDraft bit-exactness!)
        if not div0_hit:
            r32_failed = False
            for b in (65, 288, 512, 513, 768, 1024, 1025, 1280, 1536, 2048, 4096):
                if r32_failed:
                    break
                for es in (0, 64, 128, 512):
                    if r32_failed:
                        break
                    for ms in (1, 8, 32):
                        if r32_failed:
                            break
                        try:
                            ref = _invoke_calc(b, 1, 2, es, ms)
                        except ZeroDivisionError:
                            div0_hit = True
                            r32_failed = True
                            break
                        except Exception as exc:
                            violations.append(Violation("R3.2", f"Eval error in {helper_name}: {exc}", fn_calc.def_line))
                            r32_failed = True
                            break
                        for t in (2, 3, 4, 8, 16):
                            for kv in (1, 2, 4, 8):
                                try:
                                    got = _invoke_calc(b, t, kv, es, ms)
                                except Exception as exc:
                                    violations.append(
                                        Violation("R3.2", f"Eval error in {helper_name}: {exc}", fn_calc.def_line)
                                    )
                                    r32_failed = True
                                    break
                                if got != ref:
                                    violations.append(
                                        Violation(
                                            "R3.2",
                                            f"Token/KV-head invariance violated in {helper_name}: "
                                            f"(b={b},t=1,kv=2,step={es},max={ms})={ref} != "
                                            f"(b={b},t={t},kv={kv},step={es},max={ms})={got} "
                                            f"(breaks MTP==NoDraft bit-exactness!)",
                                            fn_calc.def_line,
                                        )
                                    )
                                    r32_failed = True
                                    break
                            if r32_failed:
                                break

    # ---- R4.1: Strict __MUSA_BUILD__ isolation ----
    guarded_funcs = [
        ("ov_musa_qsa_split_step", fn_step),
        ("ov_musa_qsa_direct_qgroups", fn_qg),
        ("ov_musa_qsa_direct_max_keys", fn_maxk),
        ("ov_launch_saw4_hot_tail_musa", fn_launch),
    ]
    if fn_calc is not None:
        guarded_funcs.append((fn_calc.name, fn_calc))
    for fname, fobj in guarded_funcs:
        if fobj is None:
            continue
        if not (in_musa[fobj.def_line] and in_musa[fobj.end_line]):
            violations.append(
                Violation(
                    "R4.1",
                    f"Function `{fname}` (lines {fobj.def_line}-{fobj.end_line}) is not strictly inside active #if defined(__MUSA_BUILD__)",
                    fobj.def_line,
                )
            )

    return violations


# =============================================================================
# 3. Heterogeneous Golden C++ Templates & 28 Targeted Single-Point Mutants (R6)
# =============================================================================

# Golden Style A: Canonical production style with `(void)tokens; (void)kv_heads;`
GOLDEN_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
static inline int ov_musa_qsa_split_step() {
    static const int step = []() -> int {
        const char* v = std::getenv("HERD_MUSA_QSA_SPLIT_STEP");
        if (!v || !*v) return 0;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || parsed <= 0) return 0;
        if (parsed < 64) return 64;
        if (parsed > 4096) return 4096;
        return int(parsed);
    }();
    return step;
}

static inline int ov_musa_qsa_calc_splits(int bound, int tokens, int kv_heads,
                                          int env_step, int max_splits) {
    (void)tokens;
    (void)kv_heads;
    if (max_splits <= 1) return 1;
    if (env_step > 0) {
        return std::max(1, std::min(max_splits, (bound - 1) / env_step + 1));
    }
    if (bound <= 64) return 1;
    if (bound <= 1024) {
        return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));
    }
    if (bound <= 2048) {
        return std::min(max_splits, kMusaQsaFuseMaxSplits);
    }
    return std::max(1, std::min(max_splits, (bound - 1) / 128 + 1));
}

static inline int ov_musa_qsa_direct_qgroups() {
    static const int qg = []() -> int {
        const char* v = std::getenv("HERD_MUSA_QSA_DIRECT_QGROUPS");
        if (!v || !*v) return 1;
        if (v[0] == '0' && v[1] == '\0') return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '4' && v[1] == '\0') return 4;
        return 1;
    }();
    return qg;
}

static inline int ov_musa_qsa_direct_max_keys() {
    static const int max_k = []() -> int {
        const char* v = std::getenv("HERD_MUSA_QSA_DIRECT_MAX_KEYS");
        if (!v || !*v) return 2048;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || parsed <= 0) return 2048;
        if (parsed < 64) return 64;
        if (parsed > 4096) return 4096;
        return int(parsed);
    }();
    return max_k;
}

static void ov_launch_saw4_hot_tail_musa(
    const float* query, int kv_heads, int64_t pos, int tokens, int score_stride,
    const long long* at, int max_keys) {
    const int room = at ? max_keys : (max_keys > 0 ? max_keys : int(pos + tokens));
    const int bound = std::max(1, at ? room : int(pos + tokens));
    const int split_step = ov_musa_qsa_split_step();
    const bool direct_qg4 = (ov_musa_qsa_direct_qgroups() == 4) && (bound <= ov_musa_qsa_direct_max_keys());
    if (tokens >= 2 && tokens <= 8) {
        if (direct_qg4) {
            ov_saw_skinny_window_hot_qg4();
            return;
        }
        const int max_win_splits = std::min(kSkinnySplits, score_stride / (tokens * kRecord));
        const int skinny_splits = (max_win_splits >= 1)
            ? ov_musa_qsa_calc_splits(bound, tokens, kv_heads, split_step, max_win_splits)
            : 0;
        if (skinny_splits >= 1) {
            return;
        }
    }
    for (int t = 0; t < tokens; ++t) {
        if (direct_qg4) {
            ov_saw_skinny_hot_qg4();
            continue;
        }
        const int max_s_splits = std::max(1, std::min(kSkinnySplits, score_stride / kRecord));
        const int skinny_splits = ov_musa_qsa_calc_splits(bound, 1, kv_heads, split_step, max_s_splits);
        (void)skinny_splits;
    }
}
#endif
"""

# Golden Style B: Heterogeneous style
#   - `#ifdef __MUSA_BUILD__` nested in `#if 1`
#   - renamed helper `qsa_splits_exact_n1` with permuted params, unnamed `int /*kv_heads*/`,
#     and `[[maybe_unused]] int n_tok`
#   - `if (cap_splits < 2)`, `if (bound < 65)`, `int gran; if (bound <= 1024) gran = 64; else gran = 128;`
#   - `std::clamp`, `std::strcmp`, reversed `direct_qg4`, explicit `if (cap_win > 0)` guard
GOLDEN_STYLE_B = r"""
#if 1
#ifdef __MUSA_BUILD__
static inline int ov_musa_qsa_split_step() {
    static const int cached = []() -> int {
        const char* raw = std::getenv("HERD_MUSA_QSA_SPLIT_STEP");
        if (raw == nullptr || raw[0] == '\0') return 0;
        char* tail = nullptr;
        long val = std::strtol(raw, &tail, 10);
        if (tail == raw || *tail != '\0' || val <= 0) return 0;
        return int(std::clamp<long>(val, 64L, 4096L));
    }();
    return cached;
}

static inline int qsa_splits_exact_n1(int cap_splits, int /*kv_heads*/,
                                      [[maybe_unused]] int n_tok,
                                      int bound, int override_step) {
    if (cap_splits < 2) {
        return 1;
    }
    if (override_step > 0) {
        const int fixed_n = (bound - 1) / override_step + 1;
        return std::clamp(fixed_n, 1, cap_splits);
    }
    if (bound < 65) {
        return 1;
    }
    if (bound <= 1024) {
        return std::clamp((bound - 1) / 64 + 1, 1, cap_splits);
    }
    if (bound <= 2048) {
        return std::min(cap_splits, kMusaQsaFuseMaxSplits);
    }
    const int needed = (bound - 1) / 128 + 1;
    return std::clamp(needed, 1, cap_splits);
}

static inline int ov_musa_qsa_direct_qgroups() {
    static const int mode = []() -> int {
        const char* env = std::getenv("HERD_MUSA_QSA_DIRECT_QGROUPS");
        if (!env || env[0] == '\0') return 1;
        if (std::strcmp(env, "0") == 0) return 0;
        if (std::strcmp(env, "1") == 0) return 1;
        if (std::strcmp(env, "4") == 0) return 4;
        return 1;
    }();
    return mode;
}

static inline int ov_musa_qsa_direct_max_keys() {
    static const int lim = []() -> int {
        const char* env = std::getenv("HERD_MUSA_QSA_DIRECT_MAX_KEYS");
        if (!env || !*env) return 2048;
        char* endp = nullptr;
        long v = std::strtol(env, &endp, 10);
        if (endp == env || *endp != '\0' || v <= 0) return 2048;
        return int(std::clamp<long>(v, 64L, 4096L));
    }();
    return lim;
}

static void ov_launch_saw4_hot_tail_musa(
    const float* query, int kv_heads, int64_t pos, int tokens, int score_stride,
    const long long* at, int max_keys) {
    const int room = at ? max_keys : int(pos + tokens);
    const int bound = std::max(1, at ? room : int(pos + tokens));
    const int split_step = ov_musa_qsa_split_step();
    const bool direct_qg4 = (ov_musa_qsa_direct_max_keys() >= bound) && (4 == ov_musa_qsa_direct_qgroups());
    if (tokens >= 2 && tokens <= 8) {
        if (direct_qg4) {
            ov_saw_skinny_window_hot_qg4();
            return;
        }
        const int cap_win = std::min(kSkinnySplits, score_stride / (tokens * kRecord));
        int skinny_splits = 0;
        if (cap_win > 0) {
            skinny_splits = qsa_splits_exact_n1(cap_win, kv_heads, tokens, bound, split_step);
        }
        if (skinny_splits >= 1) return;
    }
    for (int t = 0; t < tokens; ++t) {
        if (direct_qg4) {
            ov_saw_skinny_hot_qg4();
            continue;
        }
        const int cap_single = std::max(1, std::min(kSkinnySplits, score_stride / kRecord));
        const int skinny_splits = qsa_splits_exact_n1(cap_single, kv_heads, 1, bound, split_step);
        (void)skinny_splits;
    }
}
#endif
#endif
"""

# Golden Style C: Unnamed parameters + `static_cast<void>` + `std::min({a, b})` + `constexpr`
GOLDEN_STYLE_C = GOLDEN_STYLE_A.replace(
    """static inline int ov_musa_qsa_calc_splits(int bound, int tokens, int kv_heads,
                                          int env_step, int max_splits) {
    (void)tokens;
    (void)kv_heads;
    if (max_splits <= 1) return 1;
    if (env_step > 0) {
        return std::max(1, std::min(max_splits, (bound - 1) / env_step + 1));
    }
    if (bound <= 64) return 1;
    if (bound <= 1024) {
        return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));
    }
    if (bound <= 2048) {
        return std::min(max_splits, kMusaQsaFuseMaxSplits);
    }
    return std::max(1, std::min(max_splits, (bound - 1) / 128 + 1));
}""",
    """static inline int ov_musa_qsa_calc_splits(int bound, int /*tokens*/, int /*kv_heads*/,
                                          int env_step, int max_splits) {
    constexpr int kShortLimit = 64;
    constexpr int kFineLimit = 1024;
    constexpr int kMidLimit = 2048;
    if (1 >= max_splits) return 1;
    if (env_step > 0) return std::max(1, std::min({max_splits, (bound - 1) / env_step + 1}));
    if (64 >= bound) return 1;
    if (bound <= kFineLimit) return std::max(1, std::min({max_splits, (bound - 1) / kShortLimit + 1}));
    if (bound <= kMidLimit) return std::min({max_splits, kMusaQsaFuseMaxSplits});
    return std::max(1, std::min({max_splits, (bound - 1) / 128 + 1}));
}""",
)


def _replace_once(src: str, old: str, new: str) -> str:
    assert old in src, f"Mutant anchor not found: {old!r}"
    assert src.count(old) == 1, f"Mutant anchor not unique: {old!r}"
    return src.replace(old, new, 1)


# 28 targeted single-point mutants: (id, expected_rule_id, description, transform)
MUTANT_SPECS: List[Tuple[str, str, str, Callable[[str], str]]] = [
    (
        "M01",
        "R1.1",
        "direct_qgroups unset returns 4 (old broken default -> 4x KV DRAM amplification)",
        lambda s: _replace_once(
            s,
            'const char* v = std::getenv("HERD_MUSA_QSA_DIRECT_QGROUPS");\n        if (!v || !*v) return 1;',
            'const char* v = std::getenv("HERD_MUSA_QSA_DIRECT_QGROUPS");\n        if (!v || !*v) return 4;',
        ),
    ),
    (
        "M02",
        "R1.1",
        "direct_qgroups invalid fallback returns 4",
        lambda s: _replace_once(
            s,
            "if (v[0] == '4' && v[1] == '\\0') return 4;\n        return 1;",
            "if (v[0] == '4' && v[1] == '\\0') return 4;\n        return 4;",
        ),
    ),
    (
        "M03",
        "R1.1",
        "direct_qgroups drops opt-in =4 support",
        lambda s: _replace_once(
            s,
            "if (v[0] == '4' && v[1] == '\\0') return 4;",
            "if (v[0] == '4' && v[1] == '\\0') return 1;",
        ),
    ),
    (
        "M04",
        "R1.2",
        "direct_qg4 drops bound <= ov_musa_qsa_direct_max_keys() upper bound",
        lambda s: _replace_once(
            s,
            "const bool direct_qg4 = (ov_musa_qsa_direct_qgroups() == 4) && (bound <= ov_musa_qsa_direct_max_keys());",
            "const bool direct_qg4 = (ov_musa_qsa_direct_qgroups() == 4);",
        ),
    ),
    (
        "M05",
        "R1.2",
        "direct_qg4 uses || instead of && (enables qg4 even when qg==1!)",
        lambda s: _replace_once(
            s,
            "const bool direct_qg4 = (ov_musa_qsa_direct_qgroups() == 4) && (bound <= ov_musa_qsa_direct_max_keys());",
            "const bool direct_qg4 = (ov_musa_qsa_direct_qgroups() == 4) || (bound <= ov_musa_qsa_direct_max_keys());",
        ),
    ),
    (
        "M06",
        "R2.1",
        "split_step unset still defaults to 512 instead of 0 sentinel",
        lambda s: _replace_once(
            s,
            'const char* v = std::getenv("HERD_MUSA_QSA_SPLIT_STEP");\n        if (!v || !*v) return 0;',
            'const char* v = std::getenv("HERD_MUSA_QSA_SPLIT_STEP");\n        if (!v || !*v) return 512;',
        ),
    ),
    (
        "M07",
        "R2.1",
        "split_step invalid/non-positive returns 512 instead of 0 sentinel",
        lambda s: _replace_once(
            s,
            "if (end == v || *end != '\\0' || parsed <= 0) return 0;",
            "if (end == v || *end != '\\0' || parsed <= 0) return 512;",
        ),
    ),
    (
        "M08",
        "R2.1",
        "split_step drops lower clamp 64",
        lambda s: _replace_once(
            s,
            "if (parsed < 64) return 64;\n        if (parsed > 4096) return 4096;\n        return int(parsed);\n    }();\n    return step;",
            "if (parsed > 4096) return 4096;\n        return int(parsed);\n    }();\n    return step;",
        ),
    ),
    (
        "M09",
        "R2.1",
        "split_step drops upper clamp 4096",
        lambda s: _replace_once(
            s,
            "if (parsed < 64) return 64;\n        if (parsed > 4096) return 4096;\n        return int(parsed);\n    }();\n    return step;",
            "if (parsed < 64) return 64;\n        return int(parsed);\n    }();\n    return step;",
        ),
    ),
    (
        "M10",
        "R2.2",
        "calc_splits ignores explicit env_step > 0 (breaks =512 compatibility)",
        lambda s: _replace_once(
            s,
            "if (env_step > 0) {\n        return std::max(1, std::min(max_splits, (bound - 1) / env_step + 1));\n    }",
            "if (env_step < 0) {\n        return std::max(1, std::min(max_splits, (bound - 1) / 512 + 1));\n    }",
        ),
    ),
    (
        "M11",
        "R2.2",
        "calc_splits truncates explicit env_step > 0 by 32-MP target",
        lambda s: _replace_once(
            s,
            "if (env_step > 0) {\n        return std::max(1, std::min(max_splits, (bound - 1) / env_step + 1));\n    }",
            "if (env_step > 0) {\n        const int d = std::max(1, kv_heads * std::max(1, tokens));\n        const int t = std::max(1, (32 + d - 1) / d);\n        return std::max(1, std::min({max_splits, (bound - 1) / env_step + 1, t}));\n    }",
        ),
    ),
    (
        "M12",
        "R2.2",
        "calc_splits divides by env_step when env_step == 0 (division by zero!)",
        lambda s: _replace_once(
            s,
            "if (env_step > 0) {\n        return std::max(1, std::min(max_splits, (bound - 1) / env_step + 1));\n    }",
            "if (env_step >= 0) {\n        return std::max(1, std::min(max_splits, (bound - 1) / env_step + 1));\n    }",
        ),
    ),
    (
        "M13",
        "R3.1",
        "Wave M10-N1 regression: reverts bound<=1024 back to old bound<=512 (kills doc_288 e->bound_!)",
        lambda s: _replace_once(
            s,
            "    if (bound <= 1024) {\n        return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));\n    }",
            "    if (bound <= 512) {\n        return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));\n    }\n"
            "    if (bound <= 1024) {\n        return std::max(1, std::min(max_splits, (bound - 1) / 128 + 1));\n    }",
        ),
    ),
    (
        "M14",
        "R3.1",
        "Off-by-one: bound < 1024 instead of bound <= 1024 with step=128 fallback (drops bound=1024 from 16 to 8)",
        lambda s: _replace_once(
            s,
            "    if (bound <= 1024) {\n        return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));\n    }\n"
            "    if (bound <= 2048) {\n        return std::min(max_splits, kMusaQsaFuseMaxSplits);\n    }",
            "    if (bound < 1024) {\n        return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));\n    }",
        ),
    ),
    (
        "M15",
        "R3.1",
        "Over-broad threshold: step=64 up to bound<=2048 without 16-split cap (over-splits 1025..2048 to 20..32!)",
        lambda s: _replace_once(
            s,
            "    if (bound <= 1024) {\n        return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));\n    }\n"
            "    if (bound <= 2048) {\n        return std::min(max_splits, kMusaQsaFuseMaxSplits);\n    }",
            "    if (bound <= 2048) {\n        return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));\n    }",
        ),
    ),
    (
        "M16",
        "R3.1",
        "Deletes short-context early-exit guard `if (bound <= 64) return 1;`",
        lambda s: _replace_once(
            s,
            "    if (bound <= 64) return 1;\n",
            "",
        ),
    ),
    (
        "M17",
        "R3.1",
        "Lazy shortcut: bound <= 128 returns 1 (starves bound=65..128)",
        lambda s: _replace_once(
            s,
            "if (bound <= 64) return 1;",
            "if (bound <= 128) return 1;",
        ),
    ),
    (
        "M18",
        "R3.1",
        "Deletes `if (max_splits <= 1) return 1;` early-exit guard",
        lambda s: _replace_once(
            s,
            "    if (max_splits <= 1) return 1;\n",
            "",
        ),
    ),
    (
        "M19",
        "R3.2",
        "Wave M10-N1 regression: re-introduces target=ceil(32/(kv_heads*tokens)) truncation (breaks MTP==NoDraft!)",
        lambda s: _replace_once(
            s,
            "    return std::max(1, std::min(max_splits, (bound - 1) / 128 + 1));",
            "    const int raw = (bound - 1) / 128 + 1;\n"
            "    const int denom = std::max(1, kv_heads * std::max(1, tokens));\n"
            "    const int target = std::max(1, (32 + denom - 1) / denom);\n"
            "    return std::max(1, std::min({max_splits, raw, target}));",
        ),
    ),
    (
        "M20",
        "R3.2",
        "Sneaky token-dependent cap only when tokens > 1 (evades tokens=1 probes, breaks MTP==NoDraft!)",
        lambda s: _replace_once(
            s,
            "    return std::max(1, std::min(max_splits, (bound - 1) / 128 + 1));",
            "    const int raw = (bound - 1) / 128 + 1;\n"
            "    if (tokens > 1) {\n"
            "        const int denom = std::max(1, kv_heads * tokens);\n"
            "        const int target = std::max(1, (32 + denom - 1) / denom);\n"
            "        return std::max(1, std::min({max_splits, raw, target}));\n"
            "    }\n"
            "    return std::max(1, std::min(max_splits, raw));",
        ),
    ),
    (
        "M21",
        "R3.2",
        "Sneaky kv_heads-only cap target=ceil(32/kv_heads) (violates kv_head invariance & truncates bound=4096)",
        lambda s: _replace_once(
            s,
            "    return std::max(1, std::min(max_splits, (bound - 1) / 128 + 1));",
            "    const int raw = (bound - 1) / 128 + 1;\n"
            "    const int target = std::max(1, (32 + kv_heads - 1) / std::max(1, kv_heads));\n"
            "    return std::max(1, std::min({max_splits, raw, target}));",
        ),
    ),
    (
        "M22",
        "R3.3",
        "Window branch bypasses adaptive helper and hardcodes / 512",
        lambda s: _replace_once(
            s,
            "const int skinny_splits = (max_win_splits >= 1)\n            ? ov_musa_qsa_calc_splits(bound, tokens, kv_heads, split_step, max_win_splits)\n            : 0;",
            "const int skinny_splits = (max_win_splits >= 1)\n            ? std::min(max_win_splits, (bound - 1) / 512 + 1)\n            : 0;",
        ),
    ),
    (
        "M23",
        "R3.3",
        "Window branch omits max_win_splits >= 1 guard (overruns score buffer when max_win_splits==0!)",
        lambda s: _replace_once(
            s,
            "const int skinny_splits = (max_win_splits >= 1)\n            ? ov_musa_qsa_calc_splits(bound, tokens, kv_heads, split_step, max_win_splits)\n            : 0;",
            "const int skinny_splits = ov_musa_qsa_calc_splits(bound, tokens, kv_heads, split_step, max_win_splits);",
        ),
    ),
    (
        "M24",
        "R3.3",
        "Window branch divides directly by split_step (div-by-0 when env_step==0!)",
        lambda s: _replace_once(
            s,
            "const int skinny_splits = (max_win_splits >= 1)\n            ? ov_musa_qsa_calc_splits(bound, tokens, kv_heads, split_step, max_win_splits)\n            : 0;",
            "const int skinny_splits = (max_win_splits >= 1)\n            ? std::min(max_win_splits, (bound - 1) / split_step + 1)\n            : 0;",
        ),
    ),
    (
        "M25",
        "R3.3",
        "Single loop bypasses adaptive helper and hardcodes / 512",
        lambda s: _replace_once(
            s,
            "const int skinny_splits = ov_musa_qsa_calc_splits(bound, 1, kv_heads, split_step, max_s_splits);",
            "const int skinny_splits = std::max(1, std::min(max_s_splits, (bound - 1) / 512 + 1));",
        ),
    ),
    (
        "M26",
        "R3.3",
        "Single loop passes outer `tokens` instead of literal `1`",
        lambda s: _replace_once(
            s,
            "const int skinny_splits = ov_musa_qsa_calc_splits(bound, 1, kv_heads, split_step, max_s_splits);",
            "const int skinny_splits = ov_musa_qsa_calc_splits(bound, tokens, kv_heads, split_step, max_s_splits);",
        ),
    ),
    (
        "M27",
        "R4.1",
        "ov_musa_qsa_calc_splits leaks outside #if defined(__MUSA_BUILD__)",
        lambda s: _replace_once(
            s,
            "static inline int ov_musa_qsa_calc_splits(",
            "#endif\nstatic inline int ov_musa_qsa_calc_splits(",
        ).replace(
            "static inline int ov_musa_qsa_direct_qgroups()",
            "#if defined(__MUSA_BUILD__)\nstatic inline int ov_musa_qsa_direct_qgroups()",
            1,
        ),
    ),
    (
        "M28",
        "R4.1",
        "ov_musa_qsa_direct_qgroups placed inside negated #else branch of __MUSA_BUILD__",
        lambda s: _replace_once(
            s,
            "static inline int ov_musa_qsa_direct_qgroups()",
            "#else\nstatic inline int ov_musa_qsa_direct_qgroups()",
        ).replace(
            "static inline int ov_musa_qsa_direct_max_keys()",
            "#endif\n#if defined(__MUSA_BUILD__)\nstatic inline int ov_musa_qsa_direct_max_keys()",
            1,
        ),
    ),
    (
        "M29",
        "R2.2",
        "Explicit env_step > 0 drops std::max(1, ...) lower clamp (returns <= 0 on degenerate bound)",
        lambda s: _replace_once(
            s,
            "if (env_step > 0) {\n        return std::max(1, std::min(max_splits, (bound - 1) / env_step + 1));\n    }",
            "if (env_step > 0) {\n        return std::min(max_splits, (bound - 1) / env_step + 1);\n    }",
        ),
    ),
]


# =============================================================================
# 4. Algorithm-G Constrained Combinatorial Testing (CCT) Table & Unit Tests
# =============================================================================

@dataclass(frozen=True)
class CctRow:
    case_id: str
    reqs: Tuple[str, ...]
    bound: int
    tokens: int
    kv_heads: int
    score_stride: int
    env_qg: Optional[str]
    env_max_keys: Optional[str]
    env_step: Optional[str]
    fuse_on: bool
    # Expected outcome signature derived from Wave M10-N1 R1..R5
    exp_path: str
    exp_splits: int
    exp_ctas: int
    exp_kv_mult: int
    exp_uses_merge: bool


# Compact table covering all 13 R5 bounds, all 4 tokens, all 4 env_steps, all 4 max_splits regimes,
# MTP==NoDraft pairs, boundary off-by-one sentinels, env overrides, and tight score_stride fallbacks.
CCT_TABLE: Tuple[CctRow, ...] = (
    # --- Core real-machine workloads & MTP(tokens=2) vs NoDraft(tokens=1) invariance pairs ---
    CctRow("g1_288_default", ("R1", "R2", "R3", "R5"), 288, 1, 2, 64 * K_RECORD, None, None, None, False, "single_split", 5, 10, 1, True),
    CctRow("b2_288_default", ("R1", "R2", "R3", "R5"), 288, 2, 2, 64 * K_RECORD, None, None, None, False, "window_split", 5, 20, 1, True),
    CctRow("g1_doc288_bound768", ("R1", "R2", "R3", "R5"), 768, 1, 2, 64 * K_RECORD, None, None, None, False, "single_split", 12, 24, 1, True),
    CctRow("b2_doc288_bound768", ("R1", "R2", "R3", "R5"), 768, 2, 2, 64 * K_RECORD, None, None, None, False, "window_split", 12, 48, 1, True),
    CctRow("g1_1024_step64_edge", ("R1", "R2", "R3", "R5"), 1024, 1, 2, 64 * K_RECORD, None, None, None, False, "single_split", 16, 32, 1, True),
    CctRow("b2_1024_step64_edge", ("R1", "R2", "R3", "R5"), 1024, 2, 2, 64 * K_RECORD, None, None, None, False, "window_split", 16, 64, 1, True),
    CctRow("b4_1024_no_target_trunc", ("R1", "R2", "R3", "R5"), 1024, 4, 2, 128 * K_RECORD, None, None, None, False, "window_split", 16, 128, 1, True),
    CctRow("b8_1024_no_target_trunc", ("R1", "R2", "R3", "R5"), 1024, 8, 2, 256 * K_RECORD, None, None, None, False, "window_split", 16, 256, 1, True),
    CctRow("g1_1280_m10q2_16splits", ("R1", "R2", "R3", "R5"), 1280, 1, 2, 64 * K_RECORD, None, None, None, False, "single_split", 16, 32, 1, True),
    CctRow("b2_1280_m10q2_16splits_exact", ("R1", "R2", "R3", "R5"), 1280, 2, 2, 64 * K_RECORD, None, None, None, False, "window_split", 16, 64, 1, True),
    # --- Short-context <= 64 direct split=1 (0-atomic, 0-merge across all batch sizes) ---
    CctRow("b1_1_min_bound", ("R1", "R3", "R5"), 1, 1, 2, 64 * K_RECORD, None, None, None, False, "single_direct1", 1, 2, 1, False),
    CctRow("b1_64_direct1", ("R1", "R3", "R5"), 64, 1, 2, 64 * K_RECORD, None, None, None, True, "single_direct1", 1, 2, 1, False),
    CctRow("b2_64_direct1", ("R1", "R3", "R5"), 64, 2, 2, 64 * K_RECORD, None, None, None, True, "window_direct1", 1, 4, 1, False),
    CctRow("b8_64_direct1", ("R1", "R3", "R5"), 64, 8, 2, 64 * K_RECORD, None, None, None, False, "window_direct1", 1, 16, 1, False),
    # --- Boundary sentinels (65, 512, 513, 1025, 1536, 2048, 4096) ---
    CctRow("b1_65_above_64", ("R3", "R5"), 65, 1, 2, 64 * K_RECORD, None, None, None, False, "single_split", 2, 4, 1, True),
    CctRow("b1_512_step64", ("R3", "R5"), 512, 1, 2, 64 * K_RECORD, None, None, None, False, "single_split", 8, 16, 1, True),
    CctRow("b1_513_still_step64", ("R3", "R5"), 513, 1, 2, 64 * K_RECORD, None, None, None, False, "single_split", 9, 18, 1, True),
    CctRow("b2_513_still_step64", ("R3", "R5"), 513, 2, 2, 64 * K_RECORD, None, None, None, True, "window_fused", 9, 36, 1, False),
    CctRow("b1_1025_m10q2_16splits", ("R3", "R5"), 1025, 1, 2, 64 * K_RECORD, None, None, None, False, "single_split", 16, 32, 1, True),
    CctRow("b2_1025_m10q2_16splits", ("R3", "R5"), 1025, 2, 2, 64 * K_RECORD, None, None, None, False, "window_split", 16, 64, 1, True),
    CctRow("b2_1536_m10q2_16splits", ("R3", "R5"), 1536, 2, 2, 64 * K_RECORD, None, None, None, True, "window_fused", 16, 64, 1, False),
    CctRow("b1_2048_step128_fused", ("R3", "R5"), 2048, 1, 2, 64 * K_RECORD, None, None, None, True, "single_fused", 16, 32, 1, False),
    CctRow("b1_4096_step128_32splits", ("R3", "R5"), 4096, 1, 2, 32 * K_RECORD, None, None, None, True, "single_split", 32, 64, 1, True),
    CctRow("b2_4096_step128_32splits", ("R3", "R5"), 4096, 2, 2, 64 * K_RECORD, None, None, None, False, "window_split", 32, 128, 1, True),
    # --- R1: Direct QG4 opt-in & invalid env & max_keys boundary interactions ---
    CctRow("qg4_optin_win_1280", ("R1", "R5"), 1280, 2, 2, 64 * K_RECORD, "4", None, None, False, "window_qg4", 1, 16, 4, False),
    CctRow("qg4_optin_single_2048", ("R1", "R5"), 2048, 1, 2, 64 * K_RECORD, "4", "2048", None, False, "single_qg4", 1, 8, 4, False),
    CctRow("qg4_over_max_keys_2049", ("R1", "R3", "R5"), 2049, 2, 2, 64 * K_RECORD, "4", "2048", None, False, "window_split", 17, 68, 1, True),
    CctRow("qg4_custom_max_keys_256", ("R1", "R3", "R5"), 288, 2, 2, 64 * K_RECORD, "4", "256", None, False, "window_split", 5, 20, 1, True),
    CctRow("qg_invalid_bad_safe", ("R1", "R3", "R5"), 1280, 2, 2, 64 * K_RECORD, "bad", "invalid", None, False, "window_split", 16, 64, 1, True),
    CctRow("qg_zero_explicit", ("R1", "R3", "R5"), 768, 2, 2, 64 * K_RECORD, "0", None, None, False, "window_split", 12, 48, 1, True),
    # --- R2: Explicit HERD_MUSA_QSA_SPLIT_STEP overrides (64, 128, 512), clamping, invalid/0 sentinels ---
    CctRow("step_64_b2_1280_explicit", ("R2", "R5"), 1280, 2, 2, 64 * K_RECORD, None, None, "64", False, "window_split", 20, 80, 1, True),
    CctRow("step_128_b2_768_explicit", ("R2", "R5"), 768, 2, 2, 64 * K_RECORD, None, None, "128", False, "window_split", 6, 24, 1, True),
    CctRow("step_512_b2_288_compat", ("R2", "R5"), 288, 2, 2, 64 * K_RECORD, None, None, "512", False, "window_direct1", 1, 4, 1, False),
    CctRow("step_512_b2_1280_compat", ("R2", "R5"), 1280, 2, 2, 64 * K_RECORD, None, None, "512", False, "window_split", 3, 12, 1, True),
    CctRow("step_64_b8_no_target_trunc", ("R2", "R5"), 1024, 8, 2, 128 * K_RECORD, None, None, "64", False, "window_split", 16, 256, 1, True),
    CctRow("step_32_clamps_to_64", ("R2", "R5"), 288, 1, 2, 64 * K_RECORD, None, None, "32", False, "single_split", 5, 10, 1, True),
    CctRow("step_8192_clamps_to_4096", ("R2", "R5"), 4096, 2, 2, 64 * K_RECORD, None, None, "8192", False, "window_direct1", 1, 4, 1, False),
    CctRow("step_zero_adaptive", ("R2", "R3", "R5"), 768, 2, 2, 64 * K_RECORD, None, None, "0", False, "window_split", 12, 48, 1, True),
    CctRow("step_neg_adaptive", ("R2", "R3", "R5"), 1280, 2, 2, 64 * K_RECORD, None, None, "-1", False, "window_split", 16, 64, 1, True),
    CctRow("step_garbage_adaptive", ("R2", "R3", "R5"), 1024, 4, 2, 128 * K_RECORD, None, None, "64x", False, "window_split", 16, 128, 1, True),
    # --- R3.3: Tight score_stride caps (max_splits in {0, 1, 8}), Window->Single fallback, tokens>8, kv_heads ---
    CctRow("tight_stride_win_max8", ("R3", "R5"), 1024, 2, 2, 16 * K_RECORD, None, None, None, False, "window_split", 8, 32, 1, True),
    CctRow("tight_stride_win_max1", ("R3", "R5"), 1024, 2, 2, 2 * K_RECORD, None, None, None, False, "window_direct1", 1, 4, 1, False),
    CctRow("tight_stride_win_max0_fallback", ("R3", "R5"), 1024, 8, 2, 4 * K_RECORD, None, None, None, False, "single_split", 4, 8, 1, True),
    CctRow("tight_stride_single_max1", ("R3", "R5"), 4096, 1, 2, 1 * K_RECORD, None, None, None, False, "single_direct1", 1, 2, 1, False),
    CctRow("tokens16_single_uses_1", ("R3", "R5"), 1024, 16, 2, 64 * K_RECORD, None, None, None, False, "single_split", 16, 32, 1, True),
    CctRow("kv4_4096_no_target_trunc", ("R3", "R5"), 4096, 1, 4, 32 * K_RECORD, None, None, None, False, "single_split", 32, 128, 1, True),
    CctRow("kv1_1024_b1_step64", ("R3", "R5"), 1024, 1, 1, 64 * K_RECORD, None, None, None, True, "single_fused", 16, 16, 1, False),
)


class TestWaveM10M1BehavioralOracleAndCCT(unittest.TestCase):
    """R5: Compact table-driven CCT + 4D coordinate invariants + 12 adversarial counterexamples."""

    def test_cct_matrix_and_physical_invariants(self) -> None:
        covered_reqs = set()
        covered_bounds = set()
        covered_tokens = set()
        covered_steps = set()
        for row in CCT_TABLE:
            covered_reqs.update(row.reqs)
            covered_bounds.add(row.bound)
            covered_tokens.add(row.tokens)
            covered_steps.add(parse_split_step_oracle(row.env_step))
            with self.subTest(case=row.case_id, reqs=row.reqs):
                out = simulate_dispatch_oracle(
                    bound=row.bound,
                    tokens=row.tokens,
                    kv_heads=row.kv_heads,
                    score_stride=row.score_stride,
                    env_qg=row.env_qg,
                    env_max_keys=row.env_max_keys,
                    env_step=row.env_step,
                    fuse_on=row.fuse_on,
                )
                self.assertEqual(out.path, row.exp_path)
                self.assertEqual(out.splits, row.exp_splits)
                self.assertEqual(out.active_ctas, row.exp_ctas)
                self.assertEqual(out.kv_read_mult, row.exp_kv_mult)
                self.assertEqual(out.uses_merge, row.exp_uses_merge)
                self.assertLessEqual(
                    out.score_floats_needed,
                    out.score_stride,
                    f"{row.case_id}: score buffer overrun {out.score_floats_needed} > {out.score_stride}",
                )
                if row.env_qg != "4":
                    self.assertEqual(out.kv_read_mult, 1)

        self.assertEqual(covered_reqs, {"R1", "R2", "R3", "R5"})
        self.assertTrue(set(R5_BOUNDS).issubset(covered_bounds))
        self.assertTrue(set(R5_TOKENS).issubset(covered_tokens))
        self.assertTrue(set(R5_ENV_STEPS).issubset(covered_steps))

    def test_r5_full_4d_coordinate_grid_and_token_invariance(self) -> None:
        """Exhaustive 4D coordinate check: 13 bounds x 4 tokens x 4 env_steps x 4 max_splits = 832 pts."""
        checked = 0
        for b in R5_BOUNDS:
            for es in R5_ENV_STEPS:
                for ms in R5_MAX_SPLITS:
                    ref = calc_splits_oracle(b, 1, 2, es, ms)
                    # Closed-form contract verification
                    if ms <= 1:
                        self.assertEqual(ref, 1)
                    elif es > 0:
                        self.assertEqual(ref, max(1, min(ms, (b - 1) // es + 1)))
                    elif b <= 64:
                        self.assertEqual(ref, 1)
                    elif b <= 1024:
                        self.assertEqual(ref, max(1, min(ms, (b - 1) // 64 + 1)))
                    elif b <= 2048:
                        self.assertEqual(ref, min(ms, K_MUSA_FUSE_MAX_SPLITS))
                    else:
                        self.assertEqual(ref, max(1, min(ms, (b - 1) // 128 + 1)))

                    # Token-count & kv_head invariance (MTP == NoDraft bit-exactness)
                    for t in R5_TOKENS:
                        for kv in (1, 2, 4):
                            got = calc_splits_oracle(b, t, kv, es, ms)
                            self.assertEqual(
                                got,
                                ref,
                                f"Invariance broken at (b={b},t={t},kv={kv},es={es},ms={ms}): {got} != {ref}",
                            )
                        checked += 1

        self.assertEqual(checked, len(R5_BOUNDS) * len(R5_TOKENS) * len(R5_ENV_STEPS) * len(R5_MAX_SPLITS))

        # Dispatch-level MTP (tokens=2) vs NoDraft (tokens=1) split identity across all 13 bounds
        for b in R5_BOUNDS:
            nodraft = simulate_dispatch_oracle(bound=b, tokens=1, score_stride=128 * K_RECORD)
            mtp2 = simulate_dispatch_oracle(bound=b, tokens=2, score_stride=128 * K_RECORD)
            mtp4 = simulate_dispatch_oracle(bound=b, tokens=4, score_stride=256 * K_RECORD)
            self.assertEqual(nodraft.splits, mtp2.splits, f"MTP2 != NoDraft splits at bound={b}")
            self.assertEqual(nodraft.splits, mtp4.splits, f"MTP4 != NoDraft splits at bound={b}")
            self.assertEqual(nodraft.kv_read_mult, 1)
            self.assertEqual(mtp2.kv_read_mult, 1)

    def test_adversarial_counterexample_witnesses(self) -> None:
        """12 constructive negative witnesses falsifying real-machine regressions & DevOps shortcuts."""
        # W1 (Wave M10-N1 Hardware Witness #1): Old bound<=512 misclassifies (512, 1024] (doc_288 e->bound_)!
        def calc_old_512(b: int, t: int, kv: int, es: int, ms: int) -> int:
            del t, kv
            if ms <= 1:
                return 1
            if es > 0:
                return max(1, min(ms, (b - 1) // es + 1))
            if b <= 64:
                return 1
            step = 64 if b <= 512 else 128
            return max(1, min(ms, (b - 1) // step + 1))

        for b, old_sp, new_sp in ((513, 5, 9), (768, 6, 12), (1024, 8, 16)):
            self.assertEqual(calc_old_512(b, 2, 2, 0, 32), old_sp)
            self.assertEqual(calc_splits_oracle(b, 2, 2, 0, 32), new_sp)
            self.assertGreater(new_sp, old_sp)

        # W2 (Wave M10-N1 Hardware Witness #2): Old target=ceil(32/(kv*tokens)) breaks MTP==NoDraft exactness!
        def calc_old_target(b: int, t: int, kv: int, es: int, ms: int) -> int:
            if ms <= 1:
                return 1
            if es > 0:
                return max(1, min(ms, (b - 1) // es + 1))
            if b <= 64:
                return 1
            step = 64 if b <= 1024 else 128
            raw = (b - 1) // step + 1
            denom = max(1, kv * max(1, t))
            target = max(1, (32 + denom - 1) // denom)
            return max(1, min(ms, raw, target))

        # Even after raising threshold to 1024, keeping `target` splits NoDraft(t=1) vs MTP(t=2/4/8)!
        self.assertNotEqual(calc_old_target(1024, 1, 2, 0, 32), calc_old_target(1024, 2, 2, 0, 32))  # 16 vs 8
        self.assertNotEqual(calc_old_target(1280, 1, 2, 0, 32), calc_old_target(1280, 2, 2, 0, 32))  # 10 vs 8
        self.assertNotEqual(calc_old_target(1280, 1, 2, 0, 32), calc_old_target(1280, 4, 2, 0, 32))  # 10 vs 4
        self.assertNotEqual(calc_old_target(1280, 1, 2, 0, 32), calc_old_target(1280, 8, 2, 0, 32))  # 10 vs 2
        # Wave M10-N1 + M10-Q2 oracle keeps identical reduction tree across all token counts:
        for b, exp in ((1024, 16), (1280, 16), (4096, 32)):
            for t in (1, 2, 4, 8):
                self.assertEqual(calc_splits_oracle(b, t, 2, 0, 32), exp)

        # W3: Default qg=4 causes 4x KV DRAM read amplification on L2=0 S80
        w3 = simulate_dispatch_oracle(bound=1280, tokens=2, qg_fn=lambda v: 4 if not v else int(v))
        self.assertEqual(w3.kv_read_mult, 4)
        self.assertEqual(simulate_dispatch_oracle(bound=1280, tokens=2).kv_read_mult, 1)

        # W4: Using env_step == 0 directly as divisor crashes with division by zero
        def calc_div0(b: int, t: int, kv: int, es: int, ms: int) -> int:
            del t, kv
            return max(1, min(ms, cpp_div(b - 1, es) + 1))

        with self.assertRaises(ZeroDivisionError):
            simulate_dispatch_oracle(bound=288, tokens=2, calc_fn=calc_div0)

        # W5: Omitting `max_win_splits >= 1` guard causes score buffer overrun when max_win_splits == 0!
        w5 = simulate_dispatch_oracle(
            bound=1024, tokens=8, score_stride=4 * K_RECORD, window_guard_max_splits=False
        )
        self.assertGreater(w5.score_floats_needed, w5.score_stride)
        safe = simulate_dispatch_oracle(bound=1024, tokens=8, score_stride=4 * K_RECORD)
        self.assertEqual(safe.path, "single_split")
        self.assertLessEqual(safe.score_floats_needed, safe.score_stride)

        # W6: Off-by-one `bound < 1024` drops bound=1024 from 16 splits to 8 splits
        def calc_lt1024(b: int, t: int, kv: int, es: int, ms: int) -> int:
            del t, kv, es
            step = 64 if b < 1024 else 128
            return max(1, min(ms, (b - 1) // step + 1))

        self.assertEqual(simulate_dispatch_oracle(bound=1024, tokens=1, calc_fn=calc_lt1024).splits, 8)
        self.assertEqual(simulate_dispatch_oracle(bound=1024, tokens=1).splits, 16)

        # W7: Over-broad `bound <= 2048` over-splits 1025..2048 (breaks kMusaQsaFuseMaxSplits=16!)
        def calc_le2048(b: int, t: int, kv: int, es: int, ms: int) -> int:
            del t, kv, es
            step = 64 if b <= 2048 else 128
            return max(1, min(ms, (b - 1) // step + 1))

        w7 = simulate_dispatch_oracle(bound=1280, tokens=2, fuse_on=True, calc_fn=calc_le2048)
        self.assertEqual((w7.splits, w7.uses_merge), (20, True))
        ok7 = simulate_dispatch_oracle(bound=1280, tokens=2, fuse_on=True)
        self.assertEqual((ok7.splits, ok7.uses_merge), (16, False))

        # W8: Lazy `bound <= 128 -> 1` kills parallelism at bound=65 & bound=128; bound<=64 stays 1-split
        def calc_le128(b: int, t: int, kv: int, es: int, ms: int) -> int:
            if b <= 128:
                return 1
            return calc_splits_oracle(b, t, kv, es, ms)

        self.assertEqual(simulate_dispatch_oracle(bound=65, tokens=1, calc_fn=calc_le128).splits, 1)
        self.assertEqual(simulate_dispatch_oracle(bound=65, tokens=1).splits, 2)
        self.assertEqual(simulate_dispatch_oracle(bound=64, tokens=2, fuse_on=True).path, "window_direct1")

        # W9: Missing `bound <= max_keys` lets qg=4 fire at bound=2049 (> 2048)
        w9 = simulate_dispatch_oracle(bound=2049, tokens=2, env_qg="4", check_max_keys_gate=False)
        self.assertEqual(w9.path, "window_qg4")
        self.assertEqual(simulate_dispatch_oracle(bound=2049, tokens=2, env_qg="4").path, "window_split")

        # W10: Unclamped env_step="32" over-splits bound=288 to 9 (clamped 64 gives 5); explicit step ignores target
        w10 = simulate_dispatch_oracle(
            bound=288, tokens=1, env_step="32", step_fn=lambda v: int(v) if v else 0
        )
        self.assertEqual(w10.splits, 9)
        self.assertEqual(simulate_dispatch_oracle(bound=288, tokens=1, env_step="32").splits, 5)
        self.assertEqual(
            simulate_dispatch_oracle(bound=1024, tokens=8, score_stride=128 * K_RECORD, env_step="64").splits, 16
        )

        # W11: Keeping old default split_step=512 starves b2_doc288 (bound=768) at 8 CTAs vs 48 CTAs
        w11 = simulate_dispatch_oracle(bound=768, tokens=2, step_fn=lambda v: 512 if not v else int(v))
        self.assertEqual((w11.splits, w11.active_ctas), (2, 8))
        self.assertEqual(simulate_dispatch_oracle(bound=768, tokens=2).splits, 12)

        # W12: Tight max_splits=8 caps bound=1024 from 16 -> 8; max_splits=0/1 returns 1 safely
        self.assertEqual(calc_splits_oracle(1024, 1, 2, 0, 8), 8)
        self.assertEqual(calc_splits_oracle(1024, 1, 2, 0, 1), 1)
        self.assertEqual(calc_splits_oracle(1024, 1, 2, 0, 0), 1)


class TestWaveM10M1MetaQA(unittest.TestCase):
    """R6: Closed-loop Meta-QA proving 0% FP across 3 heterogeneous Goldens and 100% mutant kill."""

    def test_heterogeneous_goldens_zero_false_positives(self) -> None:
        goldens = (
            ("GoldenStyleA", GOLDEN_STYLE_A),
            ("GoldenStyleB", GOLDEN_STYLE_B),
            ("GoldenStyleC", GOLDEN_STYLE_C),
        )
        for name, src in goldens:
            with self.subTest(golden=name):
                viols = audit_attention_overhaul_source(src)
                self.assertEqual(viols, [], f"{name} triggered false positive(s): {viols}")

    def test_single_point_mutants_exact_rule_kill(self) -> None:
        self.assertGreaterEqual(len(MUTANT_SPECS), 22)
        killed = 0
        for mid, exp_rule, desc, mutator in MUTANT_SPECS:
            with self.subTest(mutant=mid, rule=exp_rule, desc=desc):
                mutated = mutator(GOLDEN_STYLE_A)
                self.assertNotEqual(mutated, GOLDEN_STYLE_A, f"{mid} produced no mutation")
                viols = audit_attention_overhaul_source(mutated)
                rule_ids = {v.rule_id for v in viols}
                self.assertIn(
                    exp_rule,
                    rule_ids,
                    f"{mid} ({desc}) escaped expected rule {exp_rule}; got {viols}",
                )
                killed += 1
        self.assertEqual(killed, len(MUTANT_SPECS))


class TestWaveM10M1LiveRepoAudit(unittest.TestCase):
    """R1..R4 & R6: Live semantic contract audit against features/turboquant-kv/src/attention_overhaul.hip."""

    def test_live_attention_overhaul_contract(self) -> None:
        self.assertTrue(os.path.isfile(LIVE_HIP_PATH), f"Missing target file: {LIVE_HIP_PATH}")
        with open(LIVE_HIP_PATH, "r", encoding="utf-8") as f:
            src = f.read()
        viols = audit_attention_overhaul_source(src)
        self.assertEqual(
            viols,
            [],
            "Live repo Wave M10-N1 contract violation(s):\n"
            + "\n".join(f"  [{v.rule_id}] line {v.line}: {v.detail}" for v in viols),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
