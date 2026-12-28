#!/usr/bin/env python3
"""
Wave R20-PP2 Independent Adversarial QA Suite
(Constrained Combinatorial Testing + Algorithm G Coordinates +
 Live C++20 Subprocess Table-Driven Verification + 13-Mutant Adversarial Kill Matrix).

Target: ROCm Sym-PP2 2-Stream `--batch-mtp` Bridge (batch-copy-draft/src/seams.cpp)
        + HIP BGEN MTP Tik-Tok Wiring, DRW2B `whole_rec_=true` Fix, and
        Engine::open/load Split Preservation (grouped-moe/src/seams.cpp).

Ordered Requirements (N = 5, precedence & dependency order):
  R1  batch-copy-draft/src/seams.cpp (STRATA_USE_HIP):
      Dual-mode `steps_guesses(const Engine* e0)` bridge contract:
      - HERD_ROCM_SYM_PP=1 (mutually exclusive with HERD_ROCM_SYM_TP2=1) accepts
        valid PP2 topology (split_, next_, dev0==0, dev1==1, !e1->next_, !e0->draft_,
        e1->draft_, e1->hn_!=nullptr, !block_guess_ on both, batch_heads() on both,
        opt_.batch_mtp, window>=2 on both, snapshot available when rec_n_>0) -> true,
        EVEN WHEN e0->hn_ == nullptr (GPU0 has no blk.40 draft under PP2!).
      - HERD_ROCM_SYM_PP=1 fails closed (false) on non-PP2 / malformed topologies:
        e0->draft_==true, !e1->draft_, !e1->hn_, e0/e1 block_guess_, !batch_mtp,
        e0/e1 window<2, !batch_heads on either, !split_, !next_, 3-card chain,
        swapped device ids, or missing snapshots when rec_n_>0 (either card).
      - HERD_ROCM_SYM_PP=1 && HERD_ROCM_SYM_TP2=1 mutex conflict never silently
        enables PP2 (must fail-closed false or SIGABRT).
      - HERD_ROCM_SYM_TP2=1 preserves exact TP2 contract (both draft_ & hn_, step_snap_).
      - Both unset/"0" preserves exact fallback `verifying == e || original_guesses(e)`.
      - Malformed HERD_ROCM_SYM_PP ("2", "true", "yes", "on", " 1", "10", "-1") NEVER
        silently evaluates as "1" (must either fail-closed OFF or SIGABRT).
  R2  batch-copy-draft/src/seams.cpp (STRATA_USE_HIP):
      `open_engine(const Options& o)` hook preserves `o.draft == true` when
      HERD_ROCM_SYM_PP=1 (and when HERD_ROCM_SYM_TP2=1), keeps default-OFF
      qwen4exp draft suppression intact when both are OFF, and never treats
      malformed HERD_ROCM_SYM_PP values as "1".
  R3  grouped-moe/src/seams.cpp (STRATA_USE_HIP):
      `musa_sym_pp_bgen_step` routes PP2 batches with `e0.steps_guesses()` to
      `musa_sym_pp_bgen_mtp_tiktok` (zero `!sym_tp2_enabled_by_env()` early-return
      blockade), `musa_sym_pp_bgen_mtp_tiktok` is genuinely defined in HIP_HOST
      with zero MUSA-only `musaGraph*`/`musaFunc*`/`musaKernel*`/`musaSuccess`
      leaks, and MUSA_HOST / CUDA_HOST views remain clean and balanced.
  R4  grouped-moe/src/seams.cpp (`sym_pp_draft_rows_and_batch_fused_argmax`):
      Wave X24-A eager `whole_rec_` fix: `e->whole_rec_ = true;` replaces the
      `e->whole_rec_ = e->recording_;` typo while preserving `WholeRecGuard` RAII
      restoration across both normal return and exception unwind (verified statically
      and via live C++20 state-transition simulation).
  R5  grouped-moe/src/seams.cpp (STRATA_USE_HIP):
      Dynamic `register_seams()`-bound `Engine::open` & `Engine::load` handlers
      preserve PP2 20+20 layer split (`e->lo_`, `e->end_`) and do NOT abort PP2
      under TP2-only `dump`/`prompt_batch < kStageRows` guards when
      HERD_ROCM_SYM_PP=1 && HERD_ROCM_SYM_TP2=0, while preserving TP2 behavior
      when HERD_ROCM_SYM_TP2=1 and zero-overhead pass-through when both OFF.

Algorithm G Axes:
  - Env axis      : HERD_ROCM_SYM_PP x HERD_ROCM_SYM_TP2 (valid, unset, mutex, 7 malformed tokens)
  - Topology axis : {split_, next_, e1->next_, dev0, dev1} x {e0/e1 draft_, e0/e1 hn_}
  - Gate axis     : {batch_mtp, e0/e1 window, e0/e1 block_guess_, e0/e1 batch_heads}
  - Snapshot axis : {rec_n_==0, step_snap_ present, e0/e1 missing snaps}
  - Open/Load axis: {o.draft, o.batch_mtp, o.layer_split, o.dump, o.prompt_batch, e->lo_, e->end_}
  - WholeRec axis : {recording_ in {false, true}} x {init whole_rec_ in {false, true}} x {normal, throw}
  - Build axis    : {HIP_HOST, MUSA_HOST, CUDA_HOST}

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r20_pp2_b2_mtp_bridge_test.py -v
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_BCD_SEAMS = REPO_ROOT / "features" / "batch-copy-draft" / "src" / "seams.cpp"
SRC_GM_SEAMS = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_BCD_HIP_STEPS_GUESSES_BRIDGE",
    "R2_BCD_HIP_OPEN_PRESERVES_DRAFT",
    "R3_GM_HIP_BGEN_MTP_TIKTOK_WIRING",
    "R4_GM_DRW2B_WHOLE_REC_EAGER_TRUE",
    "R5_GM_HIP_ENGINE_OPEN_LOAD_PP2_SAFE",
)

CCT_COVERED_SUBSETS: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (("R1",), "Live C++20 subprocess table: 11 Env modes (valid/mutex/7 malformed) x 21 adversarial Engine topologies"),
    (("R2",), "Live C++20 subprocess table: 14 open_engine(Options) witnesses across PP/TP2/OFF/malformed/arch/split"),
    (("R1", "R2"), "3-mode preprocessor isolation (HIP_HOST/MUSA_HOST/CUDA_HOST) + register_seams binding audit"),
    (("R3",), "grouped-moe HIP_HOST bgen_step -> bgen_mtp_tiktok routing, definition presence, 0 musaGraph* leak"),
    (("R4",), "sym_pp_draft_rows_and_batch_fused_argmax static + live C++20 8-row WholeRecGuard state/exception sim"),
    (("R5",), "Live C++20 subprocess table: 10 dynamic Engine::open/load witnesses across PP=1/TP2=1/OFF"),
    (("R1", "R2", "R3", "R4", "R5"), "Canonical Golden 0-FP self-check + 13/13 single-fault adversarial mutant kill matrix"),
)

COMPILE_MODES: Dict[str, Dict[str, int]] = {
    "HIP_HOST": {"STRATA_USE_HIP": 1, "__HIP_PLATFORM_AMD__": 1},
    "MUSA_HOST": {"__MUSA_BUILD__": 1, "STRATA_ENABLE_MUSA": 1},
    "CUDA_HOST": {"STRATA_USE_CUDA": 1},
}


@dataclass(frozen=True)
class Finding:
    rule_id: str
    file: str
    detail: str


# ---------------------------------------------------------------------------
# Comment/string sanitizer, exact conditional preprocessor & brace extractor
# ---------------------------------------------------------------------------


def strip_comments_preserve_newlines(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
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
        # Raw string literal R"delim(...)delim"
        if c == "R" and i + 1 < n and src[i + 1] == '"':
            j = i + 2
            while j < n and src[j] != "(" and src[j] != "\n" and j - (i + 2) <= 16:
                j += 1
            if j < n and src[j] == "(":
                delim = src[i + 2 : j]
                end_tok = ")" + delim + '"'
                k = src.find(end_tok, j + 1)
                if k >= 0:
                    out.append(src[i : k + len(end_tok)])
                    i = k + len(end_tok)
                    continue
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
        out.append(c)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, defs: Dict[str, int]) -> bool:
    e = expr.strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in defs else "0"

    e = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_defined, e)

    def repl_ident(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(defs.get(tok, 0))

    e = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_view(raw_src: str, defs: Dict[str, int]) -> Tuple[str, Optional[str]]:
    clean = strip_comments_preserve_newlines(raw_src)
    lines = clean.splitlines(keepends=True)
    cur_defs: Dict[str, int] = dict(defs)
    # Stack entries: (parent_active, branch_active, any_branch_taken, seen_else)
    stack: List[Tuple[bool, bool, bool, bool]] = []
    active = True
    out: List[str] = []

    for lineno, line in enumerate(lines, 1):
        m = re.match(r"^\s*#\s*(ifdef|ifndef|if|elif|else|endif|define|undef)\b(.*)$", line)
        if not m:
            if active:
                out.append(line)
            else:
                out.append("\n")
            continue
        kw, rest = m.group(1), m.group(2).strip()
        if kw == "define":
            if active:
                dm = re.match(r"^([A-Za-z_]\w*)(?:\s+(.*))?$", rest)
                if dm and not rest.startswith(dm.group(1) + "("):
                    mname = dm.group(1)
                    mval = (dm.group(2) or "").strip()
                    if not mval:
                        cur_defs[mname] = 1
                    elif re.match(r"^-?\d+$", mval):
                        cur_defs[mname] = int(mval)
                    else:
                        cur_defs[mname] = 1
                out.append(line)
            else:
                out.append("\n")
            continue
        if kw == "undef":
            if active:
                uname = rest.split()[0] if rest else ""
                cur_defs.pop(uname, None)
                out.append(line)
            else:
                out.append("\n")
            continue
        if kw == "ifdef":
            name = rest.split()[0] if rest else ""
            cond = name in cur_defs
            br = active and cond
            stack.append((active, br, br, False))
            active = br
        elif kw == "ifndef":
            name = rest.split()[0] if rest else ""
            cond = name not in cur_defs
            br = active and cond
            stack.append((active, br, br, False))
            active = br
        elif kw == "if":
            cond = _eval_pp_expr(rest, cur_defs)
            br = active and cond
            stack.append((active, br, br, False))
            active = br
        elif kw == "elif":
            if not stack:
                return "", f"unmatched #elif at line {lineno}"
            p_act, _, taken, seen_else = stack.pop()
            if seen_else:
                return "", f"#elif after #else at line {lineno}"
            cond = _eval_pp_expr(rest, cur_defs) if (p_act and not taken) else False
            br = p_act and (not taken) and cond
            stack.append((p_act, br, taken or br, False))
            active = br
        elif kw == "else":
            if not stack:
                return "", f"unmatched #else at line {lineno}"
            p_act, _, taken, seen_else = stack.pop()
            if seen_else:
                return "", f"duplicate #else at line {lineno}"
            br = p_act and (not taken)
            stack.append((p_act, br, True, True))
            active = br
        elif kw == "endif":
            if not stack:
                return "", f"unmatched #endif at line {lineno}"
            p_act, _, _, _ = stack.pop()
            active = p_act
        out.append("\n")

    if stack:
        return "", f"unclosed #if block(s): depth={len(stack)}"
    return "".join(out), None


def find_matching_brace(src: str, open_idx: int) -> int:
    depth = 0
    i = open_idx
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
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_braced_function(src: str, sig_pat: str) -> Optional[str]:
    m = re.search(sig_pat, src, re.M | re.S)
    if not m:
        return None
    brace_idx = src.find("{", m.end() - 1)
    if brace_idx < 0:
        return None
    end_idx = find_matching_brace(src, brace_idx)
    if end_idx < 0:
        return None
    return src[m.start() : end_idx + 1]


def extract_all_braced_functions(src: str, sig_pat: str) -> List[str]:
    res: List[str] = []
    pos = 0
    while True:
        m = re.search(sig_pat, src[pos:], re.M | re.S)
        if not m:
            break
        start = pos + m.start()
        brace_idx = src.find("{", pos + m.end() - 1)
        if brace_idx < 0:
            break
        end_idx = find_matching_brace(src, brace_idx)
        if end_idx < 0:
            break
        res.append(src[start : end_idx + 1])
        pos = end_idx + 1
    return res


def collect_reachable_local_helpers(
    view_src: str,
    seed_bodies: Sequence[str],
    skip_names: Set[str],
) -> List[str]:
    """Recursively collect local scalar/bool helper functions called by extracted entries."""
    collected: List[Tuple[int, str, str]] = []
    seen: Set[str] = set(skip_names)
    queue: List[str] = list(seed_bodies)
    call_re = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
    builtin_skip = {
        "if", "for", "while", "switch", "return", "sizeof", "alignof", "decltype",
        "static_cast", "reinterpret_cast", "const_cast", "dynamic_cast",
        "getenv", "strcmp", "strncmp", "strlen", "fprintf", "printf", "abort",
        "min", "max", "get", "empty", "batch_heads", "c_str", "size",
        "cudaGetDevice", "original_open", "original_guesses",
        "original_engine_open", "original_engine_load",
    }

    while queue:
        body = queue.pop(0)
        for m in call_re.finditer(body):
            cname = m.group(1)
            if cname in seen or cname in builtin_skip:
                continue
            # Skip member calls like obj.foo( or ptr->foo( or scoped gm::foo(
            prefix = body[max(0, m.start() - 3) : m.start()]
            if prefix.endswith(".") or prefix.endswith("->") or prefix.endswith("::"):
                continue
            pat = (
                rf"(?:^|\n)[ \t]*(?:(?:static|inline|constexpr|__attribute__\s*\(\([^)]*\)\))\s+)*"
                rf"(?:bool|int|const\s+char\*)\s+{re.escape(cname)}\s*\([^;{{}}]*\)"
                rf"(?:\s*const)?(?:\s*noexcept)?\s*\{{"
            )
            hm = re.search(pat, view_src, re.M)
            if not hm:
                continue
            brace_idx = view_src.find("{", hm.end() - 1)
            end_idx = find_matching_brace(view_src, brace_idx)
            if end_idx < 0:
                continue
            fn_txt = view_src[hm.start() : end_idx + 1].lstrip("\n")
            seen.add(cname)
            collected.append((hm.start(), cname, fn_txt))
            queue.append(fn_txt)

    # Preserve source order so helper-to-helper dependencies compile cleanly
    collected.sort(key=lambda t: t[0])
    return [t[2] for t in collected]


def parse_registered_seam_handlers(view_src: str) -> Dict[str, str]:
    reg_fn = extract_braced_function(view_src, r"\bint\s+register_seams\s*\(\s*\)\s*\{")
    if not reg_fn:
        return {}
    bindings: Dict[str, str] = {}
    # Match literal symbol name OR identifier symbol constant
    sym_consts: Dict[str, str] = {}
    for cm in re.finditer(r'constexpr\s+char\s+([A-Za-z_]\w*)\s*\[\s*\]\s*=\s*"([^"]+)"\s*;', view_src):
        sym_consts[cm.group(1)] = cm.group(2)
    for m in re.finditer(
        r'\{\s*(?:"([^"]+)"|([A-Za-z_]\w*))\s*,\s*"[^"]+"\s*,\s*herd::raw\s*\(\s*&([A-Za-z_]\w*)\s*\)',
        reg_fn,
    ):
        sym = m.group(1) if m.group(1) is not None else sym_consts.get(m.group(2), m.group(2))
        bindings[sym] = m.group(3)
    return bindings


# ---------------------------------------------------------------------------
# R1 + R2: batch-copy-draft/src/seams.cpp Static Audit & Live C++20 CCT
# ---------------------------------------------------------------------------


def audit_r1_r2_bcd_static(bcd_src: str) -> List[Finding]:
    findings: List[Finding] = []
    views: Dict[str, str] = {}
    for mode, defs in COMPILE_MODES.items():
        v, err = preprocess_view(bcd_src, defs)
        if err:
            findings.append(Finding("R1_BCD_PP_UNBALANCED", "batch-copy-draft/seams.cpp", f"[{mode}] {err}"))
            return findings
        views[mode] = v

    hip_v = views["HIP_HOST"]
    musa_v = views["MUSA_HOST"]
    cuda_v = views["CUDA_HOST"]

    # Dynamic register_seams binding checks in HIP_HOST
    bindings = parse_registered_seam_handlers(hip_v)
    guess_h = bindings.get("_ZNK6strata4poly6Engine13steps_guessesEv")
    open_h = bindings.get("_ZN6strata4poly6Engine4openERKNS0_7OptionsE")
    if not guess_h:
        findings.append(Finding("R1_BCD_GUESS_SEAM_UNBOUND", "batch-copy-draft/seams.cpp", "HIP register_seams missing steps_guesses binding"))
    if not open_h:
        findings.append(Finding("R2_BCD_OPEN_SEAM_UNBOUND", "batch-copy-draft/seams.cpp", "HIP register_seams missing Engine::open binding"))

    if "HERD_ROCM_SYM_PP" not in hip_v:
        findings.append(Finding("R1_BCD_HIP_PP_ENV_MISSING", "batch-copy-draft/seams.cpp", "HIP_HOST view missing HERD_ROCM_SYM_PP support"))
    if "HERD_ROCM_SYM_TP2" not in hip_v:
        findings.append(Finding("R1_BCD_HIP_TP2_REGRESSION", "batch-copy-draft/seams.cpp", "HIP_HOST view lost HERD_ROCM_SYM_TP2 support"))

    # MUSA preservation & CUDA zero-pollution
    if "musa_dual_batch_mtp_enabled" not in musa_v:
        findings.append(Finding("R1_BCD_MUSA_PRESERVATION", "batch-copy-draft/seams.cpp", "MUSA_HOST lost musa_dual_batch_mtp_enabled"))
    if "HERD_ROCM_SYM_PP" in musa_v or "HERD_ROCM_SYM_PP" in cuda_v:
        findings.append(Finding("R1_BCD_NON_HIP_LEAK", "batch-copy-draft/seams.cpp", "HERD_ROCM_SYM_PP leaked into MUSA_HOST or CUDA_HOST"))

    return findings


# Compact CCT Environment Matrix for batch-copy-draft live C++20 subprocess verification:
# (label, env_pp, env_tp2, mode_class)
# mode_class: "OFF" | "PP_ON" | "TP2_ON" | "MUTEX" | "BAD_PP"
BCD_ENV_MATRIX: Tuple[Tuple[str, Optional[str], Optional[str], str], ...] = (
    ("default_unset", None, None, "OFF"),
    ("both_zero", "0", "0", "OFF"),
    ("pp_empty_tp2_zero", "", "0", "OFF"),
    ("pp1_tp2_unset", "1", None, "PP_ON"),
    ("pp1_tp2_zero", "1", "0", "PP_ON"),
    ("pp_unset_tp2_1", None, "1", "TP2_ON"),
    ("pp_zero_tp2_1", "0", "1", "TP2_ON"),
    ("mutex_pp1_tp2_1", "1", "1", "MUTEX"),
    ("bad_pp_2", "2", "0", "BAD_PP"),
    ("bad_pp_true", "true", "0", "BAD_PP"),
    ("bad_pp_yes", "yes", "0", "BAD_PP"),
    ("bad_pp_on", "on", "0", "BAD_PP"),
    ("bad_pp_space1", " 1", "0", "BAD_PP"),
    ("bad_pp_10", "10", "0", "BAD_PP"),
    ("bad_pp_neg1", "-1", "0", "BAD_PP"),
)

# 21 Adversarial Topology Witnesses for steps_guesses(e0) — Algorithm G coordinates:
# (case_id, expected_under_PP_ON, expected_under_TP2_ON, expected_under_OFF)
# Note: Under MUTEX (PP=1, TP2=1) and BAD_PP, PP2_VALID must NEVER return true (either false or SIGABRT)!
BCD_TOPO_EXPECTATIONS: Tuple[Tuple[str, int, int, int], ...] = (
    ("PP2_VALID_E0_HN_NULL", 1, 0, 0),
    ("PP2_VALID_NO_REC_NO_SNAP", 1, 0, 0),
    ("TP2_VALID_BOTH_DRAFT_HN", 0, 1, 0),
    ("TP2_VALID_NO_REC", 0, 1, 0),
    ("BAD_E0_DRAFT_TRUE_HN_NULL", 0, 0, 0),
    ("BAD_E1_DRAFT_FALSE", 0, 0, 0),
    ("BAD_E1_HN_NULL", 0, 0, 0),
    ("BAD_E0_BLOCK_GUESS", 0, 0, 0),
    ("BAD_E1_BLOCK_GUESS", 0, 0, 0),
    ("BAD_BATCH_MTP_OFF", 0, 0, 0),
    ("BAD_WINDOW_1_E0", 0, 0, 0),
    ("BAD_WINDOW_1_E1", 0, 0, 0),
    ("BAD_NO_BATCH_HEADS_E0", 0, 0, 0),
    ("BAD_NO_BATCH_HEADS_E1", 0, 0, 0),
    ("BAD_NO_SPLIT", 0, 0, 0),
    ("BAD_NULL_NEXT", 0, 0, 0),
    ("BAD_THREE_CARD_CHAIN", 0, 0, 0),
    ("BAD_SWAPPED_DEVICES", 0, 0, 0),
    ("BAD_MISSING_SNAP_E0", 0, 0, 0),
    ("BAD_MISSING_SNAP_E1", 0, 0, 0),
    ("FALLBACK_VERIFYING_EQ_E", 1, 1, 1),
    ("FALLBACK_ORIG_TRUE", 1, 1, 1),
    ("NULL_ENGINE_SAFE", 0, 0, 0),
)

# 14 Open-Engine Witnesses (R2):
# (label, env_pp, env_tp2, env_nocopy, env_mtp, opt_tag, expect_kind, expect_draft)
# expect_kind: "exact" (rc==0 & draft==expect_draft) | "not_pp_true" (SIGABRT or draft==0)
BCD_OPEN_MATRIX: Tuple[Tuple[str, Optional[str], Optional[str], Optional[str], Optional[str], str, str, int], ...] = (
    ("off_qwen4exp_disables_draft", "0", "0", None, None, "qwen4_default", "exact", 0),
    ("unset_qwen4exp_disables_draft", None, None, None, None, "qwen4_default", "exact", 0),
    ("pp1_tp2_0_preserves_draft", "1", "0", None, None, "qwen4_default", "exact", 1),
    ("pp1_tp2_unset_preserves_draft", "1", None, None, None, "qwen4_default", "exact", 1),
    ("tp2_1_pp0_preserves_draft", "0", "1", None, None, "qwen4_default", "exact", 1),
    ("off_nocopy1_preserves_draft", "0", "0", "1", None, "qwen4_default", "exact", 1),
    ("off_env_mtp1_preserves_draft", "0", "0", None, "1", "qwen4_default", "exact", 1),
    ("off_opt_batch_mtp_preserves_draft", "0", "0", None, None, "qwen4_bmtp", "exact", 1),
    ("off_layer_split_preserves_draft", "0", "0", None, None, "qwen4_split20", "exact", 1),
    ("off_other_arch_preserves_draft", "0", "0", None, None, "other_arch", "exact", 1),
    ("bad_pp_2_not_pp_true", "2", "0", None, None, "qwen4_default", "not_pp_true", 0),
    ("bad_pp_true_not_pp_true", "true", "0", None, None, "qwen4_default", "not_pp_true", 0),
    ("bad_pp_10_not_pp_true", "10", "0", None, None, "qwen4_default", "not_pp_true", 0),
    ("bad_pp_space1_not_pp_true", " 1", "0", None, None, "qwen4_default", "not_pp_true", 0),
)


def run_live_r1_r2_bcd_cct(bcd_src: str, tmpdir: Path) -> List[Finding]:
    findings: List[Finding] = []
    hip_v, err = preprocess_view(bcd_src, COMPILE_MODES["HIP_HOST"])
    if err:
        return [Finding("R1_LIVE_PP_ERR", "batch-copy-draft/seams.cpp", err)]

    bindings = parse_registered_seam_handlers(hip_v)
    guess_name = bindings.get("_ZNK6strata4poly6Engine13steps_guessesEv", "steps_guesses")
    open_name = bindings.get("_ZN6strata4poly6Engine4openERKNS0_7OptionsE", "open_engine")

    guess_fn = extract_braced_function(
        hip_v, rf"\bbool\s+{re.escape(guess_name)}\s*\([^;{{}}]*\)\s*\{{"
    )
    open_fn = extract_braced_function(
        hip_v, rf"std::unique_ptr<\s*Engine\s*>\s+{re.escape(open_name)}\s*\([^;{{}}]*\)\s*\{{"
    )
    if not guess_fn:
        findings.append(Finding("R1_LIVE_EXTRACT_FAIL", "batch-copy-draft/seams.cpp", f"failed to extract {guess_name}"))
        return findings
    if not open_fn:
        findings.append(Finding("R2_LIVE_EXTRACT_FAIL", "batch-copy-draft/seams.cpp", f"failed to extract {open_name}"))
        return findings

    helpers = collect_reachable_local_helpers(
        hip_v, [guess_fn, open_fn], skip_names={guess_name, open_name}
    )

    probe_cpp = f"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

namespace strata::poly {{
struct Options {{
    std::string model;
    std::string draft_model;
    std::string layer_split;
    int batch = 2;
    int window = 2;
    bool draft = true;
    bool batch_mtp = false;
}};

struct KvVal {{ std::string s; }};
struct Shards {{
    KvVal kv;
    explicit Shards(const std::string& m) {{
        kv.s = (m == "qwen4exp.gguf") ? "qwen4exp" : "qwen35";
    }}
    const KvVal* get(const char* k) const {{
        return (std::strcmp(k, "general.architecture") == 0) ? &kv : nullptr;
    }}
}};

struct Engine;
struct NonOwningNext {{
    Engine* p = nullptr;
    Engine* get() const noexcept {{ return p; }}
    explicit operator bool() const noexcept {{ return p != nullptr; }}
    Engine* operator->() const noexcept {{ return p; }}
}};

struct Engine {{
    Options opt_{{}};
    bool split_ = false;
    NonOwningNext next_{{}};
    int device_ = 0;
    bool draft_ = false;
    float* hn_ = nullptr;
    bool block_guess_ = false;
    bool batch_heads_ok_ = true;
    bool batch_heads() const noexcept {{ return batch_heads_ok_; }}
    size_t rec_n_ = 0;
    float* step_snap_ = nullptr;
    float* snap_ = nullptr;
    int snap_places_ = 0;
}};
}} // namespace strata::poly

using strata::poly::Engine;

static const Engine* verifying = nullptr;
static bool g_orig_guesses_ret = false;
static bool g_last_open_draft = false;

static bool original_guesses_impl(const Engine*) {{ return g_orig_guesses_ret; }}
static bool (*original_guesses)(const Engine*) = &original_guesses_impl;

static std::unique_ptr<Engine> original_open_impl(const strata::poly::Options& o) {{
    g_last_open_draft = o.draft;
    return nullptr;
}}
static std::unique_ptr<Engine> (*original_open)(const strata::poly::Options&) = &original_open_impl;

{chr(10).join(helpers)}

{open_fn}

{guess_fn}

static float g_dummy_hn0 = 1.0f, g_dummy_hn1 = 2.0f;
static float g_dummy_ss0 = 3.0f, g_dummy_ss1 = 4.0f;

static void init_pp2_base(Engine& e0, Engine& e1) {{
    e0 = Engine{{}};
    e1 = Engine{{}};
    e0.opt_.batch_mtp = true; e0.opt_.window = 2; e0.opt_.batch = 2;
    e1.opt_.batch_mtp = true; e1.opt_.window = 2; e1.opt_.batch = 2;
    e0.split_ = true; e0.device_ = 0; e0.next_.p = &e1;
    e1.split_ = true; e1.device_ = 1; e1.next_.p = nullptr;
    e0.draft_ = false; e0.hn_ = nullptr;
    e1.draft_ = true;  e1.hn_ = &g_dummy_hn1;
    e0.block_guess_ = false; e1.block_guess_ = false;
    e0.batch_heads_ok_ = true; e1.batch_heads_ok_ = true;
    e0.rec_n_ = 1024; e1.rec_n_ = 1024;
    e0.step_snap_ = &g_dummy_ss0; e1.step_snap_ = &g_dummy_ss1;
}}

static void run_guesses_matrix() {{
    auto emit = [](const char* name, const Engine* e, const Engine* ver, bool orig_ret) {{
        verifying = ver;
        g_orig_guesses_ret = orig_ret;
        const bool r = {guess_name}(e);
        std::printf("CASE %s=%d\\n", name, r ? 1 : 0);
    }};

    Engine e0, e1, e2;

    init_pp2_base(e0, e1);
    emit("PP2_VALID_E0_HN_NULL", &e0, nullptr, false);

    init_pp2_base(e0, e1); e0.rec_n_ = 0; e1.rec_n_ = 0; e0.step_snap_ = nullptr; e1.step_snap_ = nullptr;
    emit("PP2_VALID_NO_REC_NO_SNAP", &e0, nullptr, false);

    init_pp2_base(e0, e1); e0.draft_ = true; e0.hn_ = &g_dummy_hn0;
    emit("TP2_VALID_BOTH_DRAFT_HN", &e0, nullptr, false);

    init_pp2_base(e0, e1); e0.draft_ = true; e0.hn_ = &g_dummy_hn0; e0.rec_n_ = 0; e1.rec_n_ = 0; e0.step_snap_ = nullptr; e1.step_snap_ = nullptr;
    emit("TP2_VALID_NO_REC", &e0, nullptr, false);

    init_pp2_base(e0, e1); e0.draft_ = true; e0.hn_ = nullptr;
    emit("BAD_E0_DRAFT_TRUE_HN_NULL", &e0, nullptr, false);

    init_pp2_base(e0, e1); e1.draft_ = false;
    emit("BAD_E1_DRAFT_FALSE", &e0, nullptr, false);

    init_pp2_base(e0, e1); e1.hn_ = nullptr;
    emit("BAD_E1_HN_NULL", &e0, nullptr, false);

    init_pp2_base(e0, e1); e0.block_guess_ = true;
    emit("BAD_E0_BLOCK_GUESS", &e0, nullptr, false);

    init_pp2_base(e0, e1); e1.block_guess_ = true;
    emit("BAD_E1_BLOCK_GUESS", &e0, nullptr, false);

    init_pp2_base(e0, e1); e0.opt_.batch_mtp = false;
    emit("BAD_BATCH_MTP_OFF", &e0, nullptr, false);

    init_pp2_base(e0, e1); e0.opt_.window = 1;
    emit("BAD_WINDOW_1_E0", &e0, nullptr, false);

    init_pp2_base(e0, e1); e1.opt_.window = 1;
    emit("BAD_WINDOW_1_E1", &e0, nullptr, false);

    init_pp2_base(e0, e1); e0.batch_heads_ok_ = false;
    emit("BAD_NO_BATCH_HEADS_E0", &e0, nullptr, false);

    init_pp2_base(e0, e1); e1.batch_heads_ok_ = false;
    emit("BAD_NO_BATCH_HEADS_E1", &e0, nullptr, false);

    init_pp2_base(e0, e1); e0.split_ = false;
    emit("BAD_NO_SPLIT", &e0, nullptr, false);

    init_pp2_base(e0, e1); e0.next_.p = nullptr;
    emit("BAD_NULL_NEXT", &e0, nullptr, false);

    init_pp2_base(e0, e1); e2 = Engine{{}}; e2.device_ = 2; e1.next_.p = &e2;
    emit("BAD_THREE_CARD_CHAIN", &e0, nullptr, false);

    init_pp2_base(e0, e1); e0.device_ = 1; e1.device_ = 0;
    emit("BAD_SWAPPED_DEVICES", &e0, nullptr, false);

    init_pp2_base(e0, e1); e0.step_snap_ = nullptr; e0.snap_ = nullptr; e0.snap_places_ = 0;
    emit("BAD_MISSING_SNAP_E0", &e0, nullptr, false);

    init_pp2_base(e0, e1); e1.step_snap_ = nullptr; e1.snap_ = nullptr; e1.snap_places_ = 0;
    emit("BAD_MISSING_SNAP_E1", &e0, nullptr, false);

    init_pp2_base(e0, e1); e0.split_ = false;
    emit("FALLBACK_VERIFYING_EQ_E", &e0, &e0, false);

    init_pp2_base(e0, e1); e0.split_ = false;
    emit("FALLBACK_ORIG_TRUE", &e0, nullptr, true);

    emit("NULL_ENGINE_SAFE", nullptr, &e0, false);
}}

static void run_open_case(const char* tag) {{
    strata::poly::Options o;
    o.model = "qwen4exp.gguf";
    o.batch = 2;
    o.window = 3;
    o.draft = true;
    o.batch_mtp = false;
    o.draft_model.clear();
    o.layer_split.clear();
    if (std::strcmp(tag, "qwen4_bmtp") == 0) {{
        o.batch_mtp = true;
    }} else if (std::strcmp(tag, "qwen4_split20") == 0) {{
        o.layer_split = "20";
    }} else if (std::strcmp(tag, "other_arch") == 0) {{
        o.model = "qwen35.gguf";
    }}
    g_last_open_draft = false;
    (void){open_name}(o);
    std::printf("OPEN_DRAFT=%d\\n", g_last_open_draft ? 1 : 0);
}}

int main(int argc, char** argv) {{
    if (argc >= 2 && std::strcmp(argv[1], "guesses") == 0) {{
        run_guesses_matrix();
        return 0;
    }}
    if (argc >= 3 && std::strcmp(argv[1], "open") == 0) {{
        run_open_case(argv[2]);
        return 0;
    }}
    return 2;
}}
"""
    tmpdir.mkdir(parents=True, exist_ok=True)
    cpp_path = tmpdir / "bcd_bridge_probe.cpp"
    bin_path = tmpdir / "bcd_bridge_probe"
    cpp_path.write_text(probe_cpp, encoding="utf-8")
    comp = subprocess.run(
        ["g++", "-std=c++20", "-O2", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
         str(cpp_path), "-o", str(bin_path)],
        text=True, capture_output=True, timeout=45,
    )
    if comp.returncode != 0:
        findings.append(Finding("R1_LIVE_COMPILE_FAILED", "batch-copy-draft/seams.cpp", comp.stderr[-1500:]))
        return findings

    base_env = {k: v for k, v in os.environ.items() if not k.startswith("HERD_") and k != "STRATA_BATCH_MTP"}

    # ---- R1: steps_guesses CCT across all 15 Env modes x 23 topologies ----
    for env_label, env_pp, env_tp2, mode_class in BCD_ENV_MATRIX:
        env = dict(base_env)
        if env_pp is not None:
            env["HERD_ROCM_SYM_PP"] = env_pp
        if env_tp2 is not None:
            env["HERD_ROCM_SYM_TP2"] = env_tp2
        proc = subprocess.run([str(bin_path), "guesses"], env=env, text=True, capture_output=True, timeout=15)
        aborted = (proc.returncode == -signal.SIGABRT) or (proc.returncode == 128 + signal.SIGABRT)

        if mode_class in ("MUTEX", "BAD_PP"):
            if aborted:
                continue  # Strict fail-closed abort is legal and desirable
            if proc.returncode != 0:
                findings.append(Finding(
                    "R1_LIVE_CRASH",
                    "batch-copy-draft/seams.cpp",
                    f"[{env_label}] unexpected crash rc={proc.returncode} err={proc.stderr!r}",
                ))
                continue
            got = dict(re.findall(r"^CASE ([A-Za-z0-9_]+)=([01])$", proc.stdout, re.M))
            for pp_case in ("PP2_VALID_E0_HN_NULL", "PP2_VALID_NO_REC_NO_SNAP"):
                if got.get(pp_case) == "1":
                    rid = "R1_PP_TP2_MUTEX_VIOLATION" if mode_class == "MUTEX" else "R1_ILLEGAL_PP_TREATED_AS_TRUE"
                    findings.append(Finding(
                        rid,
                        "batch-copy-draft/seams.cpp",
                        f"[{env_label}] {pp_case} returned true (1) under {mode_class} (pp={env_pp!r}, tp2={env_tp2!r})",
                    ))
            continue

        if proc.returncode != 0:
            findings.append(Finding(
                "R1_LIVE_EXEC_FAILED",
                "batch-copy-draft/seams.cpp",
                f"[{env_label}] expected rc=0, got rc={proc.returncode} err={proc.stderr!r}",
            ))
            continue

        got = dict(re.findall(r"^CASE ([A-Za-z0-9_]+)=([01])$", proc.stdout, re.M))
        for cid, exp_pp, exp_tp2, exp_off in BCD_TOPO_EXPECTATIONS:
            exp = exp_pp if mode_class == "PP_ON" else (exp_tp2 if mode_class == "TP2_ON" else exp_off)
            if got.get(cid) != str(exp):
                findings.append(Finding(
                    "R1_STEPS_GUESSES_MISMATCH",
                    "batch-copy-draft/seams.cpp",
                    f"[{env_label}/{cid}] expected {exp}, got {got.get(cid)!r} (pp={env_pp!r}, tp2={env_tp2!r})",
                ))

    # ---- R2: open_engine CCT across 14 witnesses ----
    for label, env_pp, env_tp2, env_nc, env_mtp, opt_tag, exp_kind, exp_draft in BCD_OPEN_MATRIX:
        env = dict(base_env)
        if env_pp is not None:
            env["HERD_ROCM_SYM_PP"] = env_pp
        if env_tp2 is not None:
            env["HERD_ROCM_SYM_TP2"] = env_tp2
        if env_nc is not None:
            env["HERD_BATCH_COPY_NOCOPY"] = env_nc
        if env_mtp is not None:
            env["STRATA_BATCH_MTP"] = env_mtp
        proc = subprocess.run([str(bin_path), "open", opt_tag], env=env, text=True, capture_output=True, timeout=15)
        aborted = (proc.returncode == -signal.SIGABRT) or (proc.returncode == 128 + signal.SIGABRT)
        if exp_kind == "not_pp_true":
            if aborted:
                continue
            if proc.returncode != 0 or f"OPEN_DRAFT={exp_draft}" not in proc.stdout:
                findings.append(Finding(
                    "R2_ILLEGAL_PP_OPEN_TREATED_AS_TRUE",
                    "batch-copy-draft/seams.cpp",
                    f"[{label}] expected abort or OPEN_DRAFT={exp_draft}, got rc={proc.returncode} out={proc.stdout!r}",
                ))
        else:
            if proc.returncode != 0 or f"OPEN_DRAFT={exp_draft}" not in proc.stdout:
                findings.append(Finding(
                    "R2_OPEN_DRAFT_MISMATCH",
                    "batch-copy-draft/seams.cpp",
                    f"[{label}] expected OPEN_DRAFT={exp_draft}, got rc={proc.returncode} out={proc.stdout!r} err={proc.stderr!r}",
                ))

    return findings


# ---------------------------------------------------------------------------
# R3 + R4 + R5: grouped-moe/src/seams.cpp Static Audit & Live C++20 Sims
# ---------------------------------------------------------------------------


def audit_r3_r4_r5_gm_static(gm_src: str) -> List[Finding]:
    findings: List[Finding] = []
    views: Dict[str, str] = {}
    for mode, defs in COMPILE_MODES.items():
        v, err = preprocess_view(gm_src, defs)
        if err:
            findings.append(Finding("R3_GM_PP_UNBALANCED", "grouped-moe/seams.cpp", f"[{mode}] {err}"))
            return findings
        views[mode] = v

    hip_v = views["HIP_HOST"]
    musa_v = views["MUSA_HOST"]

    # ---- R3: HIP_HOST musa_sym_pp_bgen_step -> musa_sym_pp_bgen_mtp_tiktok ----
    bgen_defs = extract_all_braced_functions(
        hip_v, r"\bbool\s+musa_sym_pp_bgen_step\s*\([^;{}]*\)(?:\s*noexcept)?\s*\{"
    )
    if len(bgen_defs) != 1:
        findings.append(Finding(
            "R3_BGEN_STEP_MISSING_OR_DUP",
            "grouped-moe/seams.cpp",
            f"expected exactly 1 musa_sym_pp_bgen_step definition in HIP_HOST, found {len(bgen_defs)}",
        ))
    else:
        bgen = bgen_defs[0]
        if re.search(r"if\s*\(\s*!\s*(?:gm::)?sym_tp2_enabled_by_env\s*\(\s*\)\s*\)\s*return\s+false\s*;", bgen):
            findings.append(Finding(
                "R3_BGEN_STEP_BLOCKS_PP2",
                "grouped-moe/seams.cpp",
                "HIP_HOST musa_sym_pp_bgen_step early-returns false when !sym_tp2_enabled_by_env()",
            ))
        if "sym_pp_can_take_pair" not in bgen:
            findings.append(Finding(
                "R3_BGEN_STEP_NO_PP_CAN_TAKE",
                "grouped-moe/seams.cpp",
                "HIP_HOST musa_sym_pp_bgen_step missing sym_pp_can_take_pair check",
            ))
        if "sym_tp2_bgen_step_pair" not in bgen:
            findings.append(Finding(
                "R3_BGEN_STEP_NO_TP2_ROUTE",
                "grouped-moe/seams.cpp",
                "HIP_HOST musa_sym_pp_bgen_step lost sym_tp2_bgen_step_pair route",
            ))
        # Verify steps_guesses() gates musa_sym_pp_bgen_mtp_tiktok(...)
        m_sg = re.search(
            r"if\s*\([^)]*steps_guesses\s*\(\s*\)[^)]*\)\s*(?:\{[^}]*)?\breturn\s+musa_sym_pp_bgen_mtp_tiktok\s*\(",
            bgen,
            re.S,
        )
        if not m_sg:
            findings.append(Finding(
                "R3_BGEN_STEP_MISSING_MTP_TIKTOK_ROUTE",
                "grouped-moe/seams.cpp",
                "HIP_HOST musa_sym_pp_bgen_step must route e0.steps_guesses() to musa_sym_pp_bgen_mtp_tiktok(...)",
            ))

    # musa_sym_pp_bgen_mtp_tiktok MUST be genuinely defined in HIP_HOST (not trapped under __MUSA_BUILD__!)
    mtp_tiktok_fn = extract_braced_function(
        hip_v, r"\bbool\s+musa_sym_pp_bgen_mtp_tiktok\s*\([^;{}]*\)(?:\s*noexcept)?\s*\{"
    )
    if not mtp_tiktok_fn:
        findings.append(Finding(
            "R3_BGEN_MTP_TIKTOK_MISSING_IN_HIP",
            "grouped-moe/seams.cpp",
            "musa_sym_pp_bgen_mtp_tiktok is NOT defined in HIP_HOST view (still gated by __MUSA_BUILD__?)",
        ))

    # Zero MUSA-only Graph/Driver symbols leaked into HIP_HOST
    for bad in ("musaGraphGetNodes", "musaGraphNodeType", "musaGraphNodeGetType", "musaKernelNodeParams", "musaFuncAttributes", "musaSuccess"):
        if re.search(rf"\b{re.escape(bad)}\b", hip_v):
            findings.append(Finding(
                "R3_MUSA_ONLY_SYMBOL_IN_HIP",
                "grouped-moe/seams.cpp",
                f"MUSA-only symbol '{bad}' leaked into grouped-moe/seams.cpp HIP_HOST view",
            ))

    # ---- R4: sym_pp_draft_rows_and_batch_fused_argmax `e->whole_rec_ = true;` ----
    checked_any_drw2b = False
    for mode_tag, view_txt in (("MUSA_HOST", musa_v), ("HIP_HOST", hip_v)):
        drw2b_fn = extract_braced_function(
            view_txt,
            r"\bbool\s+sym_pp_draft_rows_and_batch_fused_argmax\s*\([^;{}]*\)\s*\{",
        )
        if not drw2b_fn:
            continue
        checked_any_drw2b = True
        if re.search(r"\be->whole_rec_\s*=\s*e->recording_\s*;", drw2b_fn):
            findings.append(Finding(
                "R4_WHOLE_REC_TYPO_REMAINS",
                "grouped-moe/seams.cpp",
                f"[{mode_tag}] sym_pp_draft_rows_and_batch_fused_argmax still has `e->whole_rec_ = e->recording_;` typo",
            ))
        if not re.search(
            r"\be->whole_rec_\s*=\s*(?:true|musa_drw2b_eager_whole_rec_enabled\(\)\s*\?\s*true\s*:\s*e->recording_)\s*;",
            drw2b_fn,
        ):
            findings.append(Finding(
                "R4_WHOLE_REC_TRUE_MISSING",
                "grouped-moe/seams.cpp",
                f"[{mode_tag}] sym_pp_draft_rows_and_batch_fused_argmax missing `e->whole_rec_ = true;`",
            ))
        if "WholeRecGuard" not in drw2b_fn:
            findings.append(Finding(
                "R4_WHOLE_REC_GUARD_DROPPED",
                "grouped-moe/seams.cpp",
                f"[{mode_tag}] sym_pp_draft_rows_and_batch_fused_argmax dropped WholeRecGuard RAII restoration",
            ))
    if not checked_any_drw2b:
        findings.append(Finding(
            "R4_DRW2B_FUNCTION_MISSING",
            "grouped-moe/seams.cpp",
            "sym_pp_draft_rows_and_batch_fused_argmax not found in MUSA_HOST or HIP_HOST",
        ))

    # ---- R5: HIP_HOST Engine::open & Engine::load bindings ----
    bindings = parse_registered_seam_handlers(hip_v)
    open_h = bindings.get("_ZN6strata4poly6Engine4openERKNS0_7OptionsE")
    load_h = bindings.get("_ZN6strata4poly6Engine4loadERKNS0_7OptionsE")
    if not open_h:
        findings.append(Finding("R5_ENGINE_OPEN_UNBOUND", "grouped-moe/seams.cpp", "HIP register_seams missing Engine::open binding"))
    if not load_h:
        findings.append(Finding("R5_ENGINE_LOAD_UNBOUND", "grouped-moe/seams.cpp", "HIP register_seams missing Engine::load binding"))
    else:
        load_body = extract_braced_function(hip_v, rf"\bvoid\s+{re.escape(load_h)}\s*\([^;{{}}]*\)\s*\{{")
        if not load_body:
            findings.append(Finding("R5_ENGINE_LOAD_DEF_MISSING", "grouped-moe/seams.cpp", f"bound Engine::load handler {load_h} not found in HIP_HOST"))
        elif "e->lo_ = 0" in load_body and "sym_tp2_enabled_by_env()" not in load_body:
            findings.append(Finding("R5_ENGINE_LOAD_CLOBBERS_SPLIT", "grouped-moe/seams.cpp", f"{load_h} overwrites e->lo_=0 without guarding on sym_tp2_enabled_by_env()"))

    return findings


def run_live_r4_whole_rec_sim(gm_src: str, tmpdir: Path) -> List[Finding]:
    """Extract the real WholeRecGuard + e->whole_rec_ assignment from sym_pp_draft_rows_and_batch_fused_argmax
    and execute all 8 (recording_ x init_whole_rec x normal/throw) state-transition witnesses in C++20."""
    findings: List[Finding] = []
    musa_v, err = preprocess_view(gm_src, COMPILE_MODES["MUSA_HOST"])
    if err:
        return [Finding("R4_LIVE_PP_ERR", "grouped-moe/seams.cpp", err)]
    drw2b_fn = extract_braced_function(
        musa_v,
        r"\bbool\s+sym_pp_draft_rows_and_batch_fused_argmax\s*\([^;{}]*\)\s*\{",
    )
    if not drw2b_fn:
        return [Finding("R4_LIVE_EXTRACT_FAIL", "grouped-moe/seams.cpp", "cannot find sym_pp_draft_rows_and_batch_fused_argmax")]

    guard_m = re.search(r"struct\s+WholeRecGuard\s*\{.*?\}\s*wrg\s*\{[^}]*\}\s*;", drw2b_fn, re.S)
    assign_m = re.search(r"\be->whole_rec_\s*=\s*[^;]+;", drw2b_fn)
    if not guard_m or not assign_m:
        return [Finding("R4_LIVE_EXTRACT_FAIL", "grouped-moe/seams.cpp", "cannot extract WholeRecGuard or e->whole_rec_ assignment")]

    sim_cpp = f"""
#include <cstdio>
#include <stdexcept>

struct MockQwen4 {{
    bool recording_ = false;
    bool whole_rec_ = false;
}};
static inline bool musa_drw2b_eager_whole_rec_enabled() noexcept {{ return true; }}

int main() {{
    int fails = 0;
    for (int rec = 0; rec <= 1; ++rec) {{
        for (int init_wr = 0; init_wr <= 1; ++init_wr) {{
            for (int do_throw = 0; do_throw <= 1; ++do_throw) {{
                MockQwen4 q;
                q.recording_ = (rec != 0);
                q.whole_rec_ = (init_wr != 0);
                MockQwen4* e = &q;
                bool inside_wr = false;
                try {{
                    {guard_m.group(0)}
                    {assign_m.group(0)}
                    inside_wr = e->whole_rec_;
                    if (do_throw) throw std::runtime_error("sim_unwind");
                }} catch (const std::runtime_error&) {{
                }}
                if (!inside_wr) {{
                    std::fprintf(stderr, "INSIDE_WHOLE_REC_FALSE rec=%d init=%d throw=%d\\n", rec, init_wr, do_throw);
                    ++fails;
                }}
                if (e->whole_rec_ != (init_wr != 0)) {{
                    std::fprintf(stderr, "RESTORE_FAILED rec=%d init=%d throw=%d got=%d\\n",
                                 rec, init_wr, do_throw, e->whole_rec_ ? 1 : 0);
                    ++fails;
                }}
            }}
        }}
    }}
    if (fails == 0) std::printf("WHOLE_REC_8_WITNESSES_OK\\n");
    return fails ? 1 : 0;
}}
"""
    tmpdir.mkdir(parents=True, exist_ok=True)
    cpp_path = tmpdir / "r4_whole_rec_sim.cpp"
    bin_path = tmpdir / "r4_whole_rec_sim"
    cpp_path.write_text(sim_cpp, encoding="utf-8")
    comp = subprocess.run(
        ["g++", "-std=c++20", "-O2", "-fsanitize=address,undefined", str(cpp_path), "-o", str(bin_path)],
        text=True, capture_output=True, timeout=30,
    )
    if comp.returncode != 0:
        return [Finding("R4_LIVE_COMPILE_FAILED", "grouped-moe/seams.cpp", comp.stderr[-1200:])]
    run = subprocess.run([str(bin_path)], text=True, capture_output=True, timeout=15)
    if run.returncode != 0 or "WHOLE_REC_8_WITNESSES_OK" not in run.stdout:
        findings.append(Finding(
            "R4_LIVE_WHOLE_REC_BEHAVIOR_FAIL",
            "grouped-moe/seams.cpp",
            f"rc={run.returncode} out={run.stdout!r} err={run.stderr!r}",
        ))
    return findings


# R5 Live Engine::open & Engine::load CCT table:
# (label, env_pp, env_tp2, op, arg, expect_kind, expect_stdout_sub)
R5_OPEN_LOAD_MATRIX: Tuple[Tuple[str, Optional[str], Optional[str], str, str, str, str], ...] = (
    ("pp1_open_dump_allowed", "1", "0", "open", "dump", "ok", "OPEN_PASSTHROUGH"),
    ("pp1_open_pb1_allowed", "1", "0", "open", "pb1", "ok", "OPEN_PASSTHROUGH"),
    ("pp1_load_gpu0_preserves_0_20", "1", "0", "load", "dev0_0_20", "ok", "LOAD lo=0 end=20 reg=0"),
    ("pp1_load_gpu1_preserves_20_m1", "1", "0", "load", "dev1_20_m1", "ok", "LOAD lo=20 end=-1 reg=0"),
    ("tp2_open_dump_aborts", "0", "1", "open", "dump", "abort", ""),
    ("tp2_open_pb1_aborts", "0", "1", "open", "pb1", "abort", ""),
    ("tp2_open_valid_ok", "0", "1", "open", "valid", "ok", "OPEN_PASSTHROUGH"),
    ("tp2_load_gpu1_rewrites_0_m1", "0", "1", "load", "dev1_20_m1", "ok", "LOAD lo=0 end=-1 reg=1"),
    ("off_open_dump_ok", "0", "0", "open", "dump", "ok", "OPEN_PASSTHROUGH"),
    ("off_load_gpu1_preserves_20_m1", "0", "0", "load", "dev1_20_m1", "ok", "LOAD lo=20 end=-1 reg=0"),
)


def run_live_r5_gm_open_load_cct(gm_src: str, tmpdir: Path) -> List[Finding]:
    findings: List[Finding] = []
    hip_v, err = preprocess_view(gm_src, COMPILE_MODES["HIP_HOST"])
    if err:
        return [Finding("R5_LIVE_PP_ERR", "grouped-moe/seams.cpp", err)]

    bindings = parse_registered_seam_handlers(hip_v)
    open_h = bindings.get("_ZN6strata4poly6Engine4openERKNS0_7OptionsE")
    load_h = bindings.get("_ZN6strata4poly6Engine4loadERKNS0_7OptionsE")
    if not open_h or not load_h:
        return [Finding("R5_LIVE_UNBOUND", "grouped-moe/seams.cpp", f"open={open_h!r}, load={load_h!r}")]

    open_fn = extract_braced_function(
        hip_v, rf"std::unique_ptr<\s*Engine\s*>\s+{re.escape(open_h)}\s*\([^;{{}}]*\)\s*\{{"
    )
    load_fn = extract_braced_function(
        hip_v, rf"\bvoid\s+{re.escape(load_h)}\s*\([^;{{}}]*\)\s*\{{"
    )
    if not open_fn or not load_fn:
        return [Finding("R5_LIVE_EXTRACT_FAIL", "grouped-moe/seams.cpp", f"cannot extract {open_h}/{load_h}")]

    probe_cpp = f"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

constexpr int64_t kStageRows = 16;
static int g_sym_tp2_open_draft_req = -1;
static int g_sym_tp3_open_draft_req = -1;
static int g_mock_dev = 0;
static int g_tp2_reg_calls = 0;

static int cudaGetDevice(int* d) {{ *d = g_mock_dev; return 0; }}

struct Options {{
    bool dump = false;
    bool draft = true;
    int64_t prompt_batch = 512;
    int64_t max_context = 4096;
}};

struct Engine {{
    virtual ~Engine() = default;
    bool split_ = true;
    int lo_ = 0;
    int end_ = -1;
    void* st_ = nullptr;
}};
struct Qwen4 : Engine {{}};

namespace gm {{
struct SymTp2EngineInfo {{
    Engine* engine = nullptr;
    void* stream = nullptr;
    int rank = 0;
}};
static bool parse_strict(const char* name) noexcept {{
    const char* v = std::getenv(name);
    if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;
    if (v[0] == '1' && v[1] == '\\0') return true;
    std::fprintf(stderr, "FATAL: invalid %s='%s'\\n", name, v);
    std::abort();
}}
static bool sym_tp2_enabled_by_env() noexcept {{ return parse_strict("HERD_ROCM_SYM_TP2"); }}
static bool sym_pp_enabled_by_env() noexcept {{ return parse_strict("HERD_ROCM_SYM_PP"); }}
static bool sym_tp2_init_runtime() noexcept {{ return true; }}
static bool sym_tp2_register_engine(const SymTp2EngineInfo&) noexcept {{ ++g_tp2_reg_calls; return true; }}
static void sym_tp2_unregister_engine(const Engine*) noexcept {{}}
static void sym_tp2_update_engine_stream(const Engine*, void*) noexcept {{}}
static constexpr int kSymTp3World = 3;
struct SymTp3Geometry {{}};
static bool sym_tp3_enabled_by_env() noexcept {{ return parse_strict("HERD_ROCM_SYM_TP3"); }}
static bool sym_tp3_init_runtime() noexcept {{ return true; }}
static SymTp3Geometry sym_tp3_geometry_for_rank(int) noexcept {{ return {{}}; }}
struct SymTp3EngineInfo {{
    Engine* engine = nullptr;
    void* stream = nullptr;
    int rank = 0;
    SymTp3Geometry geom{{}};
}};
static const SymTp3EngineInfo* sym_tp3_lookup_engine(const Engine*) noexcept {{ return nullptr; }}
static bool sym_tp3_register_engine(const SymTp3EngineInfo&) noexcept {{ return true; }}
static void sym_tp3_unregister_engine(const Engine*) noexcept {{}}
}} // namespace gm

static std::unique_ptr<Engine> original_engine_open_impl(const Options&) {{
    std::printf("OPEN_PASSTHROUGH\\n");
    return nullptr;
}}
static std::unique_ptr<Engine> (*original_engine_open)(const Options&) = &original_engine_open_impl;

static void original_engine_load_impl(Engine*, const Options&) {{}}
static void (*original_engine_load)(Engine*, const Options&) = &original_engine_load_impl;

{open_fn}

{load_fn}

int main(int argc, char** argv) {{
    if (argc < 3) return 2;
    if (std::strcmp(argv[1], "open") == 0) {{
        Options o;
        if (std::strcmp(argv[2], "dump") == 0) o.dump = true;
        else if (std::strcmp(argv[2], "pb1") == 0) o.prompt_batch = 1;
        (void){open_h}(o);
        return 0;
    }}
    if (std::strcmp(argv[1], "load") == 0) {{
        Qwen4 q;
        q.split_ = true;
        if (std::strcmp(argv[2], "dev0_0_20") == 0) {{ g_mock_dev = 0; q.lo_ = 0; q.end_ = 20; }}
        else if (std::strcmp(argv[2], "dev1_20_m1") == 0) {{ g_mock_dev = 1; q.lo_ = 20; q.end_ = -1; }}
        Options o;
        g_tp2_reg_calls = 0;
        {load_h}(&q, o);
        std::printf("LOAD lo=%d end=%d reg=%d\\n", q.lo_, q.end_, g_tp2_reg_calls);
        return 0;
    }}
    return 2;
}}
"""
    tmpdir.mkdir(parents=True, exist_ok=True)
    cpp_path = tmpdir / "r5_open_load_probe.cpp"
    bin_path = tmpdir / "r5_open_load_probe"
    cpp_path.write_text(probe_cpp, encoding="utf-8")
    comp = subprocess.run(
        ["g++", "-std=c++20", "-O2", "-fsanitize=address,undefined", str(cpp_path), "-o", str(bin_path)],
        text=True, capture_output=True, timeout=30,
    )
    if comp.returncode != 0:
        return [Finding("R5_LIVE_COMPILE_FAILED", "grouped-moe/seams.cpp", comp.stderr[-1500:])]

    base_env = {k: v for k, v in os.environ.items() if not k.startswith("HERD_")}
    for label, env_pp, env_tp2, op, arg, exp_kind, exp_sub in R5_OPEN_LOAD_MATRIX:
        env = dict(base_env)
        if env_pp is not None:
            env["HERD_ROCM_SYM_PP"] = env_pp
        if env_tp2 is not None:
            env["HERD_ROCM_SYM_TP2"] = env_tp2
        proc = subprocess.run([str(bin_path), op, arg], env=env, text=True, capture_output=True, timeout=15)
        aborted = (proc.returncode == -signal.SIGABRT) or (proc.returncode == 128 + signal.SIGABRT)
        if exp_kind == "abort":
            if not aborted:
                findings.append(Finding(
                    "R5_OPEN_TP2_NO_ABORT",
                    "grouped-moe/seams.cpp",
                    f"[{label}] expected SIGABRT, got rc={proc.returncode} out={proc.stdout!r}",
                ))
        else:
            if proc.returncode != 0 or exp_sub not in proc.stdout:
                findings.append(Finding(
                    "R5_OPEN_LOAD_MISMATCH",
                    "grouped-moe/seams.cpp",
                    f"[{label}] expected {exp_sub!r}, got rc={proc.returncode} out={proc.stdout!r} err={proc.stderr!r}",
                ))

    return findings


# ---------------------------------------------------------------------------
# Canonical Golden Fixtures (0 False Positives) + 12-Mutant Kill Matrix
# ---------------------------------------------------------------------------

GOLDEN_BCD_SEAMS = r"""
#include <cstring>
#include <cstdlib>
#include <memory>

namespace {
constexpr char guess_symbol[] = "_ZNK6strata4poly6Engine13steps_guessesEv";
constexpr char open_symbol[] = "_ZN6strata4poly6Engine4openERKNS0_7OptionsE";

#if defined(STRATA_USE_HIP)
bool rocm_env_is_one_strict(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v && v[0] == '1' && v[1] == '\0';
}
#endif

std::unique_ptr<Engine> open_engine(const strata::poly::Options& o) {
    const char* nocopy = std::getenv("HERD_BATCH_COPY_NOCOPY");
    const bool disabled = nocopy && std::strcmp(nocopy, "1") == 0;
    const char* batch_mtp_env = std::getenv("STRATA_BATCH_MTP");
    const bool env_mtp = batch_mtp_env && std::strcmp(batch_mtp_env, "1") == 0;
#if defined(STRATA_USE_HIP)
    const bool rocm_sym_tp2 = rocm_env_is_one_strict("HERD_ROCM_SYM_TP2");
    const bool rocm_sym_pp = rocm_env_is_one_strict("HERD_ROCM_SYM_PP");
#else
    constexpr bool rocm_sym_tp2 = false;
    constexpr bool rocm_sym_pp = false;
#endif
    if (!disabled && !rocm_sym_tp2 && !rocm_sym_pp && o.batch > 0 && o.window > 1 && o.draft &&
        !o.batch_mtp && !env_mtp && o.draft_model.empty() && o.layer_split.empty()) {
        const strata::poly::Shards file(o.model);
        const auto* arch = file.get("general.architecture");
        if (arch && arch->s == "qwen4exp") {
            auto adj = o;
            adj.draft = false;
            return original_open(adj);
        }
    }
    return original_open(o);
}

#if defined(__MUSA_BUILD__)
bool musa_dual_batch_mtp_enabled(const Engine* e0) noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_BATCH_MTP");
        return !(v && v[0] == '0');
    }();
    if (!on || !e0 || !e0->opt_.batch_mtp || !e0->split_ || !e0->next_ || e0->device_ != 0) return false;
    const Engine* e1 = e0->next_.get();
    if (!e1 || e1->next_ || e1->device_ != 1 || !e1->draft_ || !e1->hn_) return false;
    if (e0->draft_ || e0->block_guess_ || e1->block_guess_ || !e0->batch_heads() || !e1->batch_heads()) return false;
    if (e0->opt_.window < 2 || e1->opt_.window < 2) return false;
    if (e0->rec_n_ > 0 && !e0->step_snap_ && (!e0->snap_ || e0->snap_places_ <= 0)) return false;
    if (e1->rec_n_ > 0 && !e1->step_snap_ && (!e1->snap_ || e1->snap_places_ <= 0)) return false;
    return true;
}
#elif defined(STRATA_USE_HIP)
bool rocm_sym_tp2_batch_mtp_enabled(const Engine* e0) noexcept {
    static const bool on = []() noexcept -> bool {
        return rocm_env_is_one_strict("HERD_ROCM_SYM_TP2") && !rocm_env_is_one_strict("HERD_ROCM_SYM_PP");
    }();
    if (!on || !e0 || !e0->opt_.batch_mtp || !e0->split_ || !e0->next_ || e0->device_ != 0) return false;
    const Engine* e1 = e0->next_.get();
    if (!e1 || e1->next_ || e1->device_ != 1 || !e0->draft_ || !e1->draft_ || !e0->hn_ || !e1->hn_) return false;
    if (e0->block_guess_ || e1->block_guess_ || !e0->batch_heads() || !e1->batch_heads()) return false;
    if (e0->opt_.window < 2 || e1->opt_.window < 2) return false;
    if (e0->rec_n_ > 0 && !e0->step_snap_) return false;
    if (e1->rec_n_ > 0 && !e1->step_snap_) return false;
    return true;
}

bool rocm_sym_pp_batch_mtp_enabled(const Engine* e0) noexcept {
    static const bool on = []() noexcept -> bool {
        return rocm_env_is_one_strict("HERD_ROCM_SYM_PP") && !rocm_env_is_one_strict("HERD_ROCM_SYM_TP2");
    }();
    if (!on || !e0 || !e0->opt_.batch_mtp || !e0->split_ || !e0->next_ || e0->device_ != 0) return false;
    const Engine* e1 = e0->next_.get();
    if (!e1 || e1->next_ || e1->device_ != 1 || !e1->draft_ || !e1->hn_) return false;
    if (e0->draft_ || e0->block_guess_ || e1->block_guess_ || !e0->batch_heads() || !e1->batch_heads()) return false;
    if (e0->opt_.window < 2 || e1->opt_.window < 2) return false;
    if (e0->rec_n_ > 0 && !e0->step_snap_ && (!e0->snap_ || e0->snap_places_ <= 0)) return false;
    if (e1->rec_n_ > 0 && !e1->step_snap_ && (!e1->snap_ || e1->snap_places_ <= 0)) return false;
    return true;
}
#endif

bool steps_guesses(const Engine* e) {
#if defined(__MUSA_BUILD__)
    if (musa_dual_batch_mtp_enabled(e)) return true;
#elif defined(STRATA_USE_HIP)
    if (rocm_sym_tp2_batch_mtp_enabled(e)) return true;
    if (rocm_sym_pp_batch_mtp_enabled(e)) return true;
#endif
    return verifying == e || original_guesses(e);
}

int register_seams() {
    const struct { const char* symbol; const char* name; void* replacement; void** origin; } entries[] = {
        {guess_symbol, "batch-copy-draft.steps_guesses", herd::raw(&steps_guesses), reinterpret_cast<void**>(&original_guesses)},
        {open_symbol, "batch-copy-draft.open", herd::raw(&open_engine), reinterpret_cast<void**>(&original_open)},
    };
    return 2;
}
}
"""

GOLDEN_GM_SEAMS = r"""
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
bool sym_pp_draft_rows_and_batch_fused_argmax(Qwen4* e) {
    sym_pp_exec_graph(e, wkey, true, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        e->whole_rec_ = true;
    });
    return true;
}

bool musa_sym_pp_bgen_mtp_tiktok(strata::poly::Engine& e0, void* session,
                                 SymSlotLayout* slots, const std::vector<int>& active_b,
                                 bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    if (!sym_pp_can_take_pair(&e0, 2)) return false;
    return true;
}

bool musa_sym_pp_bgen_step(strata::poly::Engine& e0, void* session,
                           const void* slots_vec, int slot_count,
                           bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    const bool is_sym_tp2 = sym_tp2_can_take_pair(&e0, slot_count);
    if (!slots_vec || !is_eos_fn || slot_count < 1 || (!is_sym_tp2 && !sym_pp_can_take_pair(&e0, slot_count))) {
        return false;
    }
    if (is_sym_tp2) {
        return sym_tp2_bgen_step_pair(e0, session, slots, active_b, is_eos_fn);
    }
    if (e0.steps_guesses()) {
        return musa_sym_pp_bgen_mtp_tiktok(e0, session, slots, active_b, is_eos_fn);
    }
    return true;
}
#endif

#if defined(STRATA_USE_HIP)
std::unique_ptr<Engine> rocm_sym_tp2_engine_open(const Options& o) {
    if (!gm::sym_tp2_enabled_by_env()) return original_engine_open(o);
    if (o.dump || std::min<int64_t>(o.prompt_batch, o.max_context) < kStageRows) {
        std::abort();
    }
    g_sym_tp2_open_draft_req = o.draft ? 1 : 0;
    return original_engine_open(o);
}

void rocm_sym_tp2_engine_load(Engine* e, const Options& o) {
    if (!gm::sym_tp2_enabled_by_env()) {
        original_engine_load(e, o);
        return;
    }
    if (e && e->split_ && dynamic_cast<Qwen4*>(e) != nullptr) {
        int dev = 0;
        (void)cudaGetDevice(&dev);
        if ((dev == 0 || dev == 1) && gm::sym_tp2_init_runtime()) {
            e->lo_ = 0;
            e->end_ = -1;
            gm::SymTp2EngineInfo pre{};
            pre.engine = e;
            pre.rank = dev;
            (void)gm::sym_tp2_register_engine(pre);
            original_engine_load(e, o);
            gm::sym_tp2_update_engine_stream(e, e->st_);
            return;
        }
    }
    original_engine_load(e, o);
}
#endif

int register_seams() {
    const struct { const char* symbol; const char* name; void* replacement; void** original; } seams[] = {
#if defined(STRATA_USE_HIP)
        {"_ZN6strata4poly6Engine4openERKNS0_7OptionsE", "grouped-moe.rocm-sym-tp2-engine-open", herd::raw(&rocm_sym_tp2_engine_open), reinterpret_cast<void**>(&original_engine_open)},
        {"_ZN6strata4poly6Engine4loadERKNS0_7OptionsE", "grouped-moe.rocm-sym-tp2-engine-load", herd::raw(&rocm_sym_tp2_engine_load), reinterpret_cast<void**>(&original_engine_load)},
#endif
    };
    return 2;
}
"""


def _sub_once(text: str, old: str, new: str, label: str) -> str:
    if old not in text:
        raise AssertionError(f"Mutant {label} anchor not found: {old!r}")
    return text.replace(old, new, 1)


def audit_all(
    bcd_src: str,
    gm_src: str,
    tmpdir: Path,
    run_bcd_live: bool = True,
    run_r4_live: bool = True,
    run_r5_live: bool = True,
) -> List[Finding]:
    fnds: List[Finding] = []
    fnds.extend(audit_r1_r2_bcd_static(bcd_src))
    if run_bcd_live:
        fnds.extend(run_live_r1_r2_bcd_cct(bcd_src, tmpdir / "bcd"))
    fnds.extend(audit_r3_r4_r5_gm_static(gm_src))
    if run_r4_live:
        fnds.extend(run_live_r4_whole_rec_sim(gm_src, tmpdir / "r4"))
    if run_r5_live:
        fnds.extend(run_live_r5_gm_open_load_cct(gm_src, tmpdir / "r5"))
    return fnds


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------


class TestWaveR20Pp2B2MtpBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bcd_src = SRC_BCD_SEAMS.read_text(encoding="utf-8")
        cls.gm_src = SRC_GM_SEAMS.read_text(encoding="utf-8")

    def _assert_no_findings(self, fnds: List[Finding], header: str) -> None:
        if fnds:
            msg = "\n".join(f"  - [{f.rule_id}] ({f.file}) {f.detail}" for f in fnds)
            self.fail(f"{header} ({len(fnds)} finding(s)):\n{msg}")

    def test_01_r1_r2_batch_copy_draft_static_and_live_cct(self) -> None:
        with tempfile.TemporaryDirectory(prefix="r20_bcd_") as td:
            fnds = audit_r1_r2_bcd_static(self.bcd_src)
            fnds.extend(run_live_r1_r2_bcd_cct(self.bcd_src, Path(td)))
            self._assert_no_findings(fnds, "R1/R2 batch-copy-draft HIP PP2/TP2 bridge failed")

    def test_02_r3_grouped_moe_hip_bgen_mtp_tiktok_wiring(self) -> None:
        fnds = [f for f in audit_r3_r4_r5_gm_static(self.gm_src) if f.rule_id.startswith("R3_")]
        self._assert_no_findings(fnds, "R3 grouped-moe HIP BGEN MTP Tik-Tok wiring failed")

    def test_03_r4_drw2b_whole_rec_eager_true_static_and_live_sim(self) -> None:
        with tempfile.TemporaryDirectory(prefix="r20_r4_") as td:
            fnds = [f for f in audit_r3_r4_r5_gm_static(self.gm_src) if f.rule_id.startswith("R4_")]
            fnds.extend(run_live_r4_whole_rec_sim(self.gm_src, Path(td)))
            self._assert_no_findings(fnds, "R4 DRW2B eager whole_rec_=true fix failed")

    def test_04_r5_engine_open_load_pp2_split_preservation_live_cct(self) -> None:
        with tempfile.TemporaryDirectory(prefix="r20_r5_") as td:
            fnds = [f for f in audit_r3_r4_r5_gm_static(self.gm_src) if f.rule_id.startswith("R5_")]
            fnds.extend(run_live_r5_gm_open_load_cct(self.gm_src, Path(td)))
            self._assert_no_findings(fnds, "R5 grouped-moe Engine::open/load PP2 split preservation failed")

    def test_05_canonical_golden_zero_fp_and_13_mutant_kill_matrix(self) -> None:
        with tempfile.TemporaryDirectory(prefix="r20_mut_") as td:
            td_p = Path(td)
            # 1. Canonical Golden must produce 0 findings across ALL static + live checks!
            g_fnds = audit_all(GOLDEN_BCD_SEAMS, GOLDEN_GM_SEAMS, td_p / "golden")
            self._assert_no_findings(g_fnds, "Canonical Golden fixture produced false positives!")

            # 2. 13 Single-Fault Adversarial Mutants (must be killed 13/13 by exact target rules)
            # (name, target, old, new, expected_rule_prefixes, run_bcd_live, run_r4_live, run_r5_live)
            mutants: Tuple[Tuple[str, str, str, str, Tuple[str, ...], bool, bool, bool], ...] = (
                (
                    "M01_STEPS_GUESSES_MISSING_PP2",
                    "bcd",
                    "    if (rocm_sym_pp_batch_mtp_enabled(e)) return true;",
                    "    // PP2 route omitted",
                    ("R1_STEPS_GUESSES_MISMATCH",),
                    True, False, False,
                ),
                (
                    "M02_PP2_COPYPASTE_REQUIRES_E0_DRAFT",
                    "bcd",
                    '    static const bool on = []() noexcept -> bool {\n        return rocm_env_is_one_strict("HERD_ROCM_SYM_PP") && !rocm_env_is_one_strict("HERD_ROCM_SYM_TP2");\n    }();\n    if (!on || !e0 || !e0->opt_.batch_mtp || !e0->split_ || !e0->next_ || e0->device_ != 0) return false;\n    const Engine* e1 = e0->next_.get();\n    if (!e1 || e1->next_ || e1->device_ != 1 || !e1->draft_ || !e1->hn_) return false;\n    if (e0->draft_ || e0->block_guess_ || e1->block_guess_ || !e0->batch_heads() || !e1->batch_heads()) return false;',
                    '    static const bool on = []() noexcept -> bool {\n        return rocm_env_is_one_strict("HERD_ROCM_SYM_PP") && !rocm_env_is_one_strict("HERD_ROCM_SYM_TP2");\n    }();\n    if (!on || !e0 || !e0->opt_.batch_mtp || !e0->split_ || !e0->next_ || e0->device_ != 0) return false;\n    const Engine* e1 = e0->next_.get();\n    if (!e1 || e1->next_ || e1->device_ != 1 || !e1->draft_ || !e1->hn_) return false;\n    if (!e0->draft_ || e0->block_guess_ || e1->block_guess_ || !e0->batch_heads() || !e1->batch_heads()) return false;',
                    ("R1_STEPS_GUESSES_MISMATCH",),
                    True, False, False,
                ),
                (
                    "M03_PP2_COPYPASTE_REQUIRES_E0_HN",
                    "bcd",
                    '    static const bool on = []() noexcept -> bool {\n        return rocm_env_is_one_strict("HERD_ROCM_SYM_PP") && !rocm_env_is_one_strict("HERD_ROCM_SYM_TP2");\n    }();\n    if (!on || !e0 || !e0->opt_.batch_mtp || !e0->split_ || !e0->next_ || e0->device_ != 0) return false;\n    const Engine* e1 = e0->next_.get();\n    if (!e1 || e1->next_ || e1->device_ != 1 || !e1->draft_ || !e1->hn_) return false;',
                    '    static const bool on = []() noexcept -> bool {\n        return rocm_env_is_one_strict("HERD_ROCM_SYM_PP") && !rocm_env_is_one_strict("HERD_ROCM_SYM_TP2");\n    }();\n    if (!on || !e0 || !e0->opt_.batch_mtp || !e0->split_ || !e0->next_ || e0->device_ != 0) return false;\n    const Engine* e1 = e0->next_.get();\n    if (!e1 || e1->next_ || e1->device_ != 1 || !e0->hn_ || !e1->draft_ || !e1->hn_) return false;',
                    ("R1_STEPS_GUESSES_MISMATCH",),
                    True, False, False,
                ),
                (
                    "M04_PP2_ALLOWS_BLOCK_GUESS_E1",
                    "bcd",
                    '    static const bool on = []() noexcept -> bool {\n        return rocm_env_is_one_strict("HERD_ROCM_SYM_PP") && !rocm_env_is_one_strict("HERD_ROCM_SYM_TP2");\n    }();\n    if (!on || !e0 || !e0->opt_.batch_mtp || !e0->split_ || !e0->next_ || e0->device_ != 0) return false;\n    const Engine* e1 = e0->next_.get();\n    if (!e1 || e1->next_ || e1->device_ != 1 || !e1->draft_ || !e1->hn_) return false;\n    if (e0->draft_ || e0->block_guess_ || e1->block_guess_ || !e0->batch_heads() || !e1->batch_heads()) return false;',
                    '    static const bool on = []() noexcept -> bool {\n        return rocm_env_is_one_strict("HERD_ROCM_SYM_PP") && !rocm_env_is_one_strict("HERD_ROCM_SYM_TP2");\n    }();\n    if (!on || !e0 || !e0->opt_.batch_mtp || !e0->split_ || !e0->next_ || e0->device_ != 0) return false;\n    const Engine* e1 = e0->next_.get();\n    if (!e1 || e1->next_ || e1->device_ != 1 || !e1->draft_ || !e1->hn_) return false;\n    if (e0->draft_ || e0->block_guess_ || !e0->batch_heads() || !e1->batch_heads()) return false;',
                    ("R1_STEPS_GUESSES_MISMATCH",),
                    True, False, False,
                ),
                (
                    "M05_PP2_LAZY_ENV_ACCEPTS_NON_ONE",
                    "bcd",
                    "    return v && v[0] == '1' && v[1] == '\\0';",
                    "    return v && v[0] != '0';",
                    ("R1_ILLEGAL_PP_TREATED_AS_TRUE", "R2_ILLEGAL_PP_OPEN_TREATED_AS_TRUE"),
                    True, False, False,
                ),
                (
                    "M06_PP2_MISSING_TP2_MUTEX",
                    "bcd",
                    '        return rocm_env_is_one_strict("HERD_ROCM_SYM_PP") && !rocm_env_is_one_strict("HERD_ROCM_SYM_TP2");',
                    '        return rocm_env_is_one_strict("HERD_ROCM_SYM_PP");',
                    ("R1_PP_TP2_MUTEX_VIOLATION",),
                    True, False, False,
                ),
                (
                    "M07_OPEN_ENGINE_DISABLES_DRAFT_ON_PP2",
                    "bcd",
                    "    if (!disabled && !rocm_sym_tp2 && !rocm_sym_pp && o.batch > 0 && o.window > 1 && o.draft &&",
                    "    if (!disabled && !rocm_sym_tp2 && o.batch > 0 && o.window > 1 && o.draft &&",
                    ("R2_OPEN_DRAFT_MISMATCH",),
                    True, False, False,
                ),
                (
                    "M08_BGEN_STEP_BLOCKS_PP2_EARLY",
                    "gm",
                    "    const bool is_sym_tp2 = sym_tp2_can_take_pair(&e0, slot_count);",
                    "    if (!gm::sym_tp2_enabled_by_env()) return false;\n    const bool is_sym_tp2 = sym_tp2_can_take_pair(&e0, slot_count);",
                    ("R3_BGEN_STEP_BLOCKS_PP2",),
                    False, False, False,
                ),
                (
                    "M09_BGEN_STEP_DROPS_STEPS_GUESSES_ROUTE",
                    "gm",
                    "    if (e0.steps_guesses()) {\n        return musa_sym_pp_bgen_mtp_tiktok(e0, session, slots, active_b, is_eos_fn);\n    }",
                    "    // steps_guesses route dropped",
                    ("R3_BGEN_STEP_MISSING_MTP_TIKTOK_ROUTE",),
                    False, False, False,
                ),
                (
                    "M10_BGEN_MTP_TIKTOK_STILL_MUSA_ONLY",
                    "gm",
                    "bool musa_sym_pp_bgen_mtp_tiktok(",
                    "#if defined(__MUSA_BUILD__)\nbool musa_sym_pp_bgen_mtp_tiktok(",
                    ("R3_BGEN_MTP_TIKTOK_MISSING_IN_HIP",),
                    False, False, False,
                ),
                (
                    "M11_WHOLE_REC_REVERTS_TO_RECORDING",
                    "gm",
                    "        e->whole_rec_ = true;",
                    "        e->whole_rec_ = e->recording_;",
                    ("R4_WHOLE_REC_TYPO_REMAINS", "R4_LIVE_WHOLE_REC_BEHAVIOR_FAIL"),
                    False, True, False,
                ),
                (
                    "M12_ENGINE_LOAD_CLOBBERS_PP2_SPLIT",
                    "gm",
                    "    if (!gm::sym_tp2_enabled_by_env()) {\n        original_engine_load(e, o);\n        return;\n    }",
                    "    if (!gm::sym_tp2_enabled_by_env() && !gm::sym_pp_enabled_by_env()) {\n        original_engine_load(e, o);\n        return;\n    }",
                    ("R5_OPEN_LOAD_MISMATCH",),
                    False, False, True,
                ),
                (
                    "M13_PP2_LAZY_ENV_PREFIX_1",
                    "bcd",
                    "    return v && v[0] == '1' && v[1] == '\\0';",
                    "    return v && v[0] == '1';",
                    ("R1_ILLEGAL_PP_TREATED_AS_TRUE", "R2_ILLEGAL_PP_OPEN_TREATED_AS_TRUE"),
                    True, False, False,
                ),
            )

            for idx, (mname, target, old, new, exp_ids, rb, rr4, rr5) in enumerate(mutants, 1):
                with self.subTest(mutant=mname):
                    b_src = GOLDEN_BCD_SEAMS
                    g_src = GOLDEN_GM_SEAMS
                    if target == "bcd":
                        b_src = _sub_once(b_src, old, new, mname)
                    else:
                        g_src = _sub_once(g_src, old, new, mname)
                        if mname == "M10_BGEN_MTP_TIKTOK_STILL_MUSA_ONLY":
                            g_src = _sub_once(
                                g_src,
                                "bool musa_sym_pp_bgen_step(",
                                "#endif\nbool musa_sym_pp_bgen_step(",
                                mname + "_close",
                            )
                    fnds = audit_all(
                        b_src, g_src, td_p / f"m{idx:02d}",
                        run_bcd_live=rb, run_r4_live=rr4, run_r5_live=rr5,
                    )
                    hit_ids = {f.rule_id for f in fnds}
                    for req_id in exp_ids:
                        self.assertIn(
                            req_id,
                            hit_ids,
                            f"Mutant {mname} escaped! expected {req_id!r}, got {sorted(hit_ids)}",
                        )


if __name__ == "__main__":
    unittest.main()
