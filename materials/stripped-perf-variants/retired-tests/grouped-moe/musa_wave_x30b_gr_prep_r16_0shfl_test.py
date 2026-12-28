#!/usr/bin/env python3
"""Wave X30-B independent adversarial TDD QA suite (pure CPU, no source edits, no remote GPU).

Ordered contract requirements (N = 4):
  R1  Static + compiled raw-SMEM audit on features/grouped-moe/src/imma_repack.hip:
      - imma_gr_prep_norm_quant_r16_kernel extended to
        template <bool DO_MOE, bool WRITE_PREV, bool WRITE_R_INPLACE = false, bool ZERO_SHFL = false>;
      - ZERO_SHFL=true branch: 0 __shfl*, 0 ballot/all/any_sync, 0 atomic, 0 local stack array;
        raw SMEM <= 1200 B; uses imma_tree32_sum_f twice (ss0/ss1), imma_block_max_256_smem,
        imma_block_sum_u_256_smem; convergent WAR __syncthreads() between ss0/ss1 tree reduces
        and between max helper and sum helper;
      - ZERO_SHFL=false branch retained intact (>=10 __shfl_xor_sync);
      - fail-closed musa_gr_prep_r16_0shfl_enabled() for HERD_MUSA_GR_PREP_R16_0SHFL;
      - host imma_gr_r16_single_launch_norm_down_and_up_gate_mean dispatches all 5 prep launch
        modes to both ZERO_SHFL=true and false, calls the env fn, and preserves
        imma_gr_finish_lo_quant_kernel untouched (shfl path retained);
      - HERD_MUSA_PROFILE_GR extended for rows==16 with [herd-prof-gr-r16], capture guard
        (cudaStreamIsCapturing == cudaStreamCaptureStatusNone) and cudaEventDestroy cleanup.
  R2  10-point fail-closed CCT subprocess on live musa_gr_prep_r16_0shfl_enabled().
  R3  256-fiber ucontext CTA simulator + C++20 UBSan 0-ULP oracle: executes BOTH live
      ZERO_SHFL=false (with a fiber-level __shfl_xor_sync simulator) and ZERO_SHFL=true
      kernels and compares r_io / gr_xn / comb_out / seg_u32 / seg_sc / seg_su bit-for-bit
      across all 5 template modes, smooth null/non-null, rows {9,12,16}, n_used {1,3,5,8},
      zeros, ULP cancellation, tie-to-even, sparse-zero-row patterns + guard sentinels.
  R4  >=20 single-fault mutants over the live source; each must be killed by its expected rule id.

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_x30b_gr_prep_r16_0shfl_test.py -v
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"

CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x30b_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

KERNEL_NAME = "imma_gr_prep_norm_quant_r16_kernel"
ENV_FN_NAME = "musa_gr_prep_r16_0shfl_enabled"
HOST_FN_NAME = "imma_gr_r16_single_launch_norm_down_and_up_gate_mean"
ENV_VAR = "HERD_MUSA_GR_PREP_R16_0SHFL"
PROF_MARKER = "[herd-prof-gr-r16]"


# ---------------------------------------------------------------------------
# Source parsing helpers (comment stripping preserves newlines)
# ---------------------------------------------------------------------------

def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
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
            i += 2
            continue
        if c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif ch == q:
                    break
            continue
        out.append(c)
        i += 1
    return "".join(out)


def match_delim(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i, n = open_idx, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                ch = src[i]
                i += 1
                if ch == "\\" and i < n:
                    i += 1
                elif ch == q:
                    break
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def find_function_span(src: str, name: str) -> Optional[Tuple[int, int, str]]:
    pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        lp = m.end() - 1
        rp = match_delim(src, lp, "(", ")")
        if rp < 0:
            continue
        tail = src[rp + 1 :]
        mb = re.match(r"\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:const\s*)?\{", tail)
        if not mb:
            continue
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix = src[line_start : m.start()].strip()
        if re.search(r"\b(?:return|if|else|while|for|switch|case)\b\s*$", prefix):
            continue
        lb = rp + 1 + mb.end() - 1
        rb = match_delim(src, lb, "{", "}")
        if rb < 0:
            continue
        start = line_start
        return start, rb + 1, src[start : rb + 1]
    return None


def extract_function(src: str, name: str) -> Optional[str]:
    sp = find_function_span(src, name)
    return sp[2] if sp else None


def extract_template_fn(src: str, name: str) -> Optional[str]:
    clean = strip_comments(src)
    pat = re.compile(
        r"\btemplate\s*<[^>]*>\s*(?:(?:__device__|__global__|__forceinline__|static|inline|constexpr)\s+)*"
        r"[^{;]*\b" + re.escape(name) + r"\s*\("
    )
    for m in pat.finditer(clean):
        tstart = m.start()
        paren = clean.find("(", m.end() - 1)
        if paren < 0:
            continue
        pclose = match_delim(clean, paren, "(", ")")
        if pclose < 0:
            continue
        brace = clean.find("{", pclose + 1)
        semi = clean.find(";", pclose + 1)
        if brace < 0 or (semi >= 0 and semi < brace):
            continue
        bend = match_delim(clean, brace, "{", "}")
        if bend < 0:
            continue
        return clean[tstart : bend + 1]
    return None


def extract_shared_decls(func_src: str) -> List[str]:
    decls: List[str] = []
    clean = strip_comments(func_src)
    pos = 0
    while True:
        idx = clean.find("__shared__", pos)
        if idx < 0:
            break
        i = idx + len("__shared__")
        depth = 0
        n = len(clean)
        while i < n:
            c = clean[i]
            if c in ('"', "'"):
                q = c
                i += 1
                while i < n:
                    ch = clean[i]
                    i += 1
                    if ch == "\\" and i < n:
                        i += 1
                    elif ch == q:
                        break
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c == ";" and depth == 0:
                break
            i += 1
        if i < n:
            decls.append(clean[idx : i + 1].strip())
            pos = i + 1
        else:
            break
    return decls


def split_top_level(text: str, sep: str = ",") -> List[str]:
    parts: List[str] = []
    depth = 0
    start = 0
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                ch = text[i]
                i += 1
                if ch == "\\" and i < n:
                    i += 1
                elif ch == q:
                    break
            continue
        if c in "([{<":
            depth += 1
        elif c in ")]}>":
            depth -= 1
        elif c == sep and depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1
        i += 1
    parts.append(text[start:].strip())
    return parts


def find_call_spans(text: str, name: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    for m in re.finditer(rf"\b{re.escape(name)}\s*\(", text):
        lp = m.end() - 1
        rp = match_delim(text, lp, "(", ")")
        if rp >= 0:
            spans.append((m.start(), rp + 1))
    return spans


def compile_cached_cpp(code: str, tag: str, extra_flags: List[str],
                       libs: Optional[List[str]] = None) -> Tuple[Optional[pathlib.Path], str]:
    libs = libs or []
    h = hashlib.sha256((tag + "\n" + " ".join(extra_flags) + "\n" + " ".join(libs) + "\n" + code).encode()).hexdigest()[:20]
    cpp = CACHE_DIR / f"{tag}_{h}.cpp"
    exe = CACHE_DIR / f"{tag}_{h}"
    if not exe.exists():
        cpp.write_text(code)
        cmd = ["g++", "-std=c++20", *extra_flags, str(cpp), "-o", str(exe), *libs]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            return None, f"compile failed rc={r.returncode}: {r.stderr[:2000]}"
    return exe, ""


def measure_zero_shfl_smem(fn_src: str, tag: str) -> Tuple[Optional[int], str]:
    decls = extract_shared_decls(fn_src)
    if not decls:
        return None, "no __shared__ declarations found"
    lines: List[str] = []
    for d in decls:
        d2 = re.sub(r"^__shared__\s*", "", d).strip()
        d2 = re.sub(r"\b(?:volatile|__restrict__)\b", "", d2)
        lines.append("    " + d2)
    code = (
        "#include <cstdint>\n#include <cstddef>\n#include <cstdio>\n"
        "template <bool ZERO_SHFL>\nstruct SmemLayout {\n"
        + "\n".join(lines)
        + "\n};\n"
        "int main() {\n"
        "    std::printf(\"SMEM=%zu\\n\", sizeof(SmemLayout<true>));\n"
        "    return 0;\n}\n"
    )
    exe, err = compile_cached_cpp(code, f"x30b_smem_{tag}", ["-O0"])
    if exe is None:
        return None, err
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
    m = re.search(r"SMEM=(\d+)", r.stdout)
    if r.returncode != 0 or not m:
        return None, f"run rc={r.returncode} out={r.stdout!r} err={r.stderr[:400]!r}"
    return int(m.group(1)), ""


# ---------------------------------------------------------------------------
# R1 Static Audit
# ---------------------------------------------------------------------------

ZERO_COND_RE = re.compile(r"\bif\s+constexpr\s*\(\s*(!\s*)?ZERO_SHFL(?:\s*==\s*(true|false))?\s*\)")


def has_zero_shfl_branch(fn_src: str) -> bool:
    return ZERO_COND_RE.search(fn_src) is not None


def flatten_zero_shfl(fn_src: str, want_zero: bool) -> str:
    """Resolve every `if constexpr (ZERO_SHFL)` (braced or single-stmt, either polarity) to one path."""
    out = fn_src
    while True:
        m = ZERO_COND_RE.search(out)
        if not m:
            break
        neg = bool(m.group(1))
        eq_false = (m.group(2) == "false")
        true_when_zero = (neg == eq_false)
        i = m.end()
        n = len(out)
        while i < n and out[i].isspace():
            i += 1
        if i < n and out[i] == "{":
            then_end = match_delim(out, i, "{", "}")
            if then_end < 0:
                break
            then_txt = out[i + 1 : then_end]
            after = then_end + 1
        else:
            semi = out.find(";", i)
            if semi < 0:
                semi = n - 1
            then_txt = out[i : semi + 1]
            after = semi + 1
        j = after
        while j < n and out[j].isspace():
            j += 1
        else_txt = ""
        end_span = after
        if out.startswith("else", j):
            k = j + 4
            while k < n and out[k].isspace():
                k += 1
            if k < n and out[k] == "{":
                else_end = match_delim(out, k, "{", "}")
                if else_end < 0:
                    break
                else_txt = out[k + 1 : else_end]
                end_span = else_end + 1
            else:
                semi = out.find(";", k)
                if semi < 0:
                    semi = n - 1
                else_txt = out[k : semi + 1]
                end_span = semi + 1
        take_then = (true_when_zero == want_zero)
        selected = then_txt if take_then else else_txt
        out = out[: m.start()] + selected + out[end_span:]
    return out


def first_zero_then_span(fn_src: str) -> Optional[Tuple[int, int]]:
    m = ZERO_COND_RE.search(fn_src)
    if not m:
        return None
    i = m.end()
    n = len(fn_src)
    while i < n and fn_src[i].isspace():
        i += 1
    if i < n and fn_src[i] == "{":
        end = match_delim(fn_src, i, "{", "}")
        return (i, end) if end >= 0 else None
    semi = fn_src.find(";", i)
    return (i, semi + 1) if semi >= 0 else None


def collect_if_returns(text: str) -> List[Tuple[str, bool]]:
    out: List[Tuple[str, bool]] = []
    for m in re.finditer(r"\bif\s*\(", text):
        lp = m.end() - 1
        rp = match_delim(text, lp, "(", ")")
        if rp < 0:
            continue
        cond = text[lp + 1 : rp]
        i = rp + 1
        while i < len(text) and text[i].isspace():
            i += 1
        if i < len(text) and text[i] == "{":
            rb = match_delim(text, i, "{", "}")
            if rb < 0:
                continue
            body = text[i + 1 : rb]
        else:
            semi = text.find(";", i)
            if semi < 0:
                continue
            body = text[i : semi + 1]
        rm = re.search(r"\breturn\s+(true|false)\s*;", body)
        if rm:
            out.append((cond, rm.group(1) == "true"))
    return out


def parse_bool_token(tok: str) -> Optional[bool]:
    t = tok.strip()
    if t in ("true", "1"):
        return True
    if t in ("false", "0"):
        return False
    return None


def parse_prep_launches(host_src: str) -> List[Tuple[int, int, Tuple[bool, bool, bool], Optional[bool]]]:
    """Return (start, end, (DO_MOE, WRITE_PREV, WRITE_R_INPLACE), ZERO_SHFL or None) for each launch."""
    out: List[Tuple[int, int, Tuple[bool, bool, bool], Optional[bool]]] = []
    pat = re.compile(rf"\b{re.escape(KERNEL_NAME)}\s*<([^<>]*)>")
    for m in pat.finditer(host_src):
        after = host_src[m.end() :]
        lm = re.match(r"\s*<<<", after)
        if not lm:
            continue
        # find closing >>> then (...) then ;
        gt = host_src.find(">>>", m.end())
        if gt < 0:
            continue
        lp = gt + 3
        while lp < len(host_src) and host_src[lp].isspace():
            lp += 1
        if lp >= len(host_src) or host_src[lp] != "(":
            continue
        rp = match_delim(host_src, lp, "(", ")")
        if rp < 0:
            continue
        semi = host_src.find(";", rp + 1)
        end = semi + 1 if semi >= 0 else rp + 1
        args = split_top_level(m.group(1))
        if len(args) < 3:
            continue
        b0, b1, b2 = parse_bool_token(args[0]), parse_bool_token(args[1]), parse_bool_token(args[2])
        if b0 is None or b1 is None or b2 is None:
            continue
        zero: Optional[bool] = parse_bool_token(args[3]) if len(args) >= 4 else False
        out.append((m.start(), end, (b0, b1, b2), zero))
    return out


REQUIRED_PREP_MODES = [
    (True, False, True),
    (True, False, False),
    (False, True, True),
    (False, True, False),
    (False, False, False),
]


def audit_source(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(src)

    fn = extract_template_fn(clean, KERNEL_NAME)
    if fn is None:
        errs.append(("R1_KERNEL_MISSING", f"missing template {KERNEL_NAME}"))
        return errs

    # Template parameter signature
    tm = re.match(r"\s*template\s*<([^>]*)>", fn, re.S)
    sig_ok = False
    if tm:
        params = split_top_level(tm.group(1))
        if len(params) == 4:
            p0, p1, p2, p3 = params
            sig_ok = (
                "DO_MOE" in p0 and "WRITE_PREV" in p1
                and "WRITE_R_INPLACE" in p2 and re.search(r"=\s*false\b", p2)
                and "ZERO_SHFL" in p3 and re.search(r"=\s*false\b", p3)
            )
    if not sig_ok:
        errs.append(("R1_TEMPLATE_ARGS_BAD",
                     "template must be <bool DO_MOE, bool WRITE_PREV, bool WRITE_R_INPLACE = false, bool ZERO_SHFL = false>"))

    # Shared declarations + s_red union
    shared_decls = extract_shared_decls(fn)
    s_red_decl = next((d for d in shared_decls
                       if re.search(r"\bs256\s*\[", d) and re.search(r"\bu256\s*\[", d)
                       and "ZERO_SHFL" in d), None)
    if s_red_decl is None:
        errs.append(("R1_SRED_UNION_MISSING",
                     "missing __shared__ union { float s256[ZERO_SHFL ? 256 : 1]; uint32_t u256[ZERO_SHFL ? 256 : 1]; } s_red;"))

    # Local stack array check across kernel body (exclude __shared__ declarations)
    no_shared = fn
    for d in shared_decls:
        no_shared = no_shared.replace(d, "", 1)
    local_arr = re.search(
        r"\b(?:float|double|int|unsigned|uint\d+_t|int\d+_t|bool|char|short|long)\s+\w+\s*\[[^\]]+\]\s*(?:=\s*[^;]+)?;",
        no_shared,
    )
    if local_arr:
        errs.append(("R1_ZERO_SHFL_LOCAL_ARRAY", f"local stack array found: {local_arr.group(0)!r}"))

    if not has_zero_shfl_branch(fn):
        errs.append(("R1_ZERO_SHFL_BRANCH_MISSING", "missing `if constexpr (ZERO_SHFL) { ... } else { ... }`"))
    else:
        zero_view = flatten_zero_shfl(fn, True)
        false_view = flatten_zero_shfl(fn, False)
        if re.search(r"\b(?:__shfl\w*|__ballot\w*|__all_sync|__any_sync)\b", zero_view):
            errs.append(("R1_ZERO_SHFL_SHFL_OR_BALLOT",
                         "ZERO_SHFL=true branch contains __shfl*/__ballot*/__all_sync/__any_sync"))
        if re.search(r"\batomic\w*\b", zero_view):
            errs.append(("R1_ZERO_SHFL_ATOMIC", "ZERO_SHFL=true branch contains atomic*"))
        tree_calls = find_call_spans(zero_view, "imma_tree32_sum_f")
        if len(tree_calls) < 2:
            errs.append(("R1_ZERO_SHFL_TREE_MISSING",
                         f"ZERO_SHFL=true must call imma_tree32_sum_f >=2 times (ss0/ss1), got {len(tree_calls)}"))
        else:
            between = zero_view[tree_calls[0][1] : tree_calls[1][0]]
            if "__syncthreads" not in between:
                errs.append(("R1_WAR_BARRIER_SS_MISSING",
                             "missing convergent __syncthreads() between ss0 and ss1 tree reductions"))

        max_calls = find_call_spans(zero_view, "imma_block_max_256_smem")
        sum_calls = find_call_spans(zero_view, "imma_block_sum_u_256_smem")
        if not max_calls or not sum_calls:
            errs.append(("R1_ZERO_SHFL_HELPER_MISSING",
                         "ZERO_SHFL=true branch must call imma_block_max_256_smem and imma_block_sum_u_256_smem"))
        else:
            max_end = max_calls[0][1]
            sum_start = sum_calls[0][0]
            if sum_start <= max_end or "__syncthreads" not in zero_view[max_end:sum_start]:
                errs.append(("R1_WAR_BARRIER_MAX_SUM_MISSING",
                             "missing convergent __syncthreads() after imma_block_max_256_smem before imma_block_sum_u_256_smem"))

        shfl_cnt = len(re.findall(r"\b__shfl_xor_sync\s*\(", false_view))
        if shfl_cnt < 10:
            errs.append(("R1_FALSE_BRANCH_SHFL_MISSING",
                         f"ZERO_SHFL=false branch must keep 10 __shfl_xor_sync calls, got {shfl_cnt}"))

    if s_red_decl is not None:
        smem_bytes, smem_err = measure_zero_shfl_smem(fn, "live")
        if smem_bytes is None:
            errs.append(("R1_ZERO_SHFL_SMEM_BUDGET", f"SMEM measurement failed: {smem_err}"))
        elif smem_bytes > 1200:
            errs.append(("R1_ZERO_SHFL_SMEM_BUDGET",
                         f"ZERO_SHFL=true raw SMEM {smem_bytes} B exceeds 1200 B 4-Cluster cap"))

    # Env fail-closed function
    env_fn = extract_function(clean, ENV_FN_NAME)
    if env_fn is None:
        errs.append(("R1_ENV_FN_MISSING", f"missing {ENV_FN_NAME}"))
    else:
        if f'"{ENV_VAR}"' not in env_fn:
            errs.append(("R1_ENV_VAR_MISSING", f'env fn must read exact "{ENV_VAR}"'))
        if "abort" not in env_fn:
            errs.append(("R1_ENV_INVALID_ABORT_MISSING", "env fn must std::abort() on invalid value"))
        ir = collect_if_returns(env_fn)
        trues = [c for c, r in ir if r]
        falses = [c for c, r in ir if not r]
        default_true = any(
            (re.search(r"!\s*v\b|v\s*==\s*nullptr", c) is not None)
            and (("'\\0'" in c) or ("!*v" in c.replace(" ", "")) or re.search(r"v\[0\]\s*==\s*0\b", c) is not None)
            for c in trues
        )
        if not default_true:
            errs.append(("R1_ENV_DEFAULT_TRUE_MISSING", "env fn must default true for unset/empty"))
        one_true = any(re.search(r"'1'", c) is not None for c in trues)
        if not one_true:
            errs.append(("R1_ENV_ONE_TRUE_MISSING", "env fn must return true for '1'"))
        zero_false = any(re.search(r"'0'", c) is not None for c in falses)
        if not zero_false:
            errs.append(("R1_ENV_ZERO_FALSE_MISSING", "env fn must return false for '0'"))

    # Host function dispatch + profiling
    host = extract_function(clean, HOST_FN_NAME)
    if host is None:
        errs.append(("R1_HOST_FN_MISSING", f"missing {HOST_FN_NAME}"))
    else:
        if ENV_FN_NAME not in host:
            errs.append(("R1_HOST_ENV_CALL_MISSING", f"{HOST_FN_NAME} must call {ENV_FN_NAME}()"))
        launches = parse_prep_launches(host)
        present = {(triple, zero) for _, _, triple, zero in launches}
        missing_modes = [m for m in REQUIRED_PREP_MODES
                         if (m, True) not in present or (m, False) not in present]
        if missing_modes:
            errs.append(("R1_HOST_PREP_0SHFL_DISPATCH_MISSING",
                         f"host missing ZERO_SHFL true/false dispatch for prep modes: {missing_modes}"))

        if "HERD_MUSA_PROFILE_GR" not in host or PROF_MARKER not in host:
            errs.append(("R1_PROFILE_GR_R16_MISSING",
                         f"{HOST_FN_NAME} must support HERD_MUSA_PROFILE_GR and print {PROF_MARKER}"))
        gp = host.find("cudaStreamIsCapturing")
        gn = host.find("cudaStreamCaptureStatusNone")
        ec = host.find("cudaEventCreate")
        es = host.find("cudaEventSynchronize")
        if gp < 0 or gn < 0 or (ec >= 0 and ec < gp) or (es >= 0 and es < gp):
            errs.append(("R1_PROFILE_GR_CAPTURE_GUARD_MISSING",
                         "rows==16 GR profile events must be guarded by cudaStreamIsCapturing == cudaStreamCaptureStatusNone"))
        if ec >= 0 and "cudaEventDestroy" not in host:
            errs.append(("R1_PROFILE_EVENT_DESTROY_MISSING",
                         "rows==16 GR profile must destroy created cudaEvent_t"))

    # Wave X33-E: finish_lo upgraded to 0-shfl SMEM tree + s_b byte pack (0 MUTEX_LOCK_CLUSTER).
    fin = extract_function(clean, "imma_gr_finish_lo_quant_kernel")
    if (fin is None or "__shfl" in fin
            or "imma_block_max_256_smem" not in fin or "imma_block_sum_u_256_smem" not in fin
            or "imma_tree32_sum_f" in fin):
        errs.append(("R1_FINISH_LO_MODIFIED",
                     "imma_gr_finish_lo_quant_kernel must use 0-shfl smem reductions with 0 __shfl*"))

    return errs


# ---------------------------------------------------------------------------
# R2 fail-closed env CCT
# ---------------------------------------------------------------------------

def run_env_cct() -> Tuple[bool, str]:
    clean = strip_comments(HIP.read_text())
    fn = extract_function(clean, ENV_FN_NAME)
    if fn is None:
        return False, f"{ENV_FN_NAME} not found in imma_repack.hip"
    code = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n"
        + fn
        + f"\nint main() {{ std::printf(\"%d\\n\", {ENV_FN_NAME}() ? 1 : 0); return 0; }}\n"
    )
    exe, err = compile_cached_cpp(code, "x30b_env_cct", ["-O0"])
    if exe is None:
        return False, f"env CCT compile failed: {err}"
    cases: List[Tuple[Optional[str], Optional[str]]] = [
        (None, "1"),
        ("", "1"),
        ("1", "1"),
        ("0", "0"),
        ("2", None),
        ("-1", None),
        ("true", None),
        ("yes", None),
        ("01", None),
        ("1 ", None),
        ("abc", None),
    ]
    for val, expect in cases:
        env = os.environ.copy()
        env.pop(ENV_VAR, None)
        if val is not None:
            env[ENV_VAR] = val
        r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=30)
        if expect is not None:
            if r.returncode != 0 or r.stdout.strip() != expect:
                return False, (f"valid env {val!r} expected {expect}, got rc={r.returncode} "
                               f"stdout={r.stdout!r} stderr={r.stderr!r}")
        else:
            if r.returncode == 0:
                return False, f"invalid env {val!r} must abort (rc=0 stdout={r.stdout!r})"
            if not r.stderr.strip():
                return False, f"invalid env {val!r} aborted without stderr diagnostic"
    return True, f"{len(cases)}/{len(cases)} fail-closed env cases OK"


# ---------------------------------------------------------------------------
# R3 256-fiber ucontext C++20 UBSan 0-ULP oracle
# ---------------------------------------------------------------------------

FIBER_PRELUDE = r'''
#include <algorithm>
#include <cmath>
#include <math.h>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <array>
#include <vector>
#include <random>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <functional>
#include <ucontext.h>
#include <unistd.h>

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__ __restrict
#define __shared__ static
#define __expf(x) ::expf(x)

using std::min;
using std::max;

struct alignas(16) float4 { float x = 0, y = 0, z = 0, w = 0; };
static inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }
struct alignas(8) uint2 { uint32_t x = 0, y = 0; };

struct alignas(2) __half { uint16_t bits; };
static_assert(sizeof(__half) == 2, "half must be 2 bytes");
static inline float __half2float(__half h) {
    const uint32_t w = h.bits;
    const uint32_t sign = (w & 0x8000u) << 16;
    const uint32_t exp = (w >> 10) & 0x1Fu;
    const uint32_t mant = w & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -14;
            uint32_t m = mant;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            bits = sign | (uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | (uint32_t(exp - 15 + 127) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}
static inline int __float2int_rn(float x) { return static_cast<int>(std::nearbyintf(x)); }

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
static thread_local dim3 blockIdx{0, 0, 0};
static thread_local dim3 threadIdx{0, 0, 0};

struct FiberFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct CtaRuntime {
    static constexpr int kThreads = 256;
    static constexpr size_t kStackBytes = 128u * 1024u;
    ucontext_t main_ctx{};
    ucontext_t fib_ctx[kThreads]{};
    std::vector<uint8_t> stacks;
    bool finished[kThreads]{};
    int cur_tid = -1;
    int arrived_in_epoch = 0;
    int finished_count = 0;
    int total_sync_rounds = 0;
    int write_buf = 0;
    uint32_t shfl_buf[2][kThreads]{};
    std::function<void()> body;
    std::exception_ptr err;
    static CtaRuntime* g_cta;

    CtaRuntime() : stacks(size_t(kThreads) * kStackBytes) {}

    void yield_to_main(const char* why) {
        if (swapcontext(&fib_ctx[cur_tid], &main_ctx) != 0) {
            throw FiberFailure(why);
        }
    }
    void barrier() {
        ++arrived_in_epoch;
        yield_to_main("swapcontext_failed_at_barrier");
    }
    uint32_t shfl_xor_u32(uint32_t v, int laneMask) {
        const int wb = write_buf;
        shfl_buf[wb][cur_tid] = v;
        ++arrived_in_epoch;
        yield_to_main("swapcontext_failed_at_shfl");
        return shfl_buf[wb][cur_tid ^ laneMask];
    }
    float shfl_xor_f32(float v, int laneMask) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        const uint32_t got = shfl_xor_u32(bits, laneMask);
        float out = 0.0f;
        std::memcpy(&out, &got, 4);
        return out;
    }
    static void fiber_trampoline() {
        auto* rt = g_cta;
        try {
            rt->body();
        } catch (...) {
            if (!rt->err) rt->err = std::current_exception();
        }
        rt->finished[rt->cur_tid] = true;
        ++rt->finished_count;
        setcontext(&rt->main_ctx);
    }
    int run(dim3 bidx, std::function<void()> fn) {
        blockIdx = bidx;
        body = std::move(fn);
        g_cta = this;
        err = nullptr;
        finished_count = 0;
        arrived_in_epoch = 0;
        total_sync_rounds = 0;
        write_buf = 0;
        for (int t = 0; t < kThreads; ++t) finished[t] = false;
        for (int t = 0; t < kThreads; ++t) {
            if (getcontext(&fib_ctx[t]) != 0) throw FiberFailure("getcontext_failed");
            fib_ctx[t].uc_stack.ss_sp = stacks.data() + size_t(t) * kStackBytes;
            fib_ctx[t].uc_stack.ss_size = kStackBytes;
            fib_ctx[t].uc_link = nullptr;
            makecontext(&fib_ctx[t], fiber_trampoline, 0);
        }
        while (finished_count < kThreads) {
            const int active_start = kThreads - finished_count;
            arrived_in_epoch = 0;
            for (int t = 0; t < kThreads; ++t) {
                if (finished[t]) continue;
                cur_tid = t;
                threadIdx = dim3(unsigned(t), 0, 0);
                if (swapcontext(&main_ctx, &fib_ctx[t]) != 0) {
                    throw FiberFailure("swapcontext_failed_to_fiber");
                }
                if (err) {
                    g_cta = nullptr;
                    throw FiberFailure("kernel_exception");
                }
            }
            if (finished_count == kThreads) break;
            const int finished_during = active_start - (kThreads - finished_count);
            if (finished_during != 0) {
                g_cta = nullptr;
                throw FiberFailure("DIVERGENT_BARRIER_SOME_EXITED_EARLY");
            }
            if (arrived_in_epoch != active_start) {
                g_cta = nullptr;
                throw FiberFailure("DIVERGENT_BARRIER_INCOMPLETE_ARRIVAL");
            }
            write_buf ^= 1;
            ++total_sync_rounds;
        }
        g_cta = nullptr;
        return total_sync_rounds;
    }
};
CtaRuntime* CtaRuntime::g_cta = nullptr;
static inline void __syncthreads() { CtaRuntime::g_cta->barrier(); }
static inline float __shfl_xor_sync(unsigned, float v, int laneMask) {
    return CtaRuntime::g_cta->shfl_xor_f32(v, laneMask);
}
static inline uint32_t __shfl_xor_sync(unsigned, uint32_t v, int laneMask) {
    return CtaRuntime::g_cta->shfl_xor_u32(v, laneMask);
}
'''

ORACLE_MAIN = r'''
template <bool DO_MOE, bool WRITE_PREV, bool INPLACE, bool ZERO_SHFL>
static void run_grid(float* r_io, const float* block_out, const float* fo, const float* sg,
                     const float* d_exp, const float* w_moe, const float* prev_inj,
                     const float* w_norm, const uint16_t* w_smooth, float* gr_xn, float* comb_out,
                     uint32_t* seg_u32, float* seg_sc, uint32_t* seg_su,
                     int rows, int n_used, float eps, CtaRuntime& rt) {
    for (int r_idx = 0; r_idx < rows; ++r_idx) {
        for (int ks = 0; ks < 4; ++ks) {
            rt.run(dim3(unsigned(ks), unsigned(r_idx), 1u), [&]() {
                imma_gr_prep_norm_quant_r16_kernel<DO_MOE, WRITE_PREV, INPLACE, ZERO_SHFL>(
                    r_io, block_out, fo, sg, d_exp, w_moe, prev_inj, w_norm, w_smooth,
                    gr_xn, comb_out, seg_u32, seg_sc, seg_su, n_used, eps);
            });
        }
    }
}

static int compare_words(const char* cname, const char* field,
                         const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    if (a.size() != b.size()) {
        std::printf("FAIL %s %s size mismatch %zu vs %zu\n", cname, field, a.size(), b.size());
        return 1;
    }
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(uint32_t)) != 0) {
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i] != b[i]) {
                std::printf("FAIL %s %s mismatch word %zu: ref=%08x got=%08x (total %zu)\n",
                            cname, field, i, a[i], b[i], a.size());
                break;
            }
        }
        return 1;
    }
    return 0;
}

struct CaseCfg {
    const char* name;
    bool do_moe;
    bool write_prev;
    bool inplace;
    bool use_smooth;
    int rows;
    int n_used;
    int pattern;   // 0=random, 1=zeros, 2=ulp_cancel, 3=ties, 4=sparse_zero_rows
    uint32_t seed;
};

static std::vector<float> gen_vec(size_t n, int pattern, uint32_t seed, float lo = -1.5f, float hi = 1.5f) {
    std::vector<float> v(n, 0.0f);
    if (pattern == 1) return v;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto& x : v) x = d(rng);
    return v;
}

template <bool DO_MOE, bool WRITE_PREV, bool INPLACE>
static int run_case(const CaseCfg& cfg, CtaRuntime& rt) {
    const int rows = cfg.rows;
    const int n_used = DO_MOE ? cfg.n_used : 0;
    const float eps = 1e-5f;
    const size_t ri_n = size_t(rows) * 4u * 2048u;
    const size_t row_n = size_t(rows) * 2048u;
    const size_t dexp_n = DO_MOE ? size_t(rows) * size_t(n_used) * 2048u : 0u;
    const size_t wmoe_n = DO_MOE ? size_t(rows) * size_t(n_used) : 0u;

    auto r_io = gen_vec(ri_n, cfg.pattern, cfg.seed + 1u);
    auto block_out = gen_vec(row_n, cfg.pattern, cfg.seed + 2u);
    auto fo = gen_vec(row_n, cfg.pattern, cfg.seed + 3u);
    auto sg = gen_vec(size_t(rows), cfg.pattern, cfg.seed + 4u, -1.0f, 1.0f);
    auto d_exp = gen_vec(dexp_n, cfg.pattern, cfg.seed + 5u);
    auto w_moe = gen_vec(wmoe_n, cfg.pattern, cfg.seed + 6u, -0.5f, 0.5f);
    auto prev_inj = gen_vec(size_t(rows) * 4u, cfg.pattern, cfg.seed + 7u);
    auto w_norm = gen_vec(4u * 2048u, cfg.pattern, cfg.seed + 8u);

    if (cfg.pattern == 2) {
        std::fill(w_norm.begin(), w_norm.end(), 1.0f);
        const size_t base = 0u * 4u * 2048u + 0u * 2048u;
        r_io[base + 0] = 1.0e4f;
        r_io[base + 1] = -1.0e4f;
        r_io[base + 2] = 3.0e-3f;
        for (int i = 3; i < 256; ++i) r_io[base + size_t(i)] = 1.0e-3f * float((i % 7) + 1);
        r_io[base + 256] = 2.0e4f;
        r_io[base + 257] = -2.0e4f;
        for (int i = 258; i < 512; ++i) r_io[base + size_t(i)] = 2.0e-3f * float((i % 5) + 1);
    } else if (cfg.pattern == 3) {
        std::fill(w_norm.begin(), w_norm.end(), 1.0f);
        const float pat[8] = {127.0f, -127.0f, 0.5f, -0.5f, 1.5f, -1.5f, 126.5f, -126.5f};
        const size_t base = 0u * 4u * 2048u + 0u * 2048u;
        for (int i = 0; i < 512; ++i) r_io[base + size_t(i)] = pat[i & 7];
    } else if (cfg.pattern == 4) {
        for (int r = 0; r < rows; ++r) {
            if ((r & 1) == 0) continue;
            const size_t st = size_t(r) * 4u * 2048u;
            std::fill(r_io.begin() + st, r_io.begin() + st + 4u * 2048u, 0.0f);
            std::fill(block_out.begin() + size_t(r) * 2048u,
                      block_out.begin() + size_t(r + 1) * 2048u, 0.0f);
            std::fill(fo.begin() + size_t(r) * 2048u,
                      fo.begin() + size_t(r + 1) * 2048u, 0.0f);
            sg[size_t(r)] = 0.0f;
            std::fill(prev_inj.begin() + size_t(r) * 4u,
                      prev_inj.begin() + size_t(r + 1) * 4u, 0.0f);
            if (DO_MOE && n_used > 0) {
                std::fill(d_exp.begin() + size_t(r) * size_t(n_used) * 2048u,
                          d_exp.begin() + size_t(r + 1) * size_t(n_used) * 2048u, 0.0f);
                std::fill(w_moe.begin() + size_t(r) * size_t(n_used),
                          w_moe.begin() + size_t(r + 1) * size_t(n_used), 0.0f);
            }
        }
    }

    std::vector<uint16_t> w_smooth(4u * 2048u, 0x3C00u);
    if (cfg.use_smooth) {
        const uint16_t hb[5] = {0x3C00u, 0x3800u, 0xBC00u, 0x4000u, 0xB800u};
        for (size_t i = 0; i < w_smooth.size(); ++i) w_smooth[i] = hb[i % 5u];
    }
    const uint16_t* ws = cfg.use_smooth ? w_smooth.data() : nullptr;

    auto make_ri_raw = [&]() {
        std::vector<uint32_t> raw(ri_n + 64u, 0xDEADBEEFu);
        std::memcpy(raw.data(), r_io.data(), ri_n * sizeof(float));
        return raw;
    };
    std::vector<uint32_t> ref_ri = make_ri_raw();
    std::vector<uint32_t> got_ri = make_ri_raw();
    std::vector<uint32_t> ref_gr(ri_n + 64u, 0xDEADBEEFu);
    std::vector<uint32_t> got_gr(ri_n + 64u, 0xDEADBEEFu);
    const size_t comb_n = DO_MOE ? row_n : 0u;
    std::vector<uint32_t> ref_comb(comb_n + (DO_MOE ? 64u : 0u), 0xDEADBEEFu);
    std::vector<uint32_t> got_comb(comb_n + (DO_MOE ? 64u : 0u), 0xDEADBEEFu);
    std::vector<uint32_t> ref_u32(64u * 512u + 64u, 0xDEADBEEFu);
    std::vector<uint32_t> got_u32(64u * 512u + 64u, 0xDEADBEEFu);
    std::vector<uint32_t> ref_sc(64u + 16u, 0xDEADBEEFu);
    std::vector<uint32_t> got_sc(64u + 16u, 0xDEADBEEFu);
    std::vector<uint32_t> ref_su(64u + 16u, 0xDEADBEEFu);
    std::vector<uint32_t> got_su(64u + 16u, 0xDEADBEEFu);

    auto ri_p = reinterpret_cast<float*>(ref_ri.data());
    auto gi_p = reinterpret_cast<float*>(got_ri.data());
    auto gr_p = reinterpret_cast<float*>(ref_gr.data());
    auto gg_p = reinterpret_cast<float*>(got_gr.data());
    float* rc_p = DO_MOE ? reinterpret_cast<float*>(ref_comb.data()) : nullptr;
    float* gc_p = DO_MOE ? reinterpret_cast<float*>(got_comb.data()) : nullptr;
    auto sc_p = reinterpret_cast<float*>(ref_sc.data());
    auto sct_p = reinterpret_cast<float*>(got_sc.data());

    run_grid<DO_MOE, WRITE_PREV, INPLACE, false>(
        ri_p, block_out.data(), fo.data(), sg.data(), d_exp.data(), w_moe.data(), prev_inj.data(),
        w_norm.data(), ws, gr_p, rc_p, ref_u32.data(), sc_p, ref_su.data(), rows, n_used, eps, rt);
    run_grid<DO_MOE, WRITE_PREV, INPLACE, true>(
        gi_p, block_out.data(), fo.data(), sg.data(), d_exp.data(), w_moe.data(), prev_inj.data(),
        w_norm.data(), ws, gg_p, gc_p, got_u32.data(), sct_p, got_su.data(), rows, n_used, eps, rt);

    int fails = 0;
    fails += compare_words(cfg.name, "r_io", ref_ri, got_ri);
    fails += compare_words(cfg.name, "gr_xn", ref_gr, got_gr);
    if (DO_MOE) fails += compare_words(cfg.name, "comb_out", ref_comb, got_comb);
    fails += compare_words(cfg.name, "seg_u32", ref_u32, got_u32);
    fails += compare_words(cfg.name, "seg_sc", ref_sc, got_sc);
    fails += compare_words(cfg.name, "seg_su", ref_su, got_su);
    if (fails == 0) {
        std::printf("CASE_OK %s rows=%d moe=%d prev=%d inplace=%d smooth=%d pat=%d\n",
                    cfg.name, rows, int(DO_MOE), int(WRITE_PREV), int(INPLACE), int(cfg.use_smooth), cfg.pattern);
    }
    return fails;
}

int main() {
    CtaRuntime rt;
    int fails = 0;
    try {
        const CaseCfg cases[] = {
            {"moe_inp_nosmooth_rand",   true,  false, true,  false, 16, 8, 0, 0x101u},
            {"moe_non_nosmooth_rand",   true,  false, false, false, 16, 5, 0, 0x202u},
            {"moe_inp_smooth_rand",     true,  false, true,  true,  12, 3, 0, 0x303u},
            {"prev_inp_nosmooth_ulp",   false, true,  true,  false, 16, 0, 2, 0x404u},
            {"prev_non_smooth_ties",    false, true,  false, true,  12, 0, 3, 0x505u},
            {"prev_non_nosmooth_rand",  false, true,  false, false, 16, 0, 0, 0x606u},
            {"plain_smooth_zeros",      false, false, false, true,  16, 0, 1, 0x707u},
            {"plain_nosmooth_sparse",   false, false, false, false, 16, 0, 4, 0x808u},
            {"moe_non_n_used1_ulp",     true,  false, false, false,  9, 1, 2, 0x909u},
        };
        for (const auto& c : cases) {
            if (c.do_moe) {
                if (c.inplace) fails += run_case<true, false, true>(c, rt);
                else           fails += run_case<true, false, false>(c, rt);
            } else if (c.write_prev) {
                if (c.inplace) fails += run_case<false, true, true>(c, rt);
                else           fails += run_case<false, true, false>(c, rt);
            } else {
                fails += run_case<false, false, false>(c, rt);
            }
        }
    } catch (const std::exception& e) {
        std::printf("ORACLE_EXCEPTION: %s\n", e.what());
        return 2;
    }
    if (fails == 0) {
        std::printf("X30B_ORACLE_OK cases=9\n");
    }
    return fails == 0 ? 0 : 1;
}
'''


def run_r3_oracle() -> Tuple[Optional[pathlib.Path], str, str]:
    clean = strip_comments(HIP.read_text())
    helper_names = [
        "imma_tree32_max_f",
        "imma_tree32_sum_f",
        "imma_tree32_sum_u",
        "imma_block_max_256_smem",
        "imma_block_sum_u_256_smem",
        "imma_block_max_256_shfl",
        "imma_block_sum_u_256_shfl",
        "pack4_u8_from_f4",
        "imma_apply_smooth_f4",
    ]
    funcs: List[Optional[str]] = [extract_function(clean, nm) for nm in helper_names]
    missing = [nm for nm, fn in zip(helper_names, funcs) if fn is None]
    if missing:
        return None, "", f"missing helper functions for oracle: {missing}"
    kernel = extract_template_fn(clean, KERNEL_NAME)
    if kernel is None:
        return None, "", f"missing {KERNEL_NAME}"
    code = (
        FIBER_PRELUDE
        + "\n// === EXTRACTED LIVE HELPERS + KERNEL ===\n"
        + "\n\n".join(funcs)  # type: ignore[arg-type]
        + "\n\n"
        + kernel
        + ORACLE_MAIN
    )
    exe, err = compile_cached_cpp(
        code,
        "x30b_oracle",
        ["-O1", "-fsanitize=undefined", "-fno-sanitize-recover=undefined"],
        ["-lm"],
    )
    if exe is None:
        return None, "", err
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=600)
    out = f"rc={r.returncode}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr[:2000]}"
    return exe, out, ""


# ---------------------------------------------------------------------------
# R4 single-fault mutants on live source
# ---------------------------------------------------------------------------

def _replace_fn_in_src(src: str, fn_name: str, transform) -> Optional[str]:
    fn = extract_template_fn(src, fn_name) or extract_function(src, fn_name)
    if fn is None:
        return None
    new_fn = transform(fn)
    if new_fn is None or new_fn == fn:
        return None
    return src.replace(fn, new_fn, 1)


def build_mutants(live_clean: str) -> List[Tuple[str, str, str]]:
    muts: List[Tuple[str, str, str]] = []

    fn = extract_template_fn(live_clean, KERNEL_NAME)
    env_fn = extract_function(live_clean, ENV_FN_NAME)
    host_fn = extract_function(live_clean, HOST_FN_NAME)
    fin_fn = extract_function(live_clean, "imma_gr_finish_lo_quant_kernel")
    if not fn or not env_fn or not host_fn or not fin_fn:
        raise AssertionError("live source missing required functions for mutant generation")

    if not has_zero_shfl_branch(fn):
        raise AssertionError("live source missing if constexpr (ZERO_SHFL) branch")

    def add(name: str, mutated: Optional[str], expected: str) -> None:
        if mutated is None or mutated == live_clean:
            raise AssertionError(f"mutant {name}: mutation anchor not found")
        muts.append((name, mutated, expected))

    def mutate_first_zero_body(fn_src: str, injection: str) -> Optional[str]:
        sp = first_zero_then_span(fn_src)
        if sp is None:
            return None
        s, e = sp
        if fn_src[s] == "{":
            return fn_src[: s + 1] + "\n        " + injection + "\n" + fn_src[s + 1:]
        return fn_src[:e] + "\n        " + injection + "\n" + fn_src[e:]

    def mutate_kernel(repl) -> Optional[str]:
        return _replace_fn_in_src(live_clean, KERNEL_NAME, repl)

    def mutate_host(repl) -> Optional[str]:
        return _replace_fn_in_src(live_clean, HOST_FN_NAME, repl)

    def mutate_env(repl) -> Optional[str]:
        return _replace_fn_in_src(live_clean, ENV_FN_NAME, repl)

    # M01: drop ZERO_SHFL template parameter
    add("M01_DROP_ZERO_SHFL_PARAM",
        mutate_kernel(lambda f: re.sub(r",\s*bool\s+ZERO_SHFL\s*=\s*false", "", f, count=1)),
        "R1_TEMPLATE_ARGS_BAD")

    # M02: rename ZERO_SHFL condition (all branches disappear)
    add("M02_RENAME_ZERO_SHFL_BRANCH",
        mutate_kernel(lambda f: re.sub(r"if\s+constexpr\s*\(\s*ZERO_SHFL\s*\)", "if constexpr (false)", f)),
        "R1_ZERO_SHFL_BRANCH_MISSING")

    # M03/M04: inject shfl / ballot into ZERO_SHFL branch
    add("M03_INJECT_SHFL_IN_ZERO",
        mutate_kernel(lambda f: mutate_first_zero_body(f, "(void)__shfl_xor_sync(0xffffffffu, ss0, 1);")),
        "R1_ZERO_SHFL_SHFL_OR_BALLOT")
    add("M04_INJECT_BALLOT_IN_ZERO",
        mutate_kernel(lambda f: mutate_first_zero_body(f, "(void)__ballot_sync(0xffffffffu, tid < 8);")),
        "R1_ZERO_SHFL_SHFL_OR_BALLOT")

    # M05: inject atomic in ZERO_SHFL branch
    add("M05_INJECT_ATOMIC_IN_ZERO",
        mutate_kernel(lambda f: mutate_first_zero_body(f, "atomicAdd(&rbuf.wsum[0], 1u);")),
        "R1_ZERO_SHFL_ATOMIC")

    # M06: inject local stack array in ZERO_SHFL branch
    add("M06_INJECT_LOCAL_ARRAY_IN_ZERO",
        mutate_kernel(lambda f: mutate_first_zero_body(f, "float tmp_local_arr[4]; tmp_local_arr[0] = 0.0f;")),
        "R1_ZERO_SHFL_LOCAL_ARRAY")

    # M07/M08: drop one imma_tree32_sum_f call (count becomes 1)
    def drop_first_tree_call(f: str) -> Optional[str]:
        spans = find_call_spans(f, "imma_tree32_sum_f")
        if len(spans) < 2:
            return None
        s, _ = spans[0]
        return f[:s] + "imma_linear_sum_f" + f[s + len("imma_tree32_sum_f"):]
    add("M07_DROP_ONE_TREE_SUM",
        mutate_kernel(drop_first_tree_call),
        "R1_ZERO_SHFL_TREE_MISSING")

    def replace_second_tree_sqsum(f: str) -> Optional[str]:
        spans = find_call_spans(f, "imma_tree32_sum_f")
        if len(spans) < 2:
            return None
        s, _ = spans[1]
        return f[:s] + "imma_tree32_sqsum_f" + f[s + len("imma_tree32_sum_f"):]
    add("M08_USE_SQSUM_FOR_SECOND_TREE",
        mutate_kernel(replace_second_tree_sqsum),
        "R1_ZERO_SHFL_TREE_MISSING")

    # M09/M10: drop max/sum smem helper names
    add("M09_DROP_MAX_HELPER",
        mutate_kernel(lambda f: f.replace("imma_block_max_256_smem", "imma_block_max_256_alt", 1)
                      if "imma_block_max_256_smem" in f else None),
        "R1_ZERO_SHFL_HELPER_MISSING")
    add("M10_DROP_SUM_HELPER",
        mutate_kernel(lambda f: f.replace("imma_block_sum_u_256_smem", "imma_block_sum_u_256_alt", 1)
                      if "imma_block_sum_u_256_smem" in f else None),
        "R1_ZERO_SHFL_HELPER_MISSING")

    # M11: SMEM bloat (>1200 B)
    add("M11_SMEM_BLOAT",
        mutate_kernel(lambda f: re.sub(r"(\n\s*__shared__\s+union\s*\{)", r"\n    __shared__ float s_bloat[128];\1", f, count=1) if "__shared__" in f else None),
        "R1_ZERO_SHFL_SMEM_BUDGET")

    # M12: remove all __syncthreads between first and second tree calls
    def drop_ss_war_barrier(f: str) -> Optional[str]:
        spans = find_call_spans(f, "imma_tree32_sum_f")
        if len(spans) < 2:
            return None
        s = spans[0][1]
        e = spans[1][0]
        mid = f[s:e]
        if "__syncthreads" not in mid:
            return None
        new_mid = re.sub(r"__syncthreads\s*\(\s*\)\s*;", "", mid)
        return f[:s] + new_mid + f[e:]
    add("M12_DROP_SS_WAR_BARRIER",
        mutate_kernel(drop_ss_war_barrier),
        "R1_WAR_BARRIER_SS_MISSING")

    # M13: remove __syncthreads between max helper and sum helper
    def drop_max_sum_barrier(f: str) -> Optional[str]:
        max_sp = find_call_spans(f, "imma_block_max_256_smem")
        sum_sp = find_call_spans(f, "imma_block_sum_u_256_smem")
        if not max_sp or not sum_sp:
            return None
        s = max_sp[0][1]
        e = sum_sp[0][0]
        if s >= e:
            return None
        mid = f[s:e]
        if "__syncthreads" not in mid:
            return None
        new_mid = re.sub(r"__syncthreads\s*\(\s*\)\s*;", "", mid)
        return f[:s] + new_mid + f[e:]
    add("M13_DROP_MAX_SUM_WAR_BARRIER",
        mutate_kernel(drop_max_sum_barrier),
        "R1_WAR_BARRIER_MAX_SUM_MISSING")

    # M14: strip shfl from ZERO_SHFL=false branch
    add("M14_FALSE_BRANCH_STRIP_SHFL",
        mutate_kernel(lambda f: f.replace("__shfl_xor_sync", "__dummy_shfl") if "__shfl_xor_sync" in f else None),
        "R1_FALSE_BRANCH_SHFL_MISSING")

    # M15: env invalid abort removed
    add("M15_ENV_ABORT_REMOVED",
        mutate_env(lambda f: f.replace("std::abort();", "return true;", 1) if "std::abort();" in f else None),
        "R1_ENV_INVALID_ABORT_MISSING")

    # M16: env default true -> false
    def env_default_false(f: str) -> Optional[str]:
        for m in re.finditer(r"\bif\s*\(", f):
            lp = m.end() - 1
            rp = match_delim(f, lp, "(", ")")
            if rp < 0:
                continue
            cond = f[lp + 1:rp]
            if not (re.search(r"!\s*v\b", cond) and ("'\\0'" in cond or "!*v" in cond.replace(" ", ""))):
                continue
            if re.search(r"'1'", cond):
                continue
            tail = f[rp + 1:]
            mret = re.match(r"\s*return\s+true\s*;", tail)
            if mret:
                rs = rp + 1 + mret.start()
                re_ = rp + 1 + mret.end()
                return f[:rs] + "return false;" + f[re_:]
        return None
    add("M16_ENV_DEFAULT_FALSE",
        mutate_env(env_default_false),
        "R1_ENV_DEFAULT_TRUE_MISSING")

    # M17: env zero branch returns true instead of false
    def env_zero_wrong(f: str) -> Optional[str]:
        for m in re.finditer(r"\bif\s*\(", f):
            lp = m.end() - 1
            rp = match_delim(f, lp, "(", ")")
            if rp < 0:
                continue
            cond = f[lp + 1:rp]
            if "'0'" not in cond:
                continue
            tail = f[rp + 1:]
            mret = re.match(r"\s*return\s+false\s*;", tail)
            if mret:
                rs = rp + 1 + mret.start()
                re_ = rp + 1 + mret.end()
                return f[:rs] + "return true;" + f[re_:]
        return None
    add("M17_ENV_ZERO_WRONG",
        mutate_env(env_zero_wrong),
        "R1_ENV_ZERO_FALSE_MISSING")

    # M18: env var renamed
    add("M18_ENV_VAR_RENAMED",
        mutate_env(lambda f: f.replace(ENV_VAR, ENV_VAR + "_BAD", 1) if ENV_VAR in f else None),
        "R1_ENV_VAR_MISSING")

    # M19: host drops one prep launch (remove one false-ZERO_SHFL launch for triple (false,false,false))
    def host_drop_one_launch(f: str) -> Optional[str]:
        launches = parse_prep_launches(f)
        target = None
        for s, e, triple, zero in launches:
            if triple == (False, False, False) and zero is False:
                target = (s, e)
                break
        if target is None and launches:
            target = (launches[-1][0], launches[-1][1])
        if target is None:
            return None
        s, e = target
        return f[:s] + f[e:]
    add("M19_HOST_DROP_ONE_BRANCH",
        mutate_host(host_drop_one_launch),
        "R1_HOST_PREP_0SHFL_DISPATCH_MISSING")

    # M20: host ignores env call
    add("M20_HOST_IGNORE_ENV",
        mutate_host(lambda f: f.replace(ENV_FN_NAME + "()", "false", 1) if ENV_FN_NAME in f else None),
        "R1_HOST_ENV_CALL_MISSING")

    # M21: finish_lo regressed to __shfl_xor_sync
    def mutate_finish_lo(f: str) -> Optional[str]:
        if "__shfl_xor_sync" in f:
            return None
        return f.replace("{", "{\n    (void)__shfl_xor_sync(0xffffffffu, 0u, 1);", 1)
    add("M21_FINISH_LO_MODIFIED",
        _replace_fn_in_src(live_clean, "imma_gr_finish_lo_quant_kernel", mutate_finish_lo),
        "R1_FINISH_LO_MODIFIED")

    # M22: profile marker dropped
    add("M22_PROFILE_MARKER_DROPPED",
        mutate_host(lambda f: f.replace(PROF_MARKER, "[herd-prof-gr-old]", 1) if PROF_MARKER in f else None),
        "R1_PROFILE_GR_R16_MISSING")

    # M23: capture guard status name changed
    add("M23_PROFILE_CAPTURE_GUARD_DROPPED",
        mutate_host(lambda f: f.replace("cudaStreamCaptureStatusNone", "cudaStreamCaptureStatusActive") if "cudaStreamCaptureStatusNone" in f else None),
        "R1_PROFILE_GR_CAPTURE_GUARD_MISSING")

    # M24: event destroy dropped
    add("M24_PROFILE_EVENT_DESTROY_DROPPED",
        mutate_host(lambda f: re.sub(r"cudaEventDestroy\s*\([^;]*\)\s*;", "", f) if "cudaEventDestroy" in f else None),
        "R1_PROFILE_EVENT_DESTROY_MISSING")

    # M25: s_red union u256 member renamed
    def drop_u256_member(f: str) -> Optional[str]:
        if "u256" not in f:
            return None
        # rename only the declaration member, not later uses: first occurrence inside union
        return f.replace("uint32_t u256[", "uint32_t u256_bad[", 1)
    add("M25_SRED_UNION_U256_MISSING",
        mutate_kernel(drop_u256_member),
        "R1_SRED_UNION_MISSING")

    return muts


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------

class TestWaveX30BGrPrepR160Shfl(unittest.TestCase):
    maxDiff = None

    def test_r1_static_contract_and_smem_budget(self) -> None:
        src = HIP.read_text()
        errs = audit_source(src)
        self.assertEqual(errs, [], f"live source failed Wave X30-B static audit:\n{errs}")

    def test_r2_env_fail_closed_cct(self) -> None:
        ok, msg = run_env_cct()
        self.assertTrue(ok, msg)

    def test_r3_fiber_oracle_0ulp_and_barriers(self) -> None:
        exe, out, err = run_r3_oracle()
        if exe is None:
            self.fail(f"oracle build/run failed: {err}")
        self.assertIn("X30B_ORACLE_OK cases=9", out, f"oracle output:\n{out}\nerr={err}")
        self.assertIn("rc=0", out, f"oracle non-zero:\n{out}\nerr={err}")

    def test_r4_adversarial_single_fault_mutants(self) -> None:
        live_clean = strip_comments(HIP.read_text())
        base_errs = audit_source(live_clean)
        self.assertEqual(base_errs, [],
                         f"live base must pass audit before mutants; got {base_errs[:5]}")
        mutants = build_mutants(live_clean)
        self.assertGreaterEqual(len(mutants), 20, f"expected >=20 mutants, got {len(mutants)}")
        for name, mutated, expected in mutants:
            errs = audit_source(mutated)
            ids = [e[0] for e in errs]
            self.assertIn(expected, ids,
                          f"mutant {name} was NOT killed by {expected}; got {ids}\n{errs[:5]}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
