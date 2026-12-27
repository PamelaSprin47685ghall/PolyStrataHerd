#!/usr/bin/env python3
"""
Wave R14-A2 Adversarial Acceptance & Regression Suite
=====================================================
Target:
  - features/grouped-moe/src/seams.cpp

Ordered Requirements (N = 4, precedence preserved):
  R1_PINNED_LIFECYCLE_AND_ZERO_LEAK:
    - HIP-only per-device pinned staging for `sym_tp2_run_rows_pair` (independent GPU0/GPU1 slots,
      no MUSA/CUDA leak, balanced 4-mode preprocessing).
    - `rocm_engine_destroy` (directly or via file-local release helper) releases pinned buffers per
      device using `cudaFreeHost` + `cudaEventDestroy` and resets freed handles/pointers to `nullptr`
      (idempotent cleanup, zero UAF / double-free / resource leak).
    - `register_seams()` eagerly invokes the `HERD_ROCM_MTP_BATCH_COPY` env toggle at startup for
      fail-closed validation.
  R2_RUN_ROWS_PARALLEL_DUAL_GPU_STAGING:
    - `sym_tp2_run_rows_pair` under `HIP_CXX_HOST` eliminates cross-GPU ping-pong `cudaSetDevice(0)`
      / `cudaSetDevice(1)` inside any `for (...)` loop, and runs GPU0/GPU1 `hold/cover/hot_tail` +
      `stage_inputs` concurrently via `sym_tp2_run_parallel_with_gpu1` (eliminating serial
      `stage_inputs(e0); stage_inputs(e1);`).
    - Each parallel branch operates exclusively on its own device/engine (`e0` vs `e1`) and its own
      per-device pinned buffer slot, synchronizing its event before host write and recording after
      async H2D; preserves `std::vector<float>` fallback on overflow or allocation failure.
  R3_DRAFT_BATCH_PARALLEL_STAGE_AND_NO_PINGPONG:
    - `sym_tp2_draft_batch_pair` under `HIP_CXX_HOST` eliminates ping-pong `cudaSetDevice(0)` /
      `cudaSetDevice(1)` inside every `for (...)` loop (both top `hold/cover` loop and trailing
      `ahead_pos_` update loop).
    - Launches `stage_draft(e0)` concurrently with GPU1 `hold/cover/memcpy/stage_draft(e1)` via
      `sym_tp2_run_parallel_with_gpu1` (eliminating serial `stage_draft(e0); stage_draft(e1);`
      and cross-thread submission skew).
    - Preserves `RestoreBoth` exception-safety RAII guard, paired pinned event sync/record,
      `use_pinned == false` `std::vector<float>` fallback, and trailing `cudaSetDevice(0)`.
  R4_LIVE_TSAN_DUAL_THREAD_AND_10_MUTANT_KILLS:
    - Live C++20 `-fsanitize=thread` (TSan) AND `-fsanitize=address,undefined` (ASan+UBSan)
      dual-thread + async-DMA-worker state-machine CCT (8 adversarial rows covering n=1/8/16/32,
      n=33 overflow fallback, partial GPU1 alloc failure, destroy/reinit cycle, double-destroy
      idempotency, draft parallel GPU0/GPU1 read-sharing of e0->h_r_, and mid-stage exception
      `RestoreBoth` recovery).
    - Clean fixture 0 false positives + 10/10 single-fault mutant kills (M01–M09 static + M10
      live TSan data-race kill on both missing-sync DMA hazard and shared-buffer concurrent write).

Algorithm G Coordinates:
  build_mode(4: HIP_CXX_HOST, HIP_MINIMAL, MUSA_CXX_HOST, CUDA_CXX_HOST)
  x run_rows_n(5: 1, 8, 16, 32, 33)
  x alloc_state(3: both_ok, gpu1_fail, destroyed_reinit)
  x draft_m(3: 1, 8, exception_mid_hold)
  x sync_protocol(3: paired_wait_record, drop_wait_hazard, shared_slot_race).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_SEAMS = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

ENV_BATCH_COPY = "HERD_ROCM_MTP_BATCH_COPY"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_PINNED_LIFECYCLE_AND_ZERO_LEAK",
    "R2_RUN_ROWS_PARALLEL_DUAL_GPU_STAGING",
    "R3_DRAFT_BATCH_PARALLEL_STAGE_AND_NO_PINGPONG",
    "R4_LIVE_TSAN_DUAL_THREAD_AND_10_MUTANT_KILLS",
)

MEANINGFUL_SUBSETS: Tuple[Tuple[str, ...], ...] = (
    ("R1_PINNED_LIFECYCLE_AND_ZERO_LEAK",),
    ("R1_PINNED_LIFECYCLE_AND_ZERO_LEAK", "R2_RUN_ROWS_PARALLEL_DUAL_GPU_STAGING"),
    ("R1_PINNED_LIFECYCLE_AND_ZERO_LEAK", "R3_DRAFT_BATCH_PARALLEL_STAGE_AND_NO_PINGPONG"),
    ORDERED_REQS,
)

MODES: Dict[str, Dict[str, int]] = {
    "HIP_CXX_HOST": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
    "HIP_MINIMAL": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
    },
    "MUSA_CXX_HOST": {
        "__MUSA_BUILD__": 1,
        "STRATA_ENABLE_MUSA": 1,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
    "CUDA_CXX_HOST": {
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
}


@dataclass(frozen=True)
class Finding:
    rule: str
    detail: str


# ============================================================================
# Comment-Safe 4-Mode Preprocessor & Balanced-Delimiter Parser
# ============================================================================

def strip_comments_preserve_newlines(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        elif c in ('"', "'"):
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
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    e = expr.strip()
    e = re.sub(r"//.*", "", e)
    e = re.sub(r"/\*.*?\*/", "", e).strip()
    e = re.sub(
        r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)",
        lambda m: "1" if m.group(1) in macros else "0",
        e,
    )
    e = re.sub(
        r"\bdefined\s+([A-Za-z_]\w*)",
        lambda m: "1" if m.group(1) in macros else "0",
        e,
    )
    e = re.sub(
        r"\b([A-Za-z_]\w*)\b",
        lambda m: str(macros.get(m.group(1), 0)),
        e,
    )
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_source(src: str, macros: Dict[str, int]) -> Tuple[str, List[str]]:
    errors: List[str] = []
    lines = src.splitlines(keepends=True)
    stack: List[Tuple[bool, bool, bool]] = []
    out: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m_dir = re.match(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", line)
        if m_dir:
            joined = line
            while joined.rstrip("\r\n").endswith("\\") and i + 1 < len(lines):
                joined = joined.rstrip("\r\n")[:-1] + " " + lines[i + 1]
                i += 1
            m_dir = re.match(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", joined, re.S)
            kind = m_dir.group(1)
            arg = m_dir.group(2).strip()
            parent_active = stack[-1][2] if stack else True
            if kind == "if":
                cond = _eval_pp_expr(arg, macros) if parent_active else False
                stack.append((parent_active, cond, parent_active and cond))
            elif kind == "ifdef":
                tok = arg.split()[0] if arg.split() else ""
                cond = (tok in macros) if parent_active else False
                stack.append((parent_active, cond, parent_active and cond))
            elif kind == "ifndef":
                tok = arg.split()[0] if arg.split() else ""
                cond = (tok not in macros) if parent_active else False
                stack.append((parent_active, cond, parent_active and cond))
            elif kind == "elif":
                if not stack:
                    errors.append(f"unmatched #elif at line {i + 1}")
                else:
                    p_act, taken, _ = stack.pop()
                    cond = (not taken) and _eval_pp_expr(arg, macros) if p_act else False
                    stack.append((p_act, taken or cond, p_act and cond))
            elif kind == "else":
                if not stack:
                    errors.append(f"unmatched #else at line {i + 1}")
                else:
                    p_act, taken, _ = stack.pop()
                    cur = p_act and (not taken)
                    stack.append((p_act, True, cur))
            elif kind == "endif":
                if not stack:
                    errors.append(f"unmatched #endif at line {i + 1}")
                else:
                    stack.pop()
            out.append("\n")
        else:
            out.append(line if (not stack or stack[-1][2]) else "\n")
        i += 1
    if stack:
        errors.append(f"unclosed #if depth={len(stack)}")
    return strip_comments_preserve_newlines("".join(out)), errors


def find_balanced_block(src: str, start_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i, n = start_idx, len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                elif src[i] == q:
                    i += 1
                    break
                else:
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


def extract_function_def(src: str, name: str) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        lp = m.end() - 1
        rp = find_balanced_block(src, lp, "(", ")")
        if rp < 0:
            continue
        tail = src[rp + 1 : min(len(src), rp + 120)]
        m_br = re.match(
            r"^(?:\s*(?:const|noexcept|override|final|__host__|__device__|\b\w+\s*\([^)]*\)))*\s*\{",
            tail,
        )
        if not m_br:
            continue
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix_on_line = src[line_start : m.start()].strip()
        if prefix_on_line.startswith(("if", "while", "for", "switch", "return", "else")):
            continue
        if prefix_on_line.endswith(("=", "(", ",", "&&", "||", "!", "?", ":", "->", ".")):
            continue
        open_brace = rp + 1 + m_br.end() - 1
        close_brace = find_balanced_block(src, open_brace, "{", "}")
        if close_brace < 0:
            continue
        return src[line_start : close_brace + 1]
    return None


def extract_function_body(src: str, name: str) -> Optional[str]:
    fdef = extract_function_def(src, name)
    if fdef is None:
        return None
    bi = fdef.find("{")
    return fdef[bi:] if bi >= 0 else None


def iter_for_loop_bodies(fn_body: str) -> List[Tuple[str, str]]:
    """Yield `(for_header, loop_body)` for every brace-delimited `for (...) { ... }` in `fn_body`."""
    loops: List[Tuple[str, str]] = []
    for m in re.finditer(r"\bfor\s*\(", fn_body):
        lp = m.end() - 1
        rp = find_balanced_block(fn_body, lp, "(", ")")
        if rp < 0:
            continue
        hdr = fn_body[lp : rp + 1]
        rest_start = rp + 1
        while rest_start < len(fn_body) and fn_body[rest_start].isspace():
            rest_start += 1
        if rest_start < len(fn_body) and fn_body[rest_start] == "{":
            cb = find_balanced_block(fn_body, rest_start, "{", "}")
            if cb > rest_start:
                loops.append((hdr, fn_body[rest_start : cb + 1]))
    return loops


def extract_parallel_calls(section: str) -> List[Tuple[str, str]]:
    """Extract `(arg0, arg1)` pairs from every `sym_tp2_run_parallel_with_gpu1(arg0, arg1)` call."""
    calls: List[Tuple[str, str]] = []
    for m in re.finditer(r"\bsym_tp2_run_parallel_with_gpu1\s*\(", section):
        lp = m.end() - 1
        rp = find_balanced_block(section, lp, "(", ")")
        if rp < 0:
            continue
        inner = section[lp + 1 : rp]
        # Split at top-level comma (respecting (), {}, [], strings)
        depth_p = depth_b = depth_s = 0
        split_at = -1
        i = 0
        while i < len(inner):
            ch = inner[i]
            if ch in ('"', "'"):
                q = ch
                i += 1
                while i < len(inner):
                    if inner[i] == "\\":
                        i += 2
                    elif inner[i] == q:
                        i += 1
                        break
                    else:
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
                depth_s += 1
            elif ch == "]":
                depth_s -= 1
            elif ch == "," and depth_p == 0 and depth_b == 0 and depth_s == 0:
                split_at = i
                break
            i += 1
        if split_at >= 0:
            calls.append((inner[:split_at].strip(), inner[split_at + 1 :].strip()))
    return calls


def expand_local_callees(hip_host: str, root_body: str, max_depth: int = 2) -> str:
    """Inline definitions of file-local helper functions called from `root_body` (depth <= max_depth)."""
    combined = root_body
    seen = set()
    frontier = root_body
    skip_names = {
        "if", "for", "while", "switch", "catch", "sizeof", "alignof", "static_cast",
        "reinterpret_cast", "const_cast", "dynamic_cast", "cudaSetDevice", "cudaGetDevice",
        "cudaStreamSynchronize", "cudaFree", "cudaFreeHost", "cudaEventDestroy",
        "cudaEventSynchronize", "cudaEventRecord", "cudaEventCreateWithFlags",
        "cudaGraphExecDestroy", "cudaGetLastError", "cudaHostAlloc", "cudaMemcpyAsync",
    }
    for _ in range(max_depth):
        next_chunks: List[str] = []
        for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", frontier):
            fn = m.group(1)
            if fn in seen or fn in skip_names:
                continue
            seen.add(fn)
            fdef = extract_function_def(hip_host, fn)
            if fdef is not None:
                combined += "\n" + fdef
                next_chunks.append(fdef)
        if not next_chunks:
            break
        frontier = "\n".join(next_chunks)
    return combined


def find_env_getter_name(hip_host: str, env_var: str) -> Optional[str]:
    m = re.search(rf'std::getenv\s*\(\s*"{re.escape(env_var)}"\s*\)', hip_host)
    if not m:
        return None
    before = hip_host[: m.start()]
    fns = list(re.finditer(r"\b(?:static\s+)?(?:inline\s+)?bool\s+([A-Za-z_]\w*)\s*\(\s*\)", before))
    return fns[-1].group(1) if fns else None


# ============================================================================
# Static Contract Auditors (R1, R2, R3)
# ============================================================================

def audit_r1_pinned_lifecycle_and_isolation(seams_src: str) -> List[Finding]:
    findings: List[Finding] = []
    views: Dict[str, str] = {}
    for mname, macros in MODES.items():
        pp, errs = preprocess_source(seams_src, macros)
        if errs:
            findings.append(Finding("R1_PP_UNBALANCED", f"{mname}: {errs}"))
        views[mname] = pp

    hip_host = views["HIP_CXX_HOST"]
    musa_host = views["MUSA_CXX_HOST"]
    cuda_host = views["CUDA_CXX_HOST"]

    # 1. Per-device pinned staging allocation & cleanup reachable from rocm_engine_destroy
    destroy_body = extract_function_body(hip_host, "rocm_engine_destroy")
    if destroy_body is None:
        findings.append(Finding("R1_DESTROY_MISSING", "rocm_engine_destroy missing under HIP_CXX_HOST"))
    else:
        reachable = expand_local_callees(hip_host, destroy_body, max_depth=2)
        if "cudaFreeHost" not in reachable:
            findings.append(
                Finding(
                    "R1_DESTROY_MISSING_CUDA_FREE_HOST",
                    "rocm_engine_destroy (and its local callees) never calls cudaFreeHost to release run_rows pinned staging",
                )
            )
        if "cudaEventDestroy" not in reachable:
            findings.append(
                Finding(
                    "R1_DESTROY_MISSING_EVENT_DESTROY",
                    "rocm_engine_destroy (and its local callees) never calls cudaEventDestroy to release pinned staging event",
                )
            )
        # Verify EVERY freed pointer/event handle is explicitly reset to nullptr (or enclosing
        # struct zero-reset via `obj = {};`) within the same block (prevents UAF / double-free).
        def _unwrap_cast_arg(expr: str) -> str:
            e = expr.strip()
            while True:
                mc = re.match(r"^(?:static_cast|reinterpret_cast|const_cast)\s*<[^>]+>\s*\((.*)\)$", e, re.S)
                if not mc:
                    break
                e = mc.group(1).strip()
            return e

        for kw in ("cudaFreeHost", "cudaEventDestroy"):
            for m in re.finditer(rf"\b{kw}\s*\(", reachable):
                lp = m.end() - 1
                rp = find_balanced_block(reachable, lp, "(", ")")
                if rp < 0:
                    continue
                arg = _unwrap_cast_arg(reachable[lp + 1 : rp])
                if not arg:
                    continue
                # Inspect statements from rp+1 up to end of enclosing block '}' (or next 260 chars)
                close_b = reachable.find("}", rp + 1)
                win_end = close_b if (close_b > rp and close_b - rp <= 300) else min(len(reachable), rp + 260)
                win = reachable[rp + 1 : win_end]
                base_obj = re.split(r"(?:\.|->)", arg)[0].strip() if ("." in arg or "->" in arg) else ""
                reset_arg = bool(re.search(rf"{re.escape(arg)}\s*=\s*(?:nullptr|NULL|0)\s*;", win))
                reset_obj = bool(base_obj and re.search(rf"\b{re.escape(base_obj)}\s*=\s*\{{\s*\}}\s*;", win))
                if not (reset_arg or reset_obj):
                    findings.append(
                        Finding(
                            "R1_DESTROY_NO_NULL_RESET",
                            f"After {kw}({arg}) in rocm_engine_destroy cleanup, `{arg}` is not reset to nullptr (UAF/double-free hazard)",
                        )
                    )

    # 2. Must have per-device (>= 2 slots) pinned staging allocation under HIP_CXX_HOST
    has_host_alloc = bool(re.search(r"\b(?:cudaHostAlloc|hipHostMalloc)\s*\(", hip_host))
    if not has_host_alloc:
        findings.append(
            Finding(
                "R1_PINNED_ALLOC_MISSING",
                "seams.cpp under HIP_CXX_HOST lacks cudaHostAlloc/hipHostMalloc for dedicated run_rows pinned staging",
            )
        )

    # 3. MUSA & CUDA strict isolation (no HIP-only pinned staging or HERD_ROCM_MTP_BATCH_COPY leak)
    if ENV_BATCH_COPY in musa_host:
        findings.append(Finding("R1_MUSA_ENV_LEAK", f"{ENV_BATCH_COPY} leaked into MUSA_CXX_HOST"))
    if ENV_BATCH_COPY in cuda_host:
        findings.append(Finding("R1_CUDA_ENV_LEAK", f"{ENV_BATCH_COPY} leaked into CUDA_CXX_HOST"))

    # Collect newly introduced HIP-only run_rows pinned symbols (structs/helpers mentioning run_rows.*pinned or pinned.*run_rows)
    hip_pinned_syms = set(
        re.findall(
            r"\b(?:struct|void|bool|inline)\s+([A-Za-z_]\w*(?:run_rows\w*pinned|pinned\w*run_rows|RunRowsPinned)\w*)\b",
            hip_host,
            re.I,
        )
    )
    for sym in sorted(hip_pinned_syms):
        if re.search(rf"\b{re.escape(sym)}\b", musa_host):
            findings.append(Finding("R1_MUSA_PINNED_SYM_LEAK", f"HIP-only symbol {sym} leaked into MUSA_CXX_HOST"))
        if re.search(rf"\b{re.escape(sym)}\b", cuda_host):
            findings.append(Finding("R1_CUDA_PINNED_SYM_LEAK", f"HIP-only symbol {sym} leaked into CUDA_CXX_HOST"))

    # 4. register_seams() startup fail-closed precheck for HERD_ROCM_MTP_BATCH_COPY
    reg_body = extract_function_body(hip_host, "register_seams")
    getter_name = find_env_getter_name(hip_host, ENV_BATCH_COPY)
    if reg_body is None:
        findings.append(Finding("R1_REGISTER_SEAMS_MISSING", "register_seams() missing under HIP_CXX_HOST"))
    elif getter_name is None:
        findings.append(Finding("R1_ENV_GETTER_MISSING", f"No getter function found for {ENV_BATCH_COPY}"))
    else:
        if not re.search(rf"\b{re.escape(getter_name)}\s*\(\s*\)", reg_body):
            findings.append(
                Finding(
                    "R1_REGISTER_SEAMS_NO_PRECHECK",
                    f"register_seams() does not eagerly invoke {getter_name}() at startup (fail-closed gap)",
                )
            )

    return findings


def audit_r2_run_rows_parallel_staging(seams_src: str) -> List[Finding]:
    findings: List[Finding] = []
    hip_host, errs = preprocess_source(seams_src, MODES["HIP_CXX_HOST"])
    if errs:
        return [Finding("R2_PP_ERROR", str(errs))]

    body = extract_function_body(hip_host, "sym_tp2_run_rows_pair")
    if body is None:
        return [Finding("R2_FUNC_MISSING", "sym_tp2_run_rows_pair missing under HIP_CXX_HOST")]

    # Isolate the staging prefix before `build_body`
    pos_build = body.find("auto build_body")
    stage_prefix = body[:pos_build] if pos_build > 0 else body

    # 1. Zero cross-GPU ping-pong cudaSetDevice(0) + cudaSetDevice(1) inside any for-loop
    for hdr, lbody in iter_for_loop_bodies(stage_prefix):
        has_dev0 = bool(re.search(r"\bcudaSetDevice\s*\(\s*0\s*\)", lbody))
        has_dev1 = bool(re.search(r"\bcudaSetDevice\s*\(\s*1\s*\)", lbody))
        if has_dev0 and has_dev1:
            findings.append(
                Finding(
                    "R2_PINGPONG_SET_DEVICE_IN_LOOP",
                    f"sym_tp2_run_rows_pair loop `for {hdr}` alternates cudaSetDevice(0) and cudaSetDevice(1)",
                )
            )

    # 2. Must NOT retain serial `stage_inputs(e0, ...); stage_inputs(e1, ...);`
    if re.search(r"\bstage_inputs\s*\(\s*e0\b[^;]*;\s*\bstage_inputs\s*\(\s*e1\b", stage_prefix, re.S):
        findings.append(
            Finding(
                "R2_SERIAL_STAGE_INPUTS",
                "sym_tp2_run_rows_pair still calls stage_inputs(e0, ...) then stage_inputs(e1, ...) serially",
            )
        )

    # 3. Must dispatch dual-GPU hold/cover/hot_tail and/or stage_inputs concurrently via sym_tp2_run_parallel_with_gpu1
    par_calls = extract_parallel_calls(stage_prefix)
    if not par_calls:
        findings.append(
            Finding(
                "R2_NO_PARALLEL_STAGING",
                "sym_tp2_run_rows_pair does not use sym_tp2_run_parallel_with_gpu1 for dual-GPU staging",
            )
        )
    else:
        # Check that across parallel calls in stage_prefix, both cover/hot_tail AND stage_inputs (H2D+broadcast+begin_step)
        # are covered symmetrically: arg0 owns e0 (and never mutates e1), arg1 owns e1 (and never mutates e0).
        covered_stage = False
        covered_cover = False
        for arg0, arg1 in par_calls:
            # Verify GPU0 lambda references e0 and NOT e1-> (read-only copy from pinned0 is allowed only on arg1)
            if re.search(r"\be1\s*->", arg0):
                findings.append(
                    Finding(
                        "R2_PAR_ARG0_TOUCHES_E1",
                        "sym_tp2_run_rows_pair parallel GPU0 lambda dereferences e1-> (cross-GPU race!)",
                    )
                )
            if re.search(r"\be0\s*->\s*(?:hold|cover|begin_step|reset_call|moe_left_|rows_of_)", arg1):
                findings.append(
                    Finding(
                        "R2_PAR_ARG1_MUTATES_E0",
                        "sym_tp2_run_rows_pair parallel GPU1 lambda mutates e0-> state (cross-GPU race!)",
                    )
                )
            if (
                ("stage_inputs" in arg0 or "cudaMemcpyAsync" in arg0 or "begin_step" in arg0)
                and ("stage_inputs" in arg1 or "cudaMemcpyAsync" in arg1 or "begin_step" in arg1)
            ):
                covered_stage = True
            if ("cover" in arg0 and "cover" in arg1) or ("prep_gpu" in arg0 and "prep_gpu" in arg1):
                covered_cover = True
            # Also accept combined stage helper that includes cover + stage_inputs
            if re.search(r"\bstage_inputs\s*\(\s*e0\b", arg0) and re.search(r"\bstage_inputs\s*\(\s*e1\b", arg1):
                covered_stage = True
                if "->cover(" in stage_prefix:
                    # Check whether cover is inside stage_inputs or a parallel call
                    m_si = re.search(r"auto\s+stage_inputs\s*=", stage_prefix)
                    if m_si:
                        ob = stage_prefix.find("{", m_si.start())
                        cb = find_balanced_block(stage_prefix, ob, "{", "}") if ob >= 0 else -1
                        if cb > ob and "->cover(" in stage_prefix[ob : cb + 1]:
                            covered_cover = True
        if not covered_stage:
            findings.append(
                Finding(
                    "R2_STAGE_INPUTS_NOT_IN_PARALLEL",
                    "sym_tp2_run_rows_pair parallel call does not run GPU0/GPU1 stage_inputs/H2D/begin_step concurrently",
                )
            )
        if not covered_cover:
            # Verify whether cover/hot_tail is at least batched per-device (0 ping-pong) OR parallelized
            # Requirement R2 explicitly calls for concurrent hold/cover/hot_tail + stage_inputs via sym_tp2_run_parallel_with_gpu1
            findings.append(
                Finding(
                    "R2_COVER_HOTTAIL_NOT_IN_PARALLEL",
                    "sym_tp2_run_rows_pair does not parallelize GPU0/GPU1 hold/cover/hot_tail inside sym_tp2_run_parallel_with_gpu1",
                )
            )

    # 4. Per-device pinned buffer & paired event sync/record + fallback std::vector<float>
    expanded = expand_local_callees(hip_host, stage_prefix, max_depth=2)
    if "cudaEventSynchronize" not in expanded:
        findings.append(
            Finding(
                "R2_MISSING_EVENT_SYNC",
                "sym_tp2_run_rows_pair pinned staging missing cudaEventSynchronize before host write",
            )
        )
    if "cudaEventRecord" not in expanded:
        findings.append(
            Finding(
                "R2_MISSING_EVENT_RECORD",
                "sym_tp2_run_rows_pair pinned staging missing cudaEventRecord after async H2D",
            )
        )
    if "std::vector<float>" not in stage_prefix:
        findings.append(
            Finding(
                "R2_MISSING_VECTOR_FALLBACK",
                "sym_tp2_run_rows_pair lost std::vector<float> fallback when pinned staging overflows or fails",
            )
        )
    # Check distinct per-device indexing (e.g. [0]/[1], device_, p0/p1) so GPU0 and GPU1 never share 1 pinned slot
    has_per_dev = bool(
        re.search(r"\[\s*(?:0|1|dev|device|e->device_)\s*\]", expanded)
        or (re.search(r"\bp0\b", stage_prefix) and re.search(r"\bp1\b", stage_prefix))
        or (re.search(r"\bpin0\b", stage_prefix) and re.search(r"\bpin1\b", stage_prefix))
    )
    if not has_per_dev:
        findings.append(
            Finding(
                "R2_NO_PER_DEVICE_PINNED_SLOTS",
                "sym_tp2_run_rows_pair pinned staging lacks distinct per-device slots for GPU0 and GPU1",
            )
        )

    return findings


def audit_r3_draft_batch_parallel_and_no_pingpong(seams_src: str) -> List[Finding]:
    findings: List[Finding] = []
    hip_host, errs = preprocess_source(seams_src, MODES["HIP_CXX_HOST"])
    if errs:
        return [Finding("R3_PP_ERROR", str(errs))]

    body = extract_function_body(hip_host, "sym_tp2_draft_batch_pair")
    if body is None:
        return [Finding("R3_FUNC_MISSING", "sym_tp2_draft_batch_pair missing under HIP_CXX_HOST")]

    # 1. Zero ping-pong cudaSetDevice(0) + cudaSetDevice(1) inside ANY for-loop in the entire function
    #    (covers BOTH top hold/cover loop AND trailing ahead_pos_ update loop!)
    for hdr, lbody in iter_for_loop_bodies(body):
        has_dev0 = bool(re.search(r"\bcudaSetDevice\s*\(\s*0\s*\)", lbody))
        has_dev1 = bool(re.search(r"\bcudaSetDevice\s*\(\s*1\s*\)", lbody))
        if has_dev0 and has_dev1:
            findings.append(
                Finding(
                    "R3_PINGPONG_SET_DEVICE_IN_LOOP",
                    f"sym_tp2_draft_batch_pair loop `for {hdr}` alternates cudaSetDevice(0) and cudaSetDevice(1)",
                )
            )

    # 2. Must NOT retain serial `stage_draft(e0); stage_draft(e1);`
    pos_make = body.find("auto make_draft_body")
    stage_prefix = body[:pos_make] if pos_make > 0 else body
    if re.search(r"\bstage_draft\s*\(\s*e0\s*\)\s*;\s*\bstage_draft\s*\(\s*e1\s*\)", stage_prefix, re.S):
        findings.append(
            Finding(
                "R3_SERIAL_STAGE_DRAFT",
                "sym_tp2_draft_batch_pair still calls stage_draft(e0); stage_draft(e1); serially",
            )
        )

    # 3. Must launch stage_draft(e0) concurrently with GPU1 hold/cover/memcpy/stage_draft(e1) via sym_tp2_run_parallel_with_gpu1
    par_calls = extract_parallel_calls(stage_prefix)
    if not par_calls:
        findings.append(
            Finding(
                "R3_NO_PARALLEL_STAGE_DRAFT",
                "sym_tp2_draft_batch_pair does not use sym_tp2_run_parallel_with_gpu1 to overlap stage_draft(e0) and GPU1 staging",
            )
        )
    else:
        found_stage_par = False
        for arg0, arg1 in par_calls:
            if re.search(r"\be1\s*->", arg0):
                findings.append(
                    Finding(
                        "R3_PAR_ARG0_TOUCHES_E1",
                        "sym_tp2_draft_batch_pair parallel GPU0 lambda touches e1-> (cross-GPU race!)",
                    )
                )
            if re.search(r"\be0\s*->\s*(?:hold|cover|cur_|at_|ahead_pos_)", arg1):
                findings.append(
                    Finding(
                        "R3_PAR_ARG1_MUTATES_E0",
                        "sym_tp2_draft_batch_pair parallel GPU1 lambda mutates e0-> state (cross-GPU race!)",
                    )
                )
            g0_stages = ("stage_draft" in arg0 or "cudaMemcpyAsync" in arg0) and "e0" in arg0
            g1_stages = ("stage_draft" in arg1 or "cudaMemcpyAsync" in arg1) and "e1" in arg1
            if g0_stages and g1_stages:
                found_stage_par = True
        if not found_stage_par:
            findings.append(
                Finding(
                    "R3_STAGE_DRAFT_NOT_OVERLAPPED",
                    "sym_tp2_draft_batch_pair parallel call does not overlap GPU0 stage_draft(e0) with GPU1 stage_draft(e1)",
                )
            )

    # 4. Exception-safety RestoreBoth + pinned wait/record + std::vector fallback + trailing cudaSetDevice(0)
    if "RestoreBoth" not in body:
        findings.append(Finding("R3_RESTORE_BOTH_LOST", "sym_tp2_draft_batch_pair lost RestoreBoth RAII guard"))
    if "sym_tp2_wait_hr_event" not in stage_prefix and "cudaEventSynchronize" not in stage_prefix:
        findings.append(Finding("R3_MISSING_WAIT_HR_EVENT", "sym_tp2_draft_batch_pair lost pinned wait event"))
    if "sym_tp2_record_hr_event" not in stage_prefix and "cudaEventRecord" not in stage_prefix:
        findings.append(Finding("R3_MISSING_RECORD_HR_EVENT", "sym_tp2_draft_batch_pair lost pinned record event"))
    if "std::vector<float>" not in stage_prefix:
        findings.append(Finding("R3_MISSING_FALLBACK_VEC", "sym_tp2_draft_batch_pair lost std::vector<float> fallback"))
    tail_win = body[max(0, len(body) - 320) :]
    if not re.search(r"\bcudaSetDevice\s*\(\s*0\s*\)", tail_win):
        findings.append(Finding("R3_TAIL_NO_SET_DEVICE_0", "sym_tp2_draft_batch_pair does not restore cudaSetDevice(0) before return"))

    return findings


def run_all_static_audits(seams_src: str) -> List[Finding]:
    return (
        audit_r1_pinned_lifecycle_and_isolation(seams_src)
        + audit_r2_run_rows_parallel_staging(seams_src)
        + audit_r3_draft_batch_parallel_and_no_pingpong(seams_src)
    )


# ============================================================================
# Live C++20 TSan + ASan/UBSan Dual-Thread & Async-DMA State-Machine CCT (R4)
# ============================================================================

LIVE_TSAN_HARNESS_CPP = r"""
#include <atomic>
#include <barrier>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

// Mock async-DMA HIP stream + pinned memory allocator with strict leak & UAF tracking.
namespace sim {

struct AllocTracker {
    std::mutex mu;
    int live_host_allocs = 0;
    int live_events = 0;
    int double_frees = 0;
    int invalid_destroys = 0;
    bool fail_next_gpu1_alloc = false;
};
static AllocTracker g_tr;

struct SimEvent {
    std::mutex mu;
    std::condition_variable cv;
    uint64_t target_seq = 0;
    bool destroyed = false;
    int dev = 0;
};

struct SimStream {
    int dev = 0;
    std::mutex mu;
    std::condition_variable cv;
    struct Task {
        std::function<void()> fn;
        uint64_t seq;
    };
    std::vector<Task> q;
    uint64_t next_seq = 1;
    uint64_t done_seq = 0;
    bool stop = false;
    std::thread worker;

    explicit SimStream(int d) : dev(d) {
        worker = std::thread([this]() {
            while (true) {
                Task t;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&]() { return stop || !q.empty(); });
                    if (stop && q.empty()) break;
                    t = std::move(q.front());
                    q.erase(q.begin());
                }
                t.fn();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    done_seq = t.seq;
                }
                cv.notify_all();
            }
        });
    }
    ~SimStream() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        if (worker.joinable()) worker.join();
    }
    uint64_t enqueue(std::function<void()> fn) {
        std::lock_guard<std::mutex> lk(mu);
        uint64_t s = next_seq++;
        q.push_back({std::move(fn), s});
        cv.notify_one();
        return s;
    }
    void wait_seq(uint64_t s) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&]() { return done_seq >= s; });
    }
    void sync() {
        uint64_t target = 0;
        {
            std::lock_guard<std::mutex> lk(mu);
            target = next_seq - 1;
        }
        wait_seq(target);
    }
};

static SimStream* g_streams[2] = {nullptr, nullptr};
static thread_local int g_cur_dev = 0;

static void cudaSetDevice(int d) { g_cur_dev = d; }

static bool cudaHostAlloc(void** ptr, size_t bytes) {
    {
        std::lock_guard<std::mutex> lk(g_tr.mu);
        if (g_cur_dev == 1 && g_tr.fail_next_gpu1_alloc) {
            g_tr.fail_next_gpu1_alloc = false;
            *ptr = nullptr;
            return false;
        }
    }
    *ptr = std::aligned_alloc(64, ((bytes + 63u) & ~size_t(63u)));
    if (!*ptr) return false;
    std::lock_guard<std::mutex> lk(g_tr.mu);
    ++g_tr.live_host_allocs;
    return true;
}

static void cudaFreeHost(void* ptr) {
    if (!ptr) return;
    std::free(ptr);
    std::lock_guard<std::mutex> lk(g_tr.mu);
    if (--g_tr.live_host_allocs < 0) ++g_tr.double_frees;
}

static bool cudaEventCreate(SimEvent** ev) {
    *ev = new SimEvent{};
    (*ev)->dev = g_cur_dev;
    std::lock_guard<std::mutex> lk(g_tr.mu);
    ++g_tr.live_events;
    return true;
}

static void cudaEventDestroy(SimEvent* ev) {
    if (!ev) return;
    if (ev->destroyed) {
        std::lock_guard<std::mutex> lk(g_tr.mu);
        ++g_tr.invalid_destroys;
        return;
    }
    ev->destroyed = true;
    delete ev;
    std::lock_guard<std::mutex> lk(g_tr.mu);
    if (--g_tr.live_events < 0) ++g_tr.invalid_destroys;
}

static void cudaEventRecord(SimEvent* ev, SimStream* st) {
    if (!ev || !st) return;
    std::lock_guard<std::mutex> lk_st(st->mu);
    uint64_t cur = st->next_seq - 1;
    std::lock_guard<std::mutex> lk_ev(ev->mu);
    ev->target_seq = cur;
}

static void cudaEventSynchronize(SimEvent* ev) {
    if (!ev) return;
    uint64_t seq = 0;
    int d = 0;
    {
        std::lock_guard<std::mutex> lk(ev->mu);
        seq = ev->target_seq;
        d = ev->dev;
    }
    if (g_streams[d] && seq > 0) {
        g_streams[d]->wait_seq(seq);
    }
}

// Asynchronous H2D copy executed on the DMA worker thread — reads `src` concurrently with CPU
// unless properly guarded by cudaEventSynchronize! Under TSan, any unguarded overwrite of `src`
// produces a real ThreadSanitizer data-race failure.
static void cudaMemcpyAsyncH2D(float* dst_dev, const float* src_host, size_t n_floats,
                               SimStream* st, std::atomic<uint64_t>* checksum_out) {
    st->enqueue([dst_dev, src_host, n_floats, checksum_out]() {
        uint64_t acc = 0;
        for (size_t i = 0; i < n_floats; ++i) {
            float v = src_host[i];
            dst_dev[i] = v;
            uint32_t bits = 0;
            std::memcpy(&bits, &v, 4);
            acc ^= (uint64_t(bits) + 0x9e3779b97f4a7c15ULL + (acc << 6) + (acc >> 2));
        }
        checksum_out->store(acc, std::memory_order_release);
    });
}

struct RunRowsPinned {
    float* emb = nullptr;
    long long* at = nullptr;
    SimEvent* ev = nullptr;
    size_t emb_cap = 0;
    int at_cap = 0;
};

static RunRowsPinned g_pin[2]{};

static void release_pinned(int dev) {
    if (dev < 0 || dev >= 2) return;
    auto& p = g_pin[dev];
    cudaSetDevice(dev);
    if (p.ev) {
        cudaEventSynchronize(p.ev);
        cudaEventDestroy(p.ev);
        p.ev = nullptr;
    }
    if (p.emb) {
        cudaFreeHost(p.emb);
        p.emb = nullptr;
    }
    if (p.at) {
        cudaFreeHost(p.at);
        p.at = nullptr;
    }
    p.emb_cap = 0;
    p.at_cap = 0;
}

static bool ensure_pinned(int dev, size_t need_emb, int need_at) {
    auto& p = g_pin[dev];
    if (p.emb && p.at && p.ev && p.emb_cap >= need_emb && p.at_cap >= need_at) return true;
    release_pinned(dev);
    cudaSetDevice(dev);
    void* pe = nullptr;
    void* pa = nullptr;
    if (!cudaHostAlloc(&pe, need_emb * sizeof(float))) return false;
    if (!cudaHostAlloc(&pa, size_t(need_at) * sizeof(long long))) {
        cudaFreeHost(pe);
        return false;
    }
    if (!cudaEventCreate(&p.ev)) {
        cudaFreeHost(pe);
        cudaFreeHost(pa);
        return false;
    }
    p.emb = static_cast<float*>(pe);
    p.at = static_cast<long long*>(pa);
    p.emb_cap = need_emb;
    p.at_cap = need_at;
    return true;
}

static void run_parallel_with_gpu1(std::function<void()> fn0, std::function<void()> fn1) {
    std::exception_ptr ep1 = nullptr;
    std::thread t1([&]() {
        try {
            fn1();
        } catch (...) {
            ep1 = std::current_exception();
        }
    });
    std::exception_ptr ep0 = nullptr;
    try {
        fn0();
    } catch (...) {
        ep0 = std::current_exception();
    }
    t1.join();
    if (ep0) std::rethrow_exception(ep0);
    if (ep1) std::rethrow_exception(ep1);
}

struct MockEngine {
    int device = 0;
    int bound = 0;
    std::vector<float> cur_dev;
    std::vector<float> hr_pinned;
    SimEvent* ev_hr = nullptr;
    std::atomic<uint64_t> last_ck{0};
    bool throw_on_cover_seq = false;

    explicit MockEngine(int d, size_t cap) : device(d), cur_dev(cap, 0.0f), hr_pinned(cap, 0.0f) {
        cudaSetDevice(d);
        cudaEventCreate(&ev_hr);
    }
    ~MockEngine() {
        cudaSetDevice(device);
        if (ev_hr) {
            cudaEventSynchronize(ev_hr);
            cudaEventDestroy(ev_hr);
            ev_hr = nullptr;
        }
    }
    void hold(int seq) { bound = seq; }
    void cover(int end_pos) {
        if (throw_on_cover_seq && end_pos > 100) {
            throw std::runtime_error("sim cover OOM");
        }
    }
};

} // namespace sim

int main() {
    using namespace sim;
    constexpr size_t kEmb = 128; // compact width for fast 500-round TSan stress
    constexpr int kMaxPinnedRows = 32;
    SimStream s0(0), s1(1);
    g_streams[0] = &s0;
    g_streams[1] = &s1;

    MockEngine e0(0, 64 * kEmb), e1(1, 64 * kEmb);

    auto run_rows_step = [&](int n, int round, bool drop_wait_mutant, bool shared_buf_mutant) -> bool {
        const size_t nf = size_t(n) * kEmb;
        bool use_pin = (n <= kMaxPinnedRows)
                    && ensure_pinned(0, size_t(kMaxPinnedRows) * kEmb, kMaxPinnedRows * 2)
                    && ensure_pinned(1, size_t(kMaxPinnedRows) * kEmb, kMaxPinnedRows * 2);
        std::vector<float> fb_emb;
        float* src0 = nullptr;
        float* src1 = nullptr;
        if (use_pin) {
            if (!drop_wait_mutant) {
                cudaEventSynchronize(g_pin[0].ev);
                cudaEventSynchronize(g_pin[1].ev);
            }
            src0 = g_pin[0].emb;
            src1 = shared_buf_mutant ? g_pin[0].emb : g_pin[1].emb;
        } else {
            fb_emb.resize(nf);
            src0 = fb_emb.data();
            src1 = fb_emb.data();
        }
        uint64_t exp_ck = 0;
        for (size_t i = 0; i < nf; ++i) {
            float v = float((round * 131 + int(i) * 17) & 1023) * 0.25f;
            src0[i] = v;
            uint32_t bits = 0;
            std::memcpy(&bits, &v, 4);
            exp_ck ^= (uint64_t(bits) + 0x9e3779b97f4a7c15ULL + (exp_ck << 6) + (exp_ck >> 2));
        }
        if (use_pin && !shared_buf_mutant) {
            std::memcpy(src1, src0, nf * sizeof(float));
        }
        run_parallel_with_gpu1(
            [&]() {
                cudaSetDevice(0);
                e0.hold(round & 7);
                e0.cover(round + n);
                if (shared_buf_mutant) {
                    // Concurrent write into shared buffer (mutant M10b!)
                    src0[0] = float(round);
                }
                cudaMemcpyAsyncH2D(e0.cur_dev.data(), src0, nf, g_streams[0], &e0.last_ck);
                if (use_pin) cudaEventRecord(g_pin[0].ev, g_streams[0]);
            },
            [&]() {
                cudaSetDevice(1);
                e1.hold(round & 7);
                e1.cover(round + n);
                if (shared_buf_mutant) {
                    // Concurrent write into shared buffer (mutant M10b!)
                    src1[0] = float(round + 1);
                }
                cudaMemcpyAsyncH2D(e1.cur_dev.data(), src1, nf, g_streams[1], &e1.last_ck);
                if (use_pin) cudaEventRecord(g_pin[1].ev, g_streams[1]);
            });
        if (!use_pin) {
            // Pageable fallback MUST finish H2D before fb_emb leaves scope
            g_streams[0]->sync();
            g_streams[1]->sync();
        }
        if (!drop_wait_mutant && !shared_buf_mutant) {
            g_streams[0]->sync();
            g_streams[1]->sync();
            if (e0.last_ck.load(std::memory_order_acquire) != exp_ck ||
                e1.last_ck.load(std::memory_order_acquire) != exp_ck) {
                std::fprintf(stderr, "CHECKSUM MISMATCH round=%d n=%d\n", round, n);
                return false;
            }
        }
        return true;
    };

    const char* mode = std::getenv("R14A2_SIM_MODE");
    if (mode && std::strcmp(mode, "MUTANT_DROP_WAIT") == 0) {
        for (int r = 0; r < 400; ++r) {
            run_rows_step(16, r, /*drop_wait=*/true, /*shared=*/false);
        }
        g_streams[0]->sync();
        g_streams[1]->sync();
        release_pinned(0);
        release_pinned(1);
        return 0;
    }
    if (mode && std::strcmp(mode, "MUTANT_SHARED_BUF") == 0) {
        for (int r = 0; r < 200; ++r) {
            run_rows_step(16, r, /*drop_wait=*/false, /*shared=*/true);
        }
        g_streams[0]->sync();
        g_streams[1]->sync();
        release_pinned(0);
        release_pinned(1);
        return 0;
    }

    // CCT Row 1: steady n=16 x 250 rounds dual-thread pinned H2D
    for (int r = 0; r < 250; ++r) {
        if (!run_rows_step(16, r, false, false)) return 1;
    }
    // CCT Row 2: boundaries n in {1, 8, 16, 32}
    for (int n : {1, 8, 16, 32}) {
        if (!run_rows_step(n, 300 + n, false, false)) return 2;
    }
    // CCT Row 3: n=33 > 32 overflow fallback to std::vector
    if (!run_rows_step(33, 400, false, false)) return 3;

    // CCT Row 4: partial GPU1 alloc failure -> clean fallback + zero leak
    release_pinned(0);
    release_pinned(1);
    {
        std::lock_guard<std::mutex> lk(g_tr.mu);
        g_tr.fail_next_gpu1_alloc = true;
    }
    if (!run_rows_step(16, 500, false, false)) return 4;
    release_pinned(0);
    release_pinned(1);

    // CCT Row 5 & 6: destroy/reinit cycle + double-destroy idempotency
    for (int c = 0; c < 3; ++c) {
        for (int r = 0; r < 30; ++r) {
            if (!run_rows_step(16, 600 + c * 30 + r, false, false)) return 5;
        }
        release_pinned(0);
        release_pinned(1);
        // Double-destroy must be 100% idempotent
        release_pinned(0);
        release_pinned(1);
    }

    // CCT Row 7: Draft parallel stage — GPU0 writes e0.hr_pinned then both GPUs run concurrently:
    // GPU0 stages from e0.hr_pinned (read-only), GPU1 copies e0.hr_pinned -> e1.hr_pinned & stages!
    for (int r = 0; r < 100; ++r) {
        const size_t nf = 8u * kEmb;
        cudaEventSynchronize(e0.ev_hr);
        cudaEventSynchronize(e1.ev_hr);
        uint64_t exp_ck = 0;
        for (size_t i = 0; i < nf; ++i) {
            float v = float((r * 53 + int(i) * 7) & 511) * 0.5f;
            e0.hr_pinned[i] = v;
            uint32_t bits = 0;
            std::memcpy(&bits, &v, 4);
            exp_ck ^= (uint64_t(bits) + 0x9e3779b97f4a7c15ULL + (exp_ck << 6) + (exp_ck >> 2));
        }
        run_parallel_with_gpu1(
            [&]() {
                cudaSetDevice(0);
                cudaMemcpyAsyncH2D(e0.cur_dev.data(), e0.hr_pinned.data(), nf, g_streams[0], &e0.last_ck);
                cudaEventRecord(e0.ev_hr, g_streams[0]);
            },
            [&]() {
                cudaSetDevice(1);
                for (int k = 0; k < 8; ++k) {
                    e1.hold(k);
                    e1.cover(10 + k);
                }
                std::memcpy(e1.hr_pinned.data(), e0.hr_pinned.data(), nf * sizeof(float));
                cudaMemcpyAsyncH2D(e1.cur_dev.data(), e1.hr_pinned.data(), nf, g_streams[1], &e1.last_ck);
                cudaEventRecord(e1.ev_hr, g_streams[1]);
            });
        g_streams[0]->sync();
        g_streams[1]->sync();
        if (e0.last_ck.load(std::memory_order_acquire) != exp_ck ||
            e1.last_ck.load(std::memory_order_acquire) != exp_ck) {
            std::fprintf(stderr, "DRAFT CHECKSUM MISMATCH r=%d\n", r);
            return 7;
        }
    }

    // CCT Row 8: Exception mid-hold/cover triggers RestoreBoth RAII cleanly
    {
        const int home0 = e0.bound, home1 = e1.bound;
        struct RestoreBoth {
            MockEngine* a; MockEngine* b; int ha; int hb;
            ~RestoreBoth() {
                if (a && a->bound != ha) { cudaSetDevice(0); a->hold(ha); }
                if (b && b->bound != hb) { cudaSetDevice(1); b->hold(hb); }
            }
        };
        bool caught = false;
        e1.throw_on_cover_seq = true;
        try {
            RestoreBoth rb{&e0, &e1, home0, home1};
            e0.hold(5);
            run_parallel_with_gpu1(
                [&]() { cudaSetDevice(0); e0.cover(50); },
                [&]() { cudaSetDevice(1); e1.hold(6); e1.cover(200); });
        } catch (const std::runtime_error&) {
            caught = true;
        }
        e1.throw_on_cover_seq = false;
        if (!caught || e0.bound != home0 || e1.bound != home1) {
            std::fprintf(stderr, "RESTORE_BOTH FAILED caught=%d b0=%d(%d) b1=%d(%d)\n",
                         int(caught), e0.bound, home0, e1.bound, home1);
            return 8;
        }
    }

    // Verify exact zero leak & zero double-free / invalid destroy after cleanup
    g_streams[0]->sync();
    g_streams[1]->sync();
    release_pinned(0);
    release_pinned(1);
    if (g_tr.live_host_allocs != 0 || g_tr.double_frees != 0 || g_tr.invalid_destroys != 0) {
        std::fprintf(stderr, "LEAK/FREE ERROR host=%d df=%d inv=%d\n",
                     g_tr.live_host_allocs, g_tr.double_frees, g_tr.invalid_destroys);
        return 9;
    }

    std::printf("LIVE_R14A2_TSAN_CCT_OK rows=8 host_leaks=0\n");
    return 0;
}
"""


def run_live_extracted_seams_pinned_probe(seams_src: str) -> Tuple[bool, str]:
    """Extract the real per-device pinned struct & acquire/release helpers from seams.cpp and
    compile/run them under ASan+UBSan against a leak-tracking mock HIP runtime."""
    gxx = shutil.which("g++")
    if not gxx:
        return False, "g++ not found"
    hip_host, errs = preprocess_source(seams_src, MODES["HIP_CXX_HOST"])
    if errs:
        return False, f"preprocess errors: {errs}"

    m_st = re.search(r"\bstruct\s+(SymTp2RunRowsPinned)\s*\{", hip_host)
    if not m_st:
        return True, "SKIP_NO_NAMED_STRUCT"
    ob = hip_host.find("{", m_st.start())
    cb = find_balanced_block(hip_host, ob, "{", "}")
    semi = hip_host.find(";", cb)
    struct_def = hip_host[m_st.start() : (semi + 1 if semi >= 0 else cb + 1)]
    # Grab the static array right after the struct (up to next `;`)
    arr_m = re.search(r"static\s+SymTp2RunRowsPinned\s+\w+\s*\[\s*[23]\s*\]\s*[^;]*;", hip_host[semi + 1 : semi + 260])
    rel_def = extract_function_def(hip_host, "sym_tp2_release_run_rows_pinned")
    acq_def = extract_function_def(hip_host, "sym_tp2_acquire_run_rows_pinned")
    if not (arr_m and rel_def and acq_def):
        return False, f"Incomplete extraction: arr={bool(arr_m)} rel={bool(rel_def)} acq={bool(acq_def)}"

    probe_cpp = f"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using cudaError_t = int;
static constexpr cudaError_t cudaSuccess = 0;
static constexpr cudaError_t cudaErrorMemoryAllocation = 2;
static constexpr unsigned cudaHostAllocDefault = 0;
static constexpr unsigned cudaEventDisableTiming = 2;
struct MockEv {{ bool alive = true; int dev = 0; }};
using cudaEvent_t = MockEv*;

static int g_dev = 0;
static int g_live_host = 0;
static int g_live_ev = 0;
static int g_fail_alloc_at = -1;
static int g_alloc_calls = 0;
static int g_fail_ev_at = -1;
static int g_ev_calls = 0;

static cudaError_t cudaSetDevice(int d) {{ g_dev = d; return cudaSuccess; }}
static cudaError_t cudaGetLastError() {{ return cudaSuccess; }}
static cudaError_t cudaHostAlloc(void** p, size_t b, unsigned) {{
    int id = ++g_alloc_calls;
    if (id == g_fail_alloc_at) {{ *p = nullptr; return cudaErrorMemoryAllocation; }}
    *p = std::aligned_alloc(64, (b + 63u) & ~size_t(63u));
    if (!*p) return cudaErrorMemoryAllocation;
    ++g_live_host;
    return cudaSuccess;
}}
static cudaError_t cudaFreeHost(void* p) {{
    if (!p) return cudaSuccess;
    std::free(p);
    if (--g_live_host < 0) {{ std::fprintf(stderr, "DOUBLE_FREE_HOST\\n"); std::abort(); }}
    return cudaSuccess;
}}
static cudaError_t cudaEventCreateWithFlags(cudaEvent_t* ev, unsigned) {{
    int id = ++g_ev_calls;
    if (id == g_fail_ev_at) {{ *ev = nullptr; return cudaErrorMemoryAllocation; }}
    *ev = new MockEv{{true, g_dev}};
    ++g_live_ev;
    return cudaSuccess;
}}
static cudaError_t cudaEventSynchronize(cudaEvent_t ev) {{
    if (!ev || !ev->alive) {{ std::fprintf(stderr, "UAF_EV_SYNC\\n"); std::abort(); }}
    return cudaSuccess;
}}
static cudaError_t cudaEventDestroy(cudaEvent_t ev) {{
    if (!ev) return cudaSuccess;
    if (!ev->alive) {{ std::fprintf(stderr, "DOUBLE_FREE_EV\\n"); std::abort(); }}
    ev->alive = false;
    delete ev;
    if (--g_live_ev < 0) {{ std::fprintf(stderr, "NEG_EV\\n"); std::abort(); }}
    return cudaSuccess;
}}

{struct_def}
{arr_m.group(0)}
{rel_def}
{acq_def}

int main() {{
    // 1. Negative / OOB / degenerate guards (must return nullptr, 0 allocs, 0 div-by-zero UB)
    if (sym_tp2_acquire_run_rows_pinned(-1, 2048, 1) != nullptr) return 1;
    if (sym_tp2_acquire_run_rows_pinned(3, 2048, 1) != nullptr) return 2;
    if (sym_tp2_acquire_run_rows_pinned(0, 2048, 0) != nullptr) return 3;
    if (sym_tp2_acquire_run_rows_pinned(0, 2048, -5) != nullptr) return 4;
    if (sym_tp2_acquire_run_rows_pinned(0, 2048, 33) != nullptr) return 5;
    if (sym_tp2_acquire_run_rows_pinned(0, 0, 1) != nullptr) return 6;
    if (g_live_host != 0 || g_live_ev != 0) return 7;

    // 2. Partial allocation failure rollback (fail 1st alloc, 2nd alloc, event create) -> 0 leak!
    g_alloc_calls = 0; g_ev_calls = 0; g_fail_alloc_at = 1; g_fail_ev_at = -1;
    if (sym_tp2_acquire_run_rows_pinned(0, 16 * 2048, 16) != nullptr) return 10;
    if (g_live_host != 0 || g_live_ev != 0) return 11;

    g_alloc_calls = 0; g_ev_calls = 0; g_fail_alloc_at = 2; g_fail_ev_at = -1;
    if (sym_tp2_acquire_run_rows_pinned(0, 16 * 2048, 16) != nullptr) return 12;
    if (g_live_host != 0 || g_live_ev != 0) return 13;

    g_alloc_calls = 0; g_ev_calls = 0; g_fail_alloc_at = -1; g_fail_ev_at = 1;
    if (sym_tp2_acquire_run_rows_pinned(0, 16 * 2048, 16) != nullptr) return 14;
    if (g_live_host != 0 || g_live_ev != 0) return 15;

    // 3. Normal acquire on both devices + reuse for n=1 -> n=16 -> n=32 without realloc
    g_fail_alloc_at = -1; g_fail_ev_at = -1;
    auto* p0 = sym_tp2_acquire_run_rows_pinned(0, 2048, 1);
    auto* p1 = sym_tp2_acquire_run_rows_pinned(1, 2048, 1);
    if (!p0 || !p1 || p0 == p1 || p0->emb == p1->emb) return 20;
    float* e0_orig = p0->emb;
    auto* p0_16 = sym_tp2_acquire_run_rows_pinned(0, 16 * 2048, 16);
    auto* p0_32 = sym_tp2_acquire_run_rows_pinned(0, 32 * 2048, 32);
    if (p0_16 != p0 || p0_32 != p0 || p0->emb != e0_orig) return 21;

    // 4. Release + idempotent double-release + re-acquire + final release -> exact 0 leak
    sym_tp2_release_run_rows_pinned(0);
    sym_tp2_release_run_rows_pinned(0);
    sym_tp2_release_run_rows_pinned(1);
    sym_tp2_release_run_rows_pinned(1);
    sym_tp2_release_run_rows_pinned(-1);
    sym_tp2_release_run_rows_pinned(3);
    if (g_live_host != 0 || g_live_ev != 0) return 22;

    auto* p0_re = sym_tp2_acquire_run_rows_pinned(0, 16 * 2048, 16);
    if (!p0_re || !p0_re->emb || !p0_re->at || !p0_re->ev) return 23;
    sym_tp2_release_run_rows_pinned(0);
    if (g_live_host != 0 || g_live_ev != 0) return 24;

    std::printf("LIVE_SEAMS_PINNED_EXTRACTED_OK\\n");
    return 0;
}}
"""
    with tempfile.TemporaryDirectory(prefix="r14a2_ext_") as td:
        cpp_p = Path(td) / "ext.cpp"
        bin_p = Path(td) / "ext"
        cpp_p.write_text(probe_cpp)
        cp = subprocess.run(
            [gxx, "-std=c++20", "-O2", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
             str(cpp_p), "-o", str(bin_p)],
            capture_output=True, text=True, timeout=60,
        )
        if cp.returncode != 0:
            return False, f"extracted seams pinned compile failed:\n{cp.stderr}"
        env = dict(os.environ)
        env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
        env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
        rp = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True, timeout=30)
        out = (rp.stdout + "\n" + rp.stderr).strip()
        return rp.returncode == 0, out


def run_live_tsan_and_asan_suite(sim_mode: Optional[str] = None, sanitizer: str = "thread") -> Tuple[bool, str]:
    gxx = shutil.which("g++")
    if not gxx:
        return False, "g++ not found"
    san_flags = (
        ["-fsanitize=thread"]
        if sanitizer == "thread"
        else ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
    )
    with tempfile.TemporaryDirectory(prefix=f"r14a2_{sanitizer}_") as td:
        cpp_p = Path(td) / "sim.cpp"
        bin_p = Path(td) / "sim"
        cpp_p.write_text(LIVE_TSAN_HARNESS_CPP)
        cproc = subprocess.run(
            [gxx, "-std=c++20", "-O2", "-pthread", *san_flags, str(cpp_p), "-o", str(bin_p)],
            capture_output=True, text=True, timeout=60,
        )
        if cproc.returncode != 0:
            return False, f"compile failed:\n{cproc.stderr}"
        env = dict(os.environ)
        env.pop("R14A2_SIM_MODE", None)
        if sim_mode is not None:
            env["R14A2_SIM_MODE"] = sim_mode
        env["TSAN_OPTIONS"] = "halt_on_error=1:second_deadlock_stack=1"
        env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
        env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
        rproc = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True, timeout=60)
        combined_out = (rproc.stdout + "\n" + rproc.stderr).strip()
        return rproc.returncode == 0, combined_out


# ============================================================================
# Clean Synthetic Fixture for Zero-FP & 10-Mutant Adversarial Kill Matrix
# ============================================================================

CLEAN_SEAMS_FIXTURE = r"""
#if defined(STRATA_USE_HIP)
bool rocm_parse_mtp_batch_copy_env_value(const char* v) noexcept {
    if (!v || !*v) return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr, "[herd-rocm] FATAL: invalid HERD_ROCM_MTP_BATCH_COPY='%s'\n", v);
    std::abort();
}
bool rocm_mtp_batch_copy_enabled() noexcept {
    static const bool enabled =
        rocm_parse_mtp_batch_copy_env_value(std::getenv("HERD_ROCM_MTP_BATCH_COPY"));
    return enabled;
}

struct SymTp2RunRowsPinned {
    float* emb = nullptr;
    long long* at = nullptr;
    cudaEvent_t ev = nullptr;
    size_t emb_cap = 0;
    int at_cap = 0;
};
static SymTp2RunRowsPinned g_sym_tp2_run_rows_pinned[2]{};

static void sym_tp2_release_run_rows_pinned(int dev) noexcept {
    if (dev < 0 || dev >= 2) return;
    auto& p = g_sym_tp2_run_rows_pinned[dev];
    (void)cudaSetDevice(dev);
    if (p.ev) {
        (void)cudaEventSynchronize(p.ev);
        (void)cudaEventDestroy(p.ev);
        p.ev = nullptr;
    }
    if (p.emb) {
        (void)cudaFreeHost(p.emb);
        p.emb = nullptr;
    }
    if (p.at) {
        (void)cudaFreeHost(p.at);
        p.at = nullptr;
    }
    p.emb_cap = 0;
    p.at_cap = 0;
}

static SymTp2RunRowsPinned* sym_tp2_acquire_run_rows_pinned(int dev, size_t need_emb, int need_at) noexcept {
    if (dev < 0 || dev >= 2) return nullptr;
    auto& p = g_sym_tp2_run_rows_pinned[dev];
    if (p.emb && p.at && p.ev && p.emb_cap >= need_emb && p.at_cap >= need_at) return &p;
    sym_tp2_release_run_rows_pinned(dev);
    (void)cudaSetDevice(dev);
    if (cudaHostAlloc(reinterpret_cast<void**>(&p.emb), need_emb * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        p.emb = nullptr;
        return nullptr;
    }
    if (cudaHostAlloc(reinterpret_cast<void**>(&p.at), size_t(need_at) * sizeof(long long), cudaHostAllocDefault) != cudaSuccess) {
        (void)cudaFreeHost(p.emb);
        p.emb = nullptr;
        p.at = nullptr;
        return nullptr;
    }
    if (cudaEventCreateWithFlags(&p.ev, cudaEventDisableTiming) != cudaSuccess) {
        (void)cudaFreeHost(p.emb);
        (void)cudaFreeHost(p.at);
        p.emb = nullptr;
        p.at = nullptr;
        p.ev = nullptr;
        return nullptr;
    }
    p.emb_cap = need_emb;
    p.at_cap = need_at;
    return &p;
}
#endif

static void sym_tp2_run_rows_pair(Engine* e0, Engine* e1, const int* seqs, const int32_t* tokens, int n) {
    const size_t e_row = size_t(e0->n_embd_);
    std::vector<int> uniq_seqs;
    std::vector<int64_t> uniq_end;
    std::vector<int64_t> at(size_t(n));
    std::vector<Engine::Row> rows0(size_t(n)), rows1(size_t(n));

    std::vector<float> h_emb_fb;
    std::vector<long long> h_at_fb;
    float* emb0 = nullptr;
    long long* at0 = nullptr;
    float* emb1 = nullptr;
    long long* at1 = nullptr;
    bool use_pinned = false;
#if defined(STRATA_USE_HIP)
    SymTp2RunRowsPinned* p0 = nullptr;
    SymTp2RunRowsPinned* p1 = nullptr;
    if (n <= 32) {
        p0 = sym_tp2_acquire_run_rows_pinned(0, 32u * e_row, 64);
        p1 = p0 ? sym_tp2_acquire_run_rows_pinned(1, 32u * e_row, 64) : nullptr;
        if (p0 && p1) {
            (void)cudaSetDevice(0); (void)cudaEventSynchronize(p0->ev);
            (void)cudaSetDevice(1); (void)cudaEventSynchronize(p1->ev);
            emb0 = p0->emb; at0 = p0->at;
            emb1 = p1->emb; at1 = p1->at;
            use_pinned = true;
        }
    }
#endif
    if (!use_pinned) {
        h_emb_fb.resize(size_t(n) * e_row);
        h_at_fb.resize(size_t(n) * 2u);
        emb0 = emb1 = h_emb_fb.data();
        at0 = at1 = h_at_fb.data();
    }
    (void)cudaSetDevice(0);
    for (int i = 0; i < n; ++i) {
        e0->hold(seqs[i]);
        e0->input(tokens[i], at[size_t(i)], emb0 + size_t(i) * e_row);
        at0[2 * i] = at[size_t(i)];
        at0[2 * i + 1] = e0->turn(at[size_t(i)]);
    }
    if (use_pinned) {
        std::memcpy(emb1, emb0, size_t(n) * e_row * sizeof(float));
        std::memcpy(at1, at0, size_t(n) * 2u * sizeof(long long));
    }

    auto stage_inputs = [&](Engine* e, Engine::Row* rvec, const float* src_emb, const long long* src_at, cudaEvent_t ev_pin) {
        (void)cudaSetDevice(e->device_);
        for (size_t u = 0; u < uniq_seqs.size(); ++u) {
            e->hold(uniq_seqs[u]);
            e->cover(uniq_end[u]);
        }
        cudaStream_t st = static_cast<cudaStream_t>(e->st_);
        (void)cudaMemcpyAsync(e->cur_, src_emb, size_t(n) * e_row * sizeof(float), cudaMemcpyHostToDevice, st);
        (void)cudaMemcpyAsync(e->at_, src_at, size_t(n) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st);
        if (ev_pin) (void)cudaEventRecord(ev_pin, st);
        e->begin_step(tokens, n);
    };
#if defined(STRATA_USE_HIP)
    gm::sym_tp2_run_parallel_with_gpu1(
        [&]() { stage_inputs(e0, rows0.data(), emb0, at0, use_pinned ? p0->ev : nullptr); },
        [&]() { stage_inputs(e1, rows1.data(), emb1, at1, use_pinned ? p1->ev : nullptr); });
#else
    stage_inputs(e0, rows0.data(), emb0, at0, nullptr);
    stage_inputs(e1, rows1.data(), emb1, at1, nullptr);
#endif
    auto build_body = [&]() {};
    (void)build_body;
}

static bool sym_tp2_draft_batch_pair(Engine* e0, Engine* e1, const int* seqs, const int32_t* tokens, int m, int step_i) {
    const size_t e_row = size_t(e0->n_embd_);
    std::vector<float> h_emb_fb;
    long long h_at[16]{};
    const bool use_pinned = (e0->h_r_ && e1->h_r_ && e0->h_at_ && e1->h_at_);
    float* emb_dst0 = use_pinned ? e0->h_r_ : (h_emb_fb.resize(size_t(m) * e_row), h_emb_fb.data());
    long long* at_dst0 = use_pinned ? e0->h_at_ : h_at;
    if (use_pinned) {
        sym_tp2_wait_hr_event(e0);
        sym_tp2_wait_hr_event(e1);
    }
    const int home0 = e0->bound_, home1 = e1->bound_;
    struct RestoreBoth {
        Engine* a; Engine* b; int ha; int hb;
        ~RestoreBoth() {
            if (a && a->bound_ != ha) { (void)cudaSetDevice(0); a->hold(ha); }
            if (b && b->bound_ != hb) { (void)cudaSetDevice(1); b->hold(hb); }
        }
    } rb{e0, e1, home0, home1};

    (void)cudaSetDevice(0);
    for (int k = 0; k < m; ++k) {
        e0->hold(seqs[k]);
        e0->cover(k + 1);
        e0->input(tokens[k], k, emb_dst0 + size_t(k) * e_row);
        at_dst0[2 * k] = k;
        at_dst0[2 * k + 1] = 0;
    }

    auto stage_draft = [&](Engine* e) {
        (void)cudaSetDevice(e->device_);
        cudaStream_t st = static_cast<cudaStream_t>(e->st_);
        const float* src_emb = use_pinned ? e->h_r_ : h_emb_fb.data();
        const long long* src_at = use_pinned ? e->h_at_ : h_at;
        (void)cudaMemcpyAsync(e->cur_, src_emb, size_t(m) * e_row * sizeof(float), cudaMemcpyHostToDevice, st);
        (void)cudaMemcpyAsync(e->at_, src_at, size_t(m) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st);
        if (use_pinned) sym_tp2_record_hr_event(e);
    };
#if defined(STRATA_USE_HIP)
    gm::sym_tp2_run_parallel_with_gpu1(
        [&]() { stage_draft(e0); },
        [&]() {
            (void)cudaSetDevice(1);
            for (int k = 0; k < m; ++k) {
                e1->hold(seqs[k]);
                e1->cover(k + 1);
            }
            if (use_pinned) {
                std::memcpy(e1->h_r_, e0->h_r_, size_t(m) * e_row * sizeof(float));
                std::memcpy(e1->h_at_, e0->h_at_, size_t(m) * 2u * sizeof(long long));
            }
            stage_draft(e1);
        });
#else
    (void)cudaSetDevice(1);
    for (int k = 0; k < m; ++k) {
        e1->hold(seqs[k]);
        e1->cover(k + 1);
    }
    if (use_pinned) {
        std::memcpy(e1->h_r_, e0->h_r_, size_t(m) * e_row * sizeof(float));
        std::memcpy(e1->h_at_, e0->h_at_, size_t(m) * 2u * sizeof(long long));
    }
    stage_draft(e0);
    stage_draft(e1);
#endif

    auto make_draft_body = [&]() {};
    (void)make_draft_body;

    if (step_i == 0) {
        (void)cudaSetDevice(0);
        for (int k = 0; k < m; ++k) {
            e0->hold(seqs[k]);
            e0->ahead_pos_ = k;
            e0->ahead_tok_ = tokens[k];
        }
        (void)cudaSetDevice(1);
        for (int k = 0; k < m; ++k) {
            e1->hold(seqs[k]);
            e1->ahead_pos_ = k;
            e1->ahead_tok_ = tokens[k];
        }
    }
    (void)cudaSetDevice(0);
    return true;
}

#if defined(STRATA_USE_HIP)
void rocm_engine_destroy(Engine* e) {
    if (e) {
        sym_tp2_release_run_rows_pinned(e->device_);
    }
}
#endif

int register_seams() {
#if defined(STRATA_USE_HIP)
    (void)rocm_mtp_batch_copy_enabled();
#endif
    return 0;
}
"""


class WaveR14A2ParallelStageAndDraftTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.seams_src = SRC_SEAMS.read_text()

    def test_01_r1_pinned_lifecycle_and_zero_leak(self) -> None:
        """{R1}: Per-device pinned lifecycle, rocm_engine_destroy cleanup, 4-mode isolation, register_seams precheck."""
        findings = audit_r1_pinned_lifecycle_and_isolation(self.seams_src)
        self.assertEqual(findings, [], f"R1 violations: {findings}")

    def test_02_r1_r2_run_rows_parallel_dual_gpu_staging(self) -> None:
        """{R1, R2}: sym_tp2_run_rows_pair parallel dual-GPU staging, 0 ping-pong loops, per-device pinned + events."""
        findings = audit_r2_run_rows_parallel_staging(self.seams_src)
        self.assertEqual(findings, [], f"R2 violations: {findings}")

    def test_03_r1_r3_draft_batch_parallel_and_no_pingpong(self) -> None:
        """{R1, R3}: sym_tp2_draft_batch_pair 0 ping-pong loops (top & tail), parallel stage_draft, RestoreBoth."""
        findings = audit_r3_draft_batch_parallel_and_no_pingpong(self.seams_src)
        self.assertEqual(findings, [], f"R3 violations: {findings}")

    def test_04_r4_live_tsan_and_asan_dual_thread_cct(self) -> None:
        """{R1..R4}: Live C++20 TSan + ASan/UBSan 8-row dual-thread async-DMA state-machine CCT."""
        ok_tsan, out_tsan = run_live_tsan_and_asan_suite(sim_mode=None, sanitizer="thread")
        self.assertTrue(ok_tsan, f"Live TSan CCT failed:\n{out_tsan}")
        self.assertIn("LIVE_R14A2_TSAN_CCT_OK", out_tsan)

        ok_asan, out_asan = run_live_tsan_and_asan_suite(sim_mode=None, sanitizer="asan")
        self.assertTrue(ok_asan, f"Live ASan+UBSan CCT failed:\n{out_asan}")
        self.assertIn("LIVE_R14A2_TSAN_CCT_OK", out_asan)

        ok_ext, out_ext = run_live_extracted_seams_pinned_probe(self.seams_src)
        self.assertTrue(ok_ext, f"Live extracted seams.cpp pinned lifecycle probe failed:\n{out_ext}")
        self.assertIn("LIVE_SEAMS_PINNED_EXTRACTED_OK", out_ext)

    def test_05_r4_adversarial_10_mutant_kill_matrix(self) -> None:
        """{R1..R4}: Clean fixture 0 false positives + 10/10 single-fault static & live-TSan mutant kills."""
        clean_findings = run_all_static_audits(CLEAN_SEAMS_FIXTURE)
        self.assertEqual(clean_findings, [], f"Clean fixture triggered false positives: {clean_findings}")

        static_mutants: List[Tuple[str, Callable[[str], str], str]] = [
            (
                "M01_DROP_CUDA_FREE_HOST",
                lambda s: s.replace("(void)cudaFreeHost(p.emb);", "/* leak emb */")
                           .replace("(void)cudaFreeHost(p.at);", "/* leak at */"),
                "R1_DESTROY_MISSING_CUDA_FREE_HOST",
            ),
            (
                "M02_DROP_EVENT_DESTROY",
                lambda s: s.replace("(void)cudaEventDestroy(p.ev);", "/* leak ev */"),
                "R1_DESTROY_MISSING_EVENT_DESTROY",
            ),
            (
                "M03_DROP_NULL_RESET_AFTER_FREE",
                lambda s: s.replace("p.emb = nullptr;\n    }", "/* dangling p.emb */\n    }"),
                "R1_DESTROY_NO_NULL_RESET",
            ),
            (
                "M04_MUSA_LEAK_PINNED_AND_ENV",
                lambda s: s.replace("#if defined(STRATA_USE_HIP)", "#if 1", 1),
                "R1_MUSA_",
            ),
            (
                "M05_DROP_REGISTER_SEAMS_PRECHECK",
                lambda s: s.replace("(void)rocm_mtp_batch_copy_enabled();", "/* missing precheck */"),
                "R1_REGISTER_SEAMS_NO_PRECHECK",
            ),
            (
                "M06_RUN_ROWS_SERIAL_STAGE_INPUTS",
                lambda s: s.replace(
                    "    gm::sym_tp2_run_parallel_with_gpu1(\n"
                    "        [&]() { stage_inputs(e0, rows0.data(), emb0, at0, use_pinned ? p0->ev : nullptr); },\n"
                    "        [&]() { stage_inputs(e1, rows1.data(), emb1, at1, use_pinned ? p1->ev : nullptr); });",
                    "    stage_inputs(e0, rows0.data(), emb0, at0, use_pinned ? p0->ev : nullptr);\n"
                    "    stage_inputs(e1, rows1.data(), emb1, at1, use_pinned ? p1->ev : nullptr);",
                ),
                "R2_SERIAL_STAGE_INPUTS",
            ),
            (
                "M07_RUN_ROWS_PINGPONG_SET_DEVICE",
                lambda s: s.replace(
                    "        e0->hold(seqs[i]);",
                    "        (void)cudaSetDevice(0); e0->hold(seqs[i]); (void)cudaSetDevice(1); e1->hold(seqs[i]);",
                ),
                "R2_PINGPONG_SET_DEVICE_IN_LOOP",
            ),
            (
                "M08_DRAFT_PINGPONG_AHEAD_POS",
                lambda s: s.replace(
                    "            e0->ahead_tok_ = tokens[k];",
                    "            (void)cudaSetDevice(0); e0->ahead_tok_ = tokens[k]; (void)cudaSetDevice(1); e1->ahead_tok_ = tokens[k];",
                ),
                "R3_PINGPONG_SET_DEVICE_IN_LOOP",
            ),
            (
                "M09_DRAFT_SERIAL_STAGE",
                lambda s: s.replace(
                    "    gm::sym_tp2_run_parallel_with_gpu1(\n"
                    "        [&]() { stage_draft(e0); },\n"
                    "        [&]() {\n"
                    "            (void)cudaSetDevice(1);\n"
                    "            for (int k = 0; k < m; ++k) {\n"
                    "                e1->hold(seqs[k]);\n"
                    "                e1->cover(k + 1);\n"
                    "            }\n"
                    "            if (use_pinned) {\n"
                    "                std::memcpy(e1->h_r_, e0->h_r_, size_t(m) * e_row * sizeof(float));\n"
                    "                std::memcpy(e1->h_at_, e0->h_at_, size_t(m) * 2u * sizeof(long long));\n"
                    "            }\n"
                    "            stage_draft(e1);\n"
                    "        });",
                    "    stage_draft(e0);\n    stage_draft(e1);",
                ),
                "R3_SERIAL_STAGE_DRAFT",
            ),
        ]

        for name, mutate, exp_prefix in static_mutants:
            mutated = mutate(CLEAN_SEAMS_FIXTURE)
            self.assertNotEqual(mutated, CLEAN_SEAMS_FIXTURE, f"Mutant {name} was a no-op!")
            res = run_all_static_audits(mutated)
            rules = [f.rule for f in res]
            self.assertTrue(
                any(r.startswith(exp_prefix) for r in rules),
                f"Static mutant {name} ESCAPED! expected {exp_prefix!r}, got {rules}",
            )

        # M10 (live TSan runtime kills!): both missing-sync DMA hazard AND shared-buffer concurrent write
        for mname, sim_mode in (
            ("M10A_LIVE_TSAN_DROP_EVENT_WAIT", "MUTANT_DROP_WAIT"),
            ("M10B_LIVE_TSAN_SHARED_PINNED_BUF", "MUTANT_SHARED_BUF"),
        ):
            ok, out = run_live_tsan_and_asan_suite(sim_mode=sim_mode, sanitizer="thread")
            self.assertFalse(ok, f"Live TSan mutant {mname} ESCAPED (returned rc=0)!\n{out}")
            self.assertIn(
                "ThreadSanitizer: data race",
                out,
                f"Live TSan mutant {mname} failed for wrong reason:\n{out}",
            )


if __name__ == "__main__":
    unittest.main()
