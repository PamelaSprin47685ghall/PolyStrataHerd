#!/usr/bin/env python3
"""Wave X9-B1 Adversarial TDD Suite: DRW2B Non-Adjacent FP16 QSA Prep & Seams Entry Points.

Ordered Requirement List (N = 5, precedence and sequence preserved):
  R1_HOST4_NONADJACENT_PREV_STATIC
      - Dual-view (MUSA `__MUSA_BUILD__=1, __MUSA_ARCH__=210` + host fallback) static audit of
        `q4_prep_fp16_body`, `q4_prep_fp16_rows_host4_musa_kernel`, `q4_prep_fp16_window_musa_kernel`
        in `features/turboquant-kv/src/qsa_fp16_musa.hip`:
          * `__launch_bounds__(256, 4)`, 0 `__shfl*`, 0 ballot, 0 atomic, 0 raw math, 0 local stack
            arrays (0 B LMEM), 0 divergent `__syncthreads()`, 0 host `__musa_*` leaks.
          * `sizeof(Q4PrepFp16Smem) == 1,056 B` (+0 B SMEM growth, verified via `g++ static_assert`).
          * `host4` scans backward `j = r - 1 .. 0` for the first `pick_rr(j) == ring` guarded by
            `ring != nullptr` (never restricted to `r - 1` alone!), and forwards explicit `idx_kraw_prev`
            + `p_prev` into `q4_prep_fp16_body<3>`.
          * `window` kernel retains `sm.sv[128+...]` scalar-stash guard (<=64 VGPR) and `<1>/<2>/<3>/<4>`
            early-return split.
      - `features/turboquant-kv/src/seams_cuda.cpp` inside `#if defined(__MUSA_BUILD__)` exports exact
        `extern "C" __attribute__((visibility("default")))` symbols:
          * `bool herd_q4_drw2b_prep_all(void* engine_ptr, int il, int hit_n, int sub_m, bool* out_any_sparse) noexcept`
          * `void herd_q4_drw2b_attend_sub(void* engine_ptr, int il, int sub_m, bool any_sparse)`

  R2_HOST4_256T_NONADJACENT_IDXP_0ULP
      - Extracts REAL `q4_prep_fp16_body`, `q4_prep_fp16_rows_host4_musa_kernel`, AND the REAL
        `q4_prep_fp16_rows_host_musa` host wrapper from `qsa_fp16_musa.hip`, compiles with
        `g++ -std=c++20 -O2` under a 256-fiber ucontext scheduler (forward, reverse & alternating warp
        schedules) + Byte/Slot Epoch-Tracked Guarded SMEM (RAW/WAR/WAW/UNINIT/OOB/divergent barrier) +
        `mprotect(PROT_NONE)` input tail-guard pages + output sentinels.
      - Adversarial within-chunk REVERSE CTA dispatch (`r = chunk - 1 .. 0`, `blk = n_ctas - 1 .. 0`)
        with POISONED pre-existing `idx_raw_ring` slots for incoming hit positions so any failure to
        read non-adjacent `idx_kraw_prev` explodes immediately with bit mismatch.
      - 15 distinct Algorithm G witnesses spanning b4 (2-hit, 1-hit adjacent, 1-hit asymmetric), b8
        (5..8 rows cross-chunk incl. `hit_3 == sub_0` boundary & distance-3 same-chunk pair `[0,3]`),
        `pos_hit % 4 in {0,1,2,3}`, ring-32 wraparound, tightest `idx_block == 31` ring-32 boundary,
        `(16,2)` & `(8,1)` head geometry, fused `idx_q`, `ring == nullptr`, and null norms / partial
        RoPE, verified 0-ULP (`memcmp == 0`) against an independent serial reference.

  R3_WINDOW_KERNEL_BACKWARD_COMPAT_0ULP
      - Extracts REAL `q4_prep_fp16_window_musa_kernel` + `q4_prep_fp16_musa_kernel` under 256-fiber
        Guarded SMEM + `TrackedRingPtr` (intercepts illegal `idx_raw_ring` reads for `pk >= p0_idx`!).
      - 8 distinct Algorithm G witnesses across `rows in {1, 2, 3, 4}`, `pos % 4 in {0..3}` (explicitly
        including `rows=3, pos=9` -> `pk=9,10,11` pooling at `11%4==3`), `at == nullptr / non-null`,
        `idx_q_last_only in {false, true}`, and `(16,2) / (8,1)`.

  R4_SEAMS_DRW2B_PREP_AND_ATTEND_MATRIX
      - Extracts REAL `herd_q4_drw2b_prep_all` and `herd_q4_drw2b_attend_sub` from `seams_cuda.cpp` and
        runs a 35-row Constrained Combinatorial Testing matrix in C++20:
          * 9 positive / boundary interaction rows (`s01..s09`: b4 dense + PerHead128 ON, b8 dense +
            PerHead128 OFF, hit-dense/sub-sparse, hit-sparse/sub-dense, mixed dense+sparse sub with
            PerHead128 forbidden & exact `row_base`/`q`/`out` offsets, `idx_block == 0` 3-mat,
            `attend_fp16_seqs` declining `ph128_done`, `score_need > score_floats` fallback, dense mode
            with null `idx_q` buffers), asserting `e->pos_` restoration invariants.
          * 23 fail-closed `prep_all` rejection rows (`f01..f20` incl. `hit_n > 4`, `sub_m > 4`,
            `buf_rows`, `idx_block > 31`, `axes_`, `null seq_buf`, HachiWare sealed slot, and HachiWare
            cold-state `!recording_ || direct_` parity with `q4attn()` / `herd_q4_drw2_prep_pair()`)
            asserting `return false`, `*out_any_sparse == false`, 0 `lin_mixed` & 0 `prep_rows`.
          * 3 invalid `attend_sub` rejection rows (`a01..a03`) asserting `fail()` invocation.

  R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS
      - 13 single-fault scalpel mutants (M01..M13) spanning static + live 256-fiber + live seams C++20
        harnesses, proving 13/13 kills with zero survivors and zero false positives, and refusing
        pseudo-green whenever live repo code violates any R1..R4 invariant.
"""

from __future__ import annotations

import hashlib
import pathlib
import re
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
HIP_PATH = ROOT / "features" / "turboquant-kv" / "src" / "qsa_fp16_musa.hip"
SEAMS_PATH = ROOT / "features" / "turboquant-kv" / "src" / "seams_cuda.cpp"

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x9b1_drw2b_qsa_prep_v1"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)

ORDERED_REQS = (
    "R1_HOST4_NONADJACENT_PREV_STATIC",
    "R2_HOST4_256T_NONADJACENT_IDXP_0ULP",
    "R3_WINDOW_KERNEL_BACKWARD_COMPAT_0ULP",
    "R4_SEAMS_DRW2B_PREP_AND_ATTEND_MATRIX",
    "R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS",
)

MUSA_DEV_MACROS: Dict[str, Optional[int]] = {
    "__MUSA_BUILD__": 1,
    "__MUSACC__": 1,
    "__MUSA_ARCH__": 210,
    "__CUDACC__": 1,
    "__CUDA_ARCH__": 610,
    "__HIPCC__": None,
}

HOST_FALLBACK_MACROS: Dict[str, Optional[int]] = {
    "__MUSA_BUILD__": None,
    "__MUSACC__": None,
    "__MUSA_ARCH__": None,
    "__CUDACC__": None,
    "__CUDA_ARCH__": None,
    "__HIPCC__": None,
}

SHFL_RE = re.compile(r"\b__shfl(?:_xor|_down|_up)?(?:_sync)?\b")
BALLOT_RE = re.compile(r"\b(?:__ballot_sync|__ballot|__all_sync|__any_sync)\b")
ATOMIC_RE = re.compile(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(")
RAW_MATH_RE = re.compile(r"(?<![\w:])(?:rsqrtf|powf|__expf|expf)\s*\(")


# =============================================================================
# Section 1: Comment Stripper, Preprocessor Slicer, Balanced AST & Compiler
# =============================================================================

def strip_comments(src: str) -> str:
    """Strip C/C++ comments while preserving string/char literals and line count."""
    out: List[str] = []
    i = 0
    n = len(src)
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


def _eval_pp_expr(expr: str, macros: Dict[str, Optional[int]]) -> bool:
    s = re.sub(r"//.*", "", expr)
    s = re.sub(r"/\*.*?\*/", "", s).strip()

    def repl_defined(m: re.Match) -> str:
        name = m.group(1) or m.group(2)
        return "1" if macros.get(name) is not None else "0"

    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_defined, s)
    s = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(macros.get(m.group(1)) or 0), s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))  # noqa: S307
    except Exception:
        return True


def preprocess_view(src: str, macros: Dict[str, Optional[int]]) -> str:
    """Evaluate `#if/#ifdef/#ifndef/#elif/#else/#endif` blocks without altering line count."""
    out: List[str] = []
    # Stack frames: (parent_active, branch_taken, current_active)
    stack: List[Tuple[bool, bool, bool]] = []
    for line in src.splitlines(keepends=True):
        st = line.lstrip()
        if st.startswith("#"):
            m_ifdef = re.match(r"#\s*ifdef\s+([A-Za-z_]\w*)", st)
            m_ifndef = re.match(r"#\s*ifndef\s+([A-Za-z_]\w*)", st)
            m_if = re.match(r"#\s*if\b(.*)", st)
            m_elif = re.match(r"#\s*elif\b(.*)", st)
            m_else = re.match(r"#\s*else\b", st)
            m_endif = re.match(r"#\s*endif\b", st)
            if m_ifdef:
                parent = stack[-1][2] if stack else True
                cond = macros.get(m_ifdef.group(1)) is not None
                stack.append((parent, cond, parent and cond))
                out.append("\n")
                continue
            if m_ifndef:
                parent = stack[-1][2] if stack else True
                cond = macros.get(m_ifndef.group(1)) is None
                stack.append((parent, cond, parent and cond))
                out.append("\n")
                continue
            if m_if:
                parent = stack[-1][2] if stack else True
                cond = _eval_pp_expr(m_if.group(1), macros)
                stack.append((parent, cond, parent and cond))
                out.append("\n")
                continue
            if m_elif and stack:
                parent, taken, _ = stack.pop()
                cond = (not taken) and _eval_pp_expr(m_elif.group(1), macros)
                stack.append((parent, taken or cond, parent and cond))
                out.append("\n")
                continue
            if m_else and stack:
                parent, taken, _ = stack.pop()
                cond = not taken
                stack.append((parent, True, parent and cond))
                out.append("\n")
                continue
            if m_endif and stack:
                stack.pop()
                out.append("\n")
                continue
        active = stack[-1][2] if stack else True
        out.append(line if active else "\n")
    return "".join(out)


def find_matching(src: str, pos: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = pos
    n = len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                elif src[i] == q:
                    i += 1
                    break
                else:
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


@dataclass
class ExtractedFunc:
    name: str
    full: str
    header: str
    body: str
    start: int
    end: int


def extract_function(src: str, name: str, required: bool = True) -> Optional[ExtractedFunc]:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        lp = m.end() - 1
        rp = find_matching(src, lp, "(", ")")
        if rp < 0:
            continue
        k = rp + 1
        # Skip qualifiers like `noexcept`, `const`, `__attribute__(...)`
        while k < len(src):
            ws = re.match(r"\s+", src[k:])
            if ws:
                k += ws.end()
                continue
            qual = re.match(r"(?:noexcept|const|override|final)\b", src[k:])
            if qual:
                k += qual.end()
                continue
            break
        if k >= len(src) or src[k] != "{":
            continue
        # Walk backwards to find function declaration start (including template / extern "C" / attributes)
        line_start = src.rfind("\n", 0, m.start()) + 1
        prev_semi = max(src.rfind(";", 0, m.start()), src.rfind("}", 0, m.start()))
        hdr_start = line_start
        # Scan backward up to 6 non-empty lines to capture template<...> / __global__ / extern "C"
        scan_pos = line_start
        for _ in range(6):
            if scan_pos <= prev_semi + 1:
                break
            prev_nl = src.rfind("\n", 0, scan_pos - 1)
            cand_start = prev_nl + 1 if prev_nl >= 0 else 0
            cand = src[cand_start:scan_pos].strip()
            if not cand or cand.endswith(";") or cand.endswith("}") or cand.startswith("#"):
                break
            hdr_start = cand_start
            scan_pos = cand_start
        rb = find_matching(src, k, "{", "}")
        if rb < 0:
            continue
        header = src[hdr_start:k].strip()
        # Reject call-like constructs (`if (foo(...)) {`)
        if re.match(r"^(?:if|for|while|switch|return|else)\b", header):
            continue
        return ExtractedFunc(
            name=name,
            full=src[hdr_start : rb + 1],
            header=header,
            body=src[k + 1 : rb],
            start=hdr_start,
            end=rb + 1,
        )
    if required:
        raise AssertionError(f"Function definition `{name}` not found")
    return None


def find_local_stack_arrays(body: str) -> List[str]:
    """Find non-`__shared__` local stack array declarations risking LMEM spill."""
    found: List[str] = []
    for m in re.finditer(
        r"(?m)^[ \t]*(?!__shared__|constexpr|static\s+constexpr|typedef|using)"
        r"(?:const\s+)?(?:unsigned\s+)?(?:float|double|int|int32_t|int64_t|uint8_t|uint16_t|uint32_t|uint64_t|long\s+long|bool)\s+"
        r"([A-Za-z_]\w*)\s*\[([^\]]+)\]",
        body,
    ):
        found.append(f"{m.group(1)}[{m.group(2).strip()}]")
    return found


def find_divergent_syncthreads(body: str) -> List[str]:
    """Detect `__syncthreads()` nested inside thread-dependent `if (...)` branches."""
    issues: List[str] = []
    tid_cond_re = re.compile(r"\b(?:tid|itid|threadIdx\.x|lane)\b")
    for m in re.finditer(r"\bif\s*\(", body):
        lp = m.end() - 1
        rp = find_matching(body, lp, "(", ")")
        if rp < 0:
            continue
        cond = body[lp + 1 : rp]
        if not tid_cond_re.search(cond):
            continue
        k = rp + 1
        while k < len(body) and body[k] in " \t\r\n":
            k += 1
        if k < len(body) and body[k] == "{":
            rb = find_matching(body, k, "{", "}")
            if rb >= 0 and "__syncthreads(" in body[k + 1 : rb]:
                issues.append(f"__syncthreads() inside thread-dependent `if ({cond.strip()})`")
        else:
            semi = body.find(";", k)
            if semi >= 0 and "__syncthreads(" in body[k : semi + 1]:
                issues.append(f"__syncthreads() inside thread-dependent `if ({cond.strip()})`")
    return issues


def compile_cached_cpp(cpp_src: str, tag: str, syntax_only: bool = False) -> pathlib.Path:
    digest = hashlib.sha256(cpp_src.encode("utf-8")).hexdigest()[:16]
    src_path = BUILD_CACHE / f"{tag}_{digest}.cpp"
    bin_path = BUILD_CACHE / f"{tag}_{digest}.bin"
    if not syntax_only and bin_path.exists():
        return bin_path
    src_path.write_text(cpp_src, encoding="utf-8")
    cmd = ["g++", "-std=c++20", "-O2", "-Wall", "-Wno-unused-function", "-Wno-unused-variable", "-Wno-unknown-pragmas"]
    if syntax_only:
        cmd += ["-fsyntax-only", str(src_path)]
    else:
        cmd += [str(src_path), "-o", str(bin_path), "-lm"]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        raise AssertionError(
            f"g++ failed for {tag} (rc={res.returncode}):\n"
            f"--- STDERR ---\n{res.stderr}\n--- SRC ---\n{src_path}"
        )
    return bin_path


def run_binary(bin_path: pathlib.Path, args: Sequence[str] = (), timeout: int = 45) -> subprocess.CompletedProcess:
    return subprocess.run([str(bin_path), *args], capture_output=True, text=True, timeout=timeout)


# =============================================================================
# Section 2: R1 Static & Dual-View Auditors (`qsa_fp16_musa.hip` & `seams_cuda.cpp`)
# =============================================================================

def audit_r1_hip_static(hip_src: str) -> List[Tuple[str, str]]:
    """Static audit for `q4_prep_fp16_body`, `q4_prep_fp16_rows_host4_musa_kernel`, `window`."""
    errs: List[Tuple[str, str]] = []
    hip_musa = strip_comments(preprocess_view(hip_src, MUSA_DEV_MACROS))
    hip_host = strip_comments(preprocess_view(hip_src, HOST_FALLBACK_MACROS))

    body_fn = extract_function(hip_musa, "q4_prep_fp16_body", required=False)
    host4_fn = extract_function(hip_musa, "q4_prep_fp16_rows_host4_musa_kernel", required=False)
    win_fn = extract_function(hip_musa, "q4_prep_fp16_window_musa_kernel", required=False)

    if not body_fn:
        errs.append(("R1_BODY_MISSING", "q4_prep_fp16_body missing in MUSA view"))
        return errs
    if not host4_fn:
        errs.append(("R1_HOST4_MISSING", "q4_prep_fp16_rows_host4_musa_kernel missing in MUSA view"))
        return errs
    if not win_fn:
        errs.append(("R1_WINDOW_MISSING", "q4_prep_fp16_window_musa_kernel missing in MUSA view"))
        return errs

    # 1. Exact SMEM budget (Q4PrepFp16Smem == 1,056 B, +0 B growth)
    m_sm = re.search(r"struct\s+Q4PrepFp16Smem\s*\{", hip_musa)
    if not m_sm:
        errs.append(("R1_PREP_SMEM_MISSING", "Q4PrepFp16Smem struct missing"))
    else:
        rb = find_matching(hip_musa, m_sm.end() - 1, "{", "}")
        sm_def = hip_musa[m_sm.start() : rb + 1] + ";"
        probe_cpp = (
            "#include <cstddef>\n#include <cstdint>\n"
            "constexpr int kHeadDim = 256;\nconstexpr int kIdxDim = 128;\n"
            + sm_def
            + '\nstatic_assert(sizeof(Q4PrepFp16Smem) == 1056u, "Q4PrepFp16Smem grew");\n'
            "int main() { return 0; }\n"
        )
        try:
            compile_cached_cpp(probe_cpp, "x9b1_r1_smem_probe", syntax_only=True)
        except AssertionError as exc:
            errs.append(("R1_PREP_SMEM_GREW", f"Q4PrepFp16Smem != 1,056 B: {exc}"))

    # 2. Launch bounds, zero-shfl/ballot/atomic/raw-math/LMEM/divergent-sync across body + host4 + window
    for fn in (host4_fn, win_fn):
        if "__launch_bounds__(256, 4)" not in fn.header:
            errs.append(("R1_LAUNCH_BOUNDS_MISSING", f"{fn.name} missing __launch_bounds__(256, 4)"))
        if re.search(r"\bq4_prep_fp16_body\s*<\s*0\s*,", fn.body):
            errs.append(("R1_PREP_MODE0_FORBIDDEN", f"{fn.name} regressed to q4_prep_fp16_body<0, ...>"))
        for mode in (1, 2, 3, 4):
            if not re.search(rf"\bq4_prep_fp16_body\s*<\s*{mode}\s*,", fn.body):
                errs.append(("R1_PREP_SPLIT_MISSING", f"{fn.name} missing q4_prep_fp16_body<{mode}, ...>"))

    for fn in (body_fn, host4_fn, win_fn):
        for label, rx, code in (
            ("shfl", SHFL_RE, "R1_MUSA_SHFL_FORBIDDEN"),
            ("ballot", BALLOT_RE, "R1_MUSA_BALLOT_FORBIDDEN"),
            ("atomic", ATOMIC_RE, "R1_MUSA_ATOMIC_FORBIDDEN"),
            ("raw math", RAW_MATH_RE, "R1_MUSA_RAW_MATH_FORBIDDEN"),
        ):
            if rx.search(fn.body):
                errs.append((code, f"{fn.name} contains forbidden {label} in MUSA view"))
        local_arrs = find_local_stack_arrays(fn.body)
        if local_arrs:
            errs.append(("R1_LOCAL_STACK_ARRAY_LMEM", f"{fn.name} declares local stack arrays: {local_arrs}"))
        for ds in find_divergent_syncthreads(fn.body):
            errs.append(("R1_DIVERGENT_SYNCTHREADS", f"{fn.name}: {ds}"))

    # 3. Host fallback view must not leak raw __musa_* intrinsics
    for fn_name in ("q4_prep_fp16_body", "q4_prep_fp16_rows_host4_musa_kernel", "q4_prep_fp16_window_musa_kernel"):
        hf = extract_function(hip_host, fn_name, required=False)
        if hf and re.search(r"\b__musa_[a-z0-9_]+\s*\(", hf.body):
            errs.append(("R1_HOST_MUSA_LEAK", f"{fn_name} leaks raw __musa_* intrinsic into host fallback view"))

    # 4. `q4_prep_fp16_body<3>` explicit prev-row support + backward-compatible defaults
    has_prev_param = bool(
        re.search(r"const\s+float\s*\*\s*(?:__restrict__\s*)?idx_kraw_prev\s*=\s*nullptr", body_fn.header)
        and re.search(r"long\s+long\s+p_prev\s*=\s*-1", body_fn.header)
    )
    if not has_prev_param:
        errs.append((
            "R1_BODY_PREV_PARAMS_MISSING",
            "q4_prep_fp16_body must append defaulted `const float* idx_kraw_prev = nullptr, long long p_prev = -1`",
        ))
    if not (
        re.search(r"pk\s*==\s*target_pos", body_fn.body)
        and re.search(r"pk\s*==\s*p_prev", body_fn.body)
        and re.search(r"pk\s*>=\s*p0_idx", body_fn.body)
    ):
        errs.append((
            "R1_BODY_MODE3_PREV_LOGIC_MISSING",
            "q4_prep_fp16_body<3> must handle both explicit (pk==target_pos / pk==p_prev) and window (pk>=p0_idx)",
        ))

    # 5. `q4_prep_fp16_rows_host4_musa_kernel` backward scan 0..r-1 with explicit ring != nullptr guard
    # Isolate MODE<3> idx_k block
    m_idx = re.search(r"if\s*\(\s*has_idx_k\s*&&\s*blk\s*==\s*kKvEnd\s*\)\s*\{", host4_fn.body)
    if not m_idx:
        errs.append(("R1_HOST4_IDXK_BLOCK_MISSING", "host4 missing `if (has_idx_k && blk == kKvEnd)` block"))
    else:
        rb_idx = find_matching(host4_fn.body, m_idx.end() - 1, "{", "}")
        idx_blk = host4_fn.body[m_idx.end() : rb_idx]
        # Must scan backward over 0..r-1 (for-loop), NOT legacy single-step `pick_rr(r - 1) == ring`!
        has_bwd_loop = bool(
            re.search(r"for\s*\(\s*int\s+\w+\s*=\s*r\s*-\s*1\s*;\s*\w+\s*>=\s*0\s*;\s*--\w+\s*\)", idx_blk)
            or re.search(r"for\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*r\s*;\s*\+\+\w+\s*\)", idx_blk)
        )
        if not has_bwd_loop:
            errs.append((
                "R1_HOST4_NO_BACKWARD_SCAN",
                "host4 idx_k block must scan 0..r-1 for same-ring prev_idx (not only r - 1!)",
            ))
        # Must guard ring != nullptr before matching pick_rr(j) == ring!
        has_null_guard = bool(
            re.search(r"if\s*\(\s*ring\s*(?:!=\s*nullptr\s*)?\)", idx_blk)
            or re.search(r"ring\s*(?:!=\s*nullptr\s*)?&&", idx_blk)
        )
        if not has_null_guard:
            errs.append((
                "R1_HOST4_NULL_RING_GUARD_MISSING",
                "host4 idx_k prev_idx scan MUST guard `ring != nullptr` so two null rings never falsely match!",
            ))
        if not re.search(r"q4_prep_fp16_body\s*<\s*3\s*,", idx_blk):
            errs.append(("R1_HOST4_BODY3_CALL_MISSING", "host4 idx_k block missing q4_prep_fp16_body<3> call"))

    # 6. `q4_prep_fp16_window_musa_kernel` preserves X8-D <=64 VGPR sm.sv[128+...] stash
    if "sm.sv[128 +" not in win_fn.body and "sm.sv[128+" not in win_fn.body:
        errs.append(("R1_WINDOW_VGPR_STASH_REGRESSED", "window kernel lost X8-D sm.sv[128+...] VGPR stash"))

    return errs


def audit_r1_seams_static(seams_src: str) -> List[Tuple[str, str]]:
    """Static audit for `herd_q4_drw2b_prep_all` and `herd_q4_drw2b_attend_sub` in `seams_cuda.cpp`."""
    errs: List[Tuple[str, str]] = []
    sm_musa = strip_comments(preprocess_view(seams_src, MUSA_DEV_MACROS))
    sm_nonmusa = strip_comments(preprocess_view(seams_src, HOST_FALLBACK_MACROS))

    prep_fn = extract_function(sm_musa, "herd_q4_drw2b_prep_all", required=False)
    att_fn = extract_function(sm_musa, "herd_q4_drw2b_attend_sub", required=False)

    if not prep_fn:
        errs.append(("R1_DRW2B_PREP_ALL_MISSING", "herd_q4_drw2b_prep_all missing in __MUSA_BUILD__ view"))
    else:
        if 'extern "C"' not in prep_fn.header:
            errs.append(("R1_DRW2B_EXTERN_C_MISSING", 'herd_q4_drw2b_prep_all missing `extern "C"` export'))
        if 'visibility("default")' not in prep_fn.header:
            errs.append(("R1_DRW2B_VISIBILITY_MISSING", 'herd_q4_drw2b_prep_all missing `__attribute__((visibility("default")))`'))
        if not re.search(r"\bbool\s+herd_q4_drw2b_prep_all\s*\(", prep_fn.header):
            errs.append(("R1_DRW2B_PREP_RET_BAD", "herd_q4_drw2b_prep_all must return `bool`"))
        if "noexcept" not in prep_fn.header:
            errs.append(("R1_DRW2B_PREP_NOEXCEPT_MISSING", "herd_q4_drw2b_prep_all must be `noexcept`"))
        if extract_function(sm_nonmusa, "herd_q4_drw2b_prep_all", required=False) is not None:
            errs.append(("R1_DRW2B_OUTSIDE_MUSA_GUARD", "herd_q4_drw2b_prep_all leaked outside `#if defined(__MUSA_BUILD__)`"))
        for sym, code in (
            ("q4_fp16_kv_active", "R1_PREP_ALL_MISSING_FP16_GUARD"),
            ("buf_rows_", "R1_PREP_ALL_MISSING_BUF_ROWS_GUARD"),
            ("q4_prep_fp16_rows_host_musa", "R1_PREP_ALL_MISSING_HOST_PREP_CALL"),
            ("lin_mixed", "R1_PREP_ALL_MISSING_LIN_MIXED"),
        ):
            if sym not in prep_fn.body:
                errs.append((code, f"herd_q4_drw2b_prep_all missing required `{sym}`"))

    if not att_fn:
        errs.append(("R1_DRW2B_ATTEND_SUB_MISSING", "herd_q4_drw2b_attend_sub missing in __MUSA_BUILD__ view"))
    else:
        if 'extern "C"' not in att_fn.header:
            errs.append(("R1_DRW2B_EXTERN_C_MISSING", 'herd_q4_drw2b_attend_sub missing `extern "C"` export'))
        if 'visibility("default")' not in att_fn.header:
            errs.append(("R1_DRW2B_VISIBILITY_MISSING", 'herd_q4_drw2b_attend_sub missing `__attribute__((visibility("default")))`'))
        if not re.search(r"\bvoid\s+herd_q4_drw2b_attend_sub\s*\(", att_fn.header):
            errs.append(("R1_DRW2B_ATTEND_RET_BAD", "herd_q4_drw2b_attend_sub must return `void`"))
        if extract_function(sm_nonmusa, "herd_q4_drw2b_attend_sub", required=False) is not None:
            errs.append(("R1_DRW2B_OUTSIDE_MUSA_GUARD", "herd_q4_drw2b_attend_sub leaked outside `#if defined(__MUSA_BUILD__)`"))
        for sym, code in (
            ("attend_fp16_seqs_musa", "R1_ATTEND_SUB_MISSING_SEQS_CALL"),
            ("herd_imma_arm_pending_perhead128", "R1_ATTEND_SUB_MISSING_ARM_PH128"),
            ("q4apply", "R1_ATTEND_SUB_MISSING_Q4APPLY_FALLBACK"),
            ("q4project_out", "R1_ATTEND_SUB_MISSING_Q4PROJECT_OUT"),
        ):
            if sym not in att_fn.body:
                errs.append((code, f"herd_q4_drw2b_attend_sub missing required `{sym}`"))

    return errs


# =============================================================================
# Section 3: R2 & R3 256-Fiber Guarded-SMEM + TrackedRingPtr Live Harness
# =============================================================================

FIBER_HARNESS_PRELUDE = r'''
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__ __restrict

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};

static thread_local dim3 blockIdx{0, 0, 0};
static thread_local dim3 threadIdx{0, 0, 0};

struct FiberFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

static void HERD_GPU_TRAP() {
    throw FiberFailure("HERD_GPU_TRAP_TRIGGERED");
}

// IEEE-754 round-to-nearest-even FP32 -> FP16 bit-exact helper.
static inline uint16_t host_float2half_rn_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int exp = int((x >> 23) & 0xFFu) - 127;
    const uint32_t mant = x & 0x007FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) {
        if (mant != 0u) return uint16_t(sign | 0x7E00u | (mant >> 13));
        return uint16_t(sign | 0x7C00u);
    }
    if (exp > 15) return uint16_t(sign | 0x7C00u);
    if (exp < -24) return uint16_t(sign);
    if (exp < -14) {
        const uint32_t m = mant | 0x00800000u;
        const int shift = -14 - exp;
        const uint32_t half_mant = m >> (shift + 13);
        const uint32_t rem = m & ((1u << (shift + 13)) - 1u);
        const uint32_t half_bit = 1u << (shift + 12);
        const uint32_t round_up = (rem > half_bit) || (rem == half_bit && (half_mant & 1u));
        return uint16_t(sign | (half_mant + round_up));
    }
    const uint32_t h_exp = uint32_t(exp + 15) << 10;
    const uint32_t h_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    const uint32_t round_up = (rem > 0x1000u) || (rem == 0x1000u && (h_mant & 1u));
    return uint16_t(sign | (h_exp + h_mant + round_up));
}

struct __half { uint16_t bits; };
static inline __half __float2half_rn(float f) { return __half{host_float2half_rn_bits(f)}; }
static inline uint16_t __half_as_ushort(__half h) { return h.bits; }

// Note: glibc <cmath> + -lm already declares extern float rsqrtf(float) and extern void sincosf(float, float*, float*).
// Do NOT redeclare them `static inline` (conflicts on GCC 16+). Use std::sqrt in fp16_rsqrtf and link -lm for sincosf.

// ============================================================================
// 256-Fiber Cooperative Scheduler + Epoch-Tracked Guarded SMEM
// ============================================================================
struct CtaRuntime;
static thread_local CtaRuntime* g_cta = nullptr;

enum class WarpSched { Forward, Reverse, Interleaved };

struct CtaRuntime {
    static constexpr int kThreads = 256;
    static constexpr size_t kStackBytes = 64u * 1024u;
    ucontext_t main_ctx{};
    ucontext_t fib_ctx[kThreads]{};
    std::vector<uint8_t> stacks;
    bool finished[kThreads]{};
    int cur_tid = -1;
    int epoch = 1;
    int arrived_in_epoch = 0;
    int finished_count = 0;
    int total_barriers = 0;
    std::function<void()> body;
    std::exception_ptr err;

    struct SlotMeta {
        int last_write_epoch = 0;
        int last_write_tid = -1;
        int last_read_epoch = 0;
        int last_read_tid = -1;
        bool initialized = false;
    };

    float sv_data[256]{};
    SlotMeta sv_meta[256]{};
    float sw_data[8]{};
    SlotMeta sw_meta[8]{};

    CtaRuntime() : stacks(size_t(kThreads) * kStackBytes) {}

    void reset_smem() {
        epoch = 1;
        arrived_in_epoch = 0;
        finished_count = 0;
        total_barriers = 0;
        err = nullptr;
        for (int i = 0; i < 256; ++i) {
            sv_data[i] = std::numeric_limits<float>::quiet_NaN();
            sv_meta[i] = {};
        }
        for (int i = 0; i < 8; ++i) {
            sw_data[i] = std::numeric_limits<float>::quiet_NaN();
            sw_meta[i] = {};
        }
        for (int t = 0; t < kThreads; ++t) finished[t] = false;
    }

    float read_slot(const char* name, float* data, SlotMeta* meta, int cap, int idx) {
        if (idx < 0 || idx >= cap) {
            throw FiberFailure(std::string("SMEM_OOB_READ:") + name + "[" + std::to_string(idx) + "]");
        }
        auto& m = meta[idx];
        if (!m.initialized) {
            throw FiberFailure(std::string("SMEM_UNINIT_READ:") + name + "[" + std::to_string(idx) + "]");
        }
        if (m.last_write_epoch == epoch && m.last_write_tid != cur_tid) {
            throw FiberFailure(std::string("SMEM_RAW_RACE:") + name + "[" + std::to_string(idx) + "]");
        }
        m.last_read_epoch = epoch;
        m.last_read_tid = cur_tid;
        return data[idx];
    }

    void write_slot(const char* name, float* data, SlotMeta* meta, int cap, int idx, float val) {
        if (idx < 0 || idx >= cap) {
            throw FiberFailure(std::string("SMEM_OOB_WRITE:") + name + "[" + std::to_string(idx) + "]");
        }
        auto& m = meta[idx];
        if (m.last_write_epoch == epoch && m.last_write_tid != cur_tid) {
            throw FiberFailure(std::string("SMEM_WAW_RACE:") + name + "[" + std::to_string(idx) + "]");
        }
        if (m.last_read_epoch == epoch && m.last_read_tid != cur_tid) {
            throw FiberFailure(std::string("SMEM_WAR_RACE:") + name + "[" + std::to_string(idx) + "]");
        }
        m.last_write_epoch = epoch;
        m.last_write_tid = cur_tid;
        m.initialized = true;
        data[idx] = val;
    }

    void barrier() {
        ++arrived_in_epoch;
        if (swapcontext(&fib_ctx[cur_tid], &main_ctx) != 0) {
            throw FiberFailure("swapcontext_failed_at_barrier");
        }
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

    void run(dim3 bidx, WarpSched sched, std::function<void()> fn) {
        reset_smem();
        blockIdx = bidx;
        body = std::move(fn);
        g_cta = this;
        for (int t = 0; t < kThreads; ++t) {
            if (getcontext(&fib_ctx[t]) != 0) throw FiberFailure("getcontext_failed");
            fib_ctx[t].uc_stack.ss_sp = stacks.data() + size_t(t) * kStackBytes;
            fib_ctx[t].uc_stack.ss_size = kStackBytes;
            fib_ctx[t].uc_link = nullptr;
            makecontext(&fib_ctx[t], fiber_trampoline, 0);
        }
        std::array<int, kThreads> order{};
        if (sched == WarpSched::Forward) {
            for (int t = 0; t < kThreads; ++t) order[t] = t;
        } else if (sched == WarpSched::Reverse) {
            int p = 0;
            for (int w = 7; w >= 0; --w)
                for (int l = 31; l >= 0; --l) order[p++] = w * 32 + l;
        } else {
            int p = 0;
            for (int w = 1; w < 8; w += 2)
                for (int l = 0; l < 32; ++l) order[p++] = w * 32 + l;
            for (int w = 6; w >= 0; w -= 2)
                for (int l = 31; l >= 0; --l) order[p++] = w * 32 + l;
        }
        while (finished_count < kThreads) {
            arrived_in_epoch = 0;
            for (int t : order) {
                if (finished[t]) continue;
                cur_tid = t;
                threadIdx = dim3(unsigned(t), 0, 0);
                if (swapcontext(&main_ctx, &fib_ctx[t]) != 0) {
                    throw FiberFailure("swapcontext_failed_to_fiber");
                }
                if (err) {
                    auto e = err;
                    g_cta = nullptr;
                    std::rethrow_exception(e);
                }
            }
            if (finished_count == kThreads) break;
            if (arrived_in_epoch + finished_count == kThreads && finished_count > 0 && arrived_in_epoch > 0) {
                g_cta = nullptr;
                throw FiberFailure("DIVERGENT_BARRIER_SOME_EXITED_EARLY");
            }
            if (arrived_in_epoch != kThreads) {
                g_cta = nullptr;
                throw FiberFailure("DIVERGENT_BARRIER_INCOMPLETE_ARRIVAL");
            }
            ++total_barriers;
            ++epoch;
        }
        g_cta = nullptr;
    }
};

static inline void __syncthreads() { g_cta->barrier(); }

struct TrackedFloatPtr {
    const char* name;
    float* data;
    CtaRuntime::SlotMeta* meta;
    int cap;
    int base;
    float operator[](int i) const { return g_cta->read_slot(name, data, meta, cap, base + i); }
};

struct TrackedFloatRef {
    const char* name;
    float* data;
    CtaRuntime::SlotMeta* meta;
    int cap;
    int idx;
    operator float() const { return g_cta->read_slot(name, data, meta, cap, idx); }
    TrackedFloatRef& operator=(float v) {
        g_cta->write_slot(name, data, meta, cap, idx, v);
        return *this;
    }
    TrackedFloatPtr operator&() const { return TrackedFloatPtr{name, data, meta, cap, idx}; }
};

template <int N>
struct TrackedSmemFloatArr {
    const char* name;
    float* data;
    CtaRuntime::SlotMeta* meta;
    TrackedFloatRef operator[](int idx) { return TrackedFloatRef{name, data, meta, N, idx}; }
};

struct Q4PrepFp16Smem {
    TrackedSmemFloatArr<256> sv;
    TrackedSmemFloatArr<8> sw_r;
    static Q4PrepFp16Smem bind() {
        return Q4PrepFp16Smem{
            TrackedSmemFloatArr<256>{"sv", g_cta->sv_data, g_cta->sv_meta},
            TrackedSmemFloatArr<8>{"sw_r", g_cta->sw_data, g_cta->sw_meta},
        };
    }
};

// TrackedRingPtr: wraps `float* idx_raw_ring` so R3 can strictly forbid reading ring slots
// that belong to `pk >= p0_idx` inside window pooling (catching M04 with 0 false negatives!).
struct RingReadGuard {
    bool active = false;
    const float* ring_base = nullptr;
    long long forbid_min_pos = -1; // forbid reading ring slot `(pos & 31)` for pos in [forbid_min_pos, forbid_max_pos]
    long long forbid_max_pos = -1;
    long long active_target_pos = -1;
    int illegal_reads = 0;
    int legal_reads = 0;
};
static thread_local RingReadGuard g_ring_guard;

struct TrackedRingElem {
    float* p;
    size_t elem_off;
    operator float() const {
        if (g_ring_guard.active && g_ring_guard.ring_base != nullptr) {
            const long long ring_slot = static_cast<long long>((elem_off / 128u) & 31u);
            for (long long pos = g_ring_guard.forbid_min_pos; pos <= g_ring_guard.forbid_max_pos; ++pos) {
                if ((pos & 31) == ring_slot) {
                    ++g_ring_guard.illegal_reads;
                    throw FiberFailure("WINDOW_READ_RING_INSTEAD_OF_KRAW_FOR_PK_GE_P0");
                }
            }
            ++g_ring_guard.legal_reads;
        }
        return *p;
    }
    TrackedRingElem& operator=(float v) {
        *p = v;
        return *this;
    }
};

struct TrackedRingPtr {
    float* base = nullptr;
    size_t off = 0;
    TrackedRingPtr() = default;
    TrackedRingPtr(std::nullptr_t) : base(nullptr), off(0) {}
    TrackedRingPtr(float* p, size_t o = 0) : base(p), off(o) {}
    explicit operator bool() const { return base != nullptr; }
    bool operator==(std::nullptr_t) const { return base == nullptr; }
    bool operator!=(std::nullptr_t) const { return base != nullptr; }
    bool operator==(const TrackedRingPtr& o) const { return base == o.base && off == o.off; }
    bool operator!=(const TrackedRingPtr& o) const { return !(*this == o); }
    TrackedRingPtr operator+(size_t delta) const { return TrackedRingPtr(base, off + delta); }
    TrackedRingElem operator[](size_t i) const { return TrackedRingElem{base + off + i, off + i}; }
    operator const float*() const {
        // Only used by ternary `(cond) ? raw_ptr : (ring + off)` -> intercept here too!
        if (g_ring_guard.active && base != nullptr && base == g_ring_guard.ring_base) {
            const long long ring_slot = static_cast<long long>((off / 128u) & 31u);
            for (long long pos = g_ring_guard.forbid_min_pos; pos <= g_ring_guard.forbid_max_pos; ++pos) {
                if ((pos & 31) == ring_slot) {
                    ++g_ring_guard.illegal_reads;
                    throw FiberFailure("WINDOW_READ_RING_INSTEAD_OF_KRAW_FOR_PK_GE_P0");
                }
            }
            ++g_ring_guard.legal_reads;
        }
        return base + off;
    }
};

// Page-aligned MMU-guarded read-only float buffer (PROT_NONE tail page catches OOB reads via SIGSEGV!)
struct GuardedRoFloats {
    void* map_base = nullptr;
    size_t map_bytes = 0;
    float* ptr = nullptr;
    size_t count = 0;

    explicit GuardedRoFloats(const std::vector<float>& src) : count(src.size()) {
        const size_t pg = size_t(sysconf(_SC_PAGESIZE));
        const size_t data_b = src.size() * sizeof(float);
        const size_t data_pages = (data_b + pg - 1u) / pg;
        const size_t usable_b = std::max<size_t>(1u, data_pages) * pg;
        map_bytes = usable_b + pg;
        map_base = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (map_base == MAP_FAILED) throw std::runtime_error("mmap failed");
        // Place data right up against the PROT_NONE guard page!
        uint8_t* dst = static_cast<uint8_t*>(map_base) + usable_b - data_b;
        if (data_b > 0) std::memcpy(dst, src.data(), data_b);
        ptr = reinterpret_cast<float*>(dst);
        if (mprotect(static_cast<uint8_t*>(map_base) + usable_b, pg, PROT_NONE) != 0)
            throw std::runtime_error("mprotect PROT_NONE failed");
        if (mprotect(map_base, usable_b, PROT_READ) != 0)
            throw std::runtime_error("mprotect PROT_READ failed");
    }
    ~GuardedRoFloats() {
        if (map_base && map_base != MAP_FAILED) munmap(map_base, map_bytes);
    }
    GuardedRoFloats(const GuardedRoFloats&) = delete;
    GuardedRoFloats& operator=(const GuardedRoFloats&) = delete;
};

static inline float fp16_rsqrtf(float x) { return 1.0f / std::sqrt(x); }
static inline float fp16_pow_pos_int(float base, int j) {
    return (j == 0) ? 1.0f : ((base > 0.0f) ? std::pow(base, float(j)) : 0.0f);
}
static inline int fp16_fresh_tid() { return int(threadIdx.x); }

static inline float fp16_reduce32_sum(TrackedFloatPtr p32) {
    auto g4 = [&p32](int j) -> float {
        return (p32[j] + p32[j + 16]) + (p32[j + 8] + p32[j + 24]);
    };
    const float even = (g4(0) + g4(4)) + (g4(2) + g4(6));
    const float odd = (g4(1) + g4(5)) + (g4(3) + g4(7));
    return even + odd;
}

constexpr int kHeadDim = 256;
constexpr int kIdxDim = 128;
constexpr int kIdxRing = 32;

struct Fp16RowCaches {
    static constexpr int kMax = 32;
    uint16_t* ptr[kMax] = {};
};
struct Fp16IdxRowPtrs {
    static constexpr int kMax = 32;
    float* raw_ring[kMax] = {};
    float* pool[kMax] = {};
};
using hipStream_t = void*;
static inline hipStream_t fp16_stream(void* s) { return s; }
static inline bool fp16_heads_is_half(int nh, int nkv, const char*) {
    if (nh == 8 && nkv == 1) return true;
    if (nh == 16 && nkv == 2) return false;
    throw std::runtime_error("unexpected head geometry");
}
static inline void fp16_check(const char*) {}
static thread_local CtaRuntime* g_host_rt = nullptr;
static thread_local WarpSched g_host_sched = WarpSched::Reverse;
static thread_local int g_host_launch_count = 0;

template <int N_HEAD, int N_KV, class KernelFn>
static void dispatch_host4_reverse_ctas(dim3 grid, dim3, size_t, hipStream_t, KernelFn&& call_one) {
    ++g_host_launch_count;
    // ADVERSARIAL REVERSE CTA ORDER within every chunk: r = chunk - 1 .. 0, blk = n_ctas - 1 .. 0!
    for (int r = int(grid.y) - 1; r >= 0; --r) {
        for (int blk = int(grid.x) - 1; blk >= 0; --blk) {
            g_host_rt->run(dim3(unsigned(blk), unsigned(r), 0), g_host_sched, call_one);
        }
    }
}
'''


def _instrument_hip_prep_for_fiber(hip_src: str) -> str:
    """Extract REAL prep body + 3 prep kernels + REAL `q4_prep_fp16_rows_host_musa` for 256-fiber execution."""
    clean = strip_comments(preprocess_view(hip_src, HOST_FALLBACK_MACROS))
    body_fn = extract_function(clean, "q4_prep_fp16_body", required=True)
    single_fn = extract_function(clean, "q4_prep_fp16_musa_kernel", required=True)
    win_fn = extract_function(clean, "q4_prep_fp16_window_musa_kernel", required=True)
    host4_fn = extract_function(clean, "q4_prep_fp16_rows_host4_musa_kernel", required=True)
    host_fn = extract_function(clean, "q4_prep_fp16_rows_host_musa", required=True)
    assert body_fn and single_fn and win_fn and host4_fn and host_fn

    def rewrite_kernel(code: str) -> str:
        code = re.sub(r"__shared__\s+Q4PrepFp16Smem\s+sm\s*;", "Q4PrepFp16Smem sm = Q4PrepFp16Smem::bind();", code)
        code = re.sub(r"\bfloat\s*\*\s*(?:__restrict__\s*)?idx_raw_ring\b", "TrackedRingPtr idx_raw_ring", code)
        code = re.sub(r"\bfloat\s*\*\s*(rr[0-3])\b", r"TrackedRingPtr \1", code)
        code = re.sub(r"\bfloat\s*\*\s*ring\s*=", "TrackedRingPtr ring =", code)
        code = re.sub(r"->\s*float\s*\*\s*\{\s*switch\s*\(\s*idx\s*\)\s*\{\s*case\s+0:\s*return\s+rr0;",
                      "-> TrackedRingPtr { switch (idx) { case 0: return rr0;", code)
        return code

    # Rewrite REAL `q4_prep_fp16_rows_host_musa` kernel launches `kernel<H,KV><<<grid,block,0,st>>>(args);`
    # into our 256-fiber reverse-CTA dispatcher so we test the REAL host chunking & offset math too!
    host_code = host_fn.full
    launch_pat = re.compile(
        r"q4_prep_fp16_rows_host4_musa_kernel\s*<\s*(\d+)\s*,\s*(\d+)\s*>\s*<<<([^>]+)>>>\s*\(",
        re.DOTALL,
    )
    while True:
        m = launch_pat.search(host_code)
        if not m:
            break
        nh_s, nkv_s, cfg_s = m.group(1), m.group(2), m.group(3)
        lp = m.end() - 1
        rp = find_matching(host_code, lp, "(", ")")
        assert rp > lp, "Unbalanced kernel launch args in q4_prep_fp16_rows_host_musa"
        args_s = host_code[lp + 1 : rp]
        repl = (
            f"dispatch_host4_reverse_ctas<{nh_s}, {nkv_s}>({cfg_s}, [&]() {{ "
            f"q4_prep_fp16_rows_host4_musa_kernel<{nh_s}, {nkv_s}>({args_s}); }})"
        )
        host_code = host_code[: m.start()] + repl + host_code[rp + 1 :]

    chunks_code = (
        rewrite_kernel(body_fn.full)
        + "\n\n"
        + rewrite_kernel(single_fn.full)
        + "\n\n"
        + rewrite_kernel(win_fn.full)
        + "\n\n"
        + rewrite_kernel(host4_fn.full)
        + "\n\n"
        + host_code
        + "\n"
    )
    return chunks_code


R2_R3_CPP_MAIN = r'''
// Independent serial scalar reference for a single row (strict sequential execution: hits first, then subs!)
struct RefRowState {
    std::vector<uint16_t> k_fp16;
    std::vector<uint16_t> v_fp16;
    std::vector<float> idx_raw_ring;
    std::vector<float> idx_pool;
};

static void ref_apply_one_row(
    int n_head, int n_kv,
    const float* qg_row, const float* kraw_row, const float* vraw_row,
    const float* q_norm, const float* k_norm,
    float* q_out_row,
    RefRowState& st,
    const float* idx_kraw_row, const float* idx_k_norm,
    int idx_block, int n_rot, float theta_scale, float eps,
    long long target_pos, long long turn_pos,
    const float* idx_qraw_row, const float* idx_q_norm, float* idx_q_out_row, int idx_heads,
    bool has_idx_ring) {
    // 1. Q norm + RoPE (matches fp16_reduce32_sum exact tree order!)
    auto reduce32_ref = [](const float* p32) -> float {
        auto g4 = [p32](int j) -> float {
            return (p32[j] + p32[j + 16]) + (p32[j + 8] + p32[j + 24]);
        };
        const float even = (g4(0) + g4(4)) + (g4(2) + g4(6));
        const float odd = (g4(1) + g4(5)) + (g4(3) + g4(7));
        return even + odd;
    };
    for (int h = 0; h < n_head; ++h) {
        const float* xr = qg_row + size_t(h) * 512u;
        float sq[256];
        for (int i = 0; i < 256; ++i) sq[i] = xr[i] * xr[i];
        float sw[8];
        for (int w = 0; w < 8; ++w) sw[w] = reduce32_ref(sq + w * 32);
        const float ss = ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
        const float scale = fp16_rsqrtf(ss * (1.0f / 256.0f) + eps);
        const int half = n_rot >> 1;
        for (int i = 0; i < 256; ++i) {
            float val;
            if (i >= n_rot) {
                val = q_norm ? (xr[i] * scale * q_norm[i]) : (xr[i] * scale);
            } else {
                const int j = (i < half) ? i : (i - half);
                const float theta = float(turn_pos) * fp16_pow_pos_int(theta_scale, j);
                const float x0 = q_norm ? (xr[j] * scale * q_norm[j]) : (xr[j] * scale);
                const float x1 = q_norm ? (xr[j + half] * scale * q_norm[j + half]) : (xr[j + half] * scale);
                float s, c;
                sincosf(theta, &s, &c);
                val = (i < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            }
            q_out_row[size_t(h) * 256u + size_t(i)] = val;
        }
    }
    // 2. K/V FP16 store
    for (int kvh = 0; kvh < n_kv; ++kvh) {
        const float* xr = kraw_row + size_t(kvh) * 256u;
        float sq[256];
        for (int i = 0; i < 256; ++i) sq[i] = xr[i] * xr[i];
        float sw[8];
        for (int w = 0; w < 8; ++w) sw[w] = reduce32_ref(sq + w * 32);
        const float ss = ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
        const float scale = fp16_rsqrtf(ss * (1.0f / 256.0f) + eps);
        const int half = n_rot >> 1;
        for (int i = 0; i < 256; ++i) {
            float val;
            if (i >= n_rot) {
                val = k_norm ? (xr[i] * scale * k_norm[i]) : (xr[i] * scale);
            } else {
                const int j = (i < half) ? i : (i - half);
                const float theta = float(turn_pos) * fp16_pow_pos_int(theta_scale, j);
                const float x0 = k_norm ? (xr[j] * scale * k_norm[j]) : (xr[j] * scale);
                const float x1 = k_norm ? (xr[j + half] * scale * k_norm[j + half]) : (xr[j + half] * scale);
                float s, c;
                sincosf(theta, &s, &c);
                val = (i < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            }
            st.k_fp16[(size_t(target_pos) * size_t(n_kv) + size_t(kvh)) * 256u + size_t(i)] =
                host_float2half_rn_bits(val);
            st.v_fp16[(size_t(target_pos) * size_t(n_kv) + size_t(kvh)) * 256u + size_t(i)] =
                host_float2half_rn_bits(vraw_row[size_t(kvh) * 256u + size_t(i)]);
        }
    }
    // 3. idx_k pool + ring update (strictly sequential!)
    if (has_idx_ring && idx_kraw_row && idx_block > 0) {
        if (target_pos % idx_block == idx_block - 1) {
            float mv[128], sq[128], nv[128];
            for (int i = 0; i < 128; ++i) {
                float sum = 0.0f;
                for (int k = 0; k < idx_block; ++k) {
                    const long long pk = target_pos - (idx_block - 1 - k);
                    const float* src = (pk == target_pos)
                        ? idx_kraw_row
                        : (st.idx_raw_ring.data() + size_t(pk & (kIdxRing - 1)) * 128u);
                    sum += src[i];
                }
                mv[i] = sum * (1.0f / float(idx_block));
                sq[i] = mv[i] * mv[i];
            }
            float sw[4];
            for (int w = 0; w < 4; ++w) sw[w] = reduce32_ref(sq + w * 32);
            const float total_ss = (sw[0] + sw[1]) + (sw[2] + sw[3]);
            const float inv = fp16_rsqrtf(total_ss * (1.0f / 128.0f) + eps);
            for (int i = 0; i < 128; ++i) nv[i] = mv[i] * inv * (idx_k_norm ? idx_k_norm[i] : 1.0f);
            const long long b = target_pos / idx_block;
            float* dst_pool = st.idx_pool.data() + size_t(b) * 128u;
            const int half = n_rot >> 1;
            const long long turn_first = turn_pos - (idx_block - 1);
            for (int i = 0; i < half; ++i) {
                const float theta = float(turn_first) * fp16_pow_pos_int(theta_scale, i);
                float s, c;
                sincosf(theta, &s, &c);
                dst_pool[i] = nv[i] * c - nv[i + half] * s;
                dst_pool[i + half] = nv[i] * s + nv[i + half] * c;
            }
            for (int i = n_rot; i < 128; ++i) dst_pool[i] = nv[i];
        }
        for (int i = 0; i < 128; ++i) {
            st.idx_raw_ring[size_t(target_pos & (kIdxRing - 1)) * 128u + size_t(i)] = idx_kraw_row[i];
        }
    }
    // 4. idx_q norm + RoPE
    if (idx_qraw_row && idx_q_out_row && idx_heads > 0) {
        const int rot_eff = std::min(n_rot, 128);
        const int half = rot_eff >> 1;
        for (int h = 0; h < idx_heads; ++h) {
            const float* xr = idx_qraw_row + size_t(h) * 128u;
            float sq[128];
            for (int i = 0; i < 128; ++i) sq[i] = xr[i] * xr[i];
            float sw[4];
            for (int w = 0; w < 4; ++w) sw[w] = reduce32_ref(sq + w * 32);
            const float ss = (sw[0] + sw[1]) + (sw[2] + sw[3]);
            const float scale = fp16_rsqrtf(ss * (1.0f / 128.0f) + eps);
            for (int i = 0; i < 128; ++i) {
                float val;
                if (i >= rot_eff) {
                    val = idx_q_norm ? (xr[i] * scale * idx_q_norm[i]) : (xr[i] * scale);
                } else {
                    const int j = (i < half) ? i : (i - half);
                    const float theta = float(turn_pos) * fp16_pow_pos_int(theta_scale, j);
                    const float x0 = idx_q_norm ? (xr[j] * scale * idx_q_norm[j]) : (xr[j] * scale);
                    const float x1 = idx_q_norm ? (xr[j + half] * scale * idx_q_norm[j + half]) : (xr[j + half] * scale);
                    float s, c;
                    sincosf(theta, &s, &c);
                    val = (i < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
                }
                idx_q_out_row[size_t(h) * 128u + size_t(i)] = val;
            }
        }
    }
}

static float det_val(uint32_t seed, size_t idx) {
    uint32_t h = seed ^ uint32_t(idx * 2654435761u);
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    return (float(int32_t(h & 0xFFFFu) - 32768) / 16384.0f) * 1.37f + 0.03125f;
}

static void assert_bit_eq_f(const std::vector<float>& got, const std::vector<float>& ref,
                            const char* tag, const char* what) {
    if (got.size() != ref.size()) {
        std::fprintf(stderr, "FAIL [%s] %s size mismatch %zu vs %zu\n", tag, what, got.size(), ref.size());
        std::exit(2);
    }
    for (size_t i = 0; i < ref.size(); ++i) {
        if (std::memcmp(&got[i], &ref[i], sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL [%s] %s 0-ULP MISMATCH at idx=%zu got=%.9g want=%.9g\n",
                         tag, what, i, double(got[i]), double(ref[i]));
            std::exit(2);
        }
    }
}

static void assert_bit_eq_u16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref,
                              const char* tag, const char* what) {
    if (got.size() != ref.size()) {
        std::fprintf(stderr, "FAIL [%s] %s size mismatch\n", tag, what);
        std::exit(2);
    }
    for (size_t i = 0; i < ref.size(); ++i) {
        if (got[i] != ref[i]) {
            std::fprintf(stderr, "FAIL [%s] %s MISMATCH at idx=%zu got=0x%04x want=0x%04x\n",
                         tag, what, i, unsigned(got[i]), unsigned(ref[i]));
            std::exit(2);
        }
    }
}

struct Host4Case {
    const char* name;
    int n_head;
    int n_kv;
    int idx_block;
    int n_rot;
    int idx_heads;
    bool use_norms;
    WarpSched sched;
    struct RowSpec { int seq; long long pos; long long turn; bool null_ring; };
    std::vector<RowSpec> rows;
};

static void run_host4_case(CtaRuntime& rt, const Host4Case& tc, uint32_t seed) {
    const int R = int(tc.rows.size());
    int n_seq = 0;
    long long max_pos = 0;
    for (const auto& rs : tc.rows) {
        n_seq = std::max(n_seq, rs.seq + 1);
        max_pos = std::max(max_pos, rs.pos);
    }
    const size_t kv_cap_pos = size_t(max_pos + 6);
    const size_t pool_blocks = size_t((max_pos + 8) / std::max(1, tc.idx_block) + 4);
    const float eps = 1e-6f;
    const float theta_scale = 0.873f;

    // Input buffers wrapped in PROT_NONE tail-guarded read-only pages!
    std::vector<float> v_qg(size_t(R) * size_t(tc.n_head) * 512u);
    std::vector<float> v_kraw(size_t(R) * size_t(tc.n_kv) * 256u);
    std::vector<float> v_vraw(size_t(R) * size_t(tc.n_kv) * 256u);
    std::vector<float> v_qnorm(256u), v_knorm(256u), v_iknorm(128u), v_iqnorm(128u);
    std::vector<float> v_ikraw(size_t(R) * 128u);
    std::vector<float> v_iqraw(size_t(R) * size_t(std::max(1, tc.idx_heads)) * 128u);

    for (size_t i = 0; i < v_qg.size(); ++i) v_qg[i] = det_val(seed + 1, i);
    for (size_t i = 0; i < v_kraw.size(); ++i) v_kraw[i] = det_val(seed + 2, i);
    for (size_t i = 0; i < v_vraw.size(); ++i) v_vraw[i] = det_val(seed + 3, i);
    for (size_t i = 0; i < 256u; ++i) {
        v_qnorm[i] = 0.7f + 0.3f * det_val(seed + 4, i);
        v_knorm[i] = 0.8f + 0.25f * det_val(seed + 5, i);
    }
    for (size_t i = 0; i < 128u; ++i) {
        v_iknorm[i] = 0.9f + 0.2f * det_val(seed + 6, i);
        v_iqnorm[i] = 1.1f + 0.15f * det_val(seed + 7, i);
    }
    for (size_t i = 0; i < v_ikraw.size(); ++i) v_ikraw[i] = det_val(seed + 8, i) * 2.5f;
    for (size_t i = 0; i < v_iqraw.size(); ++i) v_iqraw[i] = det_val(seed + 9, i) * 1.8f;

    GuardedRoFloats ro_qg(v_qg), ro_kraw(v_kraw), ro_vraw(v_vraw);
    GuardedRoFloats ro_qn(v_qnorm), ro_kn(v_knorm), ro_ikn(v_iknorm), ro_iqn(v_iqnorm);
    GuardedRoFloats ro_ikraw(v_ikraw), ro_iqraw(v_iqraw);

    std::vector<long long> at(size_t(R) * 2u);
    for (int r = 0; r < R; ++r) {
        at[2 * r] = tc.rows[r].pos;
        at[2 * r + 1] = tc.rows[r].turn;
    }

    // Per-seq state: pre-fill idx_raw_ring with valid history, AND POISON the incoming row slots!
    std::vector<RefRowState> got_seq(static_cast<size_t>(n_seq));
    std::vector<RefRowState> ref_seq;
    constexpr float kPoolSentinel = -777.125f;
    constexpr uint16_t kKvSentinel = 0x5A3Cu;
    for (int s = 0; s < n_seq; ++s) {
        got_seq[s].k_fp16.assign(kv_cap_pos * size_t(tc.n_kv) * 256u, kKvSentinel);
        got_seq[s].v_fp16.assign(kv_cap_pos * size_t(tc.n_kv) * 256u, kKvSentinel);
        got_seq[s].idx_raw_ring.resize(size_t(kIdxRing) * 128u);
        for (size_t i = 0; i < got_seq[s].idx_raw_ring.size(); ++i)
            got_seq[s].idx_raw_ring[i] = det_val(seed + 100u + uint32_t(s) * 17u, i);
        got_seq[s].idx_pool.assign(pool_blocks * 128u, kPoolSentinel);
    }
    // POISON every incoming row's ring slot before execution: if a reverse-scheduled sub row reads
    // ring[hit_pos & 31] before hit writes it, it gets POISON (-9876.5f) instead of hit's idx_kraw!
    for (int r = 0; r < R; ++r) {
        const auto& rs = tc.rows[r];
        if (!rs.null_ring) {
            const size_t slot = size_t(rs.pos & (kIdxRing - 1)) * 128u;
            for (size_t i = 0; i < 128u; ++i) {
                got_seq[rs.seq].idx_raw_ring[slot + i] = -9876.5f - float(r * 13 + int(i));
            }
        }
    }
    ref_seq = got_seq;

    constexpr size_t kTailGuard = 64u;
    constexpr float kOutSentinel = 333.625f;
    std::vector<float> got_q(size_t(R) * size_t(tc.n_head) * 256u + kTailGuard, kOutSentinel);
    std::vector<float> ref_q = got_q;
    std::vector<float> got_iq(size_t(R) * size_t(std::max(1, tc.idx_heads)) * 128u + kTailGuard, kOutSentinel);
    std::vector<float> ref_iq = got_iq;

    // 1. Run independent serial reference in forward logical order (hits committed before subs!).
    for (int r = 0; r < R; ++r) {
        const auto& rs = tc.rows[r];
        ref_apply_one_row(
            tc.n_head, tc.n_kv,
            ro_qg.ptr + size_t(r) * size_t(tc.n_head) * 512u,
            ro_kraw.ptr + size_t(r) * size_t(tc.n_kv) * 256u,
            ro_vraw.ptr + size_t(r) * size_t(tc.n_kv) * 256u,
            tc.use_norms ? ro_qn.ptr : nullptr,
            tc.use_norms ? ro_kn.ptr : nullptr,
            ref_q.data() + size_t(r) * size_t(tc.n_head) * 256u,
            ref_seq[rs.seq],
            (tc.idx_block > 0) ? (ro_ikraw.ptr + size_t(r) * 128u) : nullptr,
            tc.use_norms ? ro_ikn.ptr : nullptr,
            tc.idx_block, tc.n_rot, theta_scale, eps,
            rs.pos, rs.turn,
            (tc.idx_heads > 0) ? (ro_iqraw.ptr + size_t(r) * size_t(tc.idx_heads) * 128u) : nullptr,
            tc.use_norms ? ro_iqn.ptr : nullptr,
            (tc.idx_heads > 0) ? (ref_iq.data() + size_t(r) * size_t(tc.idx_heads) * 128u) : nullptr,
            tc.idx_heads,
            !rs.null_ring);
    }

    // 2. Call REAL extracted `q4_prep_fp16_rows_host_musa(...)` -> dispatches REAL chunking +
    //    REAL `q4_prep_fp16_rows_host4_musa_kernel` with ADVERSARIAL REVERSE `r = chunk - 1 .. 0` CTAs!
    const bool has_idx_k = (tc.idx_block > 0);
    const bool has_idx_q = (tc.idx_heads > 0);
    Fp16RowCaches kc{}, vc{};
    Fp16IdxRowPtrs idx_rows{};
    for (int r = 0; r < R; ++r) {
        const auto& rs = tc.rows[r];
        kc.ptr[r] = got_seq[rs.seq].k_fp16.data();
        vc.ptr[r] = got_seq[rs.seq].v_fp16.data();
        if (!rs.null_ring) {
            idx_rows.raw_ring[r] = got_seq[rs.seq].idx_raw_ring.data();
            idx_rows.pool[r] = got_seq[rs.seq].idx_pool.data();
        }
    }
    g_host_rt = &rt;
    g_host_sched = tc.sched;
    g_host_launch_count = 0;
    q4_prep_fp16_rows_host_musa(
        ro_qg.ptr, ro_kraw.ptr, ro_vraw.ptr,
        tc.use_norms ? ro_qn.ptr : nullptr,
        tc.use_norms ? ro_kn.ptr : nullptr,
        got_q.data(), kc, vc,
        has_idx_k ? ro_ikraw.ptr : nullptr,
        tc.use_norms ? ro_ikn.ptr : nullptr,
        idx_rows, tc.idx_block, tc.n_rot, theta_scale, eps,
        R, at.data(), nullptr, tc.n_head, tc.n_kv,
        has_idx_q ? ro_iqraw.ptr : nullptr,
        tc.use_norms ? ro_iqn.ptr : nullptr,
        has_idx_q ? got_iq.data() : nullptr,
        has_idx_q ? tc.idx_heads : 0);
    g_host_rt = nullptr;
    if (g_host_launch_count < 1) {
        std::fprintf(stderr, "FAIL [%s] host wrapper emitted 0 kernel launches\n", tc.name);
        std::exit(2);
    }

    // 3. Bit-exact 0-ULP verification on all outputs + tail sentinels
    assert_bit_eq_f(got_q, ref_q, tc.name, "q_out");
    if (has_idx_q) assert_bit_eq_f(got_iq, ref_iq, tc.name, "idx_q_out");
    for (int s = 0; s < n_seq; ++s) {
        assert_bit_eq_u16(got_seq[s].k_fp16, ref_seq[s].k_fp16, tc.name, "k_fp16");
        assert_bit_eq_u16(got_seq[s].v_fp16, ref_seq[s].v_fp16, tc.name, "v_fp16");
        assert_bit_eq_f(got_seq[s].idx_raw_ring, ref_seq[s].idx_raw_ring, tc.name, "idx_raw_ring");
        assert_bit_eq_f(got_seq[s].idx_pool, ref_seq[s].idx_pool, tc.name, "idx_pool");
    }
}

struct WindowCase {
    const char* name;
    int n_head;
    int n_kv;
    int rows;
    long long pos;
    long long turn0;
    int idx_block;
    int idx_heads;
    bool use_at;
    bool last_only;
    WarpSched sched;
};

static void run_window_case(CtaRuntime& rt, const WindowCase& tc, uint32_t seed) {
    const int R = tc.rows;
    const size_t kv_cap_pos = size_t(tc.pos + R + 6);
    const size_t pool_blocks = size_t((tc.pos + R + 8) / std::max(1, tc.idx_block) + 4);
    const float eps = 1e-6f;
    const float theta_scale = 0.873f;

    std::vector<float> v_qg(size_t(R) * size_t(tc.n_head) * 512u);
    std::vector<float> v_kraw(size_t(R) * size_t(tc.n_kv) * 256u);
    std::vector<float> v_vraw(size_t(R) * size_t(tc.n_kv) * 256u);
    std::vector<float> v_qnorm(256u), v_knorm(256u), v_iknorm(128u), v_iqnorm(128u);
    std::vector<float> v_ikraw(size_t(R) * 128u);
    std::vector<float> v_iqraw(size_t(R) * size_t(std::max(1, tc.idx_heads)) * 128u);

    for (size_t i = 0; i < v_qg.size(); ++i) v_qg[i] = det_val(seed + 11, i);
    for (size_t i = 0; i < v_kraw.size(); ++i) v_kraw[i] = det_val(seed + 12, i);
    for (size_t i = 0; i < v_vraw.size(); ++i) v_vraw[i] = det_val(seed + 13, i);
    for (size_t i = 0; i < 256u; ++i) { v_qnorm[i] = 0.75f + 0.2f * det_val(seed + 14, i); v_knorm[i] = 0.85f + 0.2f * det_val(seed + 15, i); }
    for (size_t i = 0; i < 128u; ++i) { v_iknorm[i] = 0.95f + 0.15f * det_val(seed + 16, i); v_iqnorm[i] = 1.05f + 0.15f * det_val(seed + 17, i); }
    for (size_t i = 0; i < v_ikraw.size(); ++i) v_ikraw[i] = det_val(seed + 18, i) * 2.2f;
    for (size_t i = 0; i < v_iqraw.size(); ++i) v_iqraw[i] = det_val(seed + 19, i) * 1.6f;

    GuardedRoFloats ro_qg(v_qg), ro_kraw(v_kraw), ro_vraw(v_vraw);
    GuardedRoFloats ro_qn(v_qnorm), ro_kn(v_knorm), ro_ikn(v_iknorm), ro_iqn(v_iqnorm);
    GuardedRoFloats ro_ikraw(v_ikraw), ro_iqraw(v_iqraw);

    std::vector<long long> at(size_t(R) * 2u);
    for (int t = 0; t < R; ++t) {
        at[2 * t] = tc.pos + t;
        at[2 * t + 1] = tc.turn0 + t;
    }

    RefRowState got_st, ref_st;
    got_st.k_fp16.assign(kv_cap_pos * size_t(tc.n_kv) * 256u, 0x5A3Cu);
    got_st.v_fp16.assign(kv_cap_pos * size_t(tc.n_kv) * 256u, 0x5A3Cu);
    got_st.idx_raw_ring.resize(size_t(kIdxRing) * 128u);
    for (size_t i = 0; i < got_st.idx_raw_ring.size(); ++i) got_st.idx_raw_ring[i] = det_val(seed + 200u, i);
    got_st.idx_pool.assign(pool_blocks * 128u, -555.25f);
    ref_st = got_st;

    constexpr size_t kTailGuard = 64u;
    std::vector<float> got_q(size_t(R) * size_t(tc.n_head) * 256u + kTailGuard, 222.5f);
    std::vector<float> ref_q = got_q;
    const int iq_out_rows = tc.last_only ? 1 : R;
    std::vector<float> got_iq(size_t(iq_out_rows) * size_t(std::max(1, tc.idx_heads)) * 128u + kTailGuard, 222.5f);
    std::vector<float> ref_iq = got_iq;

    for (int t = 0; t < R; ++t) {
        const bool write_iq = (tc.idx_heads > 0) && (!tc.last_only || t == R - 1);
        float* iq_dst = write_iq
            ? (tc.last_only ? ref_iq.data() : (ref_iq.data() + size_t(t) * size_t(tc.idx_heads) * 128u))
            : nullptr;
        ref_apply_one_row(
            tc.n_head, tc.n_kv,
            ro_qg.ptr + size_t(t) * size_t(tc.n_head) * 512u,
            ro_kraw.ptr + size_t(t) * size_t(tc.n_kv) * 256u,
            ro_vraw.ptr + size_t(t) * size_t(tc.n_kv) * 256u,
            ro_qn.ptr, ro_kn.ptr,
            ref_q.data() + size_t(t) * size_t(tc.n_head) * 256u,
            ref_st,
            (tc.idx_block > 0) ? (ro_ikraw.ptr + size_t(t) * 128u) : nullptr,
            ro_ikn.ptr, tc.idx_block, 128, theta_scale, eps,
            tc.pos + t, tc.turn0 + t,
            write_iq ? (ro_iqraw.ptr + size_t(t) * size_t(tc.idx_heads) * 128u) : nullptr,
            ro_iqn.ptr, iq_dst, write_iq ? tc.idx_heads : 0, true);
    }

    const bool has_idx_k = (tc.idx_block > 0);
    const bool has_idx_q = (tc.idx_heads > 0);
    const int n_ctas = tc.n_head + 2 * tc.n_kv + (has_idx_k ? 1 : 0) + (has_idx_q ? tc.idx_heads : 0);
    const int kKvEnd = tc.n_head + 2 * tc.n_kv;

    if (R == 1) {
        for (int blk = 0; blk < n_ctas; ++blk) {
            auto fn = [&]() {
                if (tc.n_head == 8 && tc.n_kv == 1) {
                    q4_prep_fp16_musa_kernel<8, 1>(
                        ro_qg.ptr, ro_kraw.ptr, ro_vraw.ptr, ro_qn.ptr, ro_kn.ptr,
                        got_q.data(), got_st.k_fp16.data(), got_st.v_fp16.data(),
                        has_idx_k ? ro_ikraw.ptr : nullptr, ro_ikn.ptr,
                        TrackedRingPtr(got_st.idx_raw_ring.data()), got_st.idx_pool.data(),
                        tc.idx_block, 128, theta_scale, tc.pos, tc.turn0, eps,
                        tc.use_at ? at.data() : nullptr,
                        has_idx_q ? ro_iqraw.ptr : nullptr, ro_iqn.ptr,
                        has_idx_q ? got_iq.data() : nullptr, tc.idx_heads);
                } else {
                    q4_prep_fp16_musa_kernel<16, 2>(
                        ro_qg.ptr, ro_kraw.ptr, ro_vraw.ptr, ro_qn.ptr, ro_kn.ptr,
                        got_q.data(), got_st.k_fp16.data(), got_st.v_fp16.data(),
                        has_idx_k ? ro_ikraw.ptr : nullptr, ro_ikn.ptr,
                        TrackedRingPtr(got_st.idx_raw_ring.data()), got_st.idx_pool.data(),
                        tc.idx_block, 128, theta_scale, tc.pos, tc.turn0, eps,
                        tc.use_at ? at.data() : nullptr,
                        has_idx_q ? ro_iqraw.ptr : nullptr, ro_iqn.ptr,
                        has_idx_q ? got_iq.data() : nullptr, tc.idx_heads);
                }
            };
            rt.run(dim3(unsigned(blk), 0, 0), tc.sched, fn);
        }
    } else {
        for (int r = R - 1; r >= 0; --r) {
            for (int blk = 0; blk < n_ctas; ++blk) {
                // Enable RingReadGuard on the idx_k CTA: forbids reading idx_raw_ring for ANY pk in [pos, pos+R-1]!
                // Window pooling MUST read pk >= p0_idx from `idx_kraw_cur`, NEVER from `idx_raw_ring` (kills M04!).
                g_ring_guard = {};
                if (has_idx_k && blk == kKvEnd && r == 0) {
                    g_ring_guard.active = true;
                    g_ring_guard.ring_base = got_st.idx_raw_ring.data();
                    g_ring_guard.forbid_min_pos = tc.pos;
                    g_ring_guard.forbid_max_pos = tc.pos + R - 1;
                }
                auto fn = [&]() {
                    if (tc.n_head == 8 && tc.n_kv == 1) {
                        q4_prep_fp16_window_musa_kernel<8, 1>(
                            ro_qg.ptr, ro_kraw.ptr, ro_vraw.ptr, ro_qn.ptr, ro_kn.ptr,
                            got_q.data(), got_st.k_fp16.data(), got_st.v_fp16.data(),
                            has_idx_k ? ro_ikraw.ptr : nullptr, ro_ikn.ptr,
                            TrackedRingPtr(got_st.idx_raw_ring.data()), got_st.idx_pool.data(),
                            tc.idx_block, 128, theta_scale, tc.pos, tc.turn0, R, eps,
                            tc.use_at ? at.data() : nullptr,
                            has_idx_q ? ro_iqraw.ptr : nullptr, ro_iqn.ptr,
                            has_idx_q ? got_iq.data() : nullptr, tc.idx_heads, tc.last_only ? 1 : 0);
                    } else {
                        q4_prep_fp16_window_musa_kernel<16, 2>(
                            ro_qg.ptr, ro_kraw.ptr, ro_vraw.ptr, ro_qn.ptr, ro_kn.ptr,
                            got_q.data(), got_st.k_fp16.data(), got_st.v_fp16.data(),
                            has_idx_k ? ro_ikraw.ptr : nullptr, ro_ikn.ptr,
                            TrackedRingPtr(got_st.idx_raw_ring.data()), got_st.idx_pool.data(),
                            tc.idx_block, 128, theta_scale, tc.pos, tc.turn0, R, eps,
                            tc.use_at ? at.data() : nullptr,
                            has_idx_q ? ro_iqraw.ptr : nullptr, ro_iqn.ptr,
                            has_idx_q ? got_iq.data() : nullptr, tc.idx_heads, tc.last_only ? 1 : 0);
                    }
                };
                rt.run(dim3(unsigned(blk), unsigned(r), 0), tc.sched, fn);
                g_ring_guard = {};
            }
        }
    }

    assert_bit_eq_f(got_q, ref_q, tc.name, "window_q_out");
    if (has_idx_q) assert_bit_eq_f(got_iq, ref_iq, tc.name, "window_idx_q_out");
    assert_bit_eq_u16(got_st.k_fp16, ref_st.k_fp16, tc.name, "window_k_fp16");
    assert_bit_eq_u16(got_st.v_fp16, ref_st.v_fp16, tc.name, "window_v_fp16");
    assert_bit_eq_f(got_st.idx_raw_ring, ref_st.idx_raw_ring, tc.name, "window_idx_raw_ring");
    assert_bit_eq_f(got_st.idx_pool, ref_st.idx_pool, tc.name, "window_idx_pool");
}

int main(int argc, char** argv) {
    const std::string mode = (argc > 1) ? argv[1] : "all";
    CtaRuntime rt;

    if (mode == "r2" || mode == "all") {
        const std::vector<Host4Case> cases = {
            // 1. b4 2-hit + 2-sub, BOTH subs hit pos % 4 == 3 (non-adjacent prev_idx 0->2, 1->3!)
            {"c01_b4_2hit_2sub_pool_both", 16, 2, 4, 128, 0, true, WarpSched::Reverse,
             {{0, 10, 10, false}, {1, 14, 14, false}, {0, 11, 11, false}, {1, 15, 15, false}}},
            // 2. b4 2-hit + 2-sub, hit0 hits 11%4==3 while subs do not pool
            {"c02_b4_2hit_2sub_mixed_mod", 16, 2, 4, 128, 0, true, WarpSched::Reverse,
             {{0, 11, 11, false}, {1, 12, 12, false}, {0, 12, 12, false}, {1, 13, 13, false}}},
            // 3. b4 2-hit + 2-sub, sparse fused idx_q (4 heads) + half head geometry (8, 1)
            {"c03_b4_2hit_2sub_idxq_half", 8, 1, 4, 128, 4, true, WarpSched::Interleaved,
             {{0, 18, 18, false}, {1, 22, 22, false}, {0, 19, 19, false}, {1, 23, 23, false}}},
            // 4. b4 1-hit (seq0) + 2-sub (adjacent prev_idx 0->1, miss seq1)
            {"c04_b4_1hit0_2sub_adj", 16, 2, 4, 128, 0, true, WarpSched::Reverse,
             {{0, 6, 6, false}, {0, 7, 7, false}, {1, 7, 7, false}}},
            // 5. b4 1-hit (seq1) + 2-sub (asymmetric non-adjacent prev_idx 0->2 skipping seq0!)
            {"c05_b4_1hit1_2sub_asym", 16, 2, 4, 128, 4, true, WarpSched::Reverse,
             {{1, 10, 10, false}, {0, 15, 15, false}, {1, 11, 11, false}}},
            // 6. b8 1-hit + 4-sub (5 rows = Chunk0[4] + Chunk1[1], pair inside Chunk0)
            {"c06_b8_1hit_4sub_5rows", 16, 2, 4, 128, 0, true, WarpSched::Reverse,
             {{0, 10, 10, false}, {0, 11, 11, false}, {1, 11, 11, false}, {2, 11, 11, false}, {3, 11, 11, false}}},
            // 7. b8 2-hit + 4-sub (6 rows: s0 pair in Chunk0, s2 split Chunk0[1]->Chunk1[4])
            {"c07_b8_2hit_4sub_6rows", 16, 2, 4, 128, 4, true, WarpSched::Reverse,
             {{0, 10, 10, false}, {2, 14, 14, false}, {0, 11, 11, false}, {1, 11, 11, false},
              {2, 15, 15, false}, {3, 15, 15, false}}},
            // 8. b8 3-hit + 4-sub (7 rows: s0 pair at [0,3] inside Chunk0, s1/s3 cross Chunk0->Chunk1)
            {"c08_b8_3hit_4sub_7rows", 16, 2, 4, 128, 0, true, WarpSched::Reverse,
             {{0, 10, 10, false}, {1, 14, 14, false}, {3, 18, 18, false}, {0, 11, 11, false},
              {1, 15, 15, false}, {2, 15, 15, false}, {3, 19, 19, false}}},
            // 9. b8 4-hit + 4-sub with hit_3 == sub_0 == s0 right across off+3 / off+4 boundary!
            {"c09_b8_4hit_4sub_hit3_eq_sub0", 16, 2, 4, 128, 4, true, WarpSched::Reverse,
             {{1, 10, 10, false}, {2, 14, 14, false}, {3, 18, 18, false}, {0, 22, 22, false},
              {0, 23, 23, false}, {1, 11, 11, false}, {2, 15, 15, false}, {3, 19, 19, false}}},
            // 10. b8 4-hit + 4-sub standard order (all hits in Chunk0, all subs in Chunk1, all pool!)
            {"c10_b8_4hit_4sub_standard", 8, 1, 4, 128, 4, true, WarpSched::Reverse,
             {{0, 10, 10, false}, {1, 14, 14, false}, {2, 18, 18, false}, {3, 22, 22, false},
              {0, 11, 11, false}, {1, 15, 15, false}, {2, 19, 19, false}, {3, 23, 23, false}}},
            // 11. Two null-ring rows followed by a valid non-adjacent pair (must not crash or false-match)
            {"c11_null_ring_no_false_match", 16, 2, 4, 128, 0, true, WarpSched::Reverse,
             {{0, 6, 6, true}, {1, 7, 7, true}, {2, 10, 10, false}, {2, 11, 11, false}}},
            // 12. No-pool positions (pos%4 in {0,1,2}): idx_pool sentinel untouched
            {"c12_pos_mod4_no_pool", 16, 2, 4, 128, 0, true, WarpSched::Forward,
             {{0, 8, 8, false}, {1, 9, 9, false}, {0, 9, 9, false}, {1, 10, 10, false}}},
            // 13. Ring-32 wraparound boundary (30->31, 62->63 both % 4 == 3)
            {"c13_ring32_wrap_boundary", 16, 2, 4, 128, 0, true, WarpSched::Reverse,
             {{0, 30, 30, false}, {1, 62, 62, false}, {0, 31, 31, false}, {1, 63, 63, false}}},
            // 14. Null norms + partial RoPE (n_rot=64 < 128) + interleaved warp schedule
            {"c14_null_norms_partial_rope", 16, 2, 4, 64, 4, false, WarpSched::Interleaved,
             {{0, 14, 100, false}, {1, 18, 200, false}, {0, 15, 101, false}, {1, 19, 201, false}}},
            // 15. Max idx_block=31 tightest ring-32 wrap (hit0=61%31==30 pools 31..61 while sub0=62 writes slot 30!)
            {"c15_idx_block31_ring32_tight", 16, 2, 31, 128, 0, true, WarpSched::Reverse,
             {{0, 61, 61, false}, {1, 91, 91, false}, {0, 62, 62, false}, {1, 92, 92, false}}},
        };
        uint32_t seed = 1001u;
        for (const auto& tc : cases) {
            run_host4_case(rt, tc, seed);
            seed += 97u;
        }
        std::printf("R2_HOST4_ALL_OK count=%zu\n", cases.size());
    }

    if (mode == "r3" || mode == "all") {
        const std::vector<WindowCase> wcases = {
            // Core M04 killer: rows=3 starting at pos=9 -> (9, 10, 11), pooling at 11%4==3 MUST read 9 & 10 from kraw!
            {"w01_rows3_pos9_pool_at_t2", 16, 2, 3, 9, 9, 4, 4, false, false, WarpSched::Reverse},
            {"w02_rows3_pos9_at_last_only", 16, 2, 3, 9, 109, 4, 4, true, true, WarpSched::Interleaved},
            {"w03_rows4_pos8_full_block", 16, 2, 4, 8, 8, 4, 4, false, false, WarpSched::Reverse},
            {"w04_rows4_pos10_cross_block", 8, 1, 4, 10, 50, 4, 4, true, false, WarpSched::Reverse},
            {"w05_rows2_pos10_drw2_pair", 16, 2, 2, 10, 10, 4, 4, true, true, WarpSched::Reverse},
            {"w06_rows2_pos11_pool_at_t0", 16, 2, 2, 11, 11, 4, 0, false, false, WarpSched::Reverse},
            {"w07_rows3_pos29_ring32_wrap", 8, 1, 3, 29, 29, 4, 4, true, false, WarpSched::Reverse},
            {"w08_rows1_pos15_single_kernel", 16, 2, 1, 15, 15, 4, 4, true, false, WarpSched::Reverse},
        };
        uint32_t seed = 5001u;
        for (const auto& wc : wcases) {
            run_window_case(rt, wc, seed);
            seed += 83u;
        }
        std::printf("R3_WINDOW_ALL_OK count=%zu\n", wcases.size());
    }

    return 0;
}
'''


def build_and_run_r2_r3(hip_src: str, mode: str, tag: str) -> subprocess.CompletedProcess:
    dev_code = _instrument_hip_prep_for_fiber(hip_src)
    cpp = FIBER_HARNESS_PRELUDE + "\n// === EXTRACTED REAL HIP CODE ===\n" + dev_code + "\n" + R2_R3_CPP_MAIN
    bin_path = compile_cached_cpp(cpp, tag)
    return run_binary(bin_path, [mode])


# =============================================================================
# Section 4: R4 Live C++20 Harness for `herd_q4_drw2b_prep_all` & `attend_sub`
# =============================================================================

SEAMS_HARNESS_PRELUDE = r'''
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace herd::qsa_fp16 {
inline constexpr int kFp16RecordFloats = 258;
inline constexpr int kFp16MaxSplits = 64;

struct Fp16RowCaches {
    static constexpr int kMax = 32;
    uint16_t* ptr[kMax] = {};
};
struct Fp16IdxRowPtrs {
    static constexpr int kMax = 32;
    float* raw_ring[kMax] = {};
    float* pool[kMax] = {};
};
struct Fp16SeqsRow {
    const float* q = nullptr;
    float* out = nullptr;
    const uint16_t* k_fp16 = nullptr;
    const uint16_t* v_fp16 = nullptr;
    const long long* at = nullptr;
    int keys = 0;
    int second_room = 0;
    int room_change = 1;
    int tokens = 0;
    float* score = nullptr;
    int score_stride = 0;
    int row_base = 0;
    int room(int r) const noexcept { return (second_room > 0 && r >= room_change) ? second_room : keys; }
    int max_room() const noexcept { return (tokens > 0) ? room(tokens - 1) : keys; }
};
struct Fp16Seqs {
    static constexpr int kMax = 32;
    int n = 0;
    Fp16SeqsRow row[kMax];
};
} // namespace herd::qsa_fp16

struct Dev {
    void* p = nullptr;
    int type = 0;
    int n_in = 0;
    int n_out = 0;
};

struct Cache {
    void* k = nullptr;
    void* ks = nullptr;
    void* v = nullptr;
    void* vs = nullptr;
};

struct RowCaches { static constexpr int kMax = 32; };
struct Q4IdxSeqs { static constexpr int kMax = 32; };

struct CallLog {
    int lin_mixed_calls = 0;
    int lin_mixed_n_mats = 0;
    int lin_mixed_rows = 0;
    std::vector<const void*> lin_mixed_wptrs;

    int prep_rows_calls = 0;
    int prep_rows_n = 0;
    const float* prep_rows_idx_qraw = nullptr;
    float* prep_rows_idx_q_out = nullptr;
    int prep_rows_idx_heads = 0;
    std::vector<uint16_t*> prep_rows_kc;

    int head_norm_rope_rows_calls = 0;
    int head_norm_rope_rows_n = 0;

    int attend_seqs_calls = 0;
    int attend_seqs_n = 0;
    std::vector<int> attend_seqs_row_bases;
    std::vector<const float*> attend_seqs_qptrs;
    std::vector<float*> attend_seqs_outptrs;
    std::vector<const uint16_t*> attend_seqs_kptrs;
    const float* attend_seqs_qg = nullptr;
    void* attend_seqs_ph128 = nullptr;
    int attend_seqs_ph128_rows = 0;

    int arm_ph128_calls = 0;
    const void* arm_ph128_att = nullptr;
    const void* arm_ph128_q8 = nullptr;
    int arm_ph128_n_in = 0;
    int arm_ph128_n = 0;

    int q4apply_calls = 0;
    std::vector<int> q4apply_seqs;
    std::vector<int> q4apply_rows;
    std::vector<bool> q4apply_sparse;

    int q4project_out_calls = 0;
    int q4project_out_n = 0;

    int lin_wo_calls = 0;
    int lin_wo_n = 0;
    const void* lin_wo_w = nullptr;
};

static CallLog g_log;

struct MockCtl {
    bool compressed = true;
    bool saw_on = true;
    bool fp16_active = true;
    bool hot_tail = false;
    bool has_axes = false;
    bool lin_mixed_ok = true;
    bool can_ph128 = true;
    bool attend_seqs_sets_ph128_done = true;
    int dense_limit = 512;
    int null_cache_seq = -1;
    int null_seq_buf_seq = -1;
    std::map<int, int> room_by_pos; // override room(m) per e->pos_
};
static MockCtl g_ctl;

static void* original_q4attn = reinterpret_cast<void*>(0x1);
static void* original_q4store = reinterpret_cast<void*>(0x2);
static void* providers[2] = {nullptr, nullptr};

enum class Model { qwen4 };
namespace bh {
struct HachiCfg { bool enabled = false; int64_t min_seal_keys = 1000000; };
static HachiCfg g_hcfg{};
static const HachiCfg& q4_hachi_cfg() { return g_hcfg; }
struct Slot { struct { bool sealed = false; int64_t seal_end = 0; } qwen_bank; };
struct State { std::map<std::pair<unsigned, unsigned>, Slot> slots; };
static std::map<void*, State>& states() { static std::map<void*, State> s; return s; }
template <class T> static std::vector<int>& images(const T&, unsigned) { static std::vector<int> v; return v; }
struct Visit { struct { unsigned slot = 0; } sequence; unsigned visit_slot = 0; };
static std::pair<unsigned, unsigned> slot_key(const Visit& v) { return {v.sequence.slot, v.visit_slot}; }
}
template <class E> static bh::Visit visit(E*, Model, int seq, int il, int, int) {
    return bh::Visit{{unsigned(seq)}, unsigned(il)};
}

namespace strata::poly {

struct Engine {
    struct Row { int seq = 0; int64_t pos = 0; const void* img = nullptr; };
    struct Opt { bool dump = false; int max_context = 4096; } opt_;
    virtual ~Engine() = default;
    int bound_ = 0;
    int64_t pos_ = 0;
    const Row* rows_of_ = nullptr;
    int n_rows_of_ = 0;
    bool recording_ = true;
    bool direct_ = false;
    int32_t* axes_ = nullptr;
    const long long* at_ = nullptr;
    void* st_ = reinterpret_cast<void*>(0x1234);

    int bound() const { return bound_; }
    const void* turns(int64_t, int, int64_t* first0 = nullptr) const {
        if (first0) *first0 = 0;
        return g_ctl.has_axes ? reinterpret_cast<const void*>(0x99) : nullptr;
    }
    int room(int) const {
        auto it = g_ctl.room_by_pos.find(int(pos_));
        if (it != g_ctl.room_by_pos.end()) return it->second;
        return int(pos_) + 1;
    }
    int qsa_dense_limit(int) const { return g_ctl.dense_limit; }
    bool lin_mixed(const Dev* const* w, float* const*, int cnt, int n) {
        ++g_log.lin_mixed_calls;
        g_log.lin_mixed_n_mats = cnt;
        g_log.lin_mixed_rows = n;
        g_log.lin_mixed_wptrs.clear();
        for (int i = 0; i < cnt; ++i) g_log.lin_mixed_wptrs.push_back(w[i]->p);
        return g_ctl.lin_mixed_ok;
    }
    void lin(const Dev& w, float*, float*, int n, void* = nullptr) {
        ++g_log.lin_wo_calls;
        g_log.lin_wo_n = n;
        g_log.lin_wo_w = w.p;
    }
    void lin_pair(const Dev& a, const Dev& b, float*, float*, float*, int n, void* = nullptr) {
        lin(a, nullptr, nullptr, n);
        lin(b, nullptr, nullptr, n);
    }
    void* seq_buf(int seq, void* base) const {
        if (!base || seq == g_ctl.null_seq_buf_seq) return nullptr;
        return static_cast<uint8_t*>(base) + size_t(seq) * 4096u;
    }
};

struct Qwen4 : Engine {
    struct Block {
        bool gdn = false;
        int idx_block = 4;
        Dev wq, wk, wv, wo, q_norm, k_norm;
        Dev idx_k_proj, idx_k_norm, idx_q_proj, idx_q_norm;
        float* idx_raw_ring = nullptr;
        float* idx_pool = nullptr;
    };
    std::vector<Block> blocks_;
    int n_layer_ = 0;
    int head_dim_ = 256;
    int n_head_ = 16;
    int n_kv_ = 2;
    int buf_rows_ = 8;
    int idx_dim_ = 128;
    int idx_heads_ = 4;
    int n_rot_ = 128;
    float theta_scale_ = 0.873f;
    float rms_eps_ = 1e-6f;
    float attn_scale_ = 0.0625f;
    const int* sections_ = nullptr;
    float* xn_ = nullptr;
    void* xq_ = nullptr;
    float* qg_ = nullptr;
    float* q_ = nullptr;
    float* kraw_ = nullptr;
    float* k_ = nullptr;
    float* v_ = nullptr;
    float* att_ = nullptr;
    float* ao_ = nullptr;
    void* q8_ = nullptr;
    float* score_ = nullptr;
    size_t score_floats_ = 1u << 20;
    float* idx_kraw_ = nullptr;
    float* idx_qraw_ = nullptr;
    float* idx_q_ = nullptr;
};

struct NonQwen4Engine : Engine {};

} // namespace strata::poly

using namespace strata::poly;

static const float* fp(const Dev& d) { return static_cast<const float*>(d.p); }
static bool q4compressed(const Qwen4*) { return g_ctl.compressed; }
static bool saw() { return g_ctl.saw_on; }
static bool q4_fp16_kv_active(const Qwen4* e) noexcept { return e && g_ctl.fp16_active && g_ctl.compressed; }
static bool q4_prep5in1_heads_ok(int nh, int nkv) noexcept {
    return (nh == 16 && nkv == 2) || (nh == 8 && nkv == 1);
}
static bool q4_hot_tail_ptrs(const Qwen4*, int, int, uint16_t*& hk, uint16_t*& hv) {
    hk = hv = nullptr;
    return g_ctl.hot_tail;
}
static Cache q4cache(Qwen4*, const Qwen4::Block&, int seq) {
    if (seq == g_ctl.null_cache_seq) return Cache{nullptr, nullptr, nullptr, nullptr};
    uintptr_t base = 0x100000u + uintptr_t(seq) * 0x10000u;
    return Cache{
        reinterpret_cast<void*>(base),
        reinterpret_cast<void*>(base + 0x1000u),
        reinterpret_cast<void*>(base + 0x2000u),
        reinterpret_cast<void*>(base + 0x3000u),
    };
}
static bool q4_can_perhead128_wo(const Qwen4* e, const Qwen4::Block& b, int n) noexcept {
    if (!e || !g_ctl.can_ph128 || e->opt_.dump || !e->q8_ || !e->qg_ || !b.wo.p) return false;
    return n >= 1 && n <= 8 && e->head_dim_ == 256 && e->n_head_ * e->head_dim_ == b.wo.n_in;
}
static int causal_rows(const Engine::Row* rows, int first, int count) {
    int m = 1;
    while (first + m < count && rows[first + m].seq == rows[first].seq &&
           rows[first + m].pos == rows[first].pos + m) {
        ++m;
    }
    return m;
}
static void fail(const char* msg) { throw std::runtime_error(msg); }
static void q4trace(const char*, int, int, bool, bool = false) {}

extern "C" void herd_imma_arm_pending_perhead128(
    const void* att, const void* q8, int n_in, int n, void*) {
    ++g_log.arm_ph128_calls;
    g_log.arm_ph128_att = att;
    g_log.arm_ph128_q8 = q8;
    g_log.arm_ph128_n_in = n_in;
    g_log.arm_ph128_n = n;
}

static void head_norm_rope_rows(const float*, int, const float*, float*, int, int, int, float,
                                int n, float, void*, const int* = nullptr, const long long* = nullptr) {
    ++g_log.head_norm_rope_rows_calls;
    g_log.head_norm_rope_rows_n = n;
}

static void q4apply(Qwen4*, const Qwen4::Block&, Cache, int seq, int, int row, int64_t, int,
                    const long long*, int, const float*, bool sparse, bool, bool = false,
                    const uint16_t* = nullptr, const uint16_t* = nullptr, bool* out_ph128 = nullptr) {
    if (out_ph128) *out_ph128 = false;
    ++g_log.q4apply_calls;
    g_log.q4apply_seqs.push_back(seq);
    g_log.q4apply_rows.push_back(row);
    g_log.q4apply_sparse.push_back(sparse);
}

static void q4project_out(Qwen4*, const Qwen4::Block&, int n) {
    ++g_log.q4project_out_calls;
    g_log.q4project_out_n = n;
}

namespace herd::qsa_fp16 {
static int calc_fp16_splits(int bound, int max_splits) noexcept {
    if (bound <= 64) return 1;
    return std::min(max_splits, (bound - 1) / 32 + 1);
}
static void q4_prep_fp16_rows_host_musa(
    const float*, const float*, const float*, const float*, const float*, float*,
    const Fp16RowCaches& kc, const Fp16RowCaches&,
    const float*, const float*, const Fp16IdxRowPtrs&,
    int, int, float, float, int rows, const long long*, void*,
    int = 16, int = 2,
    const float* idx_qraw = nullptr, const float* = nullptr, float* idx_q_out = nullptr, int idx_heads = 0) {
    ++g_log.prep_rows_calls;
    g_log.prep_rows_n = rows;
    g_log.prep_rows_idx_qraw = idx_qraw;
    g_log.prep_rows_idx_q_out = idx_q_out;
    g_log.prep_rows_idx_heads = idx_heads;
    g_log.prep_rows_kc.clear();
    for (int i = 0; i < rows; ++i) g_log.prep_rows_kc.push_back(kc.ptr[i]);
}
static void attend_fp16_seqs_musa(
    const Fp16Seqs& seqs, int, int, float, void*,
    const float* qg_gate = nullptr, void* ph128_out = nullptr,
    int ph128_total_rows = 0, bool* out_ph128_done = nullptr) {
    ++g_log.attend_seqs_calls;
    g_log.attend_seqs_n = seqs.n;
    g_log.attend_seqs_row_bases.clear();
    g_log.attend_seqs_qptrs.clear();
    g_log.attend_seqs_outptrs.clear();
    g_log.attend_seqs_kptrs.clear();
    for (int i = 0; i < seqs.n; ++i) {
        g_log.attend_seqs_row_bases.push_back(seqs.row[i].row_base);
        g_log.attend_seqs_qptrs.push_back(seqs.row[i].q);
        g_log.attend_seqs_outptrs.push_back(seqs.row[i].out);
        g_log.attend_seqs_kptrs.push_back(seqs.row[i].k_fp16);
    }
    g_log.attend_seqs_qg = qg_gate;
    g_log.attend_seqs_ph128 = ph128_out;
    g_log.attend_seqs_ph128_rows = ph128_total_rows;
    if (out_ph128_done) {
        *out_ph128_done = (qg_gate != nullptr && ph128_out != nullptr && ph128_total_rows > 0 &&
                           g_ctl.attend_seqs_sets_ph128_done);
    }
}
} // namespace herd::qsa_fp16
'''

SEAMS_HARNESS_MAIN = r'''
static void require(bool cond, const char* tag, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [%s] %s\n", tag, msg);
        std::exit(2);
    }
}

static Qwen4 make_valid_engine(std::vector<Engine::Row>& rows_buf, std::vector<long long>& at_buf) {
    static float dummy_xn[8], dummy_qg[8], dummy_q[8], dummy_kraw[8], dummy_k[8], dummy_v[8];
    static float dummy_att[8], dummy_ao[8], dummy_score[8], dummy_ik[8], dummy_iq[8], dummy_iqo[8];
    static float dummy_ring[8], dummy_pool[8];
    static uint8_t dummy_q8[64];
    static int w_tags[16];

    Qwen4 e{};
    e.n_layer_ = 2;
    e.blocks_.resize(3);
    auto& b = e.blocks_[2];
    b.gdn = false;
    b.idx_block = 4;
    b.wq = {&w_tags[0], 1, 2048, 8192};
    b.wk = {&w_tags[1], 1, 2048, 512};
    b.wv = {&w_tags[2], 1, 2048, 512};
    b.wo = {&w_tags[3], 1, 4096, 2048};
    b.q_norm = {&w_tags[4], 0, 256, 1};
    b.k_norm = {&w_tags[5], 0, 256, 1};
    b.idx_k_proj = {&w_tags[6], 1, 2048, 128};
    b.idx_k_norm = {&w_tags[7], 0, 128, 1};
    b.idx_q_proj = {&w_tags[8], 1, 2048, 512};
    b.idx_q_norm = {&w_tags[9], 0, 128, 1};
    b.idx_raw_ring = dummy_ring;
    b.idx_pool = dummy_pool;

    e.xn_ = dummy_xn; e.qg_ = dummy_qg; e.q_ = dummy_q; e.kraw_ = dummy_kraw;
    e.k_ = dummy_k; e.v_ = dummy_v; e.att_ = dummy_att; e.ao_ = dummy_ao;
    e.q8_ = dummy_q8; e.score_ = dummy_score; e.score_floats_ = 1u << 20;
    e.idx_kraw_ = dummy_ik; e.idx_qraw_ = dummy_iq; e.idx_q_ = dummy_iqo;
    e.buf_rows_ = 8;
    e.rows_of_ = rows_buf.data();
    e.n_rows_of_ = int(rows_buf.size());
    e.at_ = at_buf.data();
    return e;
}

int main() {
    int passed = 0;

    // --- Positive / Interaction Cases (s01..s08) ---

    // s01: b4 dense (hit_n=2, sub_m=2), PerHead128 ON
    {
        g_log = {}; g_ctl = {};
        std::vector<Engine::Row> rows{{0, 10}, {1, 14}, {0, 11}, {1, 15}};
        std::vector<long long> at{10, 10, 14, 14, 11, 11, 15, 15};
        auto e = make_valid_engine(rows, at);
        bool any_sp = true;
        bool ok = herd_q4_drw2b_prep_all(&e, 2, 2, 2, &any_sp);
        require(ok, "s01", "prep_all must return true");
        require(!any_sp, "s01", "dense sub rows must set any_sparse=false");
        require(g_log.lin_mixed_calls == 1 && g_log.lin_mixed_n_mats == 4 && g_log.lin_mixed_rows == 4,
                "s01", "expected 1x lin_mixed(4, 4)");
        require(g_log.prep_rows_calls == 1 && g_log.prep_rows_n == 4 && g_log.prep_rows_idx_qraw == nullptr,
                "s01", "expected 1x prep_rows(4, idx_q=null)");

        // Shift to sub rows (caller contract!)
        e.rows_of_ = rows.data() + 2;
        e.n_rows_of_ = 2;
        e.at_ = at.data() + 4;
        herd_q4_drw2b_attend_sub(&e, 2, 2, any_sp);
        require(g_log.attend_seqs_calls == 1 && g_log.attend_seqs_n == 2, "s01", "expected attend_seqs(n=2)");
        require(g_log.attend_seqs_qg == e.qg_ && g_log.attend_seqs_ph128 == e.q8_ && g_log.attend_seqs_ph128_rows == 2,
                "s01", "expected PerHead128 enabled in attend_seqs");
        require(g_log.arm_ph128_calls == 1 && g_log.arm_ph128_att == e.att_ && g_log.arm_ph128_q8 == e.q8_ &&
                g_log.arm_ph128_n_in == 4096 && g_log.arm_ph128_n == 2,
                "s01", "expected herd_imma_arm_pending_perhead128 called with exact args");
        require(g_log.lin_wo_calls == 1 && g_log.lin_wo_n == 2 && g_log.q4project_out_calls == 0 && g_log.q4apply_calls == 0,
                "s01", "expected e->lin(wo, 2) and 0 q4project_out/q4apply");
        ++passed;
    }

    // s02: b8 dense (hit_n=4, sub_m=4), PerHead128 OFF
    {
        g_log = {}; g_ctl = {}; g_ctl.can_ph128 = false;
        std::vector<Engine::Row> rows{{0, 10}, {1, 14}, {2, 18}, {3, 22}, {0, 11}, {1, 15}, {2, 19}, {3, 23}};
        std::vector<long long> at(16, 10);
        auto e = make_valid_engine(rows, at);
        bool any_sp = true;
        require(herd_q4_drw2b_prep_all(&e, 2, 4, 4, &any_sp) && !any_sp, "s02", "b8 dense prep_all failed");
        require(g_log.lin_mixed_calls == 1 && g_log.lin_mixed_n_mats == 4 && g_log.lin_mixed_rows == 8, "s02", "lin_mixed(4,8)");
        require(g_log.prep_rows_calls == 1 && g_log.prep_rows_n == 8, "s02", "prep_rows(8)");
        e.rows_of_ = rows.data() + 4; e.n_rows_of_ = 4; e.at_ = at.data() + 8;
        herd_q4_drw2b_attend_sub(&e, 2, 4, any_sp);
        require(g_log.attend_seqs_calls == 1 && g_log.attend_seqs_n == 4 && g_log.attend_seqs_ph128 == nullptr,
                "s02", "ph128 must be null when can_ph128=false");
        require(g_log.arm_ph128_calls == 0 && g_log.q4project_out_calls == 1 && g_log.q4project_out_n == 4 && g_log.lin_wo_calls == 0,
                "s02", "must use q4project_out(4) with 0 arm_ph128");
        ++passed;
    }

    // s03: Hit rows dense (pos=100<=512), Sub rows sparse (pos=700>512) -> MUST detect any_sparse=true! (kills M06!)
    {
        g_log = {}; g_ctl = {}; g_ctl.dense_limit = 512;
        std::vector<Engine::Row> rows{{0, 100}, {1, 120}, {0, 700}, {1, 720}};
        std::vector<long long> at{100, 100, 120, 120, 700, 700, 720, 720};
        auto e = make_valid_engine(rows, at);
        bool any_sp = false;
        require(herd_q4_drw2b_prep_all(&e, 2, 2, 2, &any_sp), "s03", "prep_all must return true");
        require(any_sp, "s03", "sub sparse MUST set any_sparse=true even if hit rows are dense!");
        require(g_log.lin_mixed_calls == 1 && g_log.lin_mixed_n_mats == 5 && g_log.lin_mixed_rows == 4,
                "s03", "sparse prep_all must run 5-mat lin_mixed(5, 4)");
        require(g_log.prep_rows_calls == 1 && g_log.prep_rows_idx_qraw == e.idx_qraw_ && g_log.prep_rows_idx_heads == 4,
                "s03", "sparse prep_all must fuse idx_q into q4_prep_fp16_rows_host_musa");
        e.rows_of_ = rows.data() + 2; e.n_rows_of_ = 2; e.at_ = at.data() + 4;
        herd_q4_drw2b_attend_sub(&e, 2, 2, any_sp);
        require(g_log.attend_seqs_calls == 0, "s03", "all-sparse sub rows must not call dense attend_seqs");
        require(g_log.arm_ph128_calls == 0 && g_log.q4apply_calls == 2 && g_log.q4project_out_calls == 1,
                "s03", "all-sparse sub rows must call 2x q4apply + q4project_out with 0 arm_ph128");
        ++passed;
    }

    // s04: Hit rows sparse (pos=700>512), Sub rows dense (pos=100<=512) -> MUST set any_sparse=false! (symmetric M06 killer!)
    {
        g_log = {}; g_ctl = {}; g_ctl.dense_limit = 512;
        std::vector<Engine::Row> rows{{0, 700}, {1, 100}, {2, 120}};
        std::vector<long long> at{700, 700, 100, 100, 120, 120};
        auto e = make_valid_engine(rows, at);
        bool any_sp = true;
        require(herd_q4_drw2b_prep_all(&e, 2, 1, 2, &any_sp), "s04", "prep_all must return true");
        require(!any_sp, "s04", "any_sparse MUST inspect only sub rows [hit_n..tot_m-1], ignoring hit row!");
        require(g_log.lin_mixed_calls == 1 && g_log.lin_mixed_n_mats == 4 && g_log.lin_mixed_rows == 3,
                "s04", "dense sub rows must run 4-mat lin_mixed(4, 3)");
        ++passed;
    }

    // s05: Mixed dense + sparse sub rows with can_ph128=true -> MUST forbid PerHead128 & keep exact row_base/q/out! (kills M09!)
    {
        g_log = {}; g_ctl = {}; g_ctl.dense_limit = 512; g_ctl.can_ph128 = true;
        std::vector<Engine::Row> rows{{0, 100}, {0, 101}, {1, 700}, {2, 200}};
        std::vector<long long> at{100, 100, 101, 101, 700, 700, 200, 200};
        auto e = make_valid_engine(rows, at);
        e.pos_ = 1234567LL;
        bool any_sp = false;
        require(herd_q4_drw2b_prep_all(&e, 2, 1, 3, &any_sp) && any_sp, "s05", "mixed prep_all must set any_sparse=true");
        require(e.pos_ == 1234567LL, "s05", "prep_all must restore e->pos_");
        e.rows_of_ = rows.data() + 1; e.n_rows_of_ = 3; e.at_ = at.data() + 2;
        herd_q4_drw2b_attend_sub(&e, 2, 3, any_sp);
        require(e.pos_ == 1234567LL, "s05", "attend_sub must restore e->pos_");
        const size_t hq = size_t(e.n_head_) * size_t(e.head_dim_);
        require(g_log.attend_seqs_calls == 1 && g_log.attend_seqs_n == 2, "s05", "dense subset of mixed sub must have fseqs.n==2");
        require(g_log.attend_seqs_row_bases.size() == 2 &&
                g_log.attend_seqs_row_bases[0] == 0 && g_log.attend_seqs_row_bases[1] == 2 &&
                g_log.attend_seqs_qptrs[0] == e.q_ && g_log.attend_seqs_qptrs[1] == e.q_ + 2u * hq &&
                g_log.attend_seqs_outptrs[0] == e.att_ && g_log.attend_seqs_outptrs[1] == e.att_ + 2u * hq,
                "s05", "mixed sub dense rows must keep exact row_base {0, 2} and q/out offsets!");
        require(g_log.attend_seqs_ph128 == nullptr && g_log.arm_ph128_calls == 0,
                "s05", "mixed sparse+dense MUST NOT enable PerHead128 or arm_ph128!");
        require(g_log.q4apply_calls == 1 && g_log.q4apply_seqs[0] == 1 && g_log.q4apply_rows[0] == 1,
                "s05", "sparse sub row must run q4apply at row=1");
        require(g_log.q4project_out_calls == 1 && g_log.q4project_out_n == 3 && g_log.lin_wo_calls == 0,
                "s05", "mixed sub must finish via q4project_out(3)");
        ++passed;
    }

    // s06: b.idx_block == 0 -> 3-mat lin_mixed(3, 3)
    {
        g_log = {}; g_ctl = {};
        std::vector<Engine::Row> rows{{0, 10}, {0, 11}, {1, 15}};
        std::vector<long long> at{10, 10, 11, 11, 15, 15};
        auto e = make_valid_engine(rows, at);
        e.blocks_[2].idx_block = 0;
        bool any_sp = true;
        require(herd_q4_drw2b_prep_all(&e, 2, 1, 2, &any_sp) && !any_sp, "s06", "idx_block==0 prep_all failed");
        require(g_log.lin_mixed_calls == 1 && g_log.lin_mixed_n_mats == 3 && g_log.lin_mixed_rows == 3,
                "s06", "expected 3-mat lin_mixed(3, 3)");
        ++passed;
    }

    // s07: can_ph128=true, but attend_fp16_seqs_musa declines (sets ph128_done=false) -> NO arm, fallback q4project_out!
    {
        g_log = {}; g_ctl = {}; g_ctl.can_ph128 = true; g_ctl.attend_seqs_sets_ph128_done = false;
        std::vector<Engine::Row> rows{{0, 10}, {1, 14}};
        std::vector<long long> at{10, 10, 14, 14};
        auto e = make_valid_engine(rows, at);
        herd_q4_drw2b_attend_sub(&e, 2, 2, false);
        require(g_log.attend_seqs_calls == 1 && g_log.arm_ph128_calls == 0 &&
                g_log.q4project_out_calls == 1 && g_log.lin_wo_calls == 0,
                "s07", "declined ph128_done must NOT arm and MUST fallback to q4project_out");
        ++passed;
    }

    // s08: score_need > score_floats -> fallback to q4apply + q4project_out, 0 attend_seqs, 0 arm_ph128
    {
        g_log = {}; g_ctl = {}; g_ctl.can_ph128 = true;
        std::vector<Engine::Row> rows{{0, 10}, {1, 14}};
        std::vector<long long> at{10, 10, 14, 14};
        auto e = make_valid_engine(rows, at);
        e.score_floats_ = 1; // guaranteed < score_need
        herd_q4_drw2b_attend_sub(&e, 2, 2, false);
        require(g_log.attend_seqs_calls == 0 && g_log.arm_ph128_calls == 0 &&
                g_log.q4apply_calls == 2 && g_log.q4project_out_calls == 1,
                "s08", "score overflow must fallback to 2x q4apply + q4project_out");
        ++passed;
    }

    // s09: Dense mode with null idx_q buffers (b.idx_q_proj.p == nullptr, e.idx_q_ == nullptr) must succeed!
    {
        g_log = {}; g_ctl = {};
        std::vector<Engine::Row> rows{{0, 10}, {0, 11}, {1, 15}};
        std::vector<long long> at{10, 10, 11, 11, 15, 15};
        auto e = make_valid_engine(rows, at);
        e.blocks_[2].idx_q_proj.p = nullptr;
        e.blocks_[2].idx_q_norm.p = nullptr;
        e.idx_qraw_ = nullptr;
        e.idx_q_ = nullptr;
        bool any_sp = true;
        require(herd_q4_drw2b_prep_all(&e, 2, 1, 2, &any_sp) && !any_sp, "s09",
                "dense mode must not require sparse idx_q buffers");
        require(g_log.lin_mixed_calls == 1 && g_log.lin_mixed_n_mats == 4, "s09", "expected 4-mat dense lin_mixed");
        ++passed;
    }

    // --- Fail-Closed Rejection Matrix (f01..f20): MUST return false, reset *out_any_sparse=false, restore e->pos_, 0 prep_rows ---
    auto reset_globals = []() {
        g_log = {};
        g_ctl = {};
        providers[0] = providers[1] = nullptr;
        bh::g_hcfg = {};
        bh::states().clear();
    };
    auto check_reject = [&](const char* tag, auto setup_and_call) {
        reset_globals();
        bool ok = setup_and_call();
        require(!ok, tag, "must fail-closed returning false");
        require(g_log.prep_rows_calls == 0, tag, "rejected call must NOT launch q4_prep_fp16_rows_host_musa");
        if (std::string(tag) != "f13_lin_mixed_false") {
            require(g_log.lin_mixed_calls == 0, tag, "rejected call must NOT launch lin_mixed");
        }
        ++passed;
    };

    check_reject("f01_null_engine", [&]() {
        bool sp = true;
        bool r = herd_q4_drw2b_prep_all(nullptr, 2, 1, 2, &sp);
        require(!sp, "f01_null_engine", "rejected call must clear *out_any_sparse=false");
        return r;
    });
    check_reject("f01b_non_qwen4_engine", [&]() {
        NonQwen4Engine other{}; bool sp = true;
        bool r = herd_q4_drw2b_prep_all(&other, 2, 1, 2, &sp);
        require(!sp, "f01b_non_qwen4_engine", "must clear *out_any_sparse=false");
        return r;
    });
    check_reject("f02_null_out_any_sparse", [&]() {
        std::vector<Engine::Row> rows{{0, 10}, {0, 11}, {1, 12}};
        std::vector<long long> at(6, 10);
        auto e = make_valid_engine(rows, at);
        return herd_q4_drw2b_prep_all(&e, 2, 1, 2, nullptr);
    });
    check_reject("f03_hit_n_zero", [&]() {
        std::vector<Engine::Row> rows{{0, 10}, {1, 12}};
        std::vector<long long> at(4, 10);
        auto e = make_valid_engine(rows, at);
        bool sp = true;
        bool r = herd_q4_drw2b_prep_all(&e, 2, 0, 2, &sp);
        require(!sp, "f03_hit_n_zero", "must clear *out_any_sparse=false");
        return r;
    });
    check_reject("f03b_hit_n_gt_8", [&]() {
        std::vector<Engine::Row> rows(11, Engine::Row{0, 10});
        std::vector<long long> at(22, 10);
        auto e = make_valid_engine(rows, at);
        bool sp = true;
        return herd_q4_drw2b_prep_all(&e, 2, 9, 2, &sp);
    });
    check_reject("f04_sub_m_lt_2", [&]() {
        std::vector<Engine::Row> rows{{0, 10}, {0, 11}};
        std::vector<long long> at(4, 10);
        auto e = make_valid_engine(rows, at);
        bool sp = true; return herd_q4_drw2b_prep_all(&e, 2, 1, 1, &sp);
    });
    check_reject("f04b_sub_m_gt_8", [&]() {
        std::vector<Engine::Row> rows(10, Engine::Row{0, 10});
        std::vector<long long> at(20, 10);
        auto e = make_valid_engine(rows, at);
        bool sp = true; return herd_q4_drw2b_prep_all(&e, 2, 1, 9, &sp);
    });
    check_reject("f05_tot_m_exceeds_buf_rows", [&]() {
        std::vector<Engine::Row> rows{{0, 10}, {1, 14}, {0, 11}, {1, 15}};
        std::vector<long long> at(8, 10);
        auto e = make_valid_engine(rows, at);
        e.buf_rows_ = 3; // tot_m=4 > buf_rows_=3! (kills M05!)
        bool sp = true; return herd_q4_drw2b_prep_all(&e, 2, 2, 2, &sp);
    });
    check_reject("f06_tot_m_exceeds_kmax", [&]() {
        std::vector<Engine::Row> rows(33, Engine::Row{0, 10});
        std::vector<long long> at(66, 10);
        auto e = make_valid_engine(rows, at);
        e.buf_rows_ = 64;
        bool sp = true; return herd_q4_drw2b_prep_all(&e, 2, 16, 17, &sp);
    });
    check_reject("f07_wrong_layer", [&]() {
        std::vector<Engine::Row> rows{{0, 10}, {0, 11}, {1, 12}};
        std::vector<long long> at(6, 10);
        auto e = make_valid_engine(rows, at);
        bool sp = true; return herd_q4_drw2b_prep_all(&e, 1, 1, 2, &sp);
    });
    check_reject("f08_fp16_kv_inactive", [&]() {
        std::vector<Engine::Row> rows{{0, 10}, {0, 11}, {1, 12}};
        std::vector<long long> at(6, 10);
        auto e = make_valid_engine(rows, at);
        g_ctl.fp16_active = false; // kills M07!
        bool sp = true; return herd_q4_drw2b_prep_all(&e, 2, 1, 2, &sp);
    });
    check_reject("f09_rows_of_mismatch", [&]() {
        std::vector<Engine::Row> rows{{0, 10}, {0, 11}, {1, 12}};
        std::vector<long long> at(6, 10);
        auto e = make_valid_engine(rows, at);
        e.n_rows_of_ = 2; // != tot_m(3)
        bool sp = true; return herd_q4_drw2b_prep_all(&e, 2, 1, 2, &sp);
    });
    check_reject("f10_at_null", [&]() {
        std::vector<Engine::Row> rows{{0, 10}, {0, 11}, {1, 12}};
        std::vector<long long> at(6, 10);
        auto e = make_valid_engine(rows, at);
        e.at_ = nullptr;
        bool sp = true; return herd_q4_drw2b_prep_all(&e, 2, 1, 2, &sp);
    });
    check_reject("f11_hot_tail_present", [&]() {
        std::vector<Engine::Row> rows{{0, 10}, {0, 11}, {1, 12}};
        std::vector<long long> at(6, 10);
        auto e = make_valid_engine(rows, at);
        g_ctl.hot_tail = true;
        bool sp = true; return herd_q4_drw2b_prep_all(&e, 2, 1, 2, &sp);
    });
    check_reject("f12_axes_present", [&]() {
        std::vector<Engine::Row> rows{{0, 10}, {0, 11}, {1, 12}};
        std::vector<long long> at(6, 10);
        auto e = make_valid_engine(rows, at);
        static int32_t dummy_axis[3] = {1, 2, 3};
        e.axes_ = dummy_axis;
        g_ctl.has_axes = true;
        bool sp = true; return herd_q4_drw2b_prep_all(&e, 2, 1, 2, &sp);
    });
    // f13: when lin_mixed(4) returns false (e.g. blk.40 non-IMMA idx_k_proj), herd_q4_drw2b_prep_all
    // MUST gracefully fall back via lin_mixed(3)/lin+lin_pair+idx_proj instead of crashing DRW2B capture!
    {
        reset_globals();
        std::vector<Engine::Row> rows{{0, 10}, {0, 11}, {1, 12}};
        std::vector<long long> at(6, 10);
        auto e = make_valid_engine(rows, at);
        e.pos_ = 777777LL;
        g_ctl.lin_mixed_ok = false;
        bool sp = true;
        bool r = herd_q4_drw2b_prep_all(&e, 2, 1, 2, &sp);
        require(r && !sp && e.pos_ == 777777LL, "f13_lin_mixed_fallback",
                "must succeed via lin/lin_pair fallback, keep any_sparse=false & preserve e->pos_");
        require(g_log.prep_rows_calls == 1 && g_log.lin_wo_calls >= 4, "f13_lin_mixed_fallback",
                "fallback must execute wq/wk/wv/idx_k_proj and prep_rows");
        ++passed;
    }
    check_reject("f14_null_kv_cache", [&]() {
        std::vector<Engine::Row> rows{{0, 10}, {0, 11}, {1, 12}};
        std::vector<long long> at(6, 10);
        auto e = make_valid_engine(rows, at);
        g_ctl.null_cache_seq = 1;
        bool sp = true; return herd_q4_drw2b_prep_all(&e, 2, 1, 2, &sp);
    });
    check_reject("f15_gdn_block", [&]() {
        std::vector<Engine::Row> rows{{0, 10}, {0, 11}, {1, 12}};
        std::vector<long long> at(6, 10);
        auto e = make_valid_engine(rows, at);
        e.blocks_[2].gdn = true;
        bool sp = true; return herd_q4_drw2b_prep_all(&e, 2, 1, 2, &sp);
    });
    check_reject("f16_idx_block_gt_31", [&]() {
        std::vector<Engine::Row> rows{{0, 10}, {0, 11}, {1, 12}};
        std::vector<long long> at(6, 10);
        auto e = make_valid_engine(rows, at);
        e.blocks_[2].idx_block = 32;
        bool sp = true; return herd_q4_drw2b_prep_all(&e, 2, 1, 2, &sp);
    });
    check_reject("f17_bad_head_geom", [&]() {
        std::vector<Engine::Row> rows{{0, 10}, {0, 11}, {1, 12}};
        std::vector<long long> at(6, 10);
        auto e = make_valid_engine(rows, at);
        e.n_head_ = 12; e.n_kv_ = 2;
        bool sp = true; return herd_q4_drw2b_prep_all(&e, 2, 1, 2, &sp);
    });
    check_reject("f18_null_idx_seq_buf", [&]() {
        std::vector<Engine::Row> rows{{0, 10}, {0, 11}, {1, 12}};
        std::vector<long long> at(6, 10);
        auto e = make_valid_engine(rows, at);
        g_ctl.null_seq_buf_seq = 1;
        bool sp = true; return herd_q4_drw2b_prep_all(&e, 2, 1, 2, &sp);
    });
    check_reject("f19_hachi_sealed_sub_row", [&]() {
        std::vector<Engine::Row> rows{{0, 10}, {0, 11}, {1, 200}};
        std::vector<long long> at{10, 10, 11, 11, 200, 200};
        auto e = make_valid_engine(rows, at);
        e.recording_ = true; e.direct_ = false;
        providers[1] = reinterpret_cast<void*>(0xBEEF);
        bh::g_hcfg.enabled = true;
        bh::g_hcfg.min_seal_keys = 128;
        bh::Slot sl{}; sl.qwen_bank.sealed = true;
        bh::states()[&e].slots[bh::slot_key(visit(&e, Model::qwen4, 1, 2, 0, 2))] = sl;
        bool sp = true; return herd_q4_drw2b_prep_all(&e, 2, 1, 2, &sp);
    });
    // f20: HachiWare cold-state parity with q4attn() / herd_q4_drw2_prep_pair()!
    // When providers[1] && hcfg.enabled && pos >= min_seal_keys && (!recording_ || direct_),
    // MUST return false EVEN IF bh::states() has not registered `&e` yet (first seal opportunity)! (kills M13!)
    check_reject("f20_hachi_cold_state_unrecorded", [&]() {
        std::vector<Engine::Row> rows{{0, 10}, {0, 11}, {1, 200}};
        std::vector<long long> at{10, 10, 11, 11, 200, 200};
        auto e = make_valid_engine(rows, at);
        e.recording_ = false; e.direct_ = false;
        providers[1] = reinterpret_cast<void*>(0xBEEF);
        bh::g_hcfg.enabled = true;
        bh::g_hcfg.min_seal_keys = 128;
        // Intentionally leave bh::states() empty (cold state before first seal)!
        bool sp = true; return herd_q4_drw2b_prep_all(&e, 2, 1, 2, &sp);
    });

    // --- Invalid `herd_q4_drw2b_attend_sub` calls MUST fail loudly via fail() ---
    auto check_attend_fail = [&](const char* tag, auto fn) {
        reset_globals();
        bool threw = false;
        try { fn(); } catch (const std::runtime_error&) { threw = true; }
        require(threw, tag, "invalid attend_sub args MUST invoke fail()");
        ++passed;
    };
    check_attend_fail("a01_null_engine", [&]() { herd_q4_drw2b_attend_sub(nullptr, 2, 2, false); });
    check_attend_fail("a02_bad_layer", [&]() {
        std::vector<Engine::Row> rows{{0, 10}, {1, 14}};
        std::vector<long long> at{10, 10, 14, 14};
        auto e = make_valid_engine(rows, at);
        herd_q4_drw2b_attend_sub(&e, 99, 2, false);
    });
    check_attend_fail("a03_n_rows_mismatch", [&]() {
        std::vector<Engine::Row> rows{{0, 10}, {1, 14}};
        std::vector<long long> at{10, 10, 14, 14};
        auto e = make_valid_engine(rows, at);
        e.n_rows_of_ = 1;
        herd_q4_drw2b_attend_sub(&e, 2, 2, false);
    });

    std::printf("R4_SEAMS_ALL_OK count=%d\n", passed);
    return 0;
}
'''


def build_and_run_r4_seams(seams_src: str, tag: str) -> subprocess.CompletedProcess:
    sm_musa = strip_comments(preprocess_view(seams_src, MUSA_DEV_MACROS))
    prep_fn = extract_function(sm_musa, "herd_q4_drw2b_prep_all", required=True)
    att_fn = extract_function(sm_musa, "herd_q4_drw2b_attend_sub", required=True)
    assert prep_fn and att_fn
    cpp = (
        SEAMS_HARNESS_PRELUDE
        + "\n// === EXTRACTED REAL SEAMS_CUDA CODE ===\n"
        + prep_fn.full
        + "\n\n"
        + att_fn.full
        + "\n\n"
        + SEAMS_HARNESS_MAIN
    )
    bin_path = compile_cached_cpp(cpp, tag)
    return run_binary(bin_path)


# =============================================================================
# Section 5: Clean Contract Fixture (for Meta-QA when live source is still RED)
# =============================================================================

CLEAN_SEAMS_DRW2B_SNIPPET = r'''
#if defined(__MUSA_BUILD__)
extern "C" __attribute__((visibility("default"))) bool herd_q4_drw2b_prep_all(
    void* engine_ptr, int il, int hit_n, int sub_m, bool* out_any_sparse) noexcept {
    if (out_any_sparse) *out_any_sparse = false;
    if (!engine_ptr || !out_any_sparse || !original_q4attn || !original_q4store) return false;
    if (hit_n < 1 || hit_n > 8 || sub_m < 2 || sub_m > 8) return false;
    const int tot_m = hit_n + sub_m;
    if (tot_m < 3 || tot_m > 16 || tot_m > herd::qsa_fp16::Fp16RowCaches::kMax) return false;
    try {
        auto* e = dynamic_cast<Qwen4*>(static_cast<Engine*>(engine_ptr));
        if (!e || !q4compressed(e) || !saw() || !q4_fp16_kv_active(e)) return false;
        if (tot_m > e->buf_rows_) return false;
        if (il < 0 || il >= int(e->blocks_.size()) || il != e->n_layer_) return false;
        auto& b = e->blocks_[size_t(il)];
        if (b.gdn || e->head_dim_ != 256 || !q4_prep5in1_heads_ok(e->n_head_, e->n_kv_)) return false;
        if (!e->rows_of_ || e->n_rows_of_ != tot_m || !e->at_ || e->axes_) return false;
        if (!e->xn_ || !e->qg_ || !e->q_ || !e->kraw_ || !e->v_) return false;
        if (!b.wq.p || !b.wk.p || !b.wv.p || !b.q_norm.p || !b.k_norm.p) return false;
        for (int r = 0; r < tot_m; ++r) {
            uint16_t *hk = nullptr, *hv = nullptr;
            if (q4_hot_tail_ptrs(e, il, e->rows_of_[r].seq, hk, hv)) return false;
            int64_t f0 = 0;
            if (e->turns(e->rows_of_[r].pos, 1, &f0) != nullptr) return false;
        }
        if (b.idx_block > 0) {
            if (e->idx_dim_ != 128 || b.idx_block > 31 || !b.idx_k_proj.p || !b.idx_k_norm.p ||
                !b.idx_raw_ring || !b.idx_pool || !e->idx_kraw_) return false;
        }
        bool any_sparse = false;
        if (b.idx_block > 0) {
            for (int r = hit_n; r < tot_m; ++r) {
                const auto saved = std::exchange(e->pos_, e->rows_of_[r].pos);
                const int room = e->room(1);
                e->pos_ = saved;
                if (room > e->qsa_dense_limit(b.idx_block)) any_sparse = true;
            }
            if (any_sparse && (!b.idx_q_proj.p || !b.idx_q_norm.p || !e->idx_qraw_ || !e->idx_q_)) return false;
        }
        if (providers[1]) {
            const auto& hcfg = bh::q4_hachi_cfg();
            if (hcfg.enabled) {
                const auto it = bh::states().find(e);
                const auto* st_ptr = (it != bh::states().end()) ? &it->second : nullptr;
                for (int r = hit_n; r < tot_m; ++r) {
                    const int seq = e->rows_of_[r].seq;
                    if (bh::images(*e, seq).empty() && e->rows_of_[r].pos >= hcfg.min_seal_keys) {
                        if (!e->recording_ || e->direct_) return false;
                        if (st_ptr) {
                            const auto info = visit(e, Model::qwen4, seq, il, 0, il);
                            if (auto sit = st_ptr->slots.find(bh::slot_key(info));
                                sit != st_ptr->slots.end() && sit->second.qwen_bank.sealed) {
                                return false;
                            }
                        }
                    }
                }
            }
        }
        herd::qsa_fp16::Fp16RowCaches fkc{}, fvc{};
        herd::qsa_fp16::Fp16IdxRowPtrs idx_rows{};
        for (int r = 0; r < tot_m; ++r) {
            const int seq = e->rows_of_[r].seq;
            const auto c = q4cache(e, b, seq);
            if (!c.k || !c.v) return false;
            fkc.ptr[r] = reinterpret_cast<uint16_t*>(c.k);
            fvc.ptr[r] = reinterpret_cast<uint16_t*>(c.v);
            if (b.idx_block > 0) {
                idx_rows.raw_ring[r] = static_cast<float*>(e->seq_buf(seq, b.idx_raw_ring));
                idx_rows.pool[r] = static_cast<float*>(e->seq_buf(seq, b.idx_pool));
                if (!idx_rows.raw_ring[r] || !idx_rows.pool[r]) return false;
            }
        }
        bool projected = false;
        if (b.idx_block > 0) {
            if (any_sparse) {
                const Dev* w5[]{&b.wq, &b.wk, &b.wv, &b.idx_q_proj, &b.idx_k_proj};
                float* y5[]{e->qg_, e->kraw_, e->v_, e->idx_qraw_, e->idx_kraw_};
                projected = e->lin_mixed(w5, y5, 5, tot_m);
            } else {
                const Dev* w4[]{&b.wq, &b.wk, &b.wv, &b.idx_k_proj};
                float* y4[]{e->qg_, e->kraw_, e->v_, e->idx_kraw_};
                projected = e->lin_mixed(w4, y4, 4, tot_m);
            }
        } else {
            const Dev* w3[]{&b.wq, &b.wk, &b.wv};
            float* y3[]{e->qg_, e->kraw_, e->v_};
            projected = e->lin_mixed(w3, y3, 3, tot_m);
        }
        if (!projected) return false;
        const bool fuse_idx_q = (b.idx_block > 0 && any_sparse && e->idx_dim_ == 128 && e->idx_heads_ > 0);
        herd::qsa_fp16::q4_prep_fp16_rows_host_musa(
            e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
            fkc, fvc,
            b.idx_block > 0 ? e->idx_kraw_ : nullptr,
            b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
            idx_rows, b.idx_block, e->n_rot_, e->theta_scale_, e->rms_eps_, tot_m, e->at_, e->st_,
            e->n_head_, e->n_kv_,
            fuse_idx_q ? e->idx_qraw_ : nullptr,
            fuse_idx_q ? fp(b.idx_q_norm) : nullptr,
            fuse_idx_q ? e->idx_q_ : nullptr,
            fuse_idx_q ? e->idx_heads_ : 0);
        *out_any_sparse = any_sparse;
        return true;
    } catch (...) {
        return false;
    }
}

extern "C" __attribute__((visibility("default"))) void herd_q4_drw2b_attend_sub(
    void* engine_ptr, int il, int sub_m, bool any_sparse) {
    auto* e = dynamic_cast<Qwen4*>(static_cast<Engine*>(engine_ptr));
    if (!e || il < 0 || il >= int(e->blocks_.size()) || !e->rows_of_ || e->n_rows_of_ != sub_m || !e->at_) {
        fail("herd_q4_drw2b_attend_sub: invalid arguments");
    }
    auto& b = e->blocks_[size_t(il)];
    const size_t hq = size_t(e->n_head_) * size_t(e->head_dim_);
    const float scale = e->attn_scale_;
    bool row_sparse[herd::qsa_fp16::Fp16RowCaches::kMax]{};
    int dense_rows = 0;
    size_t score_need = 0;
    for (int i = 0; i < sub_m; ++i) {
        const auto saved = std::exchange(e->pos_, e->rows_of_[i].pos);
        const int room = e->room(1);
        e->pos_ = saved;
        if (b.idx_block > 0 && room > e->qsa_dense_limit(b.idx_block)) {
            row_sparse[i] = true;
        } else {
            ++dense_rows;
            const int sp = herd::qsa_fp16::calc_fp16_splits(std::max(1, room), herd::qsa_fp16::kFp16MaxSplits);
            score_need += size_t(e->n_head_) * size_t(sp) * size_t(herd::qsa_fp16::kFp16RecordFloats);
        }
    }
    bool ph128_done = false;
    if (dense_rows > 0 && score_need <= e->score_floats_) {
        herd::qsa_fp16::Fp16Seqs fseqs{};
        float* score_at = e->score_;
        for (int i = 0; i < sub_m; ++i) {
            if (row_sparse[i]) continue;
            const auto& r = e->rows_of_[i];
            const auto c = q4cache(e, b, r.seq);
            const auto saved = std::exchange(e->pos_, r.pos);
            const int keys1 = e->room(1);
            e->pos_ = saved;
            auto& row = fseqs.row[fseqs.n++];
            row = {};
            row.q = e->q_ + size_t(i) * hq;
            row.out = e->att_ + size_t(i) * hq;
            row.k_fp16 = reinterpret_cast<uint16_t*>(c.k);
            row.v_fp16 = reinterpret_cast<uint16_t*>(c.v);
            row.at = e->at_ + 2 * i;
            row.keys = keys1;
            row.tokens = 1;
            row.row_base = i;
            const int sp = herd::qsa_fp16::calc_fp16_splits(std::max(1, keys1), herd::qsa_fp16::kFp16MaxSplits);
            const size_t stride = size_t(sp) * size_t(herd::qsa_fp16::kFp16RecordFloats);
            row.score = score_at;
            row.score_stride = int(stride);
            score_at += size_t(e->n_head_) * stride;
        }
        if (fseqs.n > 0) {
            const bool use_ph128 = (!any_sparse && dense_rows == sub_m && q4_can_perhead128_wo(e, b, sub_m));
            herd::qsa_fp16::attend_fp16_seqs_musa(
                fseqs, e->n_head_, e->n_kv_, scale, e->st_,
                use_ph128 ? e->qg_ : nullptr,
                use_ph128 ? e->q8_ : nullptr,
                use_ph128 ? sub_m : 0,
                use_ph128 ? &ph128_done : nullptr);
            if (ph128_done) {
                herd_imma_arm_pending_perhead128(e->att_, e->q8_, int(b.wo.n_in), sub_m, e->st_);
            }
        }
        if (any_sparse) {
            for (int i = 0; i < sub_m; ++i) {
                if (!row_sparse[i]) continue;
                const auto& r = e->rows_of_[i];
                const auto c = q4cache(e, b, r.seq);
                auto* pool = b.idx_block > 0 ? static_cast<float*>(e->seq_buf(r.seq, b.idx_pool)) : nullptr;
                const auto saved = std::exchange(e->pos_, r.pos);
                const int room = e->room(1);
                e->pos_ = saved;
                q4apply(e, b, c, r.seq, il, i, r.pos, 1, e->at_ + 2 * i, room, pool, true, true, false);
            }
        }
    } else {
        for (int i = 0; i < sub_m; ++i) {
            const auto& r = e->rows_of_[i];
            const auto c = q4cache(e, b, r.seq);
            auto* pool = b.idx_block > 0 ? static_cast<float*>(e->seq_buf(r.seq, b.idx_pool)) : nullptr;
            const auto saved = std::exchange(e->pos_, r.pos);
            const int room = e->room(1);
            e->pos_ = saved;
            q4apply(e, b, c, r.seq, il, i, r.pos, 1, e->at_ + 2 * i, room, pool, row_sparse[i], true, false);
        }
    }
    if (ph128_done) e->lin(b.wo, e->att_, e->ao_, sub_m);
    else q4project_out(e, b, sub_m);
}
#endif
'''


def _make_clean_hip_fixture(live_hip: str) -> str:
    """Synthesize a clean contract-compliant HIP copy strictly for meta-QA mutant testing if live is RED."""
    s = live_hip
    if "idx_kraw_prev" not in s:
        s = s.replace(
            "    int idx_q_head = 0) {",
            "    int idx_q_head = 0,\n"
            "    const float* __restrict__ idx_kraw_prev = nullptr,\n"
            "    long long p_prev = -1) {",
            1,
        )
        s = s.replace(
            "                        const float* src = (pk >= p0_idx)\n"
            "                            ? (idx_kraw_cur + size_t(pk - p0_idx) * kIdxDim)\n"
            "                            : (idx_raw_ring + size_t(pk & (kIdxRing - 1)) * kIdxDim);",
            "                        const float* src;\n"
            "                        if (idx_kraw_prev != nullptr) {\n"
            "                            src = (pk == target_pos) ? idx_kraw_row\n"
            "                                : (pk == p_prev)     ? idx_kraw_prev\n"
            "                                                     : (idx_raw_ring + size_t(pk & (kIdxRing - 1)) * kIdxDim);\n"
            "                        } else {\n"
            "                            src = (pk >= p0_idx)\n"
            "                                ? (idx_kraw_cur + size_t(pk - p0_idx) * kIdxDim)\n"
            "                                : (idx_raw_ring + size_t(pk & (kIdxRing - 1)) * kIdxDim);\n"
            "                        }",
            1,
        )
        s = s.replace(
            "        const bool prev_same = (ring && r > 0 && pick_rr(r - 1) == ring);\n"
            "        const long long p0_idx = prev_same ? at[2 * (r - 1)] : p;\n"
            "        const float* idx_cur = idx_kraw + size_t(prev_same ? (r - 1) : r) * kIdxDim;\n"
            "        q4_prep_fp16_body<3, N_HEAD, N_KV>(\n"
            "            sm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,\n"
            "            idx_kraw + size_t(r) * kIdxDim, idx_cur, idx_k_norm, ring, pool,\n"
            "            idx_block, n_rot, theta_scale, p, p0_idx, trn, eps);",
            "        int prev_idx = -1;\n"
            "        if (ring != nullptr) {\n"
            "            for (int j = r - 1; j >= 0; --j) {\n"
            "                if (pick_rr(j) == ring) { prev_idx = j; break; }\n"
            "            }\n"
            "        }\n"
            "        const long long p_prev = (prev_idx >= 0) ? at[2 * prev_idx] : -1LL;\n"
            "        const float* idx_prev = (prev_idx >= 0) ? (idx_kraw + size_t(prev_idx) * kIdxDim) : nullptr;\n"
            "        q4_prep_fp16_body<3, N_HEAD, N_KV>(\n"
            "            sm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,\n"
            "            idx_kraw + size_t(r) * kIdxDim, idx_kraw + size_t(r) * kIdxDim, idx_k_norm, ring, pool,\n"
            "            idx_block, n_rot, theta_scale, p, p, trn, eps,\n"
            "            nullptr, nullptr, nullptr, 0, idx_prev, p_prev);",
            1,
        )
    return s


# =============================================================================
# Section 6: Unit Test Suite (R1..R5)
# =============================================================================

class TestWaveX9b1Drw2bQsaPrep(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hip_src = HIP_PATH.read_text(encoding="utf-8")
        cls.seams_src = SEAMS_PATH.read_text(encoding="utf-8")

    def _assert_no_errs(self, errs: List[Tuple[str, str]], label: str) -> None:
        if errs:
            lines = [f"  - [{code}] {msg}" for code, msg in errs]
            self.fail(f"{label} failed with {len(errs)} violation(s):\n" + "\n".join(lines))

    def test_r1_host4_nonadjacent_prev_static(self) -> None:
        errs = audit_r1_hip_static(self.hip_src) + audit_r1_seams_static(self.seams_src)
        self._assert_no_errs(errs, "R1_HOST4_NONADJACENT_PREV_STATIC")

    def test_r2_host4_256t_nonadjacent_idxp_0ulp(self) -> None:
        res = build_and_run_r2_r3(self.hip_src, "r2", "x9b1_live_r2")
        self.assertEqual(
            res.returncode, 0,
            f"R2_HOST4_256T_NONADJACENT_IDXP_0ULP failed (rc={res.returncode}):\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
        )
        self.assertIn("R2_HOST4_ALL_OK count=15", res.stdout)

    def test_r3_window_kernel_backward_compat_0ulp(self) -> None:
        res = build_and_run_r2_r3(self.hip_src, "r3", "x9b1_live_r3")
        self.assertEqual(
            res.returncode, 0,
            f"R3_WINDOW_KERNEL_BACKWARD_COMPAT_0ULP failed (rc={res.returncode}):\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
        )
        self.assertIn("R3_WINDOW_ALL_OK count=8", res.stdout)

    def test_r4_seams_drw2b_prep_and_attend_matrix(self) -> None:
        res = build_and_run_r4_seams(self.seams_src, "x9b1_live_r4")
        self.assertEqual(
            res.returncode, 0,
            f"R4_SEAMS_DRW2B_PREP_AND_ATTEND_MATRIX failed (rc={res.returncode}):\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
        )
        self.assertIn("R4_SEAMS_ALL_OK count=35", res.stdout)

    def test_r5_adversarial_single_fault_mutants(self) -> None:
        """Verify 13/13 single-fault scalpel mutants are killed by R1..R4."""
        live_hip_errs = audit_r1_hip_static(self.hip_src)
        live_seams_errs = audit_r1_seams_static(self.seams_src)
        live_r4_res = None
        if not live_seams_errs:
            live_r4_res = build_and_run_r4_seams(self.seams_src, "x9b1_live_r4_probe")
        live_hip_ready = not live_hip_errs
        live_seams_ready = (not live_seams_errs) and (live_r4_res is not None and live_r4_res.returncode == 0)

        base_hip = self.hip_src if live_hip_ready else _make_clean_hip_fixture(self.hip_src)
        base_seams = self.seams_src if live_seams_ready else CLEAN_SEAMS_DRW2B_SNIPPET

        # Baseline sanity: clean base MUST pass R1..R4 with 0 false positives!
        self._assert_no_errs(audit_r1_hip_static(base_hip), "R5_BASE_HIP_STATIC")
        self._assert_no_errs(audit_r1_seams_static(base_seams), "R5_BASE_SEAMS_STATIC")
        r2_ok = build_and_run_r2_r3(base_hip, "r2", "x9b1_m_base_r2")
        self.assertEqual(r2_ok.returncode, 0, f"R5 base R2 failed:\n{r2_ok.stderr}")
        r3_ok = build_and_run_r2_r3(base_hip, "r3", "x9b1_m_base_r3")
        self.assertEqual(r3_ok.returncode, 0, f"R5 base R3 failed:\n{r3_ok.stderr}")
        r4_ok = build_and_run_r4_seams(base_seams, "x9b1_m_base_r4")
        self.assertEqual(r4_ok.returncode, 0, f"R5 base R4 failed:\n{r4_ok.stderr}")

        def mutate_in_func(src: str, fname: str, old_re: str, repl: str) -> str:
            fn = extract_function(src, fname, required=True)
            assert fn
            new_full, n_sub = re.subn(old_re, repl, fn.full, count=1, flags=re.DOTALL)
            self.assertEqual(n_sub, 1, f"Mutant anchor not matched in {fname}: {old_re!r}")
            return src[: fn.start] + new_full + src[fn.end :]

        # --- M01: host4 reverts to checking ONLY r - 1 (killed by BOTH R1 static AND R2 live reverse-CTA!) ---
        host4_fn = extract_function(base_hip, "q4_prep_fp16_rows_host4_musa_kernel", required=True)
        assert host4_fn
        m_for = re.search(r"for\s*\(\s*int\s+(\w+)\s*=\s*r\s*-\s*1\s*;\s*\1\s*>=\s*0\s*;\s*--\1\s*\)\s*\{", host4_fn.full)
        self.assertIsNotNone(m_for, "M01 anchor for-loop not found in host4")
        assert m_for
        rb_for = find_matching(host4_fn.full, m_for.end() - 1, "{", "}")
        self.assertGreater(rb_for, m_for.end() - 1, "M01 unbalanced for-loop braces")
        m01_full = (
            host4_fn.full[: m_for.start()]
            + "if (r > 0 && pick_rr(r - 1) == ring) { prev_idx = r - 1; }"
            + host4_fn.full[rb_for + 1 :]
        )
        m01_hip = base_hip[: host4_fn.start] + m01_full + base_hip[host4_fn.end :]
        m01_st = [c for c, _ in audit_r1_hip_static(m01_hip)]
        self.assertIn("R1_HOST4_NO_BACKWARD_SCAN", m01_st, "M01 must be killed by R1 static")
        m01_r2 = build_and_run_r2_r3(m01_hip, "r2", "x9b1_m01")
        self.assertNotEqual(m01_r2.returncode, 0, "M01 (r-1 only) MUST be killed by R2 live non-adjacent test!")
        self.assertIn("idx_pool 0-ULP MISMATCH", m01_r2.stderr)

        # --- M02: body<3> mis-indexes pk == p_prev as `idx_kraw_cur + (pk - p0_idx)` (killed by R2 live!) ---
        m02_hip = mutate_in_func(
            base_hip,
            "q4_prep_fp16_body",
            r":\s*\(\s*pk\s*==\s*p_prev\s*\)\s*\?\s*idx_kraw_prev",
            ": (pk == p_prev) ? (idx_kraw_cur + size_t(pk - p0_idx) * kIdxDim)",
        )
        m02_r2 = build_and_run_r2_r3(m02_hip, "r2", "x9b1_m02")
        self.assertNotEqual(m02_r2.returncode, 0, "M02 (bad prev offset) MUST be killed by R2 live!")

        # --- M03: host4 drops `ring != nullptr` null guard before matching pick_rr(j) == ring (killed by R1!) ---
        m03_hip = mutate_in_func(
            base_hip,
            "q4_prep_fp16_rows_host4_musa_kernel",
            r"if\s*\(\s*ring\s*(?:!=\s*nullptr\s*)?\)\s*\{",
            "if (true) {",
        )
        m03_st = [c for c, _ in audit_r1_hip_static(m03_hip)]
        self.assertIn("R1_HOST4_NULL_RING_GUARD_MISSING", m03_st, "M03 must be killed by R1 null-ring guard audit")

        # --- M04: body<3> breaks window `pk >= p0_idx` path, falling back to idx_raw_ring for pk=target_pos-2 ---
        m04_hip = mutate_in_func(
            base_hip,
            "q4_prep_fp16_body",
            r"\(\s*pk\s*>=\s*p0_idx\s*\)\s*\?\s*\(\s*idx_kraw_cur\s*\+\s*size_t\s*\(\s*pk\s*-\s*p0_idx\s*\)\s*\*\s*kIdxDim\s*\)",
            "(pk == target_pos) ? idx_kraw_row",
        )
        m04_r3 = build_and_run_r2_r3(m04_hip, "r3", "x9b1_m04")
        self.assertNotEqual(m04_r3.returncode, 0, "M04 (window reads ring instead of kraw) MUST be killed by R3!")
        self.assertIn("WINDOW_READ_RING_INSTEAD_OF_KRAW_FOR_PK_GE_P0", m04_r3.stderr)

        # --- M05: prep_all drops `tot_m <= e->buf_rows_` guard (killed by R4 f05!) ---
        m05_seams = mutate_in_func(
            base_seams,
            "herd_q4_drw2b_prep_all",
            r"(?:tot_m\s*>\s*e->buf_rows_|e->buf_rows_\s*<\s*tot_m)",
            "false",
        )
        m05_r4 = build_and_run_r4_seams(m05_seams, "x9b1_m05")
        self.assertNotEqual(m05_r4.returncode, 0, "M05 (missing buf_rows guard) MUST be killed by R4 f05!")
        self.assertIn("[f05_tot_m_exceeds_buf_rows]", m05_r4.stderr)

        # --- M06: prep_all scans only hit rows `[0..hit_n-1]` instead of sub rows `[hit_n..tot_m-1]` (killed by R4 s03!) ---
        m06_seams = mutate_in_func(
            base_seams,
            "herd_q4_drw2b_prep_all",
            r"for\s*\(\s*int\s+(\w+)\s*=\s*hit_n\s*;\s*\1\s*<\s*tot_m\s*;\s*\+\+\1\s*\)",
            r"for (int \1 = 0; \1 < hit_n; ++\1)",
        )
        m06_r4 = build_and_run_r4_seams(m06_seams, "x9b1_m06")
        self.assertNotEqual(m06_r4.returncode, 0, "M06 (any_sparse from hit rows) MUST be killed by R4 s03/s04!")
        self.assertIn("[s03]", m06_r4.stderr)

        # --- M07: prep_all drops `q4_fp16_kv_active(e)` guard (killed by R4 f08!) ---
        m07_seams = mutate_in_func(
            base_seams,
            "herd_q4_drw2b_prep_all",
            r"!\s*q4_fp16_kv_active\s*\(\s*e\s*\)",
            "false",
        )
        m07_r4 = build_and_run_r4_seams(m07_seams, "x9b1_m07")
        self.assertNotEqual(m07_r4.returncode, 0, "M07 (dropped fp16_kv_active guard) MUST be killed by R4 f08!")
        self.assertIn("[f08_fp16_kv_inactive]", m07_r4.stderr)

        # --- M08: attend_sub drops `herd_imma_arm_pending_perhead128(...)` call (killed by R1 & R4 s01!) ---
        m08_seams = mutate_in_func(
            base_seams,
            "herd_q4_drw2b_attend_sub",
            r"herd_imma_arm_pending_perhead128\s*\([^;]*\)\s*;",
            "/* dropped arm */",
        )
        m08_r4 = build_and_run_r4_seams(m08_seams, "x9b1_m08")
        self.assertNotEqual(m08_r4.returncode, 0, "M08 (dropped arm_ph128) MUST be killed by R4 s01!")
        self.assertIn("[s01]", m08_r4.stderr)

        # --- M09: attend_sub enables PerHead128 even when any_sparse == true (killed by R4 s05!) ---
        m09_seams = mutate_in_func(
            base_seams,
            "herd_q4_drw2b_attend_sub",
            r"!\s*any_sparse\s*&&\s*dense_rows\s*==\s*sub_m",
            "true",
        )
        m09_r4 = build_and_run_r4_seams(m09_seams, "x9b1_m09")
        self.assertNotEqual(m09_r4.returncode, 0, "M09 (PerHead128 enabled under sparse) MUST be killed by R4 s05!")
        self.assertIn("[s05]", m09_r4.stderr)

        # --- M10: host4 injects forbidden `__shfl_xor_sync` (killed by R1 static!) ---
        m10_hip = mutate_in_func(
            base_hip,
            "q4_prep_fp16_rows_host4_musa_kernel",
            r"const int blk = int\(blockIdx\.x\);",
            "const int blk = int(blockIdx.x); (void)__shfl_xor_sync(0xffffffffu, blk, 1);",
        )
        m10_st = [c for c, _ in audit_r1_hip_static(m10_hip)]
        self.assertIn("R1_MUSA_SHFL_FORBIDDEN", m10_st, "M10 must be killed by R1 zero-shfl audit")

        # --- M11: prep_all drops `extern "C"` export (killed by R1 static!) ---
        m11_seams = mutate_in_func(
            base_seams,
            "herd_q4_drw2b_prep_all",
            r'extern\s+"C"\s*',
            "",
        )
        m11_st = [c for c, _ in audit_r1_seams_static(m11_seams)]
        self.assertIn("R1_DRW2B_EXTERN_C_MISSING", m11_st, "M11 must be killed by R1 extern-C audit")

        # --- M12: Q4PrepFp16Smem bloats past 1,056 B (killed by R1 g++ static_assert!) ---
        m12_hip = base_hip.replace(
            "float sw_r[8];",
            "float sw_r[8]; int extra_bloat[4];",
            1,
        )
        m12_st = [c for c, _ in audit_r1_hip_static(m12_hip)]
        self.assertIn("R1_PREP_SMEM_GREW", m12_st, "M12 must be killed by R1 SMEM sizeof probe")

        # --- M13: prep_all traps `!e->recording_ || e->direct_` behind `bh::states().find(e)` (killed by R4 f20!) ---
        m13_seams = mutate_in_func(
            base_seams,
            "herd_q4_drw2b_prep_all",
            r"if\s*\(\s*!e->recording_\s*\|\|\s*e->direct_\s*\)\s*return\s+false\s*;",
            "if (bh::states().find(e) != bh::states().end() && (!e->recording_ || e->direct_)) return false;",
        )
        m13_r4 = build_and_run_r4_seams(m13_seams, "x9b1_m13")
        self.assertNotEqual(m13_r4.returncode, 0, "M13 (HachiWare cold-state bypass bug) MUST be killed by R4 f20!")
        self.assertIn("[f20_hachi_cold_state_unrecorded]", m13_r4.stderr)

        # Never report pseudo-green if live repository source fails any X9-B1 contract check!
        if not (live_hip_ready and live_seams_ready):
            self.fail(
                "LIVE_SOURCE_RED (all 13/13 meta-QA mutants verified killable on clean contract fixture, "
                f"but live repo is RED): hip={live_hip_errs}, seams_static={live_seams_errs}, "
                f"seams_r4_stderr={(live_r4_res.stderr.strip() if live_r4_res else 'skipped')}"
            )


if __name__ == "__main__":
    unittest.main()
