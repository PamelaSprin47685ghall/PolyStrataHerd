#!/usr/bin/env python3
"""Wave X7-B Adversarial TDD Suite: FP16 QSA Prep Split/VGPR, idx_q RoPE Fusion & Seqs4 PerHead128.

Ordered Requirement List (N = 5, precedence preserved):
  R1_API_COMPAT_AND_PREP_SPLIT_STATIC
      - Backward-compatible defaulted tail parameters in `qsa_fp16_musa.hpp` (+ `Fp16SeqsRow::row_base = 0`),
        verified statically AND via host `g++ -std=c++20 -fsyntax-only` against legacy & extended calls.
      - All 3 prep kernels (`q4_prep_fp16_musa_kernel`, `q4_prep_fp16_window_musa_kernel`,
        `q4_prep_fp16_rows_host4_musa_kernel`) MUST eliminate `q4_prep_fp16_body<0, ...>` and split by `blk`
        into mutually exclusive early-return `<1>`, `<2>`, `<3>`, `<4>` paths (V=69 -> <=44 fix).
      - MUSA view (`__MUSA_BUILD__=1, __MUSA_ARCH__=210`): 0 `__shfl*`, 0 ballot, 0 atomic, 0 raw
        `rsqrtf/powf/expf/__expf`, 0 divergent `__syncthreads()` (`MODE==4` barriers strictly outside
        `if (itid < kIdxDim)`), `sizeof(Q4PrepFp16Smem) == 1,056 B` (+0 B), 0 large local arrays,
        and 0 raw `__musa_*` leaks into host fallback view.

  R2_LIVE_256FIBER_IDX_Q_PREP_ORACLE_AND_MMU
      - Compiles & runs REAL `q4_prep_fp16_body`, all 3 prep kernels, and all 3 host launchers from
        `qsa_fp16_musa.hip` under a 256-fiber Byte-Level Guarded-SMEM race detector (4 adversarial warp
        schedules catching RAW/WAR/WAW/UNINIT/OOB/DIVERGENT_BARRIER) + `mprotect` MMU tail-guard pages
        and read-only input pages.
      - Algorithm G Coordinate Axes (entry x head_geom x has_idx_k x has_idx_q x norm/n_rot x
        rows/last_only/chunk_split x at_mode x warp_sched) verified simultaneously across ALL 4 modes:
        MODE==1 (Q), MODE==2 (K/V FP16), MODE==3 (idx_raw_ring & idx_pool incl. same-seq `prev_same`
        chunk=3+2 boundary), MODE==4 (`idx_q_out` vs upstream `head_norm_rope_kernel<false>` oracle),
        plus exact `grid.x` CTA count and `drw2` 1-row MMU tail-guard OOB trap.

  R3_LIVE_SEQS4_PERHEAD128_0ULP_WITNESS
      - Static contract: `ov_fp16_seqs4_scan_kernel<false>` MUST keep `qg_gate/ph128_out == nullptr` via
        `if constexpr (DirectSplit1)` (0 VGPR growth on split scan); host `<false>` launch MUST pass
        `nullptr, nullptr, 0`; `<true>` and `ov_fp16_seqs4_merge_kernel` forward `row_idx = rb + t`.
      - Compiles & runs REAL `attend_fp16_dense_musa` (oracle) vs REAL `attend_fp16_seqs_musa` under live
        128T/256T fiber execution with MMU tail-guard across Algorithm G coordinates:
        DirectSplit1=true, multi-split Merge (full 16/2 heads), same-chunk mixed `sp=1 + sp>1`,
        multi-chunk `n=5` with `second_room` transition across `room_change`, interleaved `split_rows` +
        `direct_rows` sharing one `ph128_out` table via `row_base`, `at==nullptr`, degenerate `n_keys==0`,
        empty `seqs.n==0`, and partial-null PerHead128 guards (`qg_gate==null` or `ph128_total_rows==0`).
      - Verifies 0-ULP bit-identical `u8_codes`, `h_scale`, `h_bias` (`131072u - (lsum << 3)`), `output`,
        and strict non-clobber sentinels on inactive output buffers.

  R4_SEAMS_CUDA_3_SITES_AND_GUARDS
      - Dual-view (MUSA + non-MUSA/CUDA) semantic audit of `features/turboquant-kv/src/seams_cuda.cpp`:
        `q4attn`, `herd_q4_drw2_prep_pair`, and `q4rows` (fusing `idx_q`, preserving mRoPE/SAW4/CUDA
        fallbacks without double launch, setting `row.row_base = i`, strictly gating `use_ph128` on
        `!any_sparse && dense_rows == n && q4_can_perhead128_wo`, arming `herd_imma_arm_pending_perhead128`).

  R5_META_QA_CLEAN_FIXTURES_AND_SCALPEL_MUTANTS
      - Clean fixture zero-false-positive proof + 12 adversarial single-fault scalpel mutants spanning R1..R4
        (both static auditors AND live 256-fiber / 128-fiber / MMU runtime witnesses).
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
HPP_PATH = ROOT / "features" / "turboquant-kv" / "include" / "qsa_fp16_musa.hpp"
HIP_PATH = ROOT / "features" / "turboquant-kv" / "src" / "qsa_fp16_musa.hip"
SEAMS_PATH = ROOT / "features" / "turboquant-kv" / "src" / "seams_cuda.cpp"
MUSA_COMPAT_INC = ROOT / "features" / "musa-compat" / "include"
TQ_INC = ROOT / "features" / "turboquant-kv" / "include"

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x7b_qsa_fp16_v2"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)

ORDERED_REQS = (
    "R1_API_COMPAT_AND_PREP_SPLIT_STATIC",
    "R2_LIVE_256FIBER_IDX_Q_PREP_ORACLE_AND_MMU",
    "R3_LIVE_SEQS4_PERHEAD128_0ULP_WITNESS",
    "R4_SEAMS_CUDA_3_SITES_AND_GUARDS",
    "R5_META_QA_CLEAN_FIXTURES_AND_SCALPEL_MUTANTS",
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

PREP_KERNELS = (
    "q4_prep_fp16_musa_kernel",
    "q4_prep_fp16_window_musa_kernel",
    "q4_prep_fp16_rows_host4_musa_kernel",
)


# =============================================================================
# Section 1: Comment Stripper, Preprocessor Slicer & Balanced AST Helpers
# =============================================================================

def strip_comments(src: str) -> str:
    """Strip C/C++ comments while preserving string literals and line count."""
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


def _eval_pp_expr(expr: str, macros: Dict[str, Optional[int]]) -> bool:
    s = expr.strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if macros.get(name) is not None else "0"

    s = re.sub(r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)", repl_defined, s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)

    def repl_ident(m: re.Match[str]) -> str:
        w = m.group(0)
        if w in ("and", "or", "not"):
            return w
        val = macros.get(w)
        return str(0 if val is None else val)

    s = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_view(src: str, macros: Dict[str, Optional[int]]) -> str:
    """Resolve `#if/#ifdef/#ifndef/#elif/#else/#endif` for a target macro profile."""
    out: List[str] = []
    stack: List[Tuple[bool, bool, bool]] = []
    for line in src.splitlines(keepends=True):
        st = line.strip()
        if st.startswith("#"):
            m_if = re.match(r"^#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", st)
            if m_if:
                kw, rest = m_if.group(1), m_if.group(2).strip()
                parent_on = all(x[1] for x in stack)
                if kw == "if":
                    cond = _eval_pp_expr(rest, macros) if parent_on else False
                    stack.append((parent_on, parent_on and cond, cond))
                    out.append("\n")
                    continue
                if kw == "ifdef":
                    name = rest.split()[0] if rest else ""
                    cond = (macros.get(name) is not None) if parent_on else False
                    stack.append((parent_on, parent_on and cond, cond))
                    out.append("\n")
                    continue
                if kw == "ifndef":
                    name = rest.split()[0] if rest else ""
                    cond = (macros.get(name) is None) if parent_on else False
                    stack.append((parent_on, parent_on and cond, cond))
                    out.append("\n")
                    continue
                if kw == "elif" and stack:
                    p_on, _, taken = stack.pop()
                    cond = (not taken) and p_on and _eval_pp_expr(rest, macros)
                    stack.append((p_on, cond, taken or cond))
                    out.append("\n")
                    continue
                if kw == "else" and stack:
                    p_on, _, taken = stack.pop()
                    cond = (not taken) and p_on
                    stack.append((p_on, cond, True))
                    out.append("\n")
                    continue
                if kw == "endif" and stack:
                    stack.pop()
                    out.append("\n")
                    continue
        out.append(line if all(x[1] for x in stack) else "\n")
    return "".join(out)


def find_matching(s: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(s)
    while i < n:
        c = s[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                if s[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if s[i] == q:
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


def split_top_args(arg_text: str) -> List[str]:
    args: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in arg_text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail or args:
        args.append(tail)
    return args


@dataclass
class FuncSpan:
    name: str
    full: str
    header: str
    body: str
    start: int
    end: int


def extract_function(src: str, name: str, required: bool = True) -> Optional[FuncSpan]:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        lp = m.end() - 1
        rp = find_matching(src, lp, "(", ")")
        if rp < 0:
            continue
        k = rp + 1
        while k < len(src) and src[k] in " \t\r\n":
            k += 1
        while True:
            mt = re.match(r"(?:noexcept|const)\b", src[k:])
            if not mt:
                break
            k += mt.end()
            while k < len(src) and src[k] in " \t\r\n":
                k += 1
        if k >= len(src) or src[k] != "{":
            continue
        rb = find_matching(src, k, "{", "}")
        if rb < 0:
            continue
        line_start = src.rfind("\n", 0, m.start()) + 1
        prelude_start = line_start
        for _ in range(5):
            prev_nl = src.rfind("\n", 0, max(0, prelude_start - 1))
            prev_line = src[prev_nl + 1 : prelude_start].strip()
            if prev_line.startswith((
                "template", "__global__", "__device__", "__host__", "extern", "static", "inline",
            )):
                prelude_start = prev_nl + 1
            else:
                break
        return FuncSpan(
            name=name,
            full=src[prelude_start : rb + 1],
            header=src[prelude_start:k],
            body=src[k + 1 : rb],
            start=prelude_start,
            end=rb + 1,
        )
    if required:
        raise AssertionError(f"Function definition not found: {name}")
    return None


def extract_declaration(src: str, name: str) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        lp = m.end() - 1
        rp = find_matching(src, lp, "(", ")")
        if rp < 0:
            continue
        semi = src.find(";", rp + 1)
        if semi < 0 or "{" in src[rp + 1 : semi]:
            continue
        line_start = src.rfind("\n", 0, m.start()) + 1
        return src[line_start : semi + 1]
    return None


def find_divergent_syncthreads(body: str) -> List[str]:
    hits: List[str] = []
    tid_re = re.compile(r"\b(?:tid|itid|threadIdx\.x|lane|l16|hh|sub|warp|k2|k4|local_tid)\b")
    for m in re.finditer(r"\bif\s*\(", body):
        lp = m.end() - 1
        rp = find_matching(body, lp, "(", ")")
        if rp < 0:
            continue
        cond = body[lp + 1 : rp]
        if not tid_re.search(cond):
            continue
        k = rp + 1
        while k < len(body) and body[k] in " \t\r\n":
            k += 1
        if k >= len(body):
            continue
        if body[k] == "{":
            rb = find_matching(body, k, "{", "}")
            if rb < 0:
                continue
            sub = body[k + 1 : rb]
        else:
            semi = body.find(";", k)
            sub = body[k : semi + 1] if semi >= 0 else body[k:]
        if "__syncthreads" in sub:
            hits.append(f"if ({cond.strip()}) contains __syncthreads()")
        elif re.search(r"\breturn\b", sub):
            # Thread-index-dependent early return before a later __syncthreads() in the same enclosing block -> deadlock!
            # Walk forward in the same brace depth to see if __syncthreads() follows.
            depth = 0
            scan_start = (rb + 1) if body[k] == "{" else ((semi + 1) if semi >= 0 else len(body))
            rest_same_block: List[str] = []
            for ch in body[scan_start:]:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    if depth == 0:
                        break
                    depth -= 1
                rest_same_block.append(ch)
            if "__syncthreads" in "".join(rest_same_block):
                hits.append(f"if ({cond.strip()}) early-returns before later __syncthreads()")
    return hits


def find_large_local_arrays(body: str) -> List[str]:
    hits: List[str] = []
    masked = re.sub(r"__shared__\s+[^;{}]+;", "", body)
    pat = re.compile(
        r"\b(?:float|int|int32_t|uint32_t|uint16_t|uint8_t|uint64_t|double|float2|float4|uint4)\s+"
        r"([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]"
    )
    for m in pat.finditer(masked):
        cnt = int(m.group(2))
        if cnt >= 32:
            hits.append(f"{m.group(1)}[{cnt}]")
    return hits


def mask_lambda_bodies(code: str) -> str:
    """Replace lambda bodies (`[...](...) { ... }`) with empty `{}` so top-level call scans ignore deferred lambdas."""
    out: List[str] = []
    i = 0
    n = len(code)
    pat = re.compile(r"\[[^\]]*\]\s*(?:\([^)]*\)\s*)?(?:mutable\s*)?(?:noexcept\s*)?(?:->\s*[^\{]+)?\{")
    while i < n:
        m = pat.search(code, i)
        if not m:
            out.append(code[i:])
            break
        # Ensure `[` is not an array subscript like `arr[i]`
        prev_idx = m.start() - 1
        while prev_idx >= 0 and code[prev_idx] in " \t\r\n":
            prev_idx -= 1
        if prev_idx >= 0 and (code[prev_idx].isalnum() or code[prev_idx] in "_)]"):
            out.append(code[i : m.start() + 1])
            i = m.start() + 1
            continue
        lb = m.end() - 1
        rb = find_matching(code, lb, "{", "}")
        if rb < 0:
            out.append(code[i:])
            break
        out.append(code[i : lb + 1])
        out.append("/*lambda_body*/}")
        i = rb + 1
    return "".join(out)


def mutate_once(text: str, pattern: str, repl: str, desc: str) -> str:
    out, cnt = re.subn(pattern, repl, text, count=1, flags=re.MULTILINE | re.DOTALL)
    if cnt != 1:
        raise AssertionError(f"Mutant '{desc}' matched {cnt} times (expected 1)")
    return out


def compile_cached_cpp(
    cpp_src: str,
    tag: str,
    extra_flags: Sequence[str] = (),
    syntax_only: bool = False,
) -> pathlib.Path:
    h = hashlib.sha256((cpp_src + "|".join(extra_flags) + str(syntax_only)).encode()).hexdigest()[:16]
    src_path = BUILD_CACHE / f"{tag}_{h}.cpp"
    exe_path = BUILD_CACHE / f"{tag}_{h}.bin"
    if not syntax_only and exe_path.exists():
        return exe_path
    src_path.write_text(cpp_src)
    cmd = ["g++", "-std=c++20", "-O2", f"-I{TQ_INC}", f"-I{MUSA_COMPAT_INC}"] + list(extra_flags)
    if syntax_only:
        cmd += ["-fsyntax-only", str(src_path)]
    else:
        cmd += [str(src_path), "-lm", "-o", str(exe_path)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        raise AssertionError(f"g++ failed ({tag}, {src_path}):\n{res.stderr}")
    return exe_path


# =============================================================================
# Section 2: R1 Static Auditor (Header API + Prep Split + MUSA Microarch Laws)
# =============================================================================

def audit_r1_api_and_prep_split(hpp_src: str, hip_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    hpp_clean = strip_comments(hpp_src)
    hip_musa = strip_comments(preprocess_view(hip_src, MUSA_DEV_MACROS))
    hip_host = strip_comments(preprocess_view(hip_src, HOST_FALLBACK_MACROS))

    # 1. Fp16SeqsRow::row_base = 0
    m_row = re.search(r"struct\s+Fp16SeqsRow\s*\{", hpp_clean)
    if not m_row:
        errs.append(("R1_HPP_SEQSROW_MISSING", "Fp16SeqsRow missing in qsa_fp16_musa.hpp"))
    else:
        rb = find_matching(hpp_clean, m_row.end() - 1, "{", "}")
        row_body = hpp_clean[m_row.end() : rb]
        if not re.search(r"\bint\s+row_base\s*=\s*0\s*;", row_body):
            errs.append(("R1_HPP_ROW_BASE_MISSING", "Fp16SeqsRow missing defaulted `int row_base = 0;`"))

    # 2. Defaulted tail parameters on all 4 extended APIs
    decl_specs = (
        (
            "q4_prep_fp16_musa",
            ("idx_qraw", "idx_q_norm", "idx_q_out", "idx_heads"),
            (r"idx_qraw\s*=\s*nullptr", r"idx_q_norm\s*=\s*nullptr", r"idx_q_out\s*=\s*nullptr", r"idx_heads\s*=\s*0"),
        ),
        (
            "q4_prep_fp16_window_musa",
            ("idx_qraw", "idx_q_norm", "idx_q_out", "idx_heads", "idx_q_last_only"),
            (
                r"idx_qraw\s*=\s*nullptr",
                r"idx_q_norm\s*=\s*nullptr",
                r"idx_q_out\s*=\s*nullptr",
                r"idx_heads\s*=\s*0",
                r"idx_q_last_only\s*=\s*false",
            ),
        ),
        (
            "q4_prep_fp16_rows_host_musa",
            ("idx_qraw", "idx_q_norm", "idx_q_out", "idx_heads"),
            (r"idx_qraw\s*=\s*nullptr", r"idx_q_norm\s*=\s*nullptr", r"idx_q_out\s*=\s*nullptr", r"idx_heads\s*=\s*0"),
        ),
        (
            "attend_fp16_seqs_musa",
            ("qg_gate", "ph128_out", "ph128_total_rows", "out_ph128_done"),
            (
                r"qg_gate\s*=\s*nullptr",
                r"ph128_out\s*=\s*nullptr",
                r"ph128_total_rows\s*=\s*0",
                r"out_ph128_done\s*=\s*nullptr",
            ),
        ),
    )
    for fn, names, pats in decl_specs:
        decl = extract_declaration(hpp_clean, fn)
        if not decl:
            errs.append(("R1_HPP_DECL_MISSING", f"Missing declaration `{fn}` in qsa_fp16_musa.hpp"))
            continue
        for pname, pat in zip(names, pats):
            if not re.search(pat, decl):
                errs.append(("R1_HPP_DEFAULT_TAIL_MISSING", f"`{fn}` missing defaulted tail param `{pname}`"))

    # 3. `q4_prep_fp16_body`: MODE==4 + zero shfl/ballot/atomic/raw-math/div-sync/lmem
    body_fn = extract_function(hip_musa, "q4_prep_fp16_body", required=False)
    if not body_fn:
        errs.append(("R1_PREP_BODY_MISSING", "q4_prep_fp16_body missing in qsa_fp16_musa.hip"))
    else:
        if not re.search(r"MODE\s*==\s*4\b", body_fn.body):
            errs.append(("R1_PREP_MODE4_MISSING", "q4_prep_fp16_body missing `MODE == 4` idx_q path"))
        for label, rx, code in (
            ("shfl", SHFL_RE, "R1_MUSA_SHFL_FORBIDDEN"),
            ("ballot", BALLOT_RE, "R1_MUSA_BALLOT_FORBIDDEN"),
            ("atomic", ATOMIC_RE, "R1_MUSA_ATOMIC_FORBIDDEN"),
            ("raw math", RAW_MATH_RE, "R1_MUSA_RAW_MATH_FORBIDDEN"),
        ):
            if rx.search(body_fn.body):
                errs.append((code, f"q4_prep_fp16_body contains forbidden {label} in MUSA view"))
        for ds in find_divergent_syncthreads(body_fn.body):
            errs.append(("R1_DIVERGENT_SYNCTHREADS", f"q4_prep_fp16_body: {ds}"))
        larr = find_large_local_arrays(body_fn.body)
        if larr:
            errs.append(("R1_LOCAL_ARRAY_LMEM", f"q4_prep_fp16_body declares large local arrays: {larr}"))

    # 4. All 3 prep kernels MUST eliminate `<0, ...>` and early-return split into <1>/<2>/<3>/<4>
    for kname in PREP_KERNELS:
        kf = extract_function(hip_musa, kname, required=False)
        if not kf:
            errs.append(("R1_PREP_KERNEL_MISSING", f"{kname} missing in qsa_fp16_musa.hip"))
            continue
        if "__launch_bounds__(256, 4)" not in kf.header:
            errs.append(("R1_PREP_LAUNCH_BOUNDS", f"{kname} must keep __launch_bounds__(256, 4)"))
        if re.search(r"\bq4_prep_fp16_body\s*<\s*0\b", kf.body):
            errs.append(("R1_PREP_MODE0_FORBIDDEN", f"{kname} still calls q4_prep_fp16_body<0, ...> (V=69 bloat!)"))
        for mode_id in (1, 2, 3, 4):
            if not re.search(rf"\bq4_prep_fp16_body\s*<\s*{mode_id}\s*,", kf.body):
                errs.append((f"R1_PREP_MODE{mode_id}_SPLIT_MISSING", f"{kname} missing MODE<{mode_id}> dispatch"))
        for m_lo, m_hi in ((1, 2), (2, 3), (3, 4)):
            p_lo = re.search(rf"\bq4_prep_fp16_body\s*<\s*{m_lo}\s*,", kf.body)
            p_hi = re.search(rf"\bq4_prep_fp16_body\s*<\s*{m_hi}\s*,", kf.body)
            if p_lo and p_hi and p_lo.start() < p_hi.start():
                if not re.search(r"\breturn\s*;", kf.body[p_lo.end() : p_hi.start()]):
                    errs.append(("R1_PREP_MISSING_EARLY_RETURN", f"{kname} missing `return;` between MODE<{m_lo}> and MODE<{m_hi}>"))
        for label, rx, code in (
            ("shfl", SHFL_RE, "R1_MUSA_SHFL_FORBIDDEN"),
            ("ballot", BALLOT_RE, "R1_MUSA_BALLOT_FORBIDDEN"),
            ("atomic", ATOMIC_RE, "R1_MUSA_ATOMIC_FORBIDDEN"),
            ("raw math", RAW_MATH_RE, "R1_MUSA_RAW_MATH_FORBIDDEN"),
        ):
            if rx.search(kf.body):
                errs.append((code, f"{kname} contains forbidden {label} in MUSA view"))
        for ds in find_divergent_syncthreads(kf.body):
            errs.append(("R1_DIVERGENT_SYNCTHREADS", f"{kname}: {ds}"))

    # 5. Exact SMEM budget static_assert via g++ (Q4PrepFp16Smem == 1,056 B; +0 B growth)
    m_sm = re.search(r"struct\s+Q4PrepFp16Smem\s*\{", hip_musa)
    if not m_sm:
        errs.append(("R1_PREP_SMEM_MISSING", "Q4PrepFp16Smem missing"))
    else:
        rb = find_matching(hip_musa, m_sm.end() - 1, "{", "}")
        sm_def = hip_musa[m_sm.start() : rb + 1] + ";"
        probe_cpp = (
            "#include <cstddef>\n#include <cstdint>\n"
            "constexpr int kHeadDim = 256;\nconstexpr int kIdxDim = 128;\n"
            + sm_def
            + "\nstatic_assert(sizeof(Q4PrepFp16Smem) == 1056u, \"Q4PrepFp16Smem grew\");\n"
            "int main() { return 0; }\n"
        )
        try:
            compile_cached_cpp(probe_cpp, "r1_prep_smem_probe", syntax_only=True)
        except AssertionError as exc:
            errs.append(("R1_PREP_SMEM_GREW", f"Q4PrepFp16Smem != 1,056 B: {exc}"))

    # 6. Host fallback view must not leak raw __musa_* intrinsics
    for fn in PREP_KERNELS + ("q4_prep_fp16_body", "ov_fp16_seqs4_scan_kernel", "ov_fp16_seqs4_merge_kernel"):
        hf = extract_function(hip_host, fn, required=False)
        if hf and re.search(r"\b__musa_[a-z0-9_]+\s*\(", hf.body):
            errs.append(("R1_HOST_MUSA_LEAK", f"{fn} leaks raw __musa_* into host fallback view"))

    return errs


def verify_r1_header_backward_compat_compile(hpp_src: str) -> List[Tuple[str, str]]:
    """Compile a C++20 syntax probe calling BOTH legacy (no tail args) and extended X7-B signatures."""
    tmp_hdr = BUILD_CACHE / "probe_qsa_fp16_musa.hpp"
    tmp_hdr.write_text(hpp_src)
    probe_cpp = (
        f'#include "{tmp_hdr}"\n'
        + r'''
using namespace herd::qsa_fp16;
void check_legacy_and_extended(
    const float* qg, const float* kr, const float* vr, const float* qn, const float* kn,
    float* qo, uint16_t* kf, uint16_t* vf, const float* ikr, const float* ikn,
    float* irr, float* ip, const float* iqr, const float* iqn, float* iqo,
    const Fp16RowCaches& rc, const Fp16IdxRowPtrs& irp, const Fp16Seqs& seqs,
    const long long* at, void* st, void* ph128, bool* done) {
    // Legacy calls (0 new tail args) MUST still compile unchanged:
    q4_prep_fp16_musa(qg, kr, vr, qn, kn, qo, kf, vf, ikr, ikn, irr, ip, 4, 64, 0.9f, 0, 0, 1e-6f, at, st);
    q4_prep_fp16_musa(qg, kr, vr, qn, kn, qo, kf, vf, ikr, ikn, irr, ip, 4, 64, 0.9f, 0, 0, 1e-6f, at, st, 16, 2);
    q4_prep_fp16_window_musa(qg, kr, vr, qn, kn, qo, kf, vf, ikr, ikn, irr, ip, 4, 64, 0.9f, 0, 0, 2, 1e-6f, at, st);
    q4_prep_fp16_window_musa(qg, kr, vr, qn, kn, qo, kf, vf, ikr, ikn, irr, ip, 4, 64, 0.9f, 0, 0, 2, 1e-6f, at, st, 16, 2);
    q4_prep_fp16_rows_host_musa(qg, kr, vr, qn, kn, qo, rc, rc, ikr, ikn, irp, 4, 64, 0.9f, 1e-6f, 4, at, st);
    q4_prep_fp16_rows_host_musa(qg, kr, vr, qn, kn, qo, rc, rc, ikr, ikn, irp, 4, 64, 0.9f, 1e-6f, 4, at, st, 8, 1);
    attend_fp16_seqs_musa(seqs, 16, 2, 0.0625f, st);

    // Extended X7-B calls MUST compile cleanly:
    q4_prep_fp16_musa(qg, kr, vr, qn, kn, qo, kf, vf, ikr, ikn, irr, ip, 4, 64, 0.9f, 0, 0, 1e-6f, at, st, 16, 2, iqr, iqn, iqo, 4);
    q4_prep_fp16_window_musa(qg, kr, vr, qn, kn, qo, kf, vf, ikr, ikn, irr, ip, 4, 64, 0.9f, 0, 0, 2, 1e-6f, at, st, 16, 2, iqr, iqn, iqo, 4, true);
    q4_prep_fp16_rows_host_musa(qg, kr, vr, qn, kn, qo, rc, rc, ikr, ikn, irp, 4, 64, 0.9f, 1e-6f, 4, at, st, 16, 2, iqr, iqn, iqo, 4);
    Fp16SeqsRow row{};
    row.row_base = 3;
    (void)row;
    attend_fp16_seqs_musa(seqs, 16, 2, 0.0625f, st, qg, ph128, 4, done);
}
'''
    )
    try:
        compile_cached_cpp(probe_cpp, "r1_hpp_compat", syntax_only=True)
        return []
    except AssertionError as exc:
        return [("R1_HPP_COMPAT_COMPILE_FAIL", str(exc))]


# =============================================================================
# Section 3: R3 Static Auditor (`ov_fp16_seqs4_{scan,merge}_kernel` & Host)
# =============================================================================

def audit_r3_seqs4_perhead128_static(hip_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    hip_musa = strip_comments(preprocess_view(hip_src, MUSA_DEV_MACROS))

    scan_fn = extract_function(hip_musa, "ov_fp16_seqs4_scan_kernel", required=False)
    merge_fn = extract_function(hip_musa, "ov_fp16_seqs4_merge_kernel", required=False)
    host_fn = extract_function(hip_musa, "attend_fp16_seqs_musa", required=False)
    if not scan_fn or not merge_fn or not host_fn:
        errs.append(("R3_SEQS4_MISSING", "Missing seqs4 scan/merge/host functions"))
        return errs

    for p in ("qg_gate", "ph128_out", "ph128_total_rows", "rb0", "rb1", "rb2", "rb3"):
        if not re.search(rf"\b{p}\b", scan_fn.header):
            errs.append(("R3_SEQS4_SCAN_PARAM_MISSING", f"ov_fp16_seqs4_scan_kernel missing param `{p}`"))
        if not re.search(rf"\b{p}\b", merge_fn.header):
            errs.append(("R3_SEQS4_MERGE_PARAM_MISSING", f"ov_fp16_seqs4_merge_kernel missing param `{p}`"))

    if SHFL_RE.search(scan_fn.body) or BALLOT_RE.search(scan_fn.body) or ATOMIC_RE.search(scan_fn.body):
        errs.append(("R3_SEQS4_SCAN_MUSA_VIOLATION", "ov_fp16_seqs4_scan_kernel violates 0-shfl/0-ballot/0-atomic"))
    if SHFL_RE.search(merge_fn.body) or BALLOT_RE.search(merge_fn.body) or ATOMIC_RE.search(merge_fn.body):
        errs.append(("R3_SEQS4_MERGE_MUSA_VIOLATION", "ov_fp16_seqs4_merge_kernel violates 0-shfl/0-ballot/0-atomic"))

    # DirectSplit1==false split scan MUST statically pass nullptr for qg_gate/ph128_out (0 VGPR overhead!)
    m_if = re.search(r"if\s+constexpr\s*\(\s*DirectSplit1\s*\)\s*\{", scan_fn.body)
    if not m_if:
        errs.append((
            "R3_SEQS4_SCAN_SPLIT_PH128_LEAK",
            "ov_fp16_seqs4_scan_kernel must guard PerHead128 args with `if constexpr (DirectSplit1)`",
        ))
    else:
        rb_if = find_matching(scan_fn.body, m_if.end() - 1, "{", "}")
        after_if = scan_fn.body[rb_if + 1 :].lstrip()
        if after_if.startswith("else"):
            m_el = re.match(r"else\s*\{", after_if)
            if m_el:
                rb_el = find_matching(after_if, m_el.end() - 1, "{", "}")
                else_body = after_if[m_el.end() : rb_el]
                if re.search(r"\bqg_gate\b|\bph128_out\b|\bph128_total_rows\b", else_body):
                    errs.append((
                        "R3_SEQS4_SCAN_SPLIT_PH128_LEAK",
                        "ov_fp16_seqs4_scan_kernel<false> else-branch references qg_gate/ph128_out!",
                    ))
        else:
            before_if = scan_fn.body[: m_if.start()]
            if "nullptr" not in before_if:
                errs.append(("R3_SEQS4_SCAN_SPLIT_PH128_LEAK", "scan_kernel<false> fails to zero qg/ph128"))

    # Merge kernel must not hardcode nullptr for qg_gate/ph128_out
    if re.search(r"ov_fp16_merge_core\s*\([^;]*nullptr\s*,\s*nullptr\s*,\s*heads", merge_fn.body):
        errs.append(("R3_SEQS4_MERGE_NULLPTR_STUB", "ov_fp16_seqs4_merge_kernel still hardcodes nullptr"))

    # Host wrapper must forward .row_base and pass nullptr on <false> split scan launch
    if "out_ph128_done" not in host_fn.header or "ph128_out" not in host_fn.header:
        errs.append(("R3_SEQS4_HOST_SIG_MISSING", "attend_fp16_seqs_musa missing PerHead128 params"))
    if ".row_base" not in host_fn.body:
        errs.append(("R3_SEQS4_HOST_ROW_BASE_UNUSED", "attend_fp16_seqs_musa never forwards `.row_base`"))
    m_split_launch = re.search(r"ov_fp16_seqs4_scan_kernel\s*<\s*false\s*>\s*<<<[^>]+>>>\s*\(", host_fn.body)
    if m_split_launch:
        rp = find_matching(host_fn.body, m_split_launch.end() - 1, "(", ")")
        call_args = host_fn.body[m_split_launch.end() : rp]
        if re.search(r"\bqg_gate\b|\bph128_out\b", call_args):
            errs.append((
                "R3_SEQS4_HOST_SPLIT_LEAKS_PH128",
                "attend_fp16_seqs_musa passes non-null qg_gate/ph128_out into ov_fp16_seqs4_scan_kernel<false>!",
            ))

    return errs


# =============================================================================
# Section 4: R4 Dual-View Semantic Auditor (`seams_cuda.cpp` 3 Sites & Guards)
# =============================================================================

def _extract_balanced_if(body: str, cond_regex: str) -> Optional[Tuple[str, str, int, int]]:
    for m in re.finditer(r"\bif\s*\(", body):
        lp = m.end() - 1
        rp = find_matching(body, lp, "(", ")")
        if rp < 0:
            continue
        cond = body[lp + 1 : rp]
        if not re.search(cond_regex, cond):
            continue
        k = rp + 1
        while k < len(body) and body[k] in " \t\r\n":
            k += 1
        if k < len(body) and body[k] == "{":
            rb = find_matching(body, k, "{", "}")
            if rb >= 0:
                return cond, body[k + 1 : rb], m.start(), rb + 1
    return None


def _iter_if_statements(body: str) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for m in re.finditer(r"\bif\s*\(", body):
        lp = m.end() - 1
        rp = find_matching(body, lp, "(", ")")
        if rp < 0:
            continue
        cond = body[lp + 1 : rp]
        k = rp + 1
        while k < len(body) and body[k] in " \t\r\n":
            k += 1
        if k >= len(body):
            continue
        if body[k] == "{":
            rb = find_matching(body, k, "{", "}")
            if rb < 0:
                continue
            sub = body[k + 1 : rb]
        else:
            semi = body.find(";", k)
            sub = body[k : semi + 1] if semi >= 0 else ""
        out.append((cond, sub))
    return out


def audit_r4_seams_cuda_3_sites(seams_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    sm_musa = strip_comments(preprocess_view(seams_src, MUSA_DEV_MACROS))
    sm_cuda = strip_comments(preprocess_view(seams_src, HOST_FALLBACK_MACROS))

    # --- Site 1: `q4attn` ---
    q4attn = extract_function(sm_musa, "q4attn", required=False)
    if not q4attn:
        errs.append(("R4_SEAMS_Q4ATTN_MISSING", "q4attn missing in seams_cuda.cpp"))
    else:
        fp16_blk = _extract_balanced_if(q4attn.body, r"\bq4_fp16_kv_active\s*\(")
        if not fp16_blk:
            errs.append(("R4_SEAMS_Q4ATTN_FP16_MISSING", "q4attn missing `if (q4_fp16_kv_active(e))` block"))
        else:
            _, fb, _, _ = fp16_blk
            fuse_var = None
            fuse_expr = ""
            for bm in re.finditer(r"\b(?:const\s+)?bool\s+(\w+)\s*=\s*([^;]+);", fb):
                if "idx_dim_" in bm.group(2) or "axes" in bm.group(2) or "idx_q" in bm.group(1):
                    fuse_var = bm.group(1)
                    fuse_expr = bm.group(2)
                    break
            if not fuse_var:
                errs.append(("R4_Q4ATTN_IDX_Q_FUSION_MISSING", "q4attn FP16 block missing idx_q fusion flag"))
            else:
                if "sparse" not in fuse_expr:
                    errs.append(("R4_Q4ATTN_FUSE_MISSING_SPARSE", f"q4attn `{fuse_var}` missing `sparse` guard"))
                if not re.search(r"!\s*axes\b|axes\s*==\s*nullptr", fuse_expr):
                    errs.append(("R4_Q4ATTN_FUSE_MISSING_NO_AXES", f"q4attn `{fuse_var}` missing `!axes` mRoPE guard!"))
                if not re.search(r"idx_dim_\s*==\s*128\b", fuse_expr):
                    errs.append(("R4_Q4ATTN_FUSE_MISSING_DIM128", f"q4attn `{fuse_var}` missing `idx_dim_ == 128` guard"))
                if not re.search(r"idx_heads_\s*>\s*0\b", fuse_expr):
                    errs.append(("R4_Q4ATTN_FUSE_MISSING_HEADS", f"q4attn `{fuse_var}` missing `idx_heads_ > 0` guard"))
                for pfn in ("q4_prep_fp16_musa", "q4_prep_fp16_window_musa"):
                    mc = re.search(rf"\b{pfn}\s*\(", fb)
                    if not mc:
                        errs.append(("R4_Q4ATTN_PREP_CALL_MISSING", f"q4attn FP16 block missing `{pfn}` call"))
                    else:
                        rp = find_matching(fb, mc.end() - 1, "(", ")")
                        cargs = fb[mc.end() : rp]
                        if "idx_qraw_" not in cargs or "idx_q_" not in cargs or "idx_heads_" not in cargs:
                            errs.append(("R4_Q4ATTN_PREP_ARGS_MISSING", f"q4attn `{pfn}` missing idx_q args"))
                        if pfn == "q4_prep_fp16_window_musa":
                            alist = split_top_args(cargs)
                            if len(alist) >= 28 and alist[27].strip() not in ("false", "0"):
                                errs.append(("R4_Q4ATTN_WINDOW_LAST_ONLY_BAD", f"q4attn window must pass idx_q_last_only=false, got {alist[27]!r}"))
                found_fb_guard = False
                for cond, sub in _iter_if_statements(fb):
                    if "head_norm_rope(" in sub:
                        if re.search(rf"!\s*{re.escape(fuse_var)}\b", cond):
                            found_fb_guard = True
                        else:
                            errs.append(("R4_Q4ATTN_DUPLICATE_HEAD_NORM_ROPE", f"q4attn calls head_norm_rope under `if ({cond.strip()})` without `!{fuse_var}`"))
                if not found_fb_guard:
                    errs.append(("R4_Q4ATTN_FALLBACK_MISSING", f"q4attn missing `if (sparse && !{fuse_var})` head_norm_rope fallback"))

    # --- Site 2: `herd_q4_drw2_prep_pair` ---
    drw2 = extract_function(sm_musa, "herd_q4_drw2_prep_pair", required=False)
    if not drw2:
        errs.append(("R4_SEAMS_DRW2_MISSING", "herd_q4_drw2_prep_pair missing in seams_cuda.cpp"))
    else:
        db = drw2.body
        mc = re.search(r"\bq4_prep_fp16_window_musa\s*\(", db)
        if not mc:
            errs.append(("R4_DRW2_PREP_CALL_MISSING", "herd_q4_drw2_prep_pair missing q4_prep_fp16_window_musa call"))
        else:
            rp = find_matching(db, mc.end() - 1, "(", ")")
            args = split_top_args(db[mc.end() : rp])
            if len(args) < 28:
                errs.append(("R4_DRW2_IDX_Q_NOT_FUSED", f"drw2 q4_prep_fp16_window_musa has only {len(args)} args (expected 28)"))
            else:
                if "idx_qraw_" not in args[23] or "idx_q_" not in args[25]:
                    errs.append(("R4_DRW2_IDX_Q_ARGS_BAD", f"drw2 bad idx_q args: raw={args[23]!r}, out={args[25]!r}"))
                if args[27].strip() not in ("true", "1") and not re.search(r"\bfuse", args[27]):
                    errs.append(("R4_DRW2_LAST_ONLY_NOT_TRUE", f"drw2 MUST pass idx_q_last_only=true/fuse_idx_q (got {args[27]!r})"))
            found_drw2_guard = False
            for cond, sub in _iter_if_statements(db):
                if "head_norm_rope(" in sub:
                    if re.search(r"!\s*\w+", cond) and "sparse" in cond:
                        found_drw2_guard = True
                    else:
                        errs.append(("R4_DRW2_DUPLICATE_HEAD_NORM_ROPE", f"drw2 calls head_norm_rope under `if ({cond.strip()})` without skipping fused FP16"))
            if not found_drw2_guard:
                errs.append(("R4_DRW2_FALLBACK_MISSING", "drw2 missing `if (sparse && !fuse_idx_q)` preserving SAW4 fallback"))

    # --- Site 3: `q4rows` (MUSA + non-MUSA/CUDA views!) ---
    q4rows_musa = extract_function(sm_musa, "q4rows", required=False)
    q4rows_cuda = extract_function(sm_cuda, "q4rows", required=False)
    if not q4rows_musa:
        errs.append(("R4_SEAMS_Q4ROWS_MISSING", "q4rows missing in seams_cuda.cpp"))
    else:
        rb_txt = q4rows_musa.body
        fp16_rows_blk = _extract_balanced_if(rb_txt, r"\bq4_fp16_kv_active\s*\(")
        if not fp16_rows_blk:
            errs.append(("R4_Q4ROWS_FP16_MISSING", "q4rows missing `if (q4_fp16_kv_active(e))` block"))
        else:
            _, fb, fp16_start, fp16_end = fp16_rows_blk
            pre_fp16_raw = rb_txt[:fp16_start]
            # Discover optional helper lambda wrapping head_norm_rope_rows(e->idx_qraw_, ...)
            m_lam = re.search(r"\bauto\s+(\w+)\s*=\s*\[[^\]]*\]\s*(?:\(\s*\))?\s*\{", pre_fp16_raw)
            helper_name: Optional[str] = None
            if m_lam:
                lb = m_lam.end() - 1
                rb = find_matching(pre_fp16_raw, lb, "{", "}")
                if rb >= 0 and "head_norm_rope_rows(e->idx_qraw_" in pre_fp16_raw[lb:rb]:
                    helper_name = m_lam.group(1)

            def has_idx_q_rows_call(segment: str) -> bool:
                top = mask_lambda_bodies(segment)
                if re.search(r"\bhead_norm_rope_rows\s*\(\s*e->idx_qraw_", top):
                    return True
                if helper_name and re.search(rf"\b{re.escape(helper_name)}\s*\(\s*\)", top):
                    return True
                return False

            # 3a. MUSA view MUST NOT execute idx_q head_norm_rope_rows BEFORE q4_fp16_kv_active!
            if has_idx_q_rows_call(pre_fp16_raw):
                errs.append((
                    "R4_Q4ROWS_EARLY_UNCONDITIONAL_IDX_Q_ROPE",
                    "q4rows executes idx_q head_norm_rope_rows BEFORE q4_fp16_kv_active in MUSA view (double launch!)",
                ))

            # 3b. Non-MUSA (CUDA) view MUST still execute idx_q head_norm_rope_rows!
            if q4rows_cuda and not has_idx_q_rows_call(q4rows_cuda.body):
                errs.append((
                    "R4_Q4ROWS_CUDA_VIEW_IDX_Q_DROPPED",
                    "q4rows dropped idx_q head_norm_rope_rows in non-MUSA (CUDA) build!",
                ))

            # 3c. FP16 prep_rows branch passes idx_q + preserves fallback; non-prep else & SAW4 post-fp16 preserve fallback
            mc_rh = re.search(r"\bq4_prep_fp16_rows_host_musa\s*\(", fb)
            if not mc_rh:
                errs.append(("R4_Q4ROWS_PREP_HOST_MISSING", "q4rows FP16 block missing q4_prep_fp16_rows_host_musa"))
            else:
                rp = find_matching(fb, mc_rh.end() - 1, "(", ")")
                rh_txt = fb[mc_rh.end() : rp]
                if len(split_top_args(rh_txt)) < 23 or "idx_qraw_" not in rh_txt or "idx_q_" not in rh_txt:
                    errs.append(("R4_Q4ROWS_PREP_HOST_IDX_Q_MISSING", "q4rows q4_prep_fp16_rows_host_musa missing idx_q args"))

            if not has_idx_q_rows_call(fb):
                errs.append(("R4_Q4ROWS_FP16_FALLBACK_IDX_Q_MISSING", "q4rows FP16 block missing idx_q fallback call"))

            post_fp16 = rb_txt[fp16_end:]
            if not has_idx_q_rows_call(post_fp16):
                errs.append(("R4_Q4ROWS_NON_FP16_IDX_Q_BROKEN", "q4rows non-FP16 (SAW4) path lost idx_q head_norm_rope_rows!"))

            # 3d. PerHead128 wiring on `attend_fp16_seqs_musa`
            if not re.search(r"\brow\.row_base\s*=\s*i\s*;", fb):
                errs.append(("R4_Q4ROWS_ROW_BASE_NOT_SET", "q4rows Fp16Seqs loop missing `row.row_base = i;`"))
            mc_att = re.search(r"\battend_fp16_seqs_musa\s*\(", fb)
            if not mc_att:
                errs.append(("R4_Q4ROWS_ATTEND_SEQS_MISSING", "q4rows FP16 block missing attend_fp16_seqs_musa"))
            else:
                rp = find_matching(fb, mc_att.end() - 1, "(", ")")
                if len(split_top_args(fb[mc_att.end() : rp])) < 9:
                    errs.append(("R4_Q4ROWS_PERHEAD128_NOT_WIRED", "q4rows attend_fp16_seqs_musa missing 9-arg PerHead128 tail"))

            ph_guard_ok = False
            for bm in re.finditer(r"\b(?:const\s+)?bool\s+(\w+)\s*=\s*([^;]+);", fb):
                expr = bm.group(2)
                if "q4_can_perhead128_wo" in expr:
                    if re.search(r"!\s*any_sparse\b", expr) and re.search(r"\bdense_rows\s*==\s*n\b|\bn\s*==\s*dense_rows\b", expr):
                        ph_guard_ok = True
                    else:
                        errs.append((
                            "R4_Q4ROWS_PH128_SPARSE_GUARD_MISSING",
                            f"q4rows PerHead128 guard `{bm.group(1)} = {expr.strip()}` MUST require `!any_sparse && dense_rows == n`!",
                        ))
            if not ph_guard_ok:
                errs.append(("R4_Q4ROWS_PH128_GUARD_MISSING", "q4rows missing `!any_sparse && dense_rows == n && q4_can_perhead128_wo(...)`"))
            m_arm = re.search(r"\bherd_imma_arm_pending_perhead128\s*\(", fb)
            m_lin = re.search(r"e->lin\s*\(\s*b\.wo\s*,\s*e->att_\s*,\s*e->ao_\s*,\s*n\s*\)", fb)
            if not m_arm:
                errs.append(("R4_Q4ROWS_ARM_PERHEAD128_MISSING", "q4rows missing herd_imma_arm_pending_perhead128(...)"))
            if not m_lin:
                errs.append(("R4_Q4ROWS_WO_LIN_MISSING", "q4rows missing `e->lin(b.wo, e->att_, e->ao_, n)` on ph128_done"))
            if m_arm and m_lin and m_arm.start() > m_lin.start():
                errs.append(("R4_Q4ROWS_ARM_AFTER_LIN", "q4rows arms PerHead128 AFTER e->lin(b.wo, ...) instead of BEFORE!"))
            if not re.search(r"\bq4project_out\s*\(\s*e\s*,\s*b\s*,\s*n\s*\)", fb):
                errs.append(("R4_Q4ROWS_FALLBACK_PROJ_MISSING", "q4rows missing fallback `q4project_out(e, b, n)` when !ph128_done"))

    return errs


# =============================================================================
# Section 5: 256-Fiber Byte-Level Guarded-SMEM + MMU + IEEE-754 FP16 Runtime
# =============================================================================

FIBER_FP16_PRELUDE = r'''
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#include <vector>

using std::min;
using std::max;
using std::isfinite;
using std::expf;
using std::fabsf;
using std::fmaf;
using std::fmaxf;
using std::fminf;
using std::powf;
using std::rintf;
using std::sqrtf;
using std::cosf;
using std::sinf;

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__ __restrict
#define HERD_GPU_TRAP() throw std::runtime_error("HERD_GPU_TRAP_TRIGGERED")

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct uint4  { uint32_t x, y, z, w; };
static inline float2 make_float2(float x, float y) { return {x, y}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline uint4  make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }

struct __half { uint16_t raw; };
struct __half2 { uint16_t lo, hi; };
static inline uint16_t __half_as_ushort(__half h) { return h.raw; }

static inline __half __float2half_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint16_t sign = uint16_t((u >> 16) & 0x8000u);
    const int exp = int((u >> 23) & 0xFFu) - 127;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp == 128) return {uint16_t(sign | (mant == 0 ? 0x7C00u : (0x7E00u | uint16_t(mant >> 13))))};
    if (exp > 15) return {uint16_t(sign | 0x7C00u)};
    if (exp < -24) return {sign};
    if (exp < -14) {
        const uint32_t m = mant | 0x800000u;
        const int shift = -14 - exp + 13;
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t h = m >> shift;
        if (rem > half_bit || (rem == half_bit && (h & 1u))) ++h;
        return {uint16_t(sign | h)};
    }
    uint32_t h_exp = uint32_t(exp + 15);
    uint32_t h_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        ++h_mant;
        if (h_mant == 0x400u) {
            h_mant = 0;
            if (++h_exp >= 31u) return {uint16_t(sign | 0x7C00u)};
        }
    }
    return {uint16_t(sign | (h_exp << 10) | h_mant)};
}

static inline float __half2float_u16(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            u = sign | (uint32_t(e + 127) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

static inline float2 __half22float2(__half2 p) {
    return {__half2float_u16(p.lo), __half2float_u16(p.hi)};
}

#if !defined(__GLIBC__)
static inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
static inline void sincosf(float x, float* s, float* c) { *s = std::sin(x); *c = std::cos(x); }
#endif
static inline int __float2int_rn(float x) { return int(std::rintf(x)); }

using hipStream_t = void*;
using hipError_t = int;
constexpr hipError_t hipSuccess = 0;
static inline hipError_t hipGetLastError() { return hipSuccess; }
static inline const char* hipGetErrorString(hipError_t) { return "ok"; }

static dim3 blockIdx{0, 0, 0}, threadIdx{0, 0, 0}, gridDim{1, 1, 1}, blockDim{256, 1, 1};

static void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

// Hardware MMU Guarded Buffer (tail guard page PROT_NONE; optional PROT_READ lock)
template <typename T>
struct GuardedBuf {
    void* map_base = nullptr;
    size_t map_len = 0;
    size_t count = 0;
    size_t data_pages_len = 0;
    T* ptr = nullptr;

    explicit GuardedBuf(size_t n, bool tail_guard = true) : count(n) {
        const size_t pg = size_t(sysconf(_SC_PAGESIZE));
        const size_t bytes = std::max<size_t>(1, n * sizeof(T));
        data_pages_len = ((bytes + pg - 1) / pg) * pg;
        map_len = data_pages_len + (tail_guard ? pg : 0);
        map_base = mmap(nullptr, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        require(map_base != MAP_FAILED, "mmap failed");
        if (tail_guard) {
            require(mprotect(static_cast<char*>(map_base) + data_pages_len, pg, PROT_NONE) == 0, "mprotect tail failed");
            // Keep 16-byte alignment while pressing end of allocation right up against PROT_NONE page!
            const size_t exact_off = data_pages_len - bytes;
            const size_t aligned_off = (exact_off & ~size_t(15));
            ptr = reinterpret_cast<T*>(static_cast<char*>(map_base) + aligned_off);
        } else {
            ptr = reinterpret_cast<T*>(map_base);
        }
    }

    void lock_readonly() {
        require(mprotect(map_base, data_pages_len, PROT_READ) == 0, "mprotect PROT_READ failed");
    }

    ~GuardedBuf() {
        if (map_base && map_base != MAP_FAILED) munmap(map_base, map_len);
    }
    GuardedBuf(const GuardedBuf&) = delete;
    GuardedBuf& operator=(const GuardedBuf&) = delete;
};

struct ByteArena {
    std::string label;
    int cap_bytes = 0;
    std::vector<uint8_t> data;
    std::vector<uint8_t> init;
    std::vector<int> w_epoch;
    std::vector<int16_t> w_tid;
    std::vector<int> r_epoch;
    std::vector<std::array<uint64_t, 4>> r_mask;

    void reset(const char* lbl, int nbytes) {
        label = lbl;
        cap_bytes = nbytes;
        data.assign(size_t(nbytes), 0xA5u);
        init.assign(size_t(nbytes), 0u);
        w_epoch.assign(size_t(nbytes), -1);
        w_tid.assign(size_t(nbytes), -1);
        r_epoch.assign(size_t(nbytes), -1);
        r_mask.assign(size_t(nbytes), {0, 0, 0, 0});
    }

    static bool has_other_reader(const std::array<uint64_t, 4>& mask, int tid) {
        const int word = tid >> 6;
        const uint64_t bit = uint64_t(1) << (tid & 63);
        for (int i = 0; i < 4; ++i) {
            const uint64_t m = (i == word) ? (mask[i] & ~bit) : mask[i];
            if (m != 0u) return true;
        }
        return false;
    }

    template <typename T>
    T read_at(int byte_off, int tid, int epoch) {
        constexpr int sz = int(sizeof(T));
        if (byte_off < 0 || byte_off + sz > cap_bytes) {
            std::ostringstream os;
            os << "SMEM_OOB_READ(" << label << "+" << byte_off << ", sz=" << sz << ", cap=" << cap_bytes << ")";
            throw std::runtime_error(os.str());
        }
        for (int k = 0; k < sz; ++k) {
            const int b = byte_off + k;
            if (!init[b]) {
                std::ostringstream os;
                os << "SMEM_UNINIT_READ(" << label << "[" << b << "] epoch=" << epoch << " tid=" << tid << ")";
                throw std::runtime_error(os.str());
            }
            if (w_epoch[b] == epoch && w_tid[b] != tid) {
                std::ostringstream os;
                os << "SMEM_RAW_RACE(" << label << "[" << b << "] epoch=" << epoch
                   << " writer=" << w_tid[b] << " reader=" << tid << ")";
                throw std::runtime_error(os.str());
            }
            if (r_epoch[b] != epoch) {
                r_epoch[b] = epoch;
                r_mask[b] = {0, 0, 0, 0};
            }
            r_mask[b][tid >> 6] |= (uint64_t(1) << (tid & 63));
        }
        T val{};
        std::memcpy(&val, &data[byte_off], sz);
        return val;
    }

    template <typename T>
    void write_at(int byte_off, T val, int tid, int epoch) {
        constexpr int sz = int(sizeof(T));
        if (byte_off < 0 || byte_off + sz > cap_bytes) {
            std::ostringstream os;
            os << "SMEM_OOB_WRITE(" << label << "+" << byte_off << ", sz=" << sz << ", cap=" << cap_bytes << ")";
            throw std::runtime_error(os.str());
        }
        uint8_t tmp[sizeof(T)];
        std::memcpy(tmp, &val, sz);
        for (int k = 0; k < sz; ++k) {
            const int b = byte_off + k;
            if (w_epoch[b] == epoch && w_tid[b] != tid) {
                std::ostringstream os;
                os << "SMEM_WAW_RACE(" << label << "[" << b << "] epoch=" << epoch
                   << " prev_writer=" << w_tid[b] << " writer=" << tid << ")";
                throw std::runtime_error(os.str());
            }
            if (r_epoch[b] == epoch && has_other_reader(r_mask[b], tid)) {
                std::ostringstream os;
                os << "SMEM_WAR_RACE(" << label << "[" << b << "] epoch=" << epoch
                   << " writer=" << tid << " after cross-thread read)";
                throw std::runtime_error(os.str());
            }
            data[b] = tmp[k];
            init[b] = 1u;
            w_epoch[b] = epoch;
            w_tid[b] = int16_t(tid);
        }
    }
};

enum class Phase { ready, barrier, done };
struct Lane {
    ucontext_t ctx{};
    alignas(std::max_align_t) char stack[32768];
    Phase phase = Phase::ready;
};

struct CtaRuntime {
    static constexpr int kMaxThreads = 256;
    std::array<Lane, kMaxThreads> lanes;
    ucontext_t host{};
    std::function<void()> step;
    std::exception_ptr error;
    int n_threads = 256;
    int epoch = 0;
    int barrier_count = 0;
    int sched_mode = 0;
    std::array<ByteArena, 8> arenas;
    std::array<bool, 8> arena_ready{};
    alignas(64) uint8_t raw_smem[4][4096]{};

    void reset_all(int nt) {
        n_threads = nt;
        epoch = 0;
        barrier_count = 0;
        arena_ready.fill(false);
        std::memset(raw_smem, 0xA5, sizeof(raw_smem));
    }

    ByteArena* slot(int id, const char* lbl, int nbytes) {
        if (!arena_ready[id]) {
            arenas[id].reset(lbl, nbytes);
            arena_ready[id] = true;
        }
        return &arenas[id];
    }
};

static CtaRuntime* cta = nullptr;
static int cur_tid = 0;

static void lane_trampoline(int tid) {
    try {
        cur_tid = tid;
        threadIdx = dim3(unsigned(tid), 0, 0);
        cta->step();
        cta->lanes[tid].phase = Phase::done;
    } catch (...) {
        cta->error = std::current_exception();
        cta->lanes[tid].phase = Phase::done;
    }
    setcontext(&cta->host);
}

static inline void __syncthreads() {
    cta->lanes[cur_tid].phase = Phase::barrier;
    swapcontext(&cta->lanes[cur_tid].ctx, &cta->host);
    cur_tid = int(threadIdx.x);
}

template <typename T>
struct BPtr;

template <typename T>
struct BRef {
    ByteArena* arena;
    int byte_off;
    operator T() const { return arena->read_at<T>(byte_off, cur_tid, cta->epoch); }
    BRef& operator=(T v) { arena->write_at<T>(byte_off, v, cur_tid, cta->epoch); return *this; }
    BRef& operator=(const BRef& o) { T v = o; return (*this = v); }
    BPtr<T> operator&() const;
};

template <typename T>
struct BPtr {
    ByteArena* arena;
    int byte_off;
    BRef<T> operator[](int i) const { return {arena, byte_off + i * int(sizeof(T))}; }
    BRef<T> operator[](size_t i) const { return {arena, byte_off + int(i) * int(sizeof(T))}; }
    BPtr operator+(int d) const { return {arena, byte_off + d * int(sizeof(T))}; }
    BPtr operator+(size_t d) const { return {arena, byte_off + int(d) * int(sizeof(T))}; }
};

template <typename T>
inline BPtr<T> BRef<T>::operator&() const { return {arena, byte_off}; }

template <typename T, int N>
struct TrackedSmem1D {
    ByteArena* arena;
    int base_bytes;
    TrackedSmem1D(ByteArena* a, int b = 0) : arena(a), base_bytes(b) {}
    template <typename I>
    BRef<T> operator[](I i) const {
        const int idx = int(i);
        if (idx < 0 || idx >= N) throw std::runtime_error("TrackedSmem1D OOB");
        return {arena, base_bytes + idx * int(sizeof(T))};
    }
    BPtr<T> operator+(int d) const { return {arena, base_bytes + d * int(sizeof(T))}; }
};

static int execute_cta(int nt, dim3 bidx, dim3 gdim, std::function<void()> fn, int sched = 0) {
    cta->reset_all(nt);
    cta->sched_mode = sched;
    cta->step = std::move(fn);
    cta->error = nullptr;
    blockIdx = bidx;
    gridDim = gdim;
    blockDim = dim3(unsigned(nt), 1, 1);

    for (int t = 0; t < nt; ++t) {
        auto& ln = cta->lanes[t];
        ln.phase = Phase::ready;
        require(getcontext(&ln.ctx) == 0, "getcontext failed");
        ln.ctx.uc_stack.ss_sp = ln.stack;
        ln.ctx.uc_stack.ss_size = sizeof(ln.stack);
        ln.ctx.uc_link = &cta->host;
        makecontext(&ln.ctx, reinterpret_cast<void (*)()>(lane_trampoline), 1, t);
    }

    std::vector<int> order(static_cast<size_t>(nt));
    const int nwarps = nt / 32;
    if (sched == 0) {
        for (int i = 0; i < nt; ++i) order[i] = i;
    } else if (sched == 1) {
        for (int i = 0; i < nt; ++i) order[i] = nt - 1 - i;
    } else if (sched == 2) {
        int k = 0;
        for (int w = nwarps - 1; w >= 0; --w)
            for (int l = 0; l < 32; ++l) order[k++] = w * 32 + l;
    } else {
        int k = 0;
        for (int p = 1; p >= 0; --p)
            for (int w = p; w < nwarps; w += 2)
                for (int l = 31; l >= 0; --l) order[k++] = w * 32 + l;
    }

    while (true) {
        int n_done = 0, n_bar = 0;
        for (int t : order) {
            if (cta->lanes[t].phase == Phase::done) { ++n_done; continue; }
            cur_tid = t;
            threadIdx = dim3(unsigned(t), 0, 0);
            swapcontext(&cta->host, &cta->lanes[t].ctx);
            if (cta->error) std::rethrow_exception(cta->error);
            if (cta->lanes[t].phase == Phase::done) ++n_done;
            else if (cta->lanes[t].phase == Phase::barrier) ++n_bar;
        }
        if (n_done == nt) break;
        if (n_bar == nt) {
            ++cta->barrier_count;
            ++cta->epoch;
            for (int t = 0; t < nt; ++t) cta->lanes[t].phase = Phase::ready;
            continue;
        }
        std::ostringstream os;
        os << "DIVERGENT_BARRIER(done=" << n_done << ", barrier=" << n_bar << ", nt=" << nt << ")";
        throw std::runtime_error(os.str());
    }
    return cta->barrier_count;
}

static int g_last_grid_x = 0, g_last_grid_y = 0, g_last_grid_z = 0;
static int g_launch_count = 0;

template <typename Fn>
static void launch_grid(dim3 grid, dim3 blk, Fn fn, int sched = 0) {
    g_last_grid_x = int(grid.x);
    g_last_grid_y = int(grid.y);
    g_last_grid_z = int(grid.z);
    ++g_launch_count;
    for (unsigned z = 0; z < grid.z; ++z)
        for (unsigned y = 0; y < grid.y; ++y)
            for (unsigned x = 0; x < grid.x; ++x)
                execute_cta(int(blk.x), dim3(x, y, z), grid, fn, sched);
}
'''


def _rewrite_hip_launches(code: str, sched_expr: str = "g_sched_mode") -> str:
    out: List[str] = []
    pos = 0
    pat = re.compile(r"\b([A-Za-z_]\w*(?:\s*<[^<>]+>)?)\s*<<<")
    while True:
        m = pat.search(code, pos)
        if not m:
            out.append(code[pos:])
            break
        out.append(code[pos : m.start()])
        kexpr = m.group(1).strip()
        cfg_end = code.find(">>>", m.end())
        if cfg_end < 0:
            out.append(code[m.start() :])
            break
        cfg_parts = split_top_args(code[m.end() : cfg_end])
        lp = code.find("(", cfg_end + 3)
        rp = find_matching(code, lp, "(", ")")
        out.append(
            f"launch_grid({cfg_parts[0]}, {cfg_parts[1]}, [&]() {{ {kexpr}({code[lp + 1 : rp]}); }}, {sched_expr})"
        )
        pos = rp + 1
    return "".join(out)


# =============================================================================
# Section 6: R2 Live 256-Fiber Guarded-SMEM + MMU Prep & 4-Mode Oracle Builder
# =============================================================================

def build_r2_prep_live_cpp(hpp_src: str, hip_src: str) -> str:
    hip_host = strip_comments(preprocess_view(hip_src, HOST_FALLBACK_MACROS))
    i_start = hip_host.find("constexpr int kHeadDim")
    rh_k = extract_function(hip_host, "q4_prep_fp16_rows_host4_musa_kernel")
    assert i_start >= 0 and rh_k is not None
    dev_block = hip_host[i_start : rh_k.end]

    # Template `fp16_reduce32_sum` so `TrackedSmem1D` BPtr tracks every byte read!
    dev_block = re.sub(
        r"__device__\s+__forceinline__\s+float\s+fp16_reduce32_sum\s*\(\s*const\s+float\*\s*p32\s*\)",
        "template <typename Ptr>\n__device__ __forceinline__ float fp16_reduce32_sum(Ptr p32)",
        dev_block,
    )
    m_sm = re.search(r"struct\s+Q4PrepFp16Smem\s*\{", dev_block)
    assert m_sm is not None
    rb_sm = find_matching(dev_block, m_sm.end() - 1, "{", "}")
    semi_sm = dev_block.find(";", rb_sm + 1)
    tracked_smem_def = r'''
struct Q4PrepFp16Smem {
    TrackedSmem1D<float, 256> sv;
    TrackedSmem1D<float, 8> sw_r;
    Q4PrepFp16Smem()
        : sv(cta->slot(0, "Q4PrepFp16Smem", 1056), 0),
          sw_r(cta->slot(0, "Q4PrepFp16Smem", 1056), 1024) {}
};
'''
    dev_block = dev_block[: m_sm.start()] + tracked_smem_def + dev_block[semi_sm + 1 :]
    dev_block = dev_block.replace("__shared__ Q4PrepFp16Smem sm;", "Q4PrepFp16Smem sm;")

    host_parts = [
        extract_function(hip_host, "q4_prep_fp16_musa").full,
        extract_function(hip_host, "q4_prep_fp16_window_musa").full,
        extract_function(hip_host, "q4_prep_fp16_rows_host_musa").full,
    ]
    host_block = _rewrite_hip_launches("\n".join(host_parts))

    tmp_hdr = BUILD_CACHE / "r2_live_qsa_fp16.hpp"
    tmp_hdr.write_text(strip_comments(hpp_src))

    driver = r'''
static int g_sched_mode = 0;

namespace herd::qsa_fp16 {
@DEV_BLOCK@
@HOST_BLOCK@
}  // namespace herd::qsa_fp16

using namespace herd::qsa_fp16;

// Upstream `head_norm_rope_kernel<false>` oracle (with rot_eff clamp for dim=128 vs n_rot=256)
static void ref_head_norm_rope(const float* x, int x_stride, const float* w, float* y,
                               int dim, int heads, int n_rot, float theta_scale,
                               long long turn_pos, float eps) {
    const int rot_eff = (n_rot <= dim) ? n_rot : dim;
    const int half = rot_eff / 2;
    for (int h = 0; h < heads; ++h) {
        const float* xr = x + size_t(h) * size_t(x_stride);
        float* yr = y + size_t(h) * size_t(dim);
        float ss = 0.0f;
        for (int i = 0; i < dim; ++i) ss += xr[i] * xr[i];
        const float scale = 1.0f / std::sqrt(ss / float(dim) + eps);
        for (int i = 0; i < dim; ++i) {
            if (i >= rot_eff) {
                yr[i] = w ? (xr[i] * scale * w[i]) : (xr[i] * scale);
                continue;
            }
            const int j = (i < half) ? i : (i - half);
            const float theta = float(turn_pos) * ((j == 0) ? 1.0f : std::pow(theta_scale, float(j)));
            const float x0 = w ? (xr[j] * scale * w[j]) : (xr[j] * scale);
            const float x1 = w ? (xr[j + half] * scale * w[j + half]) : (xr[j + half] * scale);
            const float c = std::cos(theta), s = std::sin(theta);
            yr[i] = (i < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
    }
}

static uint32_t h32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x;
}
static float detf(uint32_t s, float amp = 1.5f) {
    return float(int(h32(s) % 2001u) - 1000) * (amp * 0.001f);
}

static float max_abs_diff(const float* a, const float* b, size_t n, size_t* bad_idx = nullptr) {
    float md = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (std::isnan(d) || d > md) {
            md = std::isnan(d) ? 999.0f : d;
            if (bad_idx) *bad_idx = i;
        }
    }
    return md;
}

struct PrepCase {
    const char* name;
    int kind;         // 0=single, 1=window_all, 2=window_drw2_last_only, 3=rows_host
    int rows;
    int n_head;
    int n_kv;
    int idx_k_mode;   // 0=null, 1=active(blk=4), 2=nonnull_but_blk0 (trap!)
    int idx_heads;    // 0=disabled, 1, 4, 8
    int n_rot;        // 0, 64, 128, 256
    bool has_norm;
    bool use_at;
    bool same_seq_pair_34;   // rows_host: rows 3 & 4 share cache+ring -> forces chunk=3+2 split!
    bool partial_null_iqout; // trap: idx_qraw!=null & idx_heads>0, but idx_q_out==nullptr!
    bool neg_pos_trap;       // trap: at[0]==-1 -> must fire HERD_GPU_TRAP_TRIGGERED!
    int sched;
};

static constexpr PrepCase kPrepCases[] = {
    // Algorithm G coordinated rows covering all critical cross-axis interactions:
    {"p01_single_r1_full_h4_rot64_norm_at",         0, 1, 16, 2, 1, 4,  64, true,  true,  false, false, false, 0},
    {"p02_single_r1_half_h1_rot0_nonorm_noat",      0, 1,  8, 1, 0, 1,   0, false, false, false, false, false, 2},
    {"p03_single_r1_idxk_blk0_trap_rot256_clamp",   0, 1, 16, 2, 2, 4, 256, true,  true,  false, false, false, 3},
    {"p04_window_r1_fastfwd_last_only_true",        2, 1, 16, 2, 1, 4,  64, true,  true,  false, false, false, 1},
    {"p05_window_r2_all_rows_with_idxk_pool",       1, 2, 16, 2, 1, 4,  64, true,  true,  false, false, false, 1},
    {"p06_window_r4_all_rows_no_idxk_rot128",       1, 4, 16, 2, 0, 8, 128, true,  false, false, false, false, 3},
    {"p07_window_r2_drw2_last_only_at_mmu1row",     2, 2, 16, 2, 1, 4,  64, true,  true,  false, false, false, 2},
    {"p08_window_r2_drw2_last_only_noat_nonorm",    2, 2, 16, 2, 1, 4,  64, false, false, false, false, false, 3},
    {"p09_window_r8_max_drw2_last_only_half",       2, 8,  8, 1, 0, 4,  64, true,  true,  false, false, false, 1},
    {"p10_window_r2_idxq_heads0_disabled_sentinel", 1, 2, 16, 2, 1, 0,  64, true,  true,  false, false, false, 0},
    {"p11_rows_host_r5_chunk4_1_cross_idxq",        3, 5, 16, 2, 1, 4,  64, true,  true,  false, false, false, 2},
    {"p12_rows_host_r5_sameseq34_chunk3_2_pool",    3, 5, 16, 2, 1, 4,  64, true,  true,  true,  false, false, 3},
    {"p13_rows_host_r6_no_idxk_half_nonorm",        3, 6,  8, 1, 0, 4, 128, false, true,  false, false, false, 1},
    {"p14_partial_null_iqout_safe_disable",         0, 1, 16, 2, 1, 4,  64, true,  true,  false, true,  false, 2},
    {"p15_neg_target_pos_triggers_gpu_trap",        0, 1, 16, 2, 1, 4,  64, true,  true,  false, false, true,  0},
};

static bool run_prep_case(const PrepCase& tc, std::string& err) {
    constexpr int kIdxD = 128, kIdxBlk = 4;
    const float theta_scale = std::pow(1000000.0f, -2.0f / 64.0f);
    const float eps = 1e-6f;
    const int alloc_iqh = (tc.idx_heads > 0) ? tc.idx_heads : 4;
    const size_t iq = size_t(alloc_iqh) * kIdxD;
    const size_t qg_s = size_t(tc.n_head) * 512u;
    const size_t kv_s = size_t(tc.n_kv) * 256u;
    const size_t qo_s = size_t(tc.n_head) * 256u;

    GuardedBuf<float> qg(size_t(tc.rows) * qg_s);
    GuardedBuf<float> kraw(size_t(tc.rows) * kv_s);
    GuardedBuf<float> vraw(size_t(tc.rows) * kv_s);
    GuardedBuf<float> q_norm(256), k_norm(256), idx_k_norm(kIdxD), idx_q_norm(kIdxD);
    GuardedBuf<float> idx_kraw(size_t(tc.rows) * kIdxD);
    GuardedBuf<float> idx_qraw(size_t(tc.rows) * iq);

    for (size_t i = 0; i < qg.count; ++i) qg.ptr[i] = detf(uint32_t(i + 11));
    for (size_t i = 0; i < kraw.count; ++i) kraw.ptr[i] = detf(uint32_t(i + 37));
    for (size_t i = 0; i < vraw.count; ++i) vraw.ptr[i] = detf(uint32_t(i + 73));
    for (size_t i = 0; i < 256; ++i) {
        q_norm.ptr[i] = 0.8f + detf(uint32_t(i + 101), 0.3f);
        k_norm.ptr[i] = 0.9f + detf(uint32_t(i + 201), 0.3f);
    }
    for (size_t i = 0; i < kIdxD; ++i) {
        idx_k_norm.ptr[i] = 1.0f + detf(uint32_t(i + 301), 0.25f);
        idx_q_norm.ptr[i] = 0.85f + detf(uint32_t(i + 401), 0.35f);
    }
    for (size_t i = 0; i < idx_kraw.count; ++i) idx_kraw.ptr[i] = detf(uint32_t(i + 501));
    for (int r = 0; r < tc.rows; ++r) {
        const float bias = float(r + 1) * 2.5f * ((r & 1) ? -1.0f : 1.0f);
        for (size_t j = 0; j < iq; ++j) {
            idx_qraw.ptr[size_t(r) * iq + j] = bias + detf(uint32_t(r * 997 + j + 701), 1.2f);
        }
    }
    qg.lock_readonly(); kraw.lock_readonly(); vraw.lock_readonly();
    q_norm.lock_readonly(); k_norm.lock_readonly();
    idx_k_norm.lock_readonly(); idx_q_norm.lock_readonly();
    idx_kraw.lock_readonly(); idx_qraw.lock_readonly();

    GuardedBuf<float> q_out(size_t(tc.rows) * qo_s);
    constexpr int kMaxPos = 64;
    // Distinct per-sequence KV caches & idx rings/pools (shared by rows 3 & 4 when same_seq_pair_34=true)!
    std::vector<std::vector<uint16_t>> k_fp16s(size_t(tc.rows), std::vector<uint16_t>(size_t(kMaxPos) * kv_s, 0xBEEFu));
    std::vector<std::vector<uint16_t>> v_fp16s(size_t(tc.rows), std::vector<uint16_t>(size_t(kMaxPos) * kv_s, 0xCAFEu));
    std::vector<std::vector<float>> rings(size_t(tc.rows), std::vector<float>(32 * kIdxD));
    std::vector<std::vector<float>> pools(size_t(tc.rows), std::vector<float>(16 * kIdxD, -99.0f));
    for (int r = 0; r < tc.rows; ++r)
        for (size_t i = 0; i < 32 * kIdxD; ++i) rings[r][i] = detf(uint32_t(r * 4099 + i + 19), 0.7f);
    std::vector<float> ring_init0 = rings[0];
    std::vector<float> ring_init3 = (tc.rows > 3) ? rings[3] : rings[0];

    // CRITICAL MMU TRAP: for drw2 (`kind == 2`), allocate EXACTLY 1 row (`iq` floats) with PROT_NONE tail page!
    const size_t out_rows = (tc.kind == 2) ? 1u : size_t(tc.rows);
    GuardedBuf<float> idx_q_out(out_rows * iq, /*tail_guard=*/true);
    for (size_t i = 0; i < idx_q_out.count; ++i) idx_q_out.ptr[i] = -777.0f;

    // Pick pos0=6 so in window(rows=2) row 1 lands on pos=7 (7 % 4 == 3 -> triggers MODE==3 pool emit!)
    const long long pos0 = 6;
    const long long turn0 = 19;
    std::vector<long long> at_vec(size_t(tc.rows) * 2u);
    for (int r = 0; r < tc.rows; ++r) {
        if (tc.neg_pos_trap && r == 0) {
            at_vec[0] = -1;
            at_vec[1] = 19;
        } else if (tc.same_seq_pair_34 && r == 3) {
            at_vec[2 * r] = 6;       // pos=6
            at_vec[2 * r + 1] = 40;
        } else if (tc.same_seq_pair_34 && r == 4) {
            at_vec[2 * r] = 7;       // pos=7 (7 % 4 == 3 -> triggers prev_same pool reduction across row 3 & 4!)
            at_vec[2 * r + 1] = 41;
        } else {
            at_vec[size_t(2 * r)] = pos0 + r * ((tc.kind == 3) ? 4 : 1);
            at_vec[size_t(2 * r + 1)] = turn0 + r * 5 + 3;
        }
    }

    const bool has_idx_k = (tc.idx_k_mode == 1);
    const bool has_idx_q = (tc.idx_heads > 0 && !tc.partial_null_iqout);
    const float* p_ik = (tc.idx_k_mode != 0) ? idx_kraw.ptr : nullptr;
    const float* p_ikn = (tc.idx_k_mode != 0) ? idx_k_norm.ptr : nullptr;
    const int blk_sz = (tc.idx_k_mode == 1) ? kIdxBlk : 0;
    float* p_rr = (tc.idx_k_mode != 0) ? rings[0].data() : nullptr;
    float* p_pl = (tc.idx_k_mode != 0) ? pools[0].data() : nullptr;
    // Pass non-null idx_qraw even when idx_heads==0 or partial_null_iqout==true to verify clean disable!
    const float* p_iq = idx_qraw.ptr;
    const float* p_iqn = tc.has_norm ? idx_q_norm.ptr : nullptr;
    float* p_iqo = tc.partial_null_iqout ? nullptr : idx_q_out.ptr;
    const long long* p_at = tc.use_at ? at_vec.data() : nullptr;

    g_sched_mode = tc.sched;
    g_last_grid_x = 0;
    g_launch_count = 0;

    if (tc.neg_pos_trap) {
        bool trapped = false;
        try {
            q4_prep_fp16_musa(qg.ptr, kraw.ptr, vraw.ptr, q_norm.ptr, k_norm.ptr, q_out.ptr,
                              k_fp16s[0].data(), v_fp16s[0].data(), p_ik, p_ikn, p_rr, p_pl, blk_sz,
                              tc.n_rot, theta_scale, pos0, turn0, eps, p_at, nullptr, tc.n_head, tc.n_kv,
                              p_iq, p_iqn, p_iqo, tc.idx_heads);
        } catch (const std::runtime_error& ex) {
            if (std::string(ex.what()).find("HERD_GPU_TRAP_TRIGGERED") != std::string::npos) {
                trapped = true;
            }
        }
        if (!trapped) {
            err = std::string(tc.name) + ": expected HERD_GPU_TRAP_TRIGGERED on target_pos=-1";
            return false;
        }
        return true;
    }

    if (tc.kind == 0) {
        q4_prep_fp16_musa(qg.ptr, kraw.ptr, vraw.ptr, q_norm.ptr, k_norm.ptr, q_out.ptr,
                          k_fp16s[0].data(), v_fp16s[0].data(), p_ik, p_ikn, p_rr, p_pl, blk_sz,
                          tc.n_rot, theta_scale, pos0, turn0, eps, p_at, nullptr, tc.n_head, tc.n_kv,
                          p_iq, p_iqn, p_iqo, tc.idx_heads);
    } else if (tc.kind == 1 || tc.kind == 2) {
        q4_prep_fp16_window_musa(qg.ptr, kraw.ptr, vraw.ptr, q_norm.ptr, k_norm.ptr, q_out.ptr,
                                 k_fp16s[0].data(), v_fp16s[0].data(), p_ik, p_ikn, p_rr, p_pl, blk_sz,
                                 tc.n_rot, theta_scale, pos0, turn0, tc.rows, eps, p_at, nullptr,
                                 tc.n_head, tc.n_kv, p_iq, p_iqn, p_iqo, tc.idx_heads, tc.kind == 2);
    } else {
        Fp16RowCaches kc{}, vc{};
        Fp16IdxRowPtrs irp{};
        for (int r = 0; r < tc.rows; ++r) {
            const int src_slot = (tc.same_seq_pair_34 && r == 4) ? 3 : r;
            kc.ptr[r] = k_fp16s[src_slot].data();
            vc.ptr[r] = v_fp16s[src_slot].data();
            irp.raw_ring[r] = (tc.idx_k_mode != 0) ? rings[src_slot].data() : nullptr;
            irp.pool[r] = (tc.idx_k_mode != 0) ? pools[src_slot].data() : nullptr;
        }
        q4_prep_fp16_rows_host_musa(qg.ptr, kraw.ptr, vraw.ptr, q_norm.ptr, k_norm.ptr, q_out.ptr,
                                    kc, vc, p_ik, p_ikn, irp, blk_sz, tc.n_rot, theta_scale, eps,
                                    tc.rows, at_vec.data(), nullptr, tc.n_head, tc.n_kv,
                                    p_iq, p_iqn, p_iqo, tc.idx_heads);
    }

    // 1. Exact grid.x CTA count & rows_host launch chunking
    const int exp_grid_x = tc.n_head + 2 * tc.n_kv + (has_idx_k ? 1 : 0) + (has_idx_q ? tc.idx_heads : 0);
    if (g_last_grid_x != exp_grid_x) {
        std::ostringstream os;
        os << tc.name << ": grid.x=" << g_last_grid_x << " != expected " << exp_grid_x;
        err = os.str();
        return false;
    }
    if (tc.same_seq_pair_34 && g_last_grid_y != 2) {
        std::ostringstream os;
        os << tc.name << ": same_seq_pair_34 expected final chunk grid.y=2 (3+2 split), got " << g_last_grid_y;
        err = os.str();
        return false;
    }

    // 2. MODE==1 (Q) + MODE==2 (K/V FP16) full regression verification
    for (int r = 0; r < tc.rows; ++r) {
        const long long pos_r = p_at ? p_at[2 * r] : (pos0 + r);
        const long long trn_r = p_at ? p_at[2 * r + 1] : (turn0 + r);
        const int cache_slot = (tc.kind == 3) ? ((tc.same_seq_pair_34 && r == 4) ? 3 : r) : 0;

        std::vector<float> q_ref(qo_s, 0.0f);
        ref_head_norm_rope(qg.ptr + size_t(r) * qg_s, 512, q_norm.ptr, q_ref.data(),
                           256, tc.n_head, tc.n_rot, theta_scale, trn_r, eps);
        const float qdiff = max_abs_diff(q_ref.data(), q_out.ptr + size_t(r) * qo_s, qo_s);
        if (qdiff > 1e-5f) {
            std::ostringstream os;
            os << tc.name << ": MODE==1 q_out mismatch row=" << r << " max_abs=" << qdiff;
            err = os.str();
            return false;
        }

        std::vector<float> k_ref(kv_s, 0.0f);
        ref_head_norm_rope(kraw.ptr + size_t(r) * kv_s, 256, k_norm.ptr, k_ref.data(),
                           256, tc.n_kv, tc.n_rot, theta_scale, trn_r, eps);
        const uint16_t* k_got = k_fp16s[cache_slot].data() + size_t(pos_r) * kv_s;
        const uint16_t* v_got = v_fp16s[cache_slot].data() + size_t(pos_r) * kv_s;
        for (size_t j = 0; j < kv_s; ++j) {
            const float kd = std::fabs(__half2float_u16(k_got[j]) - __half2float_u16(__half_as_ushort(__float2half_rn(k_ref[j]))));
            if (kd > 2e-3f) {
                std::ostringstream os;
                os << tc.name << ": MODE==2 k_fp16 mismatch row=" << r << " j=" << j << " diff=" << kd;
                err = os.str();
                return false;
            }
            const uint16_t v_exp = __half_as_ushort(__float2half_rn(vraw.ptr[size_t(r) * kv_s + j]));
            if (v_got[j] != v_exp) {
                std::ostringstream os;
                os << tc.name << ": MODE==2 v_fp16 0-ULP mismatch row=" << r << " j=" << j;
                err = os.str();
                return false;
            }
        }
    }

    // 3. MODE==3 (idx_raw_ring & idx_pool) verification on pool-emitting boundary rows!
    if (tc.idx_k_mode == 2) {
        // Trap case: idx_kraw!=null but idx_block==0 -> ring & pool MUST remain untouched!
        if (rings[0] != ring_init0) {
            err = std::string(tc.name) + ": idx_block==0 unexpectedly modified idx_raw_ring";
            return false;
        }
    } else if (tc.kind == 1 && tc.rows == 2 && has_idx_k) {
        // window(rows=2, pos0=6) -> row 1 lands at pos=7 (block 1 = pos 4,5 from ring_init0 + pos 6,7 from idx_kraw)
        std::vector<float> mean(kIdxD, 0.0f);
        for (int i = 0; i < kIdxD; ++i) {
            mean[i] = 0.25f * (ring_init0[4 * kIdxD + i] + ring_init0[5 * kIdxD + i] +
                               idx_kraw.ptr[0 * kIdxD + i] + idx_kraw.ptr[1 * kIdxD + i]);
        }
        const long long trn1 = p_at ? p_at[3] : (turn0 + 1);
        std::vector<float> pool_ref(kIdxD, 0.0f);
        ref_head_norm_rope(mean.data(), kIdxD, idx_k_norm.ptr, pool_ref.data(),
                           kIdxD, 1, tc.n_rot, theta_scale, trn1 - 3, eps);
        const float pd = max_abs_diff(pool_ref.data(), pools[0].data() + 1 * kIdxD, kIdxD);
        if (pd > 1e-5f) {
            std::ostringstream os;
            os << tc.name << ": MODE==3 window idx_pool mismatch max_abs=" << pd;
            err = os.str();
            return false;
        }
    } else if (tc.same_seq_pair_34 && has_idx_k) {
        // rows_host same_seq_pair_34: row 3 (pos=6) & row 4 (pos=7) share rings[3]/pools[3], prev_same reads row 3 from idx_kraw!
        std::vector<float> mean(kIdxD, 0.0f);
        for (int i = 0; i < kIdxD; ++i) {
            mean[i] = 0.25f * (ring_init3[4 * kIdxD + i] + ring_init3[5 * kIdxD + i] +
                               idx_kraw.ptr[3 * kIdxD + i] + idx_kraw.ptr[4 * kIdxD + i]);
        }
        std::vector<float> pool_ref(kIdxD, 0.0f);
        ref_head_norm_rope(mean.data(), kIdxD, idx_k_norm.ptr, pool_ref.data(),
                           kIdxD, 1, tc.n_rot, theta_scale, at_vec[9] - 3, eps);
        const float pd = max_abs_diff(pool_ref.data(), pools[3].data() + 1 * kIdxD, kIdxD);
        if (pd > 1e-5f) {
            std::ostringstream os;
            os << tc.name << ": MODE==3 rows_host prev_same idx_pool mismatch max_abs=" << pd;
            err = os.str();
            return false;
        }
    }

    // 4. MODE==4 (`idx_q_out`) oracle verification + sentinel non-clobber check
    if (has_idx_q) {
        if (tc.kind == 2) {
            const int r_last = tc.rows - 1;
            const long long trn = p_at ? p_at[2 * r_last + 1] : (turn0 + r_last);
            std::vector<float> iq_ref(iq, 0.0f);
            ref_head_norm_rope(idx_qraw.ptr + size_t(r_last) * iq, kIdxD, p_iqn, iq_ref.data(),
                               kIdxD, tc.idx_heads, tc.n_rot, theta_scale, trn, eps);
            size_t bi = 0;
            const float diff = max_abs_diff(iq_ref.data(), idx_q_out.ptr, iq, &bi);
            if (diff > 1e-5f) {
                std::ostringstream os;
                os << tc.name << ": MODE==4 drw2 idx_q_last_only mismatch[" << bi << "] ref="
                   << iq_ref[bi] << " got=" << idx_q_out.ptr[bi] << " max_abs=" << diff;
                err = os.str();
                return false;
            }
        } else {
            for (int r = 0; r < tc.rows; ++r) {
                const long long trn = p_at ? p_at[2 * r + 1] : (turn0 + r);
                std::vector<float> iq_ref(iq, 0.0f);
                ref_head_norm_rope(idx_qraw.ptr + size_t(r) * iq, kIdxD, p_iqn, iq_ref.data(),
                                   kIdxD, tc.idx_heads, tc.n_rot, theta_scale, trn, eps);
                size_t bi = 0;
                const float diff = max_abs_diff(iq_ref.data(), idx_q_out.ptr + size_t(r) * iq, iq, &bi);
                if (diff > 1e-5f) {
                    std::ostringstream os;
                    os << tc.name << ": MODE==4 idx_q_out row=" << r << " mismatch[" << bi << "] ref="
                       << iq_ref[bi] << " got=" << idx_q_out.ptr[size_t(r) * iq + bi] << " max_abs=" << diff;
                    err = os.str();
                    return false;
                }
            }
        }
    } else {
        for (size_t i = 0; i < idx_q_out.count; ++i) {
            if (idx_q_out.ptr[i] != -777.0f) {
                err = std::string(tc.name) + ": idx_q_out clobbered when idx_heads==0";
                return false;
            }
        }
    }
    return true;
}

int main() {
    auto rt = std::make_unique<CtaRuntime>();
    cta = rt.get();
    int passed = 0;
    for (const auto& tc : kPrepCases) {
        std::string err;
        try {
            if (!run_prep_case(tc, err)) {
                std::fprintf(stderr, "PREP_FAIL %s\n", err.c_str());
                return 1;
            }
            ++passed;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "PREP_EXC %s: %s\n", tc.name, ex.what());
            return 2;
        }
    }
    std::printf("R2_PREP_256FIBER_PASS cases=%d\n", passed);
    return 0;
}
'''
    return (
        FIBER_FP16_PRELUDE
        + f'\n#include "{tmp_hdr}"\n'
        + driver.replace("@DEV_BLOCK@", dev_block).replace("@HOST_BLOCK@", host_block)
    )


# =============================================================================
# Section 7: R3 Live 128T/256T Fiber `attend_fp16_seqs_musa` 0-ULP Witness
# =============================================================================

def build_r3_seqs4_live_cpp(hpp_src: str, hip_src: str) -> str:
    hip_host = strip_comments(preprocess_view(hip_src, HOST_FALLBACK_MACROS))
    i_start = hip_host.find("namespace herd::qsa_fp16")
    assert i_start >= 0
    body = hip_host[i_start:]
    body = body.replace(
        "__shared__ Q4PrepFp16Smem sm;",
        "Q4PrepFp16Smem& sm = *reinterpret_cast<Q4PrepFp16Smem*>(cta->raw_smem[0]);",
    )
    body = body.replace(
        "__shared__ Fp16ScanSmem sm;",
        "Fp16ScanSmem& sm = *reinterpret_cast<Fp16ScanSmem*>(cta->raw_smem[1]);",
    )
    body = body.replace(
        "__shared__ Fp16MergeSmem sm;",
        "Fp16MergeSmem& sm = *reinterpret_cast<Fp16MergeSmem*>(cta->raw_smem[2]);",
    )
    body = _rewrite_hip_launches(body, "g_sched_mode")

    tmp_hdr = BUILD_CACHE / "r3_live_qsa_fp16.hpp"
    tmp_hdr.write_text(strip_comments(hpp_src))

    driver = r'''
static int g_sched_mode = 0;

@ALL_HIP_BODY@

using namespace herd::qsa_fp16;

static uint32_t h32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x;
}
static float detf(uint32_t s, float amp = 0.8f) {
    return float(int(h32(s) % 2001u) - 1000) * (amp * 0.001f);
}

static size_t ph128_total_bytes(int total_rows, int heads) {
    const size_t n_in = size_t(heads) * 256u;
    const size_t n_h = size_t(heads) * 2u;
    return size_t(total_rows) * (n_in + n_h * sizeof(float) + n_h * sizeof(int32_t));
}

struct SeqSpec {
    int tokens;
    int keys;
    int second_room;
    int room_change;
    bool has_score;
    bool use_at;
    bool zero_keys;   // Degenerate at[2*t] = -1 -> n_keys == 0!
};

// ph_mode: 0=disabled_all_null, 1=enabled, 2=disabled_null_qg, 3=disabled_zero_rows
static bool verify_seqs_batch(const char* name, int heads, int kv_heads,
                              const std::vector<SeqSpec>& specs,
                              int ph_mode, int sched, bool allow_cross_split_fp_tol, std::string& err) {
    const float scale = 1.0f / std::sqrt(256.0f);
    int total_rows = 0;
    for (const auto& sp : specs) total_rows += sp.tokens;

    const size_t hq = size_t(heads) * 256u;
    const size_t qg_row_s = size_t(heads) * 512u;
    const size_t alloc_rows = std::max(1, total_rows);
    std::vector<float> q_all(alloc_rows * hq);
    std::vector<float> qg_all(alloc_rows * qg_row_s);
    for (size_t i = 0; i < q_all.size(); ++i) q_all[i] = detf(uint32_t(i + 17), 0.7f);
    for (size_t i = 0; i < qg_all.size(); ++i) qg_all[i] = detf(uint32_t(i + 911), 1.8f);

    std::vector<std::vector<uint16_t>> k_caches(specs.size()), v_caches(specs.size());
    std::vector<std::vector<long long>> ats(specs.size());
    std::vector<std::vector<float>> scores_ref(specs.size()), scores_tst(specs.size());

    for (size_t si = 0; si < specs.size(); ++si) {
        const auto& sp = specs[si];
        const int max_k = std::max(sp.keys, sp.second_room) + 8;
        const size_t kv_w = size_t(kv_heads) * 256u;
        k_caches[si].resize(size_t(max_k) * kv_w);
        v_caches[si].resize(size_t(max_k) * kv_w);
        for (size_t j = 0; j < k_caches[si].size(); ++j) {
            k_caches[si][j] = __half_as_ushort(__float2half_rn(detf(uint32_t(si * 100003 + j + 7), 0.6f)));
            v_caches[si][j] = __half_as_ushort(__float2half_rn(detf(uint32_t(si * 199999 + j + 29), 0.9f)));
        }
        ats[si].resize(size_t(sp.tokens) * 2u);
        for (int t = 0; t < sp.tokens; ++t) {
            const int rm = (sp.second_room > 0 && t >= sp.room_change) ? sp.second_room : sp.keys;
            ats[si][size_t(2 * t)] = sp.zero_keys ? -1LL : std::max(0, rm - sp.tokens + t);
            ats[si][size_t(2 * t + 1)] = 100 + int(si) * 10 + t;
        }
        const int max_rm = (sp.second_room > 0 && sp.tokens - 1 >= sp.room_change) ? sp.second_room : sp.keys;
        const int nsp = calc_fp16_splits(std::max(1, max_rm), kFp16MaxSplits);
        const size_t stride = size_t(sp.tokens) * size_t(nsp) * size_t(kFp16RecordFloats);
        scores_ref[si].assign(size_t(heads) * stride, 0.0f);
        scores_tst[si].assign(size_t(heads) * stride, 0.0f);
    }

    const bool expect_ph128 = (ph_mode == 1 && !specs.empty());
    std::vector<float> out_ref(alloc_rows * hq, -123.0f);
    std::vector<float> out_tst(alloc_rows * hq, -123.0f);
    const size_t ph_bytes = ph128_total_bytes(int(alloc_rows), heads);
    std::vector<uint8_t> ph_ref(ph_bytes, 0xCCu);
    GuardedBuf<uint8_t> ph_tst(ph_bytes, /*tail_guard=*/true);
    std::memset(ph_tst.ptr, 0xCC, ph_bytes);

    g_sched_mode = sched;
    // Build oracle from REAL `attend_fp16_dense_musa` (using same split count per sequence as seqs4)
    int rb = 0;
    for (size_t si = 0; si < specs.size(); ++si) {
        const auto& sp = specs[si];
        const int seq_max_rm = (sp.second_room > 0 && sp.tokens - 1 >= sp.room_change) ? sp.second_room : sp.keys;
        const int seq_sp = sp.has_score ? calc_fp16_splits(std::max(1, seq_max_rm), kFp16MaxSplits) : 1;
        const int ref_stride = sp.has_score ? (seq_sp * kFp16RecordFloats) : 0;
        for (int t = 0; t < sp.tokens; ++t) {
            const int rm = (sp.second_room > 0 && t >= sp.room_change) ? sp.second_room : sp.keys;
            std::vector<uint8_t> ph_one(ph128_total_bytes(1, heads), 0xDDu);
            bool done_one = false;
            // For `use_at == false`, dense uses `pos = keys - tokens + t` -> `n_keys = pos + 1 = keys - tokens + t + 1`
            const int64_t pos_t = sp.use_at ? 0 : int64_t(sp.keys - sp.tokens + t);
            attend_fp16_dense_musa(
                q_all.data() + size_t(rb + t) * hq,
                k_caches[si].data(), v_caches[si].data(),
                out_ref.data() + size_t(rb + t) * hq,
                heads, kv_heads, pos_t, 1, false, scale, nullptr,
                sp.has_score ? scores_ref[si].data() : nullptr, ref_stride,
                sp.use_at ? (ats[si].data() + 2 * t) : nullptr, rm,
                expect_ph128 ? (qg_all.data() + size_t(rb + t) * qg_row_s) : nullptr,
                expect_ph128 ? ph_one.data() : nullptr,
                &done_one);
            if (expect_ph128) {
                if (!done_one) { err = std::string(name) + ": dense oracle did not set done_one"; return false; }
                const size_t n_in = size_t(heads) * 256u;
                const size_t n_h = size_t(heads) * 2u;
                std::memcpy(ph_ref.data() + size_t(rb + t) * n_in, ph_one.data(), n_in);
                std::memcpy(ph_ref.data() + size_t(total_rows) * n_in + size_t(rb + t) * n_h * sizeof(float),
                            ph_one.data() + n_in, n_h * sizeof(float));
                std::memcpy(ph_ref.data() + size_t(total_rows) * (n_in + n_h * sizeof(float)) + size_t(rb + t) * n_h * sizeof(int32_t),
                            ph_one.data() + n_in + n_h * sizeof(float), n_h * sizeof(int32_t));
            }
        }
        rb += sp.tokens;
    }

    Fp16Seqs seqs{};
    seqs.n = int(specs.size());
    rb = 0;
    for (size_t si = 0; si < specs.size(); ++si) {
        const auto& sp = specs[si];
        auto& r = seqs.row[si];
        r = {};
        r.q = q_all.data() + size_t(rb) * hq;
        r.out = out_tst.data() + size_t(rb) * hq;
        r.k_fp16 = k_caches[si].data();
        r.v_fp16 = v_caches[si].data();
        r.at = sp.use_at ? ats[si].data() : nullptr;
        r.keys = sp.keys;
        r.second_room = sp.second_room;
        r.room_change = sp.room_change;
        r.tokens = sp.tokens;
        r.row_base = rb;
        if (sp.has_score) {
            const int nsp = calc_fp16_splits(std::max(1, r.max_room()), kFp16MaxSplits);
            r.score = scores_tst[si].data();
            r.score_stride = sp.tokens * nsp * kFp16RecordFloats;
        }
        rb += sp.tokens;
    }

    const float* arg_qg = (ph_mode == 1 || ph_mode == 3) ? qg_all.data() : nullptr;
    void* arg_ph = (ph_mode == 1 || ph_mode == 2 || ph_mode == 3) ? static_cast<void*>(ph_tst.ptr) : nullptr;
    const int arg_rows = (ph_mode == 1 || ph_mode == 2) ? total_rows : 0;

    bool ph128_done = true;  // Sentinel true to verify reset to false whenever disabled or empty!
    attend_fp16_seqs_musa(seqs, heads, kv_heads, scale, nullptr, arg_qg, arg_ph, arg_rows, &ph128_done);

    if (ph128_done != expect_ph128) {
        std::ostringstream os;
        os << name << ": ph128_done=" << ph128_done << " != expected " << expect_ph128;
        err = os.str();
        return false;
    }

    if (!expect_ph128) {
        for (size_t i = 0; i < size_t(total_rows) * hq; ++i) {
            uint32_t a = 0, b = 0;
            std::memcpy(&a, &out_ref[i], 4);
            std::memcpy(&b, &out_tst[i], 4);
            if (a != b) {
                std::ostringstream os;
                os << name << ": output 0-ULP mismatch[" << i << "] ref=" << out_ref[i] << " got=" << out_tst[i];
                err = os.str();
                return false;
            }
        }
        for (size_t i = 0; i < ph_bytes; ++i) {
            if (ph_tst.ptr[i] != 0xCCu) {
                err = std::string(name) + ": ph128_out clobbered when PerHead128 disabled";
                return false;
            }
        }
    } else {
        // 1. Verify FP32 `out_tst` was NOT clobbered on PerHead128 fast-path!
        for (size_t i = 0; i < size_t(total_rows) * hq; ++i) {
            if (out_tst[i] != -123.0f) {
                err = std::string(name) + ": FP32 out buffer unexpectedly modified on PerHead128 path";
                return false;
            }
        }
        // 2. Exact 0-ULP byte-for-byte comparison (or bounded FP tol when cross-split-count second_room reorders FP sum)
        const size_t n_in = size_t(heads) * 256u;
        const size_t n_h = size_t(heads) * 2u;
        if (!allow_cross_split_fp_tol) {
            for (size_t i = 0; i < ph_bytes; ++i) {
                if (ph_ref[i] != ph_tst.ptr[i]) {
                    std::ostringstream os;
                    os << name << ": ph128_out 0-ULP mismatch at byte=" << i << " ref=0x"
                       << std::hex << int(ph_ref[i]) << " got=0x" << int(ph_tst.ptr[i]);
                    err = os.str();
                    return false;
                }
            }
        } else {
            const size_t u8_bytes = size_t(total_rows) * n_in;
            for (size_t i = 0; i < u8_bytes; ++i) {
                if (std::abs(int(ph_ref[i]) - int(ph_tst.ptr[i])) > 1) {
                    std::ostringstream os;
                    os << name << ": cross-split u8 diff > 1 at " << i << " ref=" << int(ph_ref[i]) << " got=" << int(ph_tst.ptr[i]);
                    err = os.str();
                    return false;
                }
            }
            const auto* sc_ref = reinterpret_cast<const float*>(ph_ref.data() + u8_bytes);
            const auto* sc_tst = reinterpret_cast<const float*>(ph_tst.ptr + u8_bytes);
            for (size_t i = 0; i < size_t(total_rows) * n_h; ++i) {
                if (std::fabs(sc_ref[i] - sc_tst[i]) > 1e-5f) {
                    std::ostringstream os;
                    os << name << ": cross-split h_scale diff > 1e-5 at " << i;
                    err = os.str();
                    return false;
                }
            }
        }
        // 3. Independent exact integer bias invariant: h_bias[slot] == 131072 - (sum(u8[128]) << 3)
        const auto* h_bias = reinterpret_cast<const int32_t*>(
            ph_tst.ptr + size_t(total_rows) * (n_in + n_h * sizeof(float)));
        for (int r = 0; r < total_rows; ++r) {
            for (int sub = 0; sub < int(n_h); ++sub) {
                uint32_t s = 0u;
                const uint8_t* p = ph_tst.ptr + size_t(r) * n_in + size_t(sub) * 128u;
                for (int k = 0; k < 128; ++k) s += p[k];
                const int32_t exp_b = int32_t(131072u - (s << 3));
                const int32_t got_b = h_bias[size_t(r) * n_h + size_t(sub)];
                if (got_b != exp_b) {
                    std::ostringstream os;
                    os << name << ": h_bias invariant broken row=" << r << " sub=" << sub
                       << " exp=" << exp_b << " got=" << got_b;
                    err = os.str();
                    return false;
                }
            }
        }
    }
    return true;
}

int main() {
    auto rt = std::make_unique<CtaRuntime>();
    cta = rt.get();
    struct BatchCase {
        const char* name;
        int heads, kv_heads;
        std::vector<SeqSpec> specs;
        int ph_mode;
        int sched;
        bool cross_split_tol;
    };
    const std::vector<BatchCase> cases = {
        {"s01_direct_split1_hetero_r4_ph128", 8, 1,
         {{2, 24, 0, 1, true, true, false}, {1, 40, 0, 1, true, true, false}, {1, 16, 0, 1, true, true, false}},
         1, 2, false},
        {"s02_multisplit_merge_full16x2_r4_ph128", 16, 2,
         {{2, 96, 0, 1, true, true, false}, {1, 140, 0, 1, true, true, false}, {1, 80, 0, 1, true, true, false}},
         1, 3, false},
        {"s03_same_chunk_mixed_sp1_and_spgt1_0ulp", 8, 1,
         {{1, 32, 0, 1, true, true, false}, {2, 96, 0, 1, true, true, false}, {1, 20, 0, 1, true, true, false}},
         1, 1, false},
        {"s04a_chunk_cross_5seqs_6rows_second_room_0ulp", 8, 1,
         {{2, 72, 96, 1, true, true, false}, {1, 80, 0, 1, true, true, false},
          {1, 128, 0, 1, true, true, false}, {1, 96, 0, 1, true, true, false}, {1, 112, 0, 1, true, true, false}},
         1, 2, false},
        {"s04b_second_room_cross_split_boundary_fp_tol", 8, 1,
         {{2, 48, 96, 1, true, true, false}, {1, 80, 0, 1, true, true, false}},
         1, 3, true},
        {"s05_interleaved_split_and_direct_groups", 8, 1,
         {{2, 96, 0, 1, true, true, false}, {1, 32, 0, 1, false, true, false},
          {1, 128, 0, 1, true, true, false}, {2, 48, 0, 1, false, true, false}},
         1, 3, false},
        {"s06_no_at_direct_and_merge_ph128", 8, 1,
         {{2, 28, 0, 1, false, false, false}, {2, 96, 0, 1, true, false, false}},
         1, 0, false},
        {"s07_degenerate_zero_keys_direct_and_merge", 8, 1,
         {{1, 24, 0, 1, false, true, true}, {1, 96, 0, 1, true, true, true}, {1, 80, 0, 1, true, true, false}},
         1, 2, false},
        {"s08_empty_seqs_resets_ph128_done_false", 8, 1, {}, 1, 0, false},
        {"s09_disabled_null_qg_guard_and_0ulp_out", 8, 1,
         {{2, 96, 0, 1, true, true, false}, {1, 32, 0, 1, false, true, false}},
         2, 1, false},
        {"s10_disabled_zero_rows_guard_and_0ulp_out", 8, 1,
         {{1, 20, 0, 1, true, true, false}, {2, 96, 0, 1, true, true, false}},
         3, 2, false},
    };
    int passed = 0;
    for (const auto& c : cases) {
        std::string err;
        try {
            if (!verify_seqs_batch(c.name, c.heads, c.kv_heads, c.specs, c.ph_mode, c.sched, c.cross_split_tol, err)) {
                std::fprintf(stderr, "SEQS4_FAIL %s\n", err.c_str());
                return 1;
            }
            ++passed;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "SEQS4_EXC %s: %s\n", c.name, ex.what());
            return 2;
        }
    }
    std::printf("R3_SEQS4_PERHEAD128_0ULP_PASS cases=%d\n", passed);
    return 0;
}
'''
    return (
        FIBER_FP16_PRELUDE
        + f'\n#include "{tmp_hdr}"\n'
        + driver.replace("@ALL_HIP_BODY@", body)
    )


# =============================================================================
# Section 8: R5 Clean Seam Fixture (Zero-FP Proof)
# =============================================================================

CLEAN_MINIMAL_SEAMS_FIXTURE = r'''
void q4attn(Engine* e, Block& b, int il, int64_t pos, int n, int first, const int* axes, const long long* at) {
    const bool sparse = true;
    if (q4_fp16_kv_active(e)) {
        const bool fuse_idx_q = sparse && !axes && e->idx_dim_ == 128 && e->idx_heads_ > 0;
        if (n == 1) {
            herd::qsa_fp16::q4_prep_fp16_musa(
                e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                b.idx_block, e->n_rot_, e->theta_scale_, pos, first, e->rms_eps_, at, e->st_,
                e->n_head_, e->n_kv_,
                fuse_idx_q ? e->idx_qraw_ : nullptr,
                fuse_idx_q ? fp(b.idx_q_norm) : nullptr,
                fuse_idx_q ? e->idx_q_ : nullptr,
                fuse_idx_q ? e->idx_heads_ : 0);
        } else {
            herd::qsa_fp16::q4_prep_fp16_window_musa(
                e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                b.idx_block, e->n_rot_, e->theta_scale_, pos, first, n, e->rms_eps_, at, e->st_,
                e->n_head_, e->n_kv_,
                fuse_idx_q ? e->idx_qraw_ : nullptr,
                fuse_idx_q ? fp(b.idx_q_norm) : nullptr,
                fuse_idx_q ? e->idx_q_ : nullptr,
                fuse_idx_q ? e->idx_heads_ : 0, false);
        }
        if (sparse && !fuse_idx_q) {
            head_norm_rope(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,
                           e->idx_heads_, e->n_rot_, e->theta_scale_, first, n, e->rms_eps_,
                           e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
        }
        return;
    }
}

bool herd_q4_drw2_prep_pair(void* engine_ptr, int il) {
    const bool fp16_kv = true;
    const bool sparse = true;
    const bool fuse_idx_q = fp16_kv && sparse && e->idx_dim_ == 128 && e->idx_heads_ > 0;
    if (fp16_kv) {
        herd::qsa_fp16::q4_prep_fp16_window_musa(
            e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            b.idx_block, e->n_rot_, e->theta_scale_, pos_keep, first0, 2, e->rms_eps_, at, e->st_,
            e->n_head_, e->n_kv_,
            fuse_idx_q ? e->idx_qraw_ : nullptr,
            fuse_idx_q ? fp(b.idx_q_norm) : nullptr,
            fuse_idx_q ? e->idx_q_ : nullptr,
            fuse_idx_q ? e->idx_heads_ : 0, fuse_idx_q);
    }
    if (sparse && !fuse_idx_q) {
        head_norm_rope(e->idx_qraw_ + iq, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,
                       e->idx_heads_, e->n_rot_, e->theta_scale_, first0 + 1, 1, e->rms_eps_,
                       e->st_, nullptr, nullptr, e->sections_, at ? at + 3 : nullptr);
    }
    return true;
}

void q4rows(Engine* e, Block& b, int il, int n, const long long* at) {
    const bool any_sparse = false;
    auto emit_idx_q_rows = [&]() {
        if (b.idx_block > 0 && any_sparse) {
            head_norm_rope_rows(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,
                                e->idx_heads_, e->n_rot_, e->theta_scale_, n, e->rms_eps_, e->st_,
                                e->sections_, at + 1);
        }
    };
#if !defined(__MUSA_BUILD__)
    emit_idx_q_rows();
#endif
#if defined(__MUSA_BUILD__)
    if (q4_fp16_kv_active(e)) {
        const bool fuse_idx_q = use_fp16_prep_rows && any_sparse && e->idx_dim_ == 128 && e->idx_heads_ > 0;
        if (use_fp16_prep_rows) {
            herd::qsa_fp16::q4_prep_fp16_rows_host_musa(
                e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                fkc, fvc, nullptr, nullptr, idx_rows, b.idx_block, e->n_rot_, e->theta_scale_, e->rms_eps_, n, at, e->st_,
                e->n_head_, e->n_kv_,
                fuse_idx_q ? e->idx_qraw_ : nullptr,
                fuse_idx_q ? fp(b.idx_q_norm) : nullptr,
                fuse_idx_q ? e->idx_q_ : nullptr,
                fuse_idx_q ? e->idx_heads_ : 0);
            if (!fuse_idx_q) emit_idx_q_rows();
        } else {
            emit_idx_q_rows();
        }
        row.row_base = i;
        const bool use_ph128 = (!any_sparse && dense_rows == n && q4_can_perhead128_wo(e, b, n));
        bool ph128_done = false;
        herd::qsa_fp16::attend_fp16_seqs_musa(
            fseqs, e->n_head_, e->n_kv_, scale, e->st_,
            use_ph128 ? e->qg_ : nullptr,
            use_ph128 ? e->q8_ : nullptr,
            use_ph128 ? n : 0,
            use_ph128 ? &ph128_done : nullptr);
        if (ph128_done) {
            herd_imma_arm_pending_perhead128(e->att_, e->q8_, int(b.wo.n_in), n, e->st_);
            e->lin(b.wo, e->att_, e->ao_, n);
        } else {
            q4project_out(e, b, n);
        }
        return;
    }
    emit_idx_q_rows();
#endif
}
'''


# =============================================================================
# Section 9: Unittest Suite
# =============================================================================

class TestWaveX7bQsaFp16PrepSeqs(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp_src = HPP_PATH.read_text()
        cls.hip_src = HIP_PATH.read_text()
        cls.seams_src = SEAMS_PATH.read_text()

    def test_r1_api_compat_and_prep_split_static(self) -> None:
        errs = audit_r1_api_and_prep_split(self.hpp_src, self.hip_src)
        errs += verify_r1_header_backward_compat_compile(self.hpp_src)
        self.assertEqual(
            errs,
            [],
            "R1 static/API violations:\n  " + "\n  ".join(f"[{c}] {m}" for c, m in errs),
        )

    def test_r2_live_256fiber_idx_q_prep_oracle_and_mmu(self) -> None:
        r1_errs = audit_r1_api_and_prep_split(self.hpp_src, self.hip_src)
        self.assertEqual(
            r1_errs,
            [],
            "R2 blocked by R1 violations:\n  " + "\n  ".join(f"[{c}] {m}" for c, m in r1_errs),
        )
        exe = compile_cached_cpp(build_r2_prep_live_cpp(self.hpp_src, self.hip_src), "x7b_r2_prep_live")
        res = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
        self.assertEqual(
            res.returncode,
            0,
            f"R2 256-Fiber Guarded-SMEM + MMU prep oracle failed (rc={res.returncode}):\n"
            f"stdout={res.stdout}\nstderr={res.stderr}",
        )
        self.assertIn("R2_PREP_256FIBER_PASS cases=15", res.stdout)

    def test_r3_live_seqs4_perhead128_0ulp_witness(self) -> None:
        r3_errs = audit_r3_seqs4_perhead128_static(self.hip_src)
        self.assertEqual(
            r3_errs,
            [],
            "R3 static violations:\n  " + "\n  ".join(f"[{c}] {m}" for c, m in r3_errs),
        )
        exe = compile_cached_cpp(build_r3_seqs4_live_cpp(self.hpp_src, self.hip_src), "x7b_r3_seqs4_live")
        res = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        self.assertEqual(
            res.returncode,
            0,
            f"R3 Live Seqs4 PerHead128 0-ULP witness failed (rc={res.returncode}):\n"
            f"stdout={res.stdout}\nstderr={res.stderr}",
        )
        self.assertIn("R3_SEQS4_PERHEAD128_0ULP_PASS cases=11", res.stdout)

    def test_r4_seams_cuda_3_sites_and_guards(self) -> None:
        errs = audit_r4_seams_cuda_3_sites(self.seams_src)
        self.assertEqual(
            errs,
            [],
            "R4 seams_cuda.cpp violations:\n  " + "\n  ".join(f"[{c}] {m}" for c, m in errs),
        )

    def test_r5_meta_qa_clean_fixtures_and_13_scalpel_mutants(self) -> None:
        # 1. Clean seams fixture MUST produce zero false positives
        self.assertEqual(
            audit_r4_seams_cuda_3_sites(CLEAN_MINIMAL_SEAMS_FIXTURE),
            [],
            "False positive on clean seams fixture!",
        )

        # 2. Seams table-driven mutants (M07, M08, M08b, M08c, M08d)
        seams_mutants = (
            ("M07_q4attn_drops_not_axes", r"&&\s*!\s*axes\b", "", "R4_Q4ATTN_FUSE_MISSING_NO_AXES"),
            ("M08_q4rows_drops_not_any_sparse", r"!\s*any_sparse\s*&&\s*(?=dense_rows)", "", "R4_Q4ROWS_PH128_SPARSE_GUARD_MISSING"),
            ("M08b_drw2_last_only_false", r"fuse_idx_q\s*\?\s*e->idx_heads_\s*:\s*0\s*,\s*fuse_idx_q", "fuse_idx_q ? e->idx_heads_ : 0, false", "R4_DRW2_LAST_ONLY_NOT_TRUE"),
            ("M08c_q4rows_drops_row_base", r"row\.row_base\s*=\s*i\s*;", "/* dropped */", "R4_Q4ROWS_ROW_BASE_NOT_SET"),
            ("M08d_q4rows_early_call_before_fp16", r"#if !defined\(__MUSA_BUILD__\)\n\s*emit_idx_q_rows\(\);\n#endif", "emit_idx_q_rows();", "R4_Q4ROWS_EARLY_UNCONDITIONAL_IDX_Q_ROPE"),
        )
        for mname, pat, repl, exp_code in seams_mutants:
            mut = mutate_once(CLEAN_MINIMAL_SEAMS_FIXTURE, pat, repl, mname)
            codes = {c for c, _ in audit_r4_seams_cuda_3_sites(mut)}
            self.assertIn(exp_code, codes, f"Mutant {mname} escaped! Got: {codes}")

        # 3. Kernel static & live runtime mutants against REAL `qsa_fp16_musa.hip`
        # M01: window kernel reverts to <0>
        m01 = mutate_once(
            self.hip_src,
            r"(q4_prep_fp16_window_musa_kernel[\s\S]*?)q4_prep_fp16_body\s*<\s*1\s*,",
            r"\1q4_prep_fp16_body<0,",
            "M01_window_body_mode0",
        )
        self.assertIn("R1_PREP_MODE0_FORBIDDEN", {c for c, _ in audit_r1_api_and_prep_split(self.hpp_src, m01)})

        # M02a: MODE==4 first __syncthreads() inside `if (itid < kIdxDim)` -> static + live SMEM_RAW_RACE (misaligned barrier)!
        m02a = mutate_once(
            self.hip_src,
            r"(MODE\s*==\s*4[\s\S]*?sm\.sv\[itid\]\s*=\s*[^;]+;\s*)__syncthreads\(\);",
            r"\1if (itid < kIdxDim) { __syncthreads(); }",
            "M02a_mode4_div_sync1_raw_race",
        )
        self.assertIn("R1_DIVERGENT_SYNCTHREADS", {c for c, _ in audit_r1_api_and_prep_split(self.hpp_src, m02a)})
        exe_m02a = compile_cached_cpp(build_r2_prep_live_cpp(self.hpp_src, m02a), "x7b_m02a_raw")
        res_m02a = subprocess.run([str(exe_m02a)], capture_output=True, text=True, timeout=20)
        self.assertNotEqual(res_m02a.returncode, 0, "M02a escaped 256-fiber Guarded-SMEM race detector!")
        self.assertIn("SMEM_RAW_RACE", res_m02a.stderr)

        # M02b: MODE==4 classic lazy early-return `if (itid >= kIdxDim) return;` before __syncthreads() -> static + live DIVERGENT_BARRIER deadlock!
        m02b = mutate_once(
            self.hip_src,
            r"(MODE\s*==\s*4[\s\S]*?const int itid = fp16_fresh_tid\(\);)",
            r"\1\n            if (itid >= kIdxDim) return;",
            "M02b_mode4_early_return_deadlock",
        )
        self.assertIn("R1_DIVERGENT_SYNCTHREADS", {c for c, _ in audit_r1_api_and_prep_split(self.hpp_src, m02b)})
        exe_m02b = compile_cached_cpp(build_r2_prep_live_cpp(self.hpp_src, m02b), "x7b_m02b_div")
        res_m02b = subprocess.run([str(exe_m02b)], capture_output=True, text=True, timeout=20)
        self.assertNotEqual(res_m02b.returncode, 0, "M02b escaped 256-fiber divergent barrier detector!")
        self.assertIn("DIVERGENT_BARRIER", res_m02b.stderr)

        # M03: window ignores idx_q_last_only=true and writes idx_q_out + r*iq -> MMU SIGSEGV / oracle kill!
        m03 = mutate_once(
            self.hip_src,
            r"idx_q_last_only\s*\?\s*idx_q_out\s*:\s*\(",
            "false ? idx_q_out : (",
            "M03_drw2_oob_write",
        )
        exe_m03 = compile_cached_cpp(build_r2_prep_live_cpp(self.hpp_src, m03), "x7b_m03_oob")
        res_m03 = subprocess.run([str(exe_m03)], capture_output=True, text=True, timeout=20)
        self.assertNotEqual(res_m03.returncode, 0, "M03 drw2 OOB write escaped MMU tail-guard!")

        # M04: window idx_q_last_only=true picks r == 0 instead of r == rows - 1 -> value oracle kill!
        m04 = mutate_once(
            self.hip_src,
            r"r\s*!=\s*rows\s*-\s*1",
            "r != 0",
            "M04_drw2_wrong_row0",
        )
        exe_m04 = compile_cached_cpp(build_r2_prep_live_cpp(self.hpp_src, m04), "x7b_m04_row0")
        res_m04 = subprocess.run([str(exe_m04)], capture_output=True, text=True, timeout=20)
        self.assertNotEqual(res_m04.returncode, 0, "M04 drw2 row-0 confusion escaped oracle!")

        # M05: seqs4_scan_kernel<false> leaks qg_gate/ph128_out
        m05 = mutate_once(
            self.hip_src,
            r"if\s+constexpr\s*\(\s*DirectSplit1\s*\)",
            "if (true)",
            "M05_seqs4_scan_split_leaks",
        )
        self.assertIn("R3_SEQS4_SCAN_SPLIT_PH128_LEAK", {c for c, _ in audit_r3_seqs4_perhead128_static(m05)})

        # M06: seqs4_merge_kernel uses local `t` instead of `rb + t` -> live 0-ULP kill!
        m06 = mutate_once(
            self.hip_src,
            r"(ov_fp16_seqs4_merge_kernel[\s\S]*?)const\s+int\s+row_idx\s*=\s*rb\s*\+\s*t\s*;",
            r"\1const int row_idx = t;",
            "M06_seqs4_merge_local_t",
        )
        exe_m06 = compile_cached_cpp(build_r3_seqs4_live_cpp(self.hpp_src, m06), "x7b_m06_merge_t")
        res_m06 = subprocess.run([str(exe_m06)], capture_output=True, text=True, timeout=30)
        self.assertNotEqual(res_m06.returncode, 0, "M06 seqs4 merge local-t bug escaped 0-ULP witness!")

        # M09: MODE==4 calls raw rsqrtf
        m09 = mutate_once(
            self.hip_src,
            r"(MODE\s*==\s*4[\s\S]*?)fp16_rsqrtf\s*\(",
            r"\1rsqrtf(",
            "M09_mode4_raw_rsqrtf",
        )
        self.assertIn("R1_MUSA_RAW_MATH_FORBIDDEN", {c for c, _ in audit_r1_api_and_prep_split(self.hpp_src, m09)})

        # M10: rows_host drops chunk offset `size_t(off)` on idx_q_out -> live chunk-cross oracle kill!
        m10 = mutate_once(
            self.hip_src,
            r"(q4_prep_fp16_rows_host_musa[\s\S]*?idx_q_out\s*\+\s*)size_t\s*\(\s*off\s*\)",
            r"\1size_t(0)",
            "M10_rows_host_drops_chunk_off",
        )
        exe_m10 = compile_cached_cpp(build_r2_prep_live_cpp(self.hpp_src, m10), "x7b_m10_off")
        res_m10 = subprocess.run([str(exe_m10)], capture_output=True, text=True, timeout=20)
        self.assertNotEqual(res_m10.returncode, 0, "M10 rows_host chunk offset bug escaped oracle!")

        # M11: window `rows == 1` fast-forward drops idx_q tail args -> live `p04` oracle kill!
        m11 = mutate_once(
            self.hip_src,
            r"(if\s*\(\s*rows\s*==\s*1\s*\)\s*\{\s*q4_prep_fp16_musa\([^;]+?n_head,\s*n_kv),\s*idx_qraw,\s*idx_q_norm,\s*idx_q_out,\s*idx_heads\);",
            r"\1);",
            "M11_window_rows1_drops_idx_q",
        )
        exe_m11 = compile_cached_cpp(build_r2_prep_live_cpp(self.hpp_src, m11), "x7b_m11_r1")
        res_m11 = subprocess.run([str(exe_m11)], capture_output=True, text=True, timeout=20)
        self.assertNotEqual(res_m11.returncode, 0, "M11 window rows==1 fast-forward drop escaped oracle!")

        # M12: seqs4_scan_kernel<true> uses local `t` instead of `rb + t` -> live DirectSplit1 0-ULP kill!
        m12 = mutate_once(
            self.hip_src,
            r"(if\s+constexpr\s*\(\s*DirectSplit1\s*\)\s*\{[\s\S]*?)const\s+int\s+row_idx\s*=\s*rb\s*\+\s*t\s*;",
            r"\1const int row_idx = t;",
            "M12_seqs4_direct_local_t",
        )
        exe_m12 = compile_cached_cpp(build_r3_seqs4_live_cpp(self.hpp_src, m12), "x7b_m12_dir_t")
        res_m12 = subprocess.run([str(exe_m12)], capture_output=True, text=True, timeout=30)
        self.assertNotEqual(res_m12.returncode, 0, "M12 seqs4 DirectSplit1 local-t bug escaped 0-ULP witness!")


if __name__ == "__main__":
    unittest.main()
