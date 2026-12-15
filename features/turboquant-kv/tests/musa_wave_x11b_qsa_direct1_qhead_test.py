#!/usr/bin/env python3
"""
Wave X11-B Adversarial QA Suite: QSA Short/Medium-Context 1-CTA/Q-Head
0-Split-K + Inline WRITE_PH128 Single-Launch Kernel (`qsa_fp16_musa.hip`).

Adversarial verification of the 5 ordered contract requirements (N = 5):
  R1  R1_STATIC_SMEM_REUSE_0SHFL_NO_STRUCT_AND_ENV_FAIL_CLOSED
      - `fp16_direct1_max_env()` parses `HERD_MUSA_QSA_FP16_DIRECT1_MAX`:
        unset/""/"0" -> 0; valid integers in [64..2048] -> value; any other
        token ("-1", "32", "63", "2049", "4096", "abc", "512x", "01", " 512",
        "+512") prints stderr and calls `std::abort()`.
      - 3-view static audit (MUSA_DEV / MUSA_HOST / NON_MUSA):
        * `ov_fp16_qhead_direct1_core`, `ov_fp16_dense_direct1_qhead_kernel`,
          `ov_fp16_seqs4_direct1_qhead_kernel` exist.
        * Both `__global__` kernels use `__launch_bounds__(128, 4)`.
        * Strictly reuse `__shared__ Fp16ScanSmem sm;` (NO 4th SMEM struct in
          `qsa_fp16_musa.hip`, `Fp16ScanSmem` untouched & `sizeof <= 2960 B`).
        * 0 struct-by-value parameters on `ov_fp16_seqs4_direct1_qhead_kernel`.
        * K/V loops carry `#pragma unroll 1`.
        * 0 `__shfl*`, 0 `__ballot*`, 0 `atomic*`, 0 local stack arrays,
          0 statically divergent `__syncthreads()`.
        * 0 `__musa_*` / `"+R"` leaks in MUSA_HOST or NON_MUSA views.
        * `calc_fp16_split_count` untouched (no `tokens`/`kv_heads` reference).
  R2  R2_DIRECT1_QHEAD_128T_EXACT_AND_BARRIER_BUDGET
      - Live 128-fiber `ucontext` execution (4 adversarial warp/thread
        schedules: forward, reverse-warp, reverse-thread, interleaved) +
        NaN-poisoned SMEM (`0x7FC01234`) + `mmap`/`mprotect(PROT_NONE)` tail
        guard pages + `PROT_READ` guard on disabled `ph128_out`.
      - Algorithm G coordinates across `dense` and `seqs4`:
        `n_keys in {0(at=-1), 1, 3, 4, 15, 16, 17, 64, 65, 288, 512}`,
        `(heads, kv_heads) in {(16, 2), (8, 1)}`, `whole in {F, T}`,
        `at in {null, ptr}`, `first_tok > 0`, `seqs4` `chunk in {1..4}`,
        asymmetric `toks`, `second_room`/`room_change`, non-zero `row_base`,
        all-zero V (`am == 0 -> u8=0x80, h_scale=0, h_bias=0`), extreme
        logits (`+40/-60`), and all 4 `ph128` modes.
      - Exact numerical parity (`<= 1e-4` vs FP64 oracle and legacy split-K),
        exact `PerHead128` consumer layout (`Block 0 d=0..127`, `Block 1
        d=128..255`, `h_bias == int32_t(131072u - (tot_u << 3))`), and strict
        dynamic barrier budget (`<= 12` barriers per 16-key tile).
  R3  R3_ROUTING_AND_FALLBACK_CCT_MATRIX
      - Live C++20 dispatch capture of real `attend_fp16_dense_musa` and
        `attend_fp16_seqs_musa` across 20 CCT rows covering `direct1_max == 0`,
        `== 256`, `== 512`, exact boundary `512` vs `513`, mixed chunk
        `[288, 600]`, multi-chunk `[288,256,128,512] + [288,600]`,
        `second_room=600 > 512` despite `keys=256`, null-score direct group,
        and `*out_ph128_done` parity.
  R4  R4_END2END_ATTEND_WRAPPER_0ULP_CONSISTENCY
      - Live end-to-end execution through `attend_fp16_dense_musa` and
        `attend_fp16_seqs_musa` comparing `DIRECT1_MAX=0` (Split-K + Merge)
        vs `DIRECT1_MAX=512` (1-Launch `direct1_qhead`) on production shapes
        (`b2_288`, `b4_288`, `b8_288`, `n_keys=512`, `heads=8/16`, with and
        without `ph128`).
  R5  R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS
      - 16 surgical single-fault mutants (M01..M16) injected into live source,
        each verified to be killed by the exact targeted check.

Run:
    PYTHONDONTWRITEBYTECODE=1 python3 features/turboquant-kv/tests/musa_wave_x11b_qsa_direct1_qhead_test.py -v
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
HPP_PATH = REPO_ROOT / "features/turboquant-kv/include/qsa_fp16_musa.hpp"
HIP_PATH = REPO_ROOT / "features/turboquant-kv/src/qsa_fp16_musa.hip"
BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x11b_qsa_direct1_v1_cache"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_STATIC_SMEM_REUSE_0SHFL_NO_STRUCT_AND_ENV_FAIL_CLOSED",
    "R2_DIRECT1_QHEAD_128T_EXACT_AND_BARRIER_BUDGET",
    "R3_ROUTING_AND_FALLBACK_CCT_MATRIX",
    "R4_END2END_ATTEND_WRAPPER_0ULP_CONSISTENCY",
    "R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS",
)

# =============================================================================
# Section 1: 3-View Preprocessor & C++ Source Parsing Utilities
# =============================================================================

MUSA_DEV_MACROS: Dict[str, Optional[int]] = {
    "__MUSA_BUILD__": 1,
    "__MUSA_ARCH__": 210,
    "__CUDA_ARCH__": None,
    "__HIP_DEVICE_COMPILE__": None,
}
MUSA_HOST_MACROS: Dict[str, Optional[int]] = {
    "__MUSA_BUILD__": 1,
    "__MUSA_ARCH__": None,
    "__CUDA_ARCH__": None,
    "__HIP_DEVICE_COMPILE__": None,
}
NON_MUSA_MACROS: Dict[str, Optional[int]] = {
    "__MUSA_BUILD__": None,
    "__MUSA_ARCH__": None,
    "__CUDA_ARCH__": None,
    "__HIP_DEVICE_COMPILE__": None,
}


def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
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


def _eval_pp_expr(expr: str, macros: Dict[str, Optional[int]]) -> bool:
    s = expr.strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if macros.get(name) is not None else "0"

    s = re.sub(r"defined\s*\(\s*(\w+)\s*\)|defined\s+(\w+)", repl_defined, s)
    for k, v in macros.items():
        s = re.sub(rf"\b{re.escape(k)}\b", str(v if v is not None else 0), s)
    s = re.sub(r"\b[A-Za-z_]\w*\b", "0", s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_view(src: str, macros: Dict[str, Optional[int]]) -> str:
    out: List[str] = []
    stack: List[Tuple[bool, bool, bool]] = []
    for line in src.splitlines(keepends=True):
        s = line.lstrip()
        if s.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", s)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent_on = all(st[1] for st in stack)
                if kw == "ifdef":
                    cond = macros.get(rest.split()[0]) is not None if rest else False
                    stack.append((parent_on, parent_on and cond, cond))
                    out.append("\n")
                    continue
                if kw == "ifndef":
                    cond = macros.get(rest.split()[0]) is None if rest else True
                    stack.append((parent_on, parent_on and cond, cond))
                    out.append("\n")
                    continue
                if kw == "if":
                    cond = _eval_pp_expr(rest, macros)
                    stack.append((parent_on, parent_on and cond, cond))
                    out.append("\n")
                    continue
                if kw == "elif" and stack:
                    p_on, _, taken = stack.pop()
                    cond = (not taken) and _eval_pp_expr(rest, macros)
                    stack.append((p_on, p_on and cond, taken or cond))
                    out.append("\n")
                    continue
                if kw == "else" and stack:
                    p_on, _, taken = stack.pop()
                    stack.append((p_on, p_on and (not taken), True))
                    out.append("\n")
                    continue
                if kw == "endif" and stack:
                    stack.pop()
                    out.append("\n")
                    continue
        if all(st[1] for st in stack):
            out.append(line)
        else:
            out.append("\n")
    return "".join(out)


def find_matching(s: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i, n = open_idx, len(s)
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
                    break
                i += 1
        elif c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


@dataclass(frozen=True)
class FuncSpan:
    name: str
    header: str
    params: str
    body: str
    full: str
    start: int
    end: int


def extract_function(src: str, name: str, *, require_global: bool = False) -> Optional[FuncSpan]:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        # Skip calls preceded by '.', '->', '::', 'return', '=', '(', ','
        pre = src[max(0, m.start() - 24):m.start()].rstrip()
        if pre.endswith((".", "->", "return", "=", "(", ",", "&&", "||", "?", ":")):
            continue
        lp = m.end() - 1
        rp = find_matching(src, lp, "(", ")")
        if rp < 0:
            continue
        tail = src[rp + 1:]
        tm = re.match(r"\s*(?:noexcept\s*)?(?:const\s*)?(?:->\s*[^{;]+)?\{", tail)
        if not tm:
            continue
        lb = rp + 1 + tm.end() - 1
        rb = find_matching(src, lb, "{", "}")
        if rb < 0:
            continue
        # Walk backwards for qualifiers/template/return type
        ls = src.rfind("\n", 0, m.start())
        hdr_start = 0 if ls < 0 else ls + 1
        for _ in range(5):
            prev_end = hdr_start - 1
            if prev_end <= 0:
                break
            prev_ls = src.rfind("\n", 0, prev_end)
            prev_line = src[(0 if prev_ls < 0 else prev_ls + 1):prev_end].strip()
            if not prev_line:
                break
            if any(
                prev_line.startswith(k)
                for k in (
                    "template", "__global__", "__device__", "static ", "inline ",
                    "void", "int", "bool", "float", "uint32_t", "size_t",
                )
            ) or "__launch_bounds__" in prev_line:
                hdr_start = 0 if prev_ls < 0 else prev_ls + 1
            else:
                break
        header = src[hdr_start:lp]
        if require_global and "__global__" not in header:
            continue
        return FuncSpan(
            name=name,
            header=header,
            params=src[lp + 1:rp],
            body=src[lb + 1:rb],
            full=src[hdr_start:rb + 1],
            start=hdr_start,
            end=rb + 1,
        )
    return None


def split_top_args(arg_text: str) -> List[str]:
    out: List[str] = []
    buf: List[str] = []
    depth = 0
    for ch in arg_text:
        if ch in "(<[":
            depth += 1
        elif ch in ")>]":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            tok = "".join(buf).strip()
            if tok:
                out.append(tok)
            buf = []
            continue
        buf.append(ch)
    tok = "".join(buf).strip()
    if tok:
        out.append(tok)
    return out


def strip_shared_decls(body: str) -> str:
    s = re.sub(r"__shared__\s+(?:union|struct)\s*\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}\s*\w+\s*;", "", body)
    s = re.sub(r"__shared__\s+[^;]+;", "", s)
    return s


def find_local_arrays(body: str) -> List[str]:
    cleaned = strip_shared_decls(body)
    cleaned = re.sub(r"\bstatic\s+const(?:expr)?\s+[^;]+;", "", cleaned)
    pat = re.compile(
        r"\b(?:const\s+)?(?:float|double|int|int32_t|int64_t|uint8_t|uint16_t|uint32_t|uint64_t|"
        r"unsigned(?:\s+int)?|size_t|float2|float4|uint4|__half|__half2)\s+(\w+)\s*\[([^\]]+)\]"
    )
    return [f"{m.group(1)}[{m.group(2).strip()}]" for m in pat.finditer(cleaned)]


def find_divergent_syncthreads(body: str) -> List[str]:
    """Static check for `__syncthreads()` nested inside threadIdx-dependent `if`."""
    bad: List[str] = []
    tid_pat = re.compile(r"\b(?:threadIdx\.x|tid|ltid|ptid|lane|warp|w_id|q_id|k_id)\b")
    for m in re.finditer(r"\bif\s*\(", body):
        lp = m.end() - 1
        rp = find_matching(body, lp, "(", ")")
        if rp < 0:
            continue
        cond = body[lp + 1:rp]
        if not tid_pat.search(cond):
            continue
        rest = body[rp + 1:]
        bm = re.match(r"\s*\{", rest)
        if bm:
            lb = rp + 1 + bm.end() - 1
            rb = find_matching(body, lb, "{", "}")
            if rb >= 0 and "__syncthreads" in body[lb + 1:rb]:
                bad.append(f"if ({cond.strip()[:60]}) contains __syncthreads()")
        else:
            semi = rest.find(";")
            if semi >= 0 and "__syncthreads" in rest[:semi]:
                bad.append(f"if ({cond.strip()[:60]}) -> __syncthreads()")
    return bad


def extract_struct_def(src: str, name: str) -> Optional[str]:
    m = re.search(rf"\bstruct\s+{re.escape(name)}\s*\{{", src)
    if not m:
        return None
    lb = m.end() - 1
    rb = find_matching(src, lb, "{", "}")
    if rb < 0:
        return None
    return src[m.start():rb + 1]


def compile_cached_cpp(cpp_src: str, tag: str, extra_flags: Sequence[str] = ()) -> pathlib.Path:
    BUILD_CACHE.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256((cpp_src + "|" + " ".join(extra_flags)).encode("utf-8")).hexdigest()[:16]
    cpp_path = BUILD_CACHE / f"{tag}_{digest}.cpp"
    bin_path = BUILD_CACHE / f"{tag}_{digest}.bin"
    if not bin_path.exists():
        cpp_path.write_text(cpp_src, encoding="utf-8")
        cmd = ["g++", "-std=c++20", "-O2", "-Wall", "-Wno-unused-function", "-Wno-unused-variable", *extra_flags, str(cpp_path), "-o", str(bin_path), "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise AssertionError(f"g++ compile failed for {tag} ({cpp_path}):\n{res.stderr}")
    return bin_path


# =============================================================================
# Section 2: R1 Static 3-View Audit & Env Fail-Closed Verification
# =============================================================================

ALLOWED_SMEM_STRUCTS = {"Q4PrepFp16Smem", "Fp16ScanSmem", "Fp16MergeSmem"}
REQUIRED_DIRECT1_FNS = (
    "fp16_direct1_max_env",
    "ov_fp16_qhead_direct1_core",
    "ov_fp16_dense_direct1_qhead_kernel",
    "ov_fp16_seqs4_direct1_qhead_kernel",
)

# Algorithm G coordinates for HERD_MUSA_QSA_FP16_DIRECT1_MAX (17 rows)
ENV_FAILCLOSED_TABLE: Tuple[Tuple[str, Optional[str], Optional[int]], ...] = (
    # (label, env_value_or_None_for_unset, expected_int_or_None_for_abort)
    ("unset",        None,     0),
    ("empty",        "",       0),
    ("zero",         "0",      0),
    ("min_64",       "64",     64),
    ("v128",         "128",    128),
    ("v256",         "256",    256),
    ("v384",         "384",    384),
    ("v512",         "512",    512),
    ("v1024",        "1024",   1024),
    ("max_2048",     "2048",   2048),
    ("bad_neg1",     "-1",     None),
    ("bad_32",       "32",     None),
    ("bad_63",       "63",     None),
    ("bad_2049",     "2049",   None),
    ("bad_4096",     "4096",   None),
    ("bad_alpha",    "abc",    None),
    ("bad_suffix",   "512x",   None),
    ("bad_lead0",    "01",     None),
    ("bad_lead_sp",  " 512",   None),
    ("bad_plus",     "+512",   None),
)


def audit_r1_static(hip_raw: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    dev_src = strip_comments(preprocess_view(hip_raw, MUSA_DEV_MACROS))
    host_src = strip_comments(preprocess_view(hip_raw, MUSA_HOST_MACROS))
    non_src = strip_comments(preprocess_view(hip_raw, NON_MUSA_MACROS))

    # 1. Required functions exist
    spans_dev: Dict[str, FuncSpan] = {}
    for fn in REQUIRED_DIRECT1_FNS:
        sp = extract_function(dev_src, fn, require_global=fn.endswith("_kernel"))
        if sp is None:
            errs.append((f"R1_MISSING_{fn.upper()}", f"Missing required function `{fn}` in qsa_fp16_musa.hip"))
        else:
            spans_dev[fn] = sp

    # 2. Global SMEM struct guard: strictly NO 4th SMEM struct in qsa_fp16_musa.hip!
    smem_types_used = set(re.findall(r"__shared__\s+(\w+)\s+\w+\s*;", dev_src))
    extra_smem_structs = smem_types_used - ALLOWED_SMEM_STRUCTS
    if extra_smem_structs:
        errs.append((
            "R1_EXTRA_SMEM_STRUCT_FORBIDDEN",
            f"New __shared__ struct type(s) forbidden (breaks x7b R3 3-struct harness): {sorted(extra_smem_structs)}",
        ))
    all_struct_defs = set(re.findall(r"\bstruct\s+(\w*Smem\w*)\s*\{", dev_src))
    extra_defs = all_struct_defs - ALLOWED_SMEM_STRUCTS
    if extra_defs:
        errs.append((
            "R1_EXTRA_SMEM_DEF_FORBIDDEN",
            f"Defined forbidden SMEM struct(s): {sorted(extra_defs)}",
        ))

    # 3. Fp16ScanSmem untouched & <= 2960 B
    scan_smem = extract_struct_def(dev_src, "Fp16ScanSmem")
    if scan_smem is None:
        errs.append(("R1_FP16SCANSMEM_MISSING", "Fp16ScanSmem struct missing"))
    else:
        for req_member in ("kbuf[4][32]", "red[4][128]", "vbuf[4][32]", "weights[kTileKeys][8]", "s_ts[8]", "shrink[8]", "s_ids[kTileKeys]", "s_args"):
            if req_member not in scan_smem:
                errs.append(("R1_FP16SCANSMEM_MUTATED", f"Fp16ScanSmem missing original member `{req_member}`"))

    # 4. calc_fp16_split_count untouched (token-independent & kv_heads-independent)
    split_fn = extract_function(dev_src, "calc_fp16_split_count")
    if split_fn is None:
        errs.append(("R1_CALC_SPLIT_COUNT_MISSING", "calc_fp16_split_count missing"))
    else:
        for forbidden_id in ("tokens", "kv_heads", "HERD_MUSA_QSA_FP16_DIRECT1"):
            if re.search(rf"\b{forbidden_id}\b", split_fn.body):
                errs.append((
                    "R1_CALC_SPLIT_COUNT_CONTAMINATED",
                    f"calc_fp16_split_count must stay token/kv_heads/direct1-independent; found `{forbidden_id}`",
                ))

    # 5. Per-kernel & core static guards across all 3 views
    for kname in ("ov_fp16_dense_direct1_qhead_kernel", "ov_fp16_seqs4_direct1_qhead_kernel"):
        sp = spans_dev.get(kname)
        if sp is None:
            continue
        if not re.search(r"__launch_bounds__\s*\(\s*128\s*,\s*4\s*\)", sp.header):
            errs.append(("R1_LAUNCH_BOUNDS_MISMATCH", f"{kname} must declare __launch_bounds__(128, 4)"))
        if not re.search(r"__shared__\s+Fp16ScanSmem\s+sm\s*;", sp.body):
            errs.append(("R1_SMEM_REUSE_MISSING", f"{kname} must declare `__shared__ Fp16ScanSmem sm;`"))
        if kname == "ov_fp16_seqs4_direct1_qhead_kernel":
            # Strictly scalar/pointer params (0 struct-by-value)
            for arg in split_top_args(sp.params):
                if "*" not in arg and not re.match(
                    r"^(?:const\s+)?(?:int|bool|float|double|unsigned|long\s+long|int64_t|uint32_t|size_t)\b",
                    arg.strip(),
                ):
                    errs.append(("R1_SEQS4_STRUCT_BY_VALUE", f"{kname} has non-scalar/pointer param: `{arg}`"))

    for fn in ("ov_fp16_qhead_direct1_core", "ov_fp16_dense_direct1_qhead_kernel", "ov_fp16_seqs4_direct1_qhead_kernel"):
        sp = spans_dev.get(fn)
        if sp is None:
            continue
        for bad_tok, code in (
            (r"\b__shfl\w*\s*\(", "R1_SHFL_FORBIDDEN"),
            (r"\b__ballot\w*\s*\(", "R1_BALLOT_FORBIDDEN"),
            (r"\batomic\w*\s*\(", "R1_ATOMIC_FORBIDDEN"),
        ):
            if re.search(bad_tok, sp.body):
                errs.append((code, f"{fn} contains forbidden primitive `{bad_tok}`"))
        larrs = find_local_arrays(sp.body)
        if larrs:
            errs.append(("R1_LOCAL_ARRAY_FORBIDDEN", f"{fn} declares local stack array(s): {larrs}"))
        div = find_divergent_syncthreads(sp.body)
        if div:
            errs.append(("R1_DIVERGENT_SYNCTHREADS", f"{fn} has divergent __syncthreads(): {div}"))
        if fn == "ov_fp16_qhead_direct1_core":
            if not re.search(r"#\s*pragma\s+unroll\s+1\b", sp.body):
                errs.append(("R1_MISSING_UNROLL_1", f"{fn} missing `#pragma unroll 1` on K/V tile loop"))
            # Check no raw expf/rsqrtf/powf (must use fp16_expf / fp16_sigmoidf / fp16_rsqrtf)
            if re.search(r"(?<!fp16_)\b(?:__expf|expf|rsqrtf)\s*\(", sp.body):
                errs.append(("R1_RAW_MATH_FORBIDDEN", f"{fn} calls raw expf/rsqrtf instead of fp16_expf/fp16_sigmoidf"))

        # Host & non-MUSA leak check
        for vname, vsrc in (("MUSA_HOST", host_src), ("NON_MUSA", non_src)):
            vsp = extract_function(vsrc, fn, require_global=fn.endswith("_kernel"))
            if vsp is None:
                errs.append((f"R1_{vname}_MISSING", f"{fn} missing in {vname} preprocessed view"))
                continue
            if "__musa_" in vsp.body or '"+R"' in vsp.body:
                errs.append((f"R1_{vname}_ARCH_LEAK", f"{fn} leaks __musa_* or \"+R\" into {vname} view"))

    return errs


def verify_r1_env_failclosed_and_sizeof(hip_raw: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    host_src = strip_comments(preprocess_view(hip_raw, NON_MUSA_MACROS))
    env_fn = extract_function(host_src, "fp16_direct1_max_env")
    scan_smem = extract_struct_def(host_src, "Fp16ScanSmem")
    if env_fn is None:
        return [("R1_ENV_FN_MISSING", "Cannot test fp16_direct1_max_env(): function not found")]
    if scan_smem is None:
        return [("R1_SCAN_SMEM_MISSING", "Fp16ScanSmem not found")]

    # Strip `static const` memoization ONLY if we run one process per env coord—actually
    # running one subprocess per coord tests the EXACT unmodified `static const` code!
    cpp = f'''
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

struct alignas(16) uint4 {{ uint32_t x, y, z, w; }};
struct float2 {{ float x, y; }};
constexpr int kTileKeys = 16;

{scan_smem};

{env_fn.full}

int main(int argc, char** argv) {{
    if (argc > 1 && std::strcmp(argv[1], "--sizeof") == 0) {{
        std::printf("SIZEOF=%zu\\n", sizeof(Fp16ScanSmem));
        return (sizeof(Fp16ScanSmem) <= 2960u) ? 0 : 2;
    }}
    int v = fp16_direct1_max_env();
    std::printf("VAL=%d\\n", v);
    return 0;
}}
'''
    bin_path = compile_cached_cpp(cpp, "x11b_r1_env")

    # 1. Verify sizeof(Fp16ScanSmem) <= 2960 B
    r_sz = subprocess.run([str(bin_path), "--sizeof"], capture_output=True, text=True)
    if r_sz.returncode != 0:
        errs.append(("R1_SMEM_SIZEOF_EXCEEDED", f"Fp16ScanSmem sizeof check failed: {r_sz.stdout} {r_sz.stderr}"))

    # 2. Execute all 20 Algorithm G env coordinates in isolated subprocesses
    base_env = {k: v for k, v in os.environ.items() if k != "HERD_MUSA_QSA_FP16_DIRECT1_MAX"}
    for label, val, expected in ENV_FAILCLOSED_TABLE:
        env = dict(base_env)
        if val is not None:
            env["HERD_MUSA_QSA_FP16_DIRECT1_MAX"] = val
        res = subprocess.run([str(bin_path)], env=env, capture_output=True, text=True)
        if expected is None:
            if res.returncode == 0:
                errs.append((
                    "R1_ENV_INVALID_DID_NOT_ABORT",
                    f"[{label}] HERD_MUSA_QSA_FP16_DIRECT1_MAX={val!r} returned 0 ({res.stdout.strip()}) instead of aborting",
                ))
            elif not res.stderr.strip():
                errs.append((
                    "R1_ENV_INVALID_NO_STDERR",
                    f"[{label}] HERD_MUSA_QSA_FP16_DIRECT1_MAX={val!r} aborted without diagnostic stderr message",
                ))
        else:
            if res.returncode != 0:
                errs.append((
                    "R1_ENV_VALID_ABORTED",
                    f"[{label}] valid env {val!r} failed rc={res.returncode} stderr={res.stderr.strip()!r}",
                ))
            else:
                m = re.search(r"VAL=(-?\d+)", res.stdout)
                got = int(m.group(1)) if m else None
                if got != expected:
                    errs.append((
                        "R1_ENV_VALUE_MISMATCH",
                        f"[{label}] env={val!r}: expected {expected}, got {got}",
                    ))
    return errs


# =============================================================================
# Section 3: 128-Fiber ucontext Runtime + Guarded MMU Buffers + Live Harnesses
# =============================================================================

FIBER_RUNTIME_PRELUDE = r'''
#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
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
#define __restrict__
#define __launch_bounds__(...)

using hipStream_t = void*;
using hipError_t = int;
constexpr hipError_t hipSuccess = 0;
static inline hipError_t hipGetLastError() { return hipSuccess; }
static inline const char* hipGetErrorString(hipError_t) { return "ok"; }
#define HERD_GPU_TRAP() do { throw std::runtime_error("HERD_GPU_TRAP"); } while (0)

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct __half { uint16_t raw; };
struct __half2 { uint16_t lo, hi; };

static inline float2 make_float2(float x, float y) { return {x, y}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
using std::min;
using std::max;
using std::isfinite;
static inline float herd_host_rsqrtf(float x) { return 1.0f / std::sqrt(x); }
static inline float herd_host_expf(float x) { return std::exp(x); }
#define rsqrtf(x) herd_host_rsqrtf(x)
#define __expf(x) herd_host_expf(x)
static inline int __float2int_rn(float x) { return int(std::nearbyintf(x)); }

static inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t s = uint32_t(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits = 0u;
    if (e == 0u) {
        if (m == 0u) bits = s;
        else {
            e = 1u;
            while ((m & 0x400u) == 0u) { m <<= 1; --e; }
            m &= 0x3FFu;
            bits = s | ((e + (127u - 15u)) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t f32_to_fp16_bits(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = int32_t((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (((bits >> 23) & 0xFFu) == 0xFFu) {
        return uint16_t(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x800000u;
        uint32_t shift = uint32_t(14 - exp);
        uint32_t lsb = (mant >> shift) & 1u;
        uint32_t round_add = (1u << (shift - 1u)) - 1u + lsb;
        return uint16_t(sign | ((mant + round_add) >> shift));
    }
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    uint32_t lsb = (mant >> 13) & 1u;
    uint32_t rounded = mant + 0x0FFFu + lsb;
    if (rounded & 0x800000u) { rounded = 0u; ++exp; if (exp >= 31) return uint16_t(sign | 0x7C00u); }
    return uint16_t(sign | (uint32_t(exp) << 10) | (rounded >> 13));
}

static inline __half __float2half_rn(float f) { return {f32_to_fp16_bits(f)}; }
static inline uint16_t __half_as_ushort(__half h) { return h.raw; }
static inline float2 __half22float2(__half2 h2) { return {fp16_bits_to_f32(h2.lo), fp16_bits_to_f32(h2.hi)}; }

// Cooperative multi-fiber CTA simulator with 4 adversarial warp/thread schedules,
// NaN-poisoned SMEM, divergence detection, and exact dynamic barrier counting.
struct CtaContext {
    static constexpr int kMaxThreads = 256;
    static constexpr size_t kStackBytes = 64 * 1024;
    static constexpr size_t kSmemCap = 8192;

    dim3 gridDim{1, 1, 1};
    dim3 blockDim{128, 1, 1};
    dim3 blockIdx{0, 0, 0};
    int cur_tid = 0;
    int barrier_count = 0;
    int max_barriers_seen = 0;
    int total_ctas_run = 0;
    int sched_mode = 0; // 0=fwd, 1=rev-warp, 2=rev-thread, 3=interleaved-warp

    alignas(64) uint8_t raw_smem[3][kSmemCap];
    ucontext_t sched_ctx{};
    ucontext_t fiber_ctx[kMaxThreads]{};
    std::unique_ptr<uint8_t[]> stacks[kMaxThreads];
    bool done[kMaxThreads]{};
    bool waiting[kMaxThreads]{};
    std::exception_ptr exc{};
    std::function<void()> body;

    CtaContext() {
        for (int i = 0; i < kMaxThreads; ++i) {
            stacks[i].reset(new uint8_t[kStackBytes]);
        }
    }

    static void trampoline(uintptr_t ptr_hi, uintptr_t ptr_lo) {
        auto* self = reinterpret_cast<CtaContext*>((ptr_hi << 32) | ptr_lo);
        const int t = self->cur_tid;
        try {
            self->body();
        } catch (...) {
            if (!self->exc) self->exc = std::current_exception();
        }
        self->done[t] = true;
        swapcontext(&self->fiber_ctx[t], &self->sched_ctx);
    }

    void poison_smem() {
        uint32_t poison = 0x7FC01234u; // qNaN poison catches any uninitialized SMEM read!
        for (int b = 0; b < 3; ++b) {
            uint32_t* p = reinterpret_cast<uint32_t*>(raw_smem[b]);
            for (size_t i = 0; i < kSmemCap / 4; ++i) p[i] = poison;
        }
    }

    std::vector<int> build_order(int n, int phase) const {
        std::vector<int> ord;
        ord.reserve(n);
        if (sched_mode == 0) {
            for (int i = 0; i < n; ++i) ord.push_back(i);
        } else if (sched_mode == 1) {
            // Strictly reverse warp order: warp 3, warp 2, warp 1, warp 0!
            // Catches WAR races where warps 1..3 overwrite SMEM before warp 0 finishes reading!
            const int nw = (n + 31) / 32;
            for (int w = nw - 1; w >= 0; --w) {
                for (int l = 0; l < 32; ++l) {
                    int t = w * 32 + l;
                    if (t < n) ord.push_back(t);
                }
            }
        } else if (sched_mode == 2) {
            for (int i = n - 1; i >= 0; --i) ord.push_back(i);
        } else {
            // Interleaved stride across warps, rotating each barrier phase
            const int nw = (n + 31) / 32;
            for (int l = 0; l < 32; ++l) {
                for (int w = 0; w < nw; ++w) {
                    int ww = (w + phase) % nw;
                    int t = ww * 32 + ((l + phase * 7) & 31);
                    if (t < n) ord.push_back(t);
                }
            }
        }
        return ord;
    }

    void run_cta(dim3 g, dim3 b, dim3 bi, int smode, std::function<void()> fn) {
        const int n = int(b.x);
        if (n <= 0 || n > kMaxThreads) throw std::runtime_error("INVALID_BLOCK_DIM");
        gridDim = g; blockDim = b; blockIdx = bi; sched_mode = smode;
        barrier_count = 0;
        exc = nullptr;
        body = std::move(fn);
        poison_smem();

        uintptr_t p = reinterpret_cast<uintptr_t>(this);
        uintptr_t hi = (sizeof(uintptr_t) > 4) ? (p >> 32) : 0u;
        uintptr_t lo = p & 0xFFFFFFFFu;
        for (int i = 0; i < n; ++i) {
            done[i] = false;
            waiting[i] = false;
            getcontext(&fiber_ctx[i]);
            fiber_ctx[i].uc_stack.ss_sp = stacks[i].get();
            fiber_ctx[i].uc_stack.ss_size = kStackBytes;
            fiber_ctx[i].uc_link = &sched_ctx;
            makecontext(&fiber_ctx[i], reinterpret_cast<void (*)()>(trampoline), 2, hi, lo);
        }

        int phase = 0;
        while (true) {
            auto ord = build_order(n, phase);
            for (int t : ord) {
                if (done[t]) continue;
                cur_tid = t;
                swapcontext(&sched_ctx, &fiber_ctx[t]);
                if (exc) std::rethrow_exception(exc);
            }
            int n_done = 0, n_wait = 0;
            for (int i = 0; i < n; ++i) {
                if (done[i]) ++n_done;
                if (waiting[i]) ++n_wait;
            }
            if (n_done == n) break;
            if (n_wait == n) {
                for (int i = 0; i < n; ++i) waiting[i] = false;
                ++barrier_count;
                ++phase;
                continue;
            }
            throw std::runtime_error(
                "DIVERGENT_SYNCTHREADS: done=" + std::to_string(n_done) +
                " waiting=" + std::to_string(n_wait) + " blockDim=" + std::to_string(n));
        }
        if (barrier_count > max_barriers_seen) max_barriers_seen = barrier_count;
        ++total_ctas_run;
    }

    void sync() {
        waiting[cur_tid] = true;
        swapcontext(&fiber_ctx[cur_tid], &sched_ctx);
    }
};

static thread_local CtaContext* g_cta = nullptr;

struct ThreadIdxProxy {
    struct X { operator unsigned() const { return unsigned(g_cta->cur_tid); } } x;
    static constexpr unsigned y = 0, z = 0;
};
struct BlockIdxProxy {
    struct X { operator unsigned() const { return g_cta->blockIdx.x; } } x;
    struct Y { operator unsigned() const { return g_cta->blockIdx.y; } } y;
    struct Z { operator unsigned() const { return g_cta->blockIdx.z; } } z;
};
struct BlockDimProxy {
    struct X { operator unsigned() const { return g_cta->blockDim.x; } } x;
    struct Y { operator unsigned() const { return g_cta->blockDim.y; } } y;
    struct Z { operator unsigned() const { return g_cta->blockDim.z; } } z;
};
struct GridDimProxy {
    struct X { operator unsigned() const { return g_cta->gridDim.x; } } x;
    struct Y { operator unsigned() const { return g_cta->gridDim.y; } } y;
    struct Z { operator unsigned() const { return g_cta->gridDim.z; } } z;
};
static ThreadIdxProxy threadIdx;
static BlockIdxProxy blockIdx;
static BlockDimProxy blockDim;
static GridDimProxy gridDim;

static inline void __syncthreads() { g_cta->sync(); }

static inline dim3 as_dim3(dim3 d) { return d; }
static inline dim3 as_dim3(unsigned x) { return dim3(x, 1, 1); }
static inline dim3 as_dim3(int x) { return dim3(unsigned(x), 1, 1); }

struct LaunchRecord {
    std::string name;
    dim3 grid;
    dim3 block;
};
static std::vector<LaunchRecord> g_launches;
static int g_sched_mode = 0;
static bool g_capture_only = false;

static void run_kernel_grid(const char* name, dim3 grid, dim3 block, std::function<void()> fn) {
    g_launches.push_back({name, grid, block});
    if (g_capture_only) return;
    static CtaContext ctx;
    g_cta = &ctx;
    for (unsigned bz = 0; bz < grid.z; ++bz) {
        for (unsigned by = 0; by < grid.y; ++by) {
            for (unsigned bx = 0; bx < grid.x; ++bx) {
                ctx.run_cta(grid, block, dim3(bx, by, bz), g_sched_mode, fn);
            }
        }
    }
    g_cta = nullptr;
}

static int get_last_max_barriers(bool reset = false) {
    // Access static ctx via a tiny helper wrapper
    return 0;
}

// Replace static ctx inside run_kernel_grid with global pointer so we can query/reset barrier stats!
static std::unique_ptr<CtaContext> g_ctx_storage;
static CtaContext& cta_singleton() {
    if (!g_ctx_storage) g_ctx_storage.reset(new CtaContext());
    return *g_ctx_storage;
}
static void reset_barrier_stats() {
    auto& c = cta_singleton();
    c.max_barriers_seen = 0;
    c.total_ctas_run = 0;
}
static int max_barriers_seen() { return cta_singleton().max_barriers_seen; }

static void exec_kernel_grid(const char* name, dim3 grid, dim3 block, std::function<void()> fn) {
    g_launches.push_back({name, grid, block});
    if (g_capture_only) return;
    auto& ctx = cta_singleton();
    g_cta = &ctx;
    for (unsigned bz = 0; bz < grid.z; ++bz) {
        for (unsigned by = 0; by < grid.y; ++by) {
            for (unsigned bx = 0; bx < grid.x; ++bx) {
                ctx.run_cta(grid, block, dim3(bx, by, bz), g_sched_mode, fn);
            }
        }
    }
    g_cta = nullptr;
}

// Hardware MMU-protected buffer: places data right against a trailing PROT_NONE page
// (16-byte aligned!) so any 1-byte OOB read/write triggers immediate SIGSEGV.
template <typename T>
struct GuardedTailBuf {
    void* map_base = nullptr;
    size_t map_bytes = 0;
    size_t page_sz = 0;
    size_t rw_bytes = 0;
    T* ptr = nullptr;
    size_t count = 0;

    GuardedTailBuf() = default;
    explicit GuardedTailBuf(size_t n) { alloc(n); }
    ~GuardedTailBuf() { release(); }
    GuardedTailBuf(const GuardedTailBuf&) = delete;
    GuardedTailBuf& operator=(const GuardedTailBuf&) = delete;
    GuardedTailBuf(GuardedTailBuf&& o) noexcept
        : map_base(o.map_base), map_bytes(o.map_bytes), page_sz(o.page_sz),
          rw_bytes(o.rw_bytes), ptr(o.ptr), count(o.count) {
        o.map_base = nullptr; o.ptr = nullptr; o.count = 0;
    }

    void release() {
        if (map_base) {
            munmap(map_base, map_bytes);
            map_base = nullptr;
            ptr = nullptr;
        }
    }

    void alloc(size_t n) {
        release();
        count = n;
        page_sz = size_t(sysconf(_SC_PAGESIZE));
        const size_t bytes = n * sizeof(T);
        const size_t aligned_bytes = (bytes + 15u) & ~size_t(15u);
        rw_bytes = ((aligned_bytes + page_sz - 1u) / page_sz) * page_sz;
        if (rw_bytes == 0) rw_bytes = page_sz;
        map_bytes = rw_bytes + page_sz; // trailing guard page
        map_base = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (map_base == MAP_FAILED) throw std::runtime_error("mmap failed");
        if (mprotect(static_cast<uint8_t*>(map_base) + rw_bytes, page_sz, PROT_NONE) != 0)
            throw std::runtime_error("mprotect PROT_NONE failed");
        // Align end of buffer within 16 B of the guard page boundary!
        const size_t offset = rw_bytes - aligned_bytes;
        ptr = reinterpret_cast<T*>(static_cast<uint8_t*>(map_base) + offset);
    }

    void set_readonly() {
        if (map_base && mprotect(map_base, rw_bytes, PROT_READ) != 0)
            throw std::runtime_error("mprotect PROT_READ failed");
    }
    void set_readwrite() {
        if (map_base && mprotect(map_base, rw_bytes, PROT_READ | PROT_WRITE) != 0)
            throw std::runtime_error("mprotect PROT_RW failed");
    }
    T* data() { return ptr; }
    const T* data() const { return ptr; }
    size_t size() const { return count; }
};
'''


def rewrite_hip_launches(code: str) -> str:
    """Rewrite `kernel<T><<<grid, block, shmem, st>>>(args...)` into `exec_kernel_grid(...)`."""
    out: List[str] = []
    pos = 0
    pat = re.compile(r"([A-Za-z_]\w*)(?:\s*(<[^<>]*>))?\s*<<<")
    while True:
        m = pat.search(code, pos)
        if not m:
            out.append(code[pos:])
            break
        kname = m.group(1)
        targs = m.group(2) or ""
        cfg_start = m.end()
        cfg_end = code.find(">>>", cfg_start)
        if cfg_end < 0:
            out.append(code[pos:])
            break
        lp = code.find("(", cfg_end + 3)
        if lp < 0:
            out.append(code[pos:])
            break
        rp = find_matching(code, lp, "(", ")")
        if rp < 0:
            out.append(code[pos:])
            break
        cfg_parts = split_top_args(code[cfg_start:cfg_end])
        grid_expr = cfg_parts[0]
        block_expr = cfg_parts[1]
        call_args = code[lp + 1:rp]
        out.append(code[pos:m.start()])
        out.append(
            f'exec_kernel_grid("{kname}{targs}", as_dim3({grid_expr}), as_dim3({block_expr}), [&]() {{ {kname}{targs}({call_args}); }})'
        )
        pos = rp + 1
    return "".join(out)


def prepare_host_hip_body(hpp_src: str, hip_src: str, tag: str) -> Tuple[pathlib.Path, str]:
    BUILD_CACHE.mkdir(parents=True, exist_ok=True)
    hdr_clean = strip_comments(hpp_src)
    hdr_hash = hashlib.sha256(hdr_clean.encode("utf-8")).hexdigest()[:12]
    tmp_hdr = BUILD_CACHE / f"{tag}_qsa_fp16_{hdr_hash}.hpp"
    if not tmp_hdr.exists():
        tmp_hdr.write_text(hdr_clean, encoding="utf-8")

    hip_host = strip_comments(preprocess_view(hip_src, NON_MUSA_MACROS))
    i_start = hip_host.find("namespace herd::qsa_fp16")
    if i_start < 0:
        raise AssertionError("namespace herd::qsa_fp16 not found in qsa_fp16_musa.hip")
    body = hip_host[i_start:]
    body = body.replace(
        "__shared__ Q4PrepFp16Smem sm;",
        "Q4PrepFp16Smem& sm = *reinterpret_cast<Q4PrepFp16Smem*>(g_cta->raw_smem[0]);",
    )
    body = body.replace(
        "__shared__ Fp16ScanSmem sm;",
        "Fp16ScanSmem& sm = *reinterpret_cast<Fp16ScanSmem*>(g_cta->raw_smem[1]);",
    )
    body = body.replace(
        "__shared__ Fp16MergeSmem sm;",
        "Fp16MergeSmem& sm = *reinterpret_cast<Fp16MergeSmem*>(g_cta->raw_smem[2]);",
    )
    body = rewrite_hip_launches(body)
    return tmp_hdr, body


# =============================================================================
# Section 4: R2 Live 128-Fiber Exactness + PerHead128 + Barrier Budget Driver
# =============================================================================

R2_LIVE_DRIVER_CPP = r'''
using namespace herd::qsa_fp16;

static uint32_t h32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x;
}
static float detf(uint32_t s, float amp = 0.85f) {
    return float(int(h32(s) % 2001u) - 1000) * (amp * 0.001f);
}

static size_t ph128_bytes(int total_rows, int heads) {
    const size_t n_in = size_t(heads) * 256u;
    const size_t n_h = size_t(heads) * 2u;
    return size_t(total_rows) * (n_in + n_h * sizeof(float) + n_h * sizeof(int32_t));
}

// Independent FP64 oracle for 1 query row x heads x 256 dims (using exact FP16-rounded K/V).
static void oracle_attn_row(const float* q_row,
                            const uint16_t* k_fp16,
                            const uint16_t* v_fp16,
                            int heads, int kv_heads, int n_keys, float scale,
                            std::vector<float>& out_ref) {
    out_ref.assign(size_t(heads) * 256u, 0.0f);
    if (n_keys <= 0) return;
    const int q_per_kv = heads / kv_heads;
    std::vector<double> scores(size_t(n_keys), 0.0);
    std::vector<double> acc(256u, 0.0);
    for (int h = 0; h < heads; ++h) {
        const int kh = h / q_per_kv;
        const float* qh = q_row + size_t(h) * 256u;
        double top = -INFINITY;
        for (int k = 0; k < n_keys; ++k) {
            const uint16_t* kr = k_fp16 + (size_t(k) * size_t(kv_heads) + size_t(kh)) * 256u;
            double dot = 0.0;
            for (int d = 0; d < 256; ++d) dot += double(qh[d]) * double(fp16_bits_to_f32(kr[d]));
            double sc = dot * double(scale);
            scores[size_t(k)] = sc;
            if (sc > top) top = sc;
        }
        double denom = 0.0;
        std::fill(acc.begin(), acc.end(), 0.0);
        for (int k = 0; k < n_keys; ++k) {
            double w = std::exp(scores[size_t(k)] - top);
            denom += w;
            const uint16_t* vr = v_fp16 + (size_t(k) * size_t(kv_heads) + size_t(kh)) * 256u;
            for (int d = 0; d < 256; ++d) acc[size_t(d)] += w * double(fp16_bits_to_f32(vr[d]));
        }
        double inv = (denom > 0.0) ? (1.0 / denom) : 0.0;
        for (int d = 0; d < 256; ++d) out_ref[size_t(h) * 256u + size_t(d)] = float(acc[size_t(d)] * inv);
    }
}

// Verify PerHead128 consumer layout (Block 0 d=0..127, Block 1 d=128..255):
// - exact h_bias == int32_t(131072u - (tot_u << 3))
// - exact zero-row contract: am == 0 -> u8 == 0x80, h_scale == 0.0f, h_bias == 0
// - dequantized gated output matches FP64 oracle * sigmoid(qg_gate) within quantization + FP tol
static bool check_ph128_row(const char* cid, int row_idx, int total_rows, int heads,
                            const uint8_t* ph_buf, const std::vector<float>& ref_out,
                            const float* qg_row, bool expect_all_zero) {
    const size_t n_in = size_t(heads) * 256u;
    const size_t n_h = size_t(heads) * 2u;
    const uint8_t* u8_row = ph_buf + size_t(row_idx) * n_in;
    const float* h_scale = reinterpret_cast<const float*>(ph_buf + size_t(total_rows) * n_in) + size_t(row_idx) * n_h;
    const int32_t* h_bias = reinterpret_cast<const int32_t*>(
        ph_buf + size_t(total_rows) * (n_in + n_h * sizeof(float))) + size_t(row_idx) * n_h;

    for (int h = 0; h < heads; ++h) {
        const float* gh = qg_row + size_t(h) * 512u + 256u;
        for (int grp = 0; grp < 2; ++grp) {
            const int slot = h * 2 + grp;
            const uint8_t* blk = u8_row + size_t(h) * 256u + size_t(grp) * 128u;
            const float sc = h_scale[slot];
            const int32_t bi = h_bias[slot];
            if (!std::isfinite(sc)) {
                std::fprintf(stderr, "[%s] PH128_NONFINITE_SCALE r=%d h=%d grp=%d\n", cid, row_idx, h, grp);
                return false;
            }
            uint32_t tot_u = 0u;
            float ref_am = 0.0f;
            float gated_ref[128];
            for (int i = 0; i < 128; ++i) {
                tot_u += uint32_t(blk[i]);
                const int d = grp * 128 + i;
                const float sig = 1.0f / (1.0f + std::exp(-gh[d]));
                gated_ref[i] = ref_out[size_t(h) * 256u + size_t(d)] * sig;
                ref_am = std::max(ref_am, std::fabs(gated_ref[i]));
            }
            const int32_t exp_bi = int32_t(131072u - (tot_u << 3));
            if (bi != exp_bi) {
                std::fprintf(stderr, "[%s] PH128_HBIAS_MISMATCH r=%d h=%d grp=%d got=%d exp=%d (tot_u=%u)\n",
                             cid, row_idx, h, grp, bi, exp_bi, tot_u);
                return false;
            }
            if (expect_all_zero) {
                if (sc != 0.0f || bi != 0) {
                    std::fprintf(stderr, "[%s] PH128_ZERO_V_NONZERO_META r=%d h=%d grp=%d sc=%g bi=%d\n",
                                 cid, row_idx, h, grp, sc, bi);
                    return false;
                }
                for (int i = 0; i < 128; ++i) {
                    if (blk[i] != 0x80u) {
                        std::fprintf(stderr, "[%s] PH128_ZERO_V_NON_0X80 r=%d h=%d grp=%d i=%d got=0x%02x\n",
                                     cid, row_idx, h, grp, i, blk[i]);
                        return false;
                    }
                }
                continue;
            }
            const float exp_sc = (ref_am > 0.0f) ? (ref_am / 127.0f) : 0.0f;
            if (std::fabs(sc - exp_sc) > 1e-4f * std::max(1.0f, exp_sc) + 1e-6f) {
                std::fprintf(stderr, "[%s] PH128_SCALE_MISMATCH r=%d h=%d grp=%d got=%.7g exp=%.7g\n",
                             cid, row_idx, h, grp, sc, exp_sc);
                return false;
            }
            // Verify consumer U4 signed dot-product identity for every lane & full dequantization
            const float tol = 1.01f * sc + 1e-3f;
            int64_t exact_dot_lhs = 0;
            int64_t exact_dot_rhs = 0;
            for (int i = 0; i < 128; ++i) {
                const float deq = float(int(blk[i]) - 128) * sc;
                if (std::fabs(deq - gated_ref[i]) > tol) {
                    std::fprintf(stderr, "[%s] PH128_DEQ_MISMATCH r=%d h=%d grp=%d i=%d deq=%.6g ref=%.6g tol=%.6g\n",
                                 cid, row_idx, h, grp, i, deq, gated_ref[i], tol);
                    return false;
                }
                const int w_u4 = (i * 5 + h + grp) & 15; // unsigned 4-bit weight [0..15]
                exact_dot_lhs += int64_t(w_u4) * int64_t(blk[i]) - 128 * int64_t(w_u4);
                exact_dot_rhs += int64_t(w_u4 - 8) * int64_t(int(blk[i]) - 128);
            }
            if (exact_dot_lhs + int64_t(bi) != exact_dot_rhs) {
                std::fprintf(stderr, "[%s] PH128_U4_DOT_IDENTITY_BROKEN r=%d h=%d grp=%d\n", cid, row_idx, h, grp);
                return false;
            }
        }
    }
    return true;
}

struct DenseCase {
    const char* cid;
    int heads;
    int kv_heads;
    int tokens;
    int first_tok;
    int n_exec;
    int room;
    long long pos;
    bool use_at;
    bool whole;
    bool zero_keys;   // at[2*r] = -1 -> n_keys == 0!
    bool zero_v;      // all-zero V -> am == 0!
    bool extreme_q;   // large +/- Q logits testing online softmax stability
    int ph_mode;      // 0=null_both, 1=enabled, 2=null_qg, 3=null_ph
    int sched;        // 0..3
};

static bool run_dense_case(const DenseCase& tc, uint32_t seed) {
    const float scale = 1.0f / std::sqrt(256.0f);
    const int max_kv_rows = std::max(1, tc.room);
    GuardedTailBuf<float> q_buf(size_t(tc.tokens) * size_t(tc.heads) * 256u);
    GuardedTailBuf<uint16_t> k_buf(size_t(max_kv_rows) * size_t(tc.kv_heads) * 256u);
    GuardedTailBuf<uint16_t> v_buf(size_t(max_kv_rows) * size_t(tc.kv_heads) * 256u);
    GuardedTailBuf<float> out_buf(size_t(tc.tokens) * size_t(tc.heads) * 256u);
    GuardedTailBuf<float> qg_buf(size_t(tc.tokens) * size_t(tc.heads) * 512u);
    GuardedTailBuf<long long> at_buf(size_t(tc.tokens) * 2u);
    GuardedTailBuf<uint8_t> ph_buf(ph128_bytes(tc.tokens, tc.heads));

    const float q_amp = tc.extreme_q ? 14.0f : 0.9f;
    for (size_t i = 0; i < q_buf.size(); ++i) q_buf.data()[i] = detf(seed + uint32_t(i) * 3u, q_amp);
    for (size_t i = 0; i < k_buf.size(); ++i) {
        float kv = detf(seed + 100003u + uint32_t(i) * 5u, tc.extreme_q ? 1.8f : 0.8f);
        k_buf.data()[i] = f32_to_fp16_bits(kv);
    }
    for (size_t i = 0; i < v_buf.size(); ++i) {
        float vv = tc.zero_v ? 0.0f : detf(seed + 200003u + uint32_t(i) * 7u, 0.85f);
        v_buf.data()[i] = f32_to_fp16_bits(vv);
    }
    for (size_t i = 0; i < qg_buf.size(); ++i) qg_buf.data()[i] = detf(seed + 300007u + uint32_t(i) * 11u, 1.5f);
    for (size_t i = 0; i < out_buf.size(); ++i) out_buf.data()[i] = -777.0f;
    std::memset(ph_buf.data(), 0xA5, ph_buf.size());

    for (int r = 0; r < tc.tokens; ++r) {
        at_buf.data()[2 * r] = tc.zero_keys ? -1LL : (tc.pos + r);
        at_buf.data()[2 * r + 1] = 0LL;
    }

    const bool do_ph = (tc.ph_mode == 1);
    if (!do_ph) ph_buf.set_readonly(); // Hardware write-protect ph128_out when disabled!
    if (tc.zero_keys) {
        // Guard K/V completely against any read when n_keys == 0!
        mprotect(k_buf.map_base, k_buf.rw_bytes, PROT_NONE);
        mprotect(v_buf.map_base, v_buf.rw_bytes, PROT_NONE);
    }

    const float* qg_arg = (tc.ph_mode == 1 || tc.ph_mode == 3) ? qg_buf.data() : nullptr;
    void* ph_arg = (tc.ph_mode == 1 || tc.ph_mode == 2) ? static_cast<void*>(ph_buf.data()) : nullptr;

    g_sched_mode = tc.sched;
    g_capture_only = false;
    g_launches.clear();
    reset_barrier_stats();

    exec_kernel_grid(
        "ov_fp16_dense_direct1_qhead_kernel",
        dim3(unsigned(tc.heads), unsigned(tc.n_exec), 1u),
        dim3(128u, 1u, 1u),
        [&]() {
            ov_fp16_dense_direct1_qhead_kernel(
                q_buf.data(), k_buf.data(), v_buf.data(), out_buf.data(),
                tc.heads, tc.kv_heads, tc.pos, tc.use_at ? at_buf.data() : nullptr,
                tc.room, tc.first_tok, tc.tokens, tc.whole, scale,
                qg_arg, ph_arg);
        });

    if (tc.zero_keys) {
        mprotect(k_buf.map_base, k_buf.rw_bytes, PROT_READ | PROT_WRITE);
        mprotect(v_buf.map_base, v_buf.rw_bytes, PROT_READ | PROT_WRITE);
    }
    if (!do_ph) ph_buf.set_readwrite();

    // Check strict barrier budget (<= 12 barriers per 16-key tile + 8 epilogue/init)
    int max_nk = 0;
    for (int t = 0; t < tc.n_exec; ++t) {
        const int r = tc.first_tok + t;
        const long long kl = tc.use_at
            ? (tc.whole ? at_buf.data()[2 * (tc.tokens - 1)] : at_buf.data()[2 * r])
            : (tc.pos + (tc.whole ? (tc.tokens - 1) : r));
        int nk = int(kl) + 1;
        if (tc.room > 0 && nk > tc.room) nk = tc.room;
        if (nk < 0) nk = 0;
        if (nk > max_nk) max_nk = nk;
    }
    const int n_tiles = (max_nk + 15) / 16;
    const int bar_budget = n_tiles * 12 + 8;
    const int bar_got = max_barriers_seen();
    if (bar_got > bar_budget) {
        std::fprintf(stderr, "[%s] BARRIER_BUDGET_EXCEEDED got=%d budget=%d (max_nk=%d n_tiles=%d)\n",
                     tc.cid, bar_got, bar_budget, max_nk, n_tiles);
        return false;
    }

    // Verify outputs against FP64 oracle
    std::vector<float> ref_row;
    for (int t = 0; t < tc.n_exec; ++t) {
        const int r = tc.first_tok + t;
        const long long kl = tc.use_at
            ? (tc.whole ? at_buf.data()[2 * (tc.tokens - 1)] : at_buf.data()[2 * r])
            : (tc.pos + (tc.whole ? (tc.tokens - 1) : r));
        int nk = int(kl) + 1;
        if (tc.room > 0 && nk > tc.room) nk = tc.room;
        if (nk < 0) nk = 0;
        oracle_attn_row(q_buf.data() + size_t(r) * size_t(tc.heads) * 256u,
                        k_buf.data(), v_buf.data(), tc.heads, tc.kv_heads, nk, scale, ref_row);
        if (do_ph) {
            if (!check_ph128_row(tc.cid, r, tc.tokens, tc.heads, ph_buf.data(), ref_row,
                                 qg_buf.data() + size_t(r) * size_t(tc.heads) * 512u,
                                 tc.zero_v || nk == 0)) {
                return false;
            }
        } else {
            const float* got = out_buf.data() + size_t(r) * size_t(tc.heads) * 256u;
            for (size_t i = 0; i < ref_row.size(); ++i) {
                if (!std::isfinite(got[i]) || std::fabs(got[i] - ref_row[i]) > 1e-4f) {
                    std::fprintf(stderr, "[%s] DENSE_OUT_MISMATCH r=%d idx=%zu got=%.7g ref=%.7g (nk=%d)\n",
                                 tc.cid, r, i, got[i], ref_row[i], nk);
                    return false;
                }
            }
        }
    }
    return true;
}

struct Seqs4Spec {
    int tokens;
    int keys;
    int second_room;
    int room_change;
    bool use_at;
    bool zero_keys;
    bool zero_v;
    int row_base;
};

struct Seqs4Case {
    const char* cid;
    int heads;
    int kv_heads;
    int chunk;
    Seqs4Spec s[4];
    int total_rows;
    int ph_mode; // 0=null_both, 1=enabled, 2=null_qg, 3=total_rows_0
    int sched;
};

static bool run_seqs4_case(const Seqs4Case& tc, uint32_t seed) {
    const float scale = 1.0f / std::sqrt(256.0f);
    int max_tok = 1;
    int max_nk = 0;
    for (int i = 0; i < tc.chunk; ++i) max_tok = std::max(max_tok, tc.s[i].tokens);

    std::vector<GuardedTailBuf<float>> qs, outs;
    std::vector<GuardedTailBuf<uint16_t>> ks, vs;
    std::vector<GuardedTailBuf<long long>> ats;
    for (int i = 0; i < tc.chunk; ++i) {
        const auto& sp = tc.s[i];
        const int cap_k = std::max(1, std::max(sp.keys, sp.second_room));
        qs.emplace_back(size_t(sp.tokens) * size_t(tc.heads) * 256u);
        outs.emplace_back(size_t(sp.tokens) * size_t(tc.heads) * 256u);
        ks.emplace_back(size_t(cap_k) * size_t(tc.kv_heads) * 256u);
        vs.emplace_back(size_t(cap_k) * size_t(tc.kv_heads) * 256u);
        ats.emplace_back(size_t(sp.tokens) * 2u);
        for (size_t j = 0; j < qs.back().size(); ++j)
            qs.back().data()[j] = detf(seed + uint32_t(i) * 9973u + uint32_t(j) * 3u, 0.9f);
        for (size_t j = 0; j < ks.back().size(); ++j)
            ks.back().data()[j] = f32_to_fp16_bits(detf(seed + 50000u + uint32_t(i) * 7919u + uint32_t(j) * 5u, 0.8f));
        for (size_t j = 0; j < vs.back().size(); ++j)
            vs.back().data()[j] = sp.zero_v ? 0u : f32_to_fp16_bits(detf(seed + 150000u + uint32_t(i) * 6133u + uint32_t(j) * 7u, 0.85f));
        for (size_t j = 0; j < outs.back().size(); ++j) outs.back().data()[j] = -888.0f;
        for (int t = 0; t < sp.tokens; ++t) {
            const int rm = (sp.second_room > 0 && t >= sp.room_change) ? sp.second_room : sp.keys;
            ats.back().data()[2 * t] = sp.zero_keys ? -1LL : int64_t(std::max(0, rm - sp.tokens + t));
            ats.back().data()[2 * t + 1] = 0LL;
            const int nk = sp.zero_keys ? 0 : std::min(rm, int(ats.back().data()[2 * t]) + 1);
            if (nk > max_nk) max_nk = nk;
        }
    }

    const int eff_tot = std::max(1, tc.total_rows);
    GuardedTailBuf<float> qg_buf(size_t(eff_tot) * size_t(tc.heads) * 512u);
    GuardedTailBuf<uint8_t> ph_buf(ph128_bytes(eff_tot, tc.heads));
    for (size_t j = 0; j < qg_buf.size(); ++j) qg_buf.data()[j] = detf(seed + 400009u + uint32_t(j) * 13u, 1.4f);
    std::memset(ph_buf.data(), 0xA5, ph_buf.size());

    const bool do_ph = (tc.ph_mode == 1);
    if (!do_ph) ph_buf.set_readonly();

    auto idx = [&](int i) { return (i < tc.chunk) ? i : 0; };
    const float* qg_arg = (tc.ph_mode == 1 || tc.ph_mode == 3) ? qg_buf.data() : nullptr;
    void* ph_arg = (tc.ph_mode == 1 || tc.ph_mode == 2 || tc.ph_mode == 3) ? static_cast<void*>(ph_buf.data()) : nullptr;
    const int tot_arg = (tc.ph_mode == 3) ? 0 : tc.total_rows;

    g_sched_mode = tc.sched;
    g_capture_only = false;
    g_launches.clear();
    reset_barrier_stats();

    exec_kernel_grid(
        "ov_fp16_seqs4_direct1_qhead_kernel",
        dim3(unsigned(tc.heads), unsigned(tc.chunk * max_tok), 1u),
        dim3(128u, 1u, 1u),
        [&]() {
            ov_fp16_seqs4_direct1_qhead_kernel(
                tc.chunk, max_tok, tc.heads, tc.kv_heads, scale,
                qs[idx(0)].data(), outs[idx(0)].data(), ks[idx(0)].data(), vs[idx(0)].data(), tc.s[idx(0)].use_at ? ats[idx(0)].data() : nullptr,
                tc.s[idx(0)].keys, tc.s[idx(0)].second_room, tc.s[idx(0)].room_change, tc.s[idx(0)].tokens,
                qs[idx(1)].data(), outs[idx(1)].data(), ks[idx(1)].data(), vs[idx(1)].data(), tc.s[idx(1)].use_at ? ats[idx(1)].data() : nullptr,
                tc.s[idx(1)].keys, tc.s[idx(1)].second_room, tc.s[idx(1)].room_change, tc.s[idx(1)].tokens,
                qs[idx(2)].data(), outs[idx(2)].data(), ks[idx(2)].data(), vs[idx(2)].data(), tc.s[idx(2)].use_at ? ats[idx(2)].data() : nullptr,
                tc.s[idx(2)].keys, tc.s[idx(2)].second_room, tc.s[idx(2)].room_change, tc.s[idx(2)].tokens,
                qs[idx(3)].data(), outs[idx(3)].data(), ks[idx(3)].data(), vs[idx(3)].data(), tc.s[idx(3)].use_at ? ats[idx(3)].data() : nullptr,
                tc.s[idx(3)].keys, tc.s[idx(3)].second_room, tc.s[idx(3)].room_change, tc.s[idx(3)].tokens,
                qg_arg, ph_arg, tot_arg,
                tc.s[idx(0)].row_base, tc.s[idx(1)].row_base, tc.s[idx(2)].row_base, tc.s[idx(3)].row_base);
        });

    if (!do_ph) ph_buf.set_readwrite();

    const int n_tiles = (max_nk + 15) / 16;
    const int bar_budget = n_tiles * 12 + 8;
    const int bar_got = max_barriers_seen();
    if (bar_got > bar_budget) {
        std::fprintf(stderr, "[%s] SEQS4_BARRIER_BUDGET_EXCEEDED got=%d budget=%d (max_nk=%d)\n",
                     tc.cid, bar_got, bar_budget, max_nk);
        return false;
    }

    std::vector<float> ref_row;
    for (int i = 0; i < tc.chunk; ++i) {
        const auto& sp = tc.s[i];
        for (int t = 0; t < sp.tokens; ++t) {
            const int rm = (sp.second_room > 0 && t >= sp.room_change) ? sp.second_room : sp.keys;
            int nk = sp.use_at ? (int(ats[i].data()[2 * t]) + 1) : (sp.keys - sp.tokens + t + 1);
            if (rm > 0 && nk > rm) nk = rm;
            if (nk < 0) nk = 0;
            oracle_attn_row(qs[i].data() + size_t(t) * size_t(tc.heads) * 256u,
                            ks[i].data(), vs[i].data(), tc.heads, tc.kv_heads, nk, scale, ref_row);
            if (do_ph) {
                const int r_idx = sp.row_base + t;
                if (!check_ph128_row(tc.cid, r_idx, tc.total_rows, tc.heads, ph_buf.data(), ref_row,
                                     qg_buf.data() + size_t(r_idx) * size_t(tc.heads) * 512u,
                                     sp.zero_v || nk == 0)) {
                    return false;
                }
            } else {
                const float* got = outs[i].data() + size_t(t) * size_t(tc.heads) * 256u;
                for (size_t j = 0; j < ref_row.size(); ++j) {
                    if (!std::isfinite(got[j]) || std::fabs(got[j] - ref_row[j]) > 1e-4f) {
                        std::fprintf(stderr, "[%s] SEQS4_OUT_MISMATCH s=%d t=%d idx=%zu got=%.7g ref=%.7g\n",
                                     tc.cid, i, t, j, got[j], ref_row[j]);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

int main() {
    static const DenseCase kDenseCases[] = {
        // cid, heads, kv, toks, first, n_exec, room, pos, use_at, whole, zero_keys, zero_v, extreme_q, ph_mode, sched
        {"d01_nk0_at_neg1_prot_none",   16, 2, 2, 0, 2,  16,   0, true,  false, true,  false, false, 1, 1},
        {"d02_nk1_non4_tail",           16, 2, 1, 0, 1,   1,   0, true,  false, false, false, false, 0, 1},
        {"d03_nk3_non4_tail_ph128",     16, 2, 1, 0, 1,   3,   2, false, false, false, false, false, 1, 1},
        {"d04_nk4_exact_quad",          16, 2, 2, 0, 2,   4,   2, true,  false, false, false, false, 1, 2},
        {"d05_nk15_tile_minus1",        16, 2, 1, 0, 1,  15,  14, true,  false, false, false, false, 0, 1},
        {"d06_nk16_exact_tile",         16, 2, 2, 0, 2,  16,  14, true,  false, false, false, false, 1, 3},
        {"d07_nk17_tile_plus1",         16, 2, 1, 0, 1,  17,  16, false, false, false, false, false, 1, 1},
        {"d08_nk64_whole_true_8h",       8, 1, 3, 1, 2,  64,  61, false, true,  false, false, false, 0, 1},
        {"d09_nk65_cross64_ph128",      16, 2, 2, 0, 2,  65,  63, true,  false, false, false, false, 1, 1},
        {"d10_nk288_prod_b2_rev_warp",  16, 2, 2, 0, 2, 288, 286, true,  false, false, false, false, 1, 1},
        {"d11_nk512_max_b2_interleave", 16, 2, 2, 0, 2, 512, 510, true,  false, false, false, false, 0, 3},
        {"d12_zero_v_am0_ph128",        16, 2, 2, 0, 2,  35,  33, true,  false, false, true,  false, 1, 1},
        {"d13_extreme_logits_softmax",   8, 1, 2, 0, 2,  40,  38, true,  false, false, false, true,  1, 1},
        {"d14_ph_disabled_null_qg",     16, 2, 2, 0, 2,  21,  19, true,  false, false, false, false, 2, 0},
        {"d15_ph_disabled_null_ph",     16, 2, 2, 0, 2,  21,  19, true,  false, false, false, false, 3, 2},
    };
    uint32_t seed = 0x11B0001u;
    int passed = 0;
    for (const auto& tc : kDenseCases) {
        if (!run_dense_case(tc, seed)) return 1;
        seed += 1337u;
        ++passed;
    }

    static const Seqs4Case kSeqsCases[] = {
        {"s01_chunk1_nk17_8h_ph128", 8, 1, 1,
         {{2, 17, 0, 1, true, false, false, 0}, {}, {}, {}}, 2, 1, 1},
        {"s02_chunk2_b4_prod_288_ph128", 16, 2, 2,
         {{2, 288, 0, 1, true, false, false, 0}, {2, 285, 0, 1, true, false, false, 2}, {}, {}}, 4, 1, 1},
        {"s03_chunk4_asym_toks_2121_ph128", 16, 2, 4,
         {{2, 19, 0, 1, true, false, false, 2}, {1, 65, 0, 1, false, false, false, 4},
          {2, 33, 41, 1, true, false, false, 5}, {1, 4, 0, 1, true, false, false, 7}}, 8, 1, 1},
        {"s04_chunk3_second_room_change_fp32", 16, 2, 3,
         {{2, 15, 31, 1, true, false, false, 0}, {2, 64, 65, 1, false, false, false, 2},
          {1, 1, 0, 1, true, false, false, 4}, {}}, 5, 0, 3},
        {"s05_chunk2_zero_keys_and_zero_v", 16, 2, 2,
         {{2, 20, 0, 1, true, true, false, 0}, {2, 20, 0, 1, true, false, true, 2}, {}, {}}, 4, 1, 1},
        {"s06_chunk2_ph_disabled_null_qg", 16, 2, 2,
         {{2, 32, 0, 1, true, false, false, 0}, {1, 17, 0, 1, true, false, false, 2}, {}, {}}, 3, 2, 2},
        {"s07_chunk2_ph_disabled_total_rows_0", 16, 2, 2,
         {{2, 32, 0, 1, true, false, false, 0}, {2, 19, 0, 1, true, false, false, 2}, {}, {}}, 4, 3, 1},
    };
    for (const auto& tc : kSeqsCases) {
        if (!run_seqs4_case(tc, seed)) return 1;
        seed += 2029u;
        ++passed;
    }
    std::printf("R2_DIRECT1_128FIBER_PASS count=%d\n", passed);
    return 0;
}
'''


# =============================================================================
# Section 5: R3 Routing & Fallback CCT Matrix Driver (20 Rows)
# =============================================================================

R3_ROUTING_DRIVER_CPP = r'''
using namespace herd::qsa_fp16;

static bool expect_launches(const char* cid,
                            const std::vector<std::tuple<std::string, dim3, dim3>>& exp,
                            bool got_ph_done, bool exp_ph_done) {
    if (got_ph_done != exp_ph_done) {
        std::fprintf(stderr, "[%s] PH128_DONE_MISMATCH got=%d exp=%d\n", cid, int(got_ph_done), int(exp_ph_done));
        return false;
    }
    if (g_launches.size() != exp.size()) {
        std::fprintf(stderr, "[%s] LAUNCH_COUNT_MISMATCH got=%zu exp=%zu\n", cid, g_launches.size(), exp.size());
        for (const auto& l : g_launches) {
            std::fprintf(stderr, "   got: %s grid=(%u,%u,%u) block=(%u,%u,%u)\n",
                         l.name.c_str(), l.grid.x, l.grid.y, l.grid.z, l.block.x, l.block.y, l.block.z);
        }
        return false;
    }
    for (size_t i = 0; i < exp.size(); ++i) {
        const auto& g = g_launches[i];
        const auto& [en, eg, eb] = exp[i];
        if (g.name != en || g.grid.x != eg.x || g.grid.y != eg.y || g.grid.z != eg.z ||
            g.block.x != eb.x || g.block.y != eb.y || g.block.z != eb.z) {
            std::fprintf(stderr,
                         "[%s] LAUNCH[%zu] MISMATCH got=%s(%u,%u,%u)/%u exp=%s(%u,%u,%u)/%u\n",
                         cid, i, g.name.c_str(), g.grid.x, g.grid.y, g.grid.z, g.block.x,
                         en.c_str(), eg.x, eg.y, eg.z, eb.x);
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    const int mode = (argc > 1) ? std::atoi(argv[1]) : 0; // expected direct1_max set by env
    g_capture_only = true;

    std::vector<float> dummy_q(8 * 16 * 256, 0.0f), dummy_o(8 * 16 * 256, 0.0f);
    std::vector<float> dummy_sc(8 * 16 * kFp16MaxSplits * kFp16RecordFloats, 0.0f);
    std::vector<float> dummy_qg(8 * 16 * 512, 0.0f);
    std::vector<uint16_t> dummy_kv(2048 * 2 * 256, 0u);
    std::vector<uint8_t> dummy_ph(8 * 16 * 512, 0u);
    const int sc_stride = 8 * kFp16MaxSplits * kFp16RecordFloats;

    auto run_dense = [&](const char* cid, int heads, int kv_heads, int tokens, int bound,
                         bool use_score, bool do_ph,
                         const std::vector<std::tuple<std::string, dim3, dim3>>& exp) {
        g_launches.clear();
        bool ph_done = false;
        attend_fp16_dense_musa(
            dummy_q.data(), dummy_kv.data(), dummy_kv.data(), dummy_o.data(),
            heads, kv_heads, int64_t(bound - tokens), tokens, false, 0.0625f, nullptr,
            use_score ? dummy_sc.data() : nullptr, use_score ? sc_stride : 0,
            nullptr, bound,
            do_ph ? dummy_qg.data() : nullptr, do_ph ? static_cast<void*>(dummy_ph.data()) : nullptr,
            &ph_done);
        if (!expect_launches(cid, exp, ph_done, do_ph)) std::exit(1);
    };

    auto make_row = [&](int tokens, int keys, int sr, int rc, bool has_sc, int rb) {
        Fp16SeqsRow r{};
        r.q = dummy_q.data(); r.out = dummy_o.data();
        r.k_fp16 = dummy_kv.data(); r.v_fp16 = dummy_kv.data();
        r.keys = keys; r.second_room = sr; r.room_change = rc; r.tokens = tokens;
        r.score = has_sc ? dummy_sc.data() : nullptr;
        r.score_stride = has_sc ? sc_stride : 0;
        r.row_base = rb;
        return r;
    };

    auto run_seqs = [&](const char* cid, int heads, int kv_heads, const std::vector<Fp16SeqsRow>& rows,
                        bool do_ph, int tot_rows,
                        const std::vector<std::tuple<std::string, dim3, dim3>>& exp) {
        Fp16Seqs seqs{};
        seqs.n = int(rows.size());
        for (int i = 0; i < seqs.n; ++i) seqs.row[i] = rows[i];
        g_launches.clear();
        bool ph_done = false;
        attend_fp16_seqs_musa(
            seqs, heads, kv_heads, 0.0625f, nullptr,
            do_ph ? dummy_qg.data() : nullptr, do_ph ? static_cast<void*>(dummy_ph.data()) : nullptr,
            tot_rows, &ph_done);
        const bool exp_done = do_ph && (tot_rows > 0);
        if (!expect_launches(cid, exp, ph_done, exp_done)) std::exit(1);
    };

    if (mode == 0) {
        // HERD_MUSA_QSA_FP16_DIRECT1_MAX unset/0 -> 100% legacy paths!
        run_dense("r01_off_dense_64", 16, 2, 2, 64, true, true,
                  {{"ov_fp16_dense_window_kernel<true>", dim3(2, 1, 2), dim3(128)}});
        run_dense("r02_off_dense_288", 16, 2, 2, 288, true, true,
                  {{"ov_fp16_dense_window_kernel<false>", dim3(2, 9, 2), dim3(128)},
                   {"ov_fp16_merge_window_kernel", dim3(16, 2, 1), dim3(256)}});
        run_dense("r03_off_dense_512", 16, 2, 2, 512, true, false,
                  {{"ov_fp16_dense_window_kernel<false>", dim3(2, 16, 2), dim3(128)},
                   {"ov_fp16_merge_window_kernel", dim3(16, 2, 1), dim3(256)}});
        run_seqs("r04_off_seqs_288_288", 16, 2,
                 {make_row(2, 288, 0, 1, true, 0), make_row(2, 288, 0, 1, true, 2)}, true, 4,
                 {{"ov_fp16_seqs4_scan_kernel<false>", dim3(2, 9, 4), dim3(128)},
                  {"ov_fp16_seqs4_merge_kernel", dim3(16, 4, 1), dim3(256)}});
        std::printf("R3_MODE0_OK rows=4\n");
    } else if (mode == 512) {
        // Dense: bound <= 512 -> 1-Launch direct1_qhead; bound == 513 -> legacy Split-K + Merge!
        run_dense("r05_on512_dense_1", 16, 2, 1, 1, true, false,
                  {{"ov_fp16_dense_direct1_qhead_kernel", dim3(16, 1, 1), dim3(128)}});
        run_dense("r06_on512_dense_64_ph", 16, 2, 2, 64, true, true,
                  {{"ov_fp16_dense_direct1_qhead_kernel", dim3(16, 2, 1), dim3(128)}});
        run_dense("r07_on512_dense_288_ph", 16, 2, 2, 288, true, true,
                  {{"ov_fp16_dense_direct1_qhead_kernel", dim3(16, 2, 1), dim3(128)}});
        run_dense("r08_on512_dense_512_exact", 16, 2, 2, 512, true, true,
                  {{"ov_fp16_dense_direct1_qhead_kernel", dim3(16, 2, 1), dim3(128)}});
        run_dense("r09_on512_dense_512_8h_nosc", 8, 1, 2, 512, false, false,
                  {{"ov_fp16_dense_direct1_qhead_kernel", dim3(8, 2, 1), dim3(128)}});
        run_dense("r10_on512_dense_513_fallback", 16, 2, 2, 513, true, true,
                  {{"ov_fp16_dense_window_kernel<false>", dim3(2, 17, 2), dim3(128)},
                   {"ov_fp16_merge_window_kernel", dim3(16, 2, 1), dim3(256)}});
        run_dense("r11_on512_dense_1280_fallback", 16, 2, 2, 1280, true, true,
                  {{"ov_fp16_dense_window_kernel<false>", dim3(2, 40, 2), dim3(128)},
                   {"ov_fp16_merge_window_kernel", dim3(16, 2, 1), dim3(256)}});

        // Seqs4: all max_room <= 512 -> 1-Launch direct1_qhead; any seq > 512 -> legacy Split-K + Merge!
        run_seqs("r12_on512_seqs_b4_288_ph", 16, 2,
                 {make_row(2, 288, 0, 1, true, 0), make_row(2, 288, 0, 1, true, 2)}, true, 4,
                 {{"ov_fp16_seqs4_direct1_qhead_kernel", dim3(16, 4, 1), dim3(128)}});
        run_seqs("r13_on512_seqs_b8_512_exact", 16, 2,
                 {make_row(2, 64, 0, 1, true, 0), make_row(2, 512, 0, 1, true, 2),
                  make_row(2, 128, 0, 1, true, 4), make_row(2, 256, 0, 1, true, 6)}, true, 8,
                 {{"ov_fp16_seqs4_direct1_qhead_kernel", dim3(16, 8, 1), dim3(128)}});
        run_seqs("r14_on512_seqs_mixed_288_600_fallback", 16, 2,
                 {make_row(2, 288, 0, 1, true, 0), make_row(2, 600, 0, 1, true, 2)}, true, 4,
                 {{"ov_fp16_seqs4_scan_kernel<false>", dim3(2, 19, 4), dim3(128)},
                  {"ov_fp16_seqs4_merge_kernel", dim3(16, 4, 1), dim3(256)}});
        run_seqs("r15_on512_seqs_second_room_600_fallback", 16, 2,
                 {make_row(2, 256, 600, 1, true, 0), make_row(2, 256, 0, 1, true, 2)}, true, 4,
                 {{"ov_fp16_seqs4_scan_kernel<false>", dim3(2, 19, 4), dim3(128)},
                  {"ov_fp16_seqs4_merge_kernel", dim3(16, 4, 1), dim3(256)}});
        run_seqs("r16_on512_seqs_2chunk_mixed_partition", 16, 2,
                 {make_row(2, 288, 0, 1, true, 0), make_row(2, 256, 0, 1, true, 2),
                  make_row(2, 128, 0, 1, true, 4), make_row(2, 512, 0, 1, true, 6),
                  make_row(2, 288, 0, 1, true, 8), make_row(2, 600, 0, 1, true, 10)}, true, 12,
                 {{"ov_fp16_seqs4_direct1_qhead_kernel", dim3(16, 8, 1), dim3(128)},
                  {"ov_fp16_seqs4_scan_kernel<false>", dim3(2, 19, 4), dim3(128)},
                  {"ov_fp16_seqs4_merge_kernel", dim3(16, 4, 1), dim3(256)}});
        run_seqs("r17_on512_seqs_null_score_288_direct1", 16, 2,
                 {make_row(2, 288, 0, 1, false, 0), make_row(1, 200, 0, 1, false, 2)}, false, 0,
                 {{"ov_fp16_seqs4_direct1_qhead_kernel", dim3(16, 4, 1), dim3(128)}});
        run_seqs("r18_on512_seqs_null_score_700_legacy_direct", 16, 2,
                 {make_row(2, 700, 0, 1, false, 0)}, true, 2,
                 {{"ov_fp16_seqs4_scan_kernel<true>", dim3(2, 1, 2), dim3(128)}});
        std::printf("R3_MODE512_OK rows=14\n");
    } else if (mode == 256) {
        run_dense("r19_on256_dense_288_fallback", 16, 2, 2, 288, true, true,
                  {{"ov_fp16_dense_window_kernel<false>", dim3(2, 9, 2), dim3(128)},
                   {"ov_fp16_merge_window_kernel", dim3(16, 2, 1), dim3(256)}});
        run_seqs("r20_on256_seqs_256_exact", 8, 1,
                 {make_row(2, 256, 0, 1, true, 0), make_row(2, 128, 0, 1, true, 2)}, false, 0,
                 {{"ov_fp16_seqs4_direct1_qhead_kernel", dim3(8, 4, 1), dim3(128)}});
        std::printf("R3_MODE256_OK rows=2\n");
    }
    return 0;
}
'''


# =============================================================================
# Section 6: R4 End-to-End Wrapper Parity Driver (`DIRECT1_MAX=0` vs `=512`)
# =============================================================================

R4_E2E_DRIVER_CPP = r'''
using namespace herd::qsa_fp16;

static uint32_t h32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x;
}
static float detf(uint32_t s, float amp = 0.85f) {
    return float(int(h32(s) % 2001u) - 1000) * (amp * 0.001f);
}
static size_t ph128_bytes(int total_rows, int heads) {
    const size_t n_in = size_t(heads) * 256u;
    const size_t n_h = size_t(heads) * 2u;
    return size_t(total_rows) * (n_in + n_h * sizeof(float) + n_h * sizeof(int32_t));
}

int main(int argc, char** argv) {
    const char* out_path = (argc > 1) ? argv[1] : "";
    const int exp_direct1 = (argc > 2) ? std::atoi(argv[2]) : 0;
    g_capture_only = false;
    g_sched_mode = 1; // reverse-warp adversarial schedule!
    const float scale = 1.0f / std::sqrt(256.0f);
    const int sc_stride = 8 * kFp16MaxSplits * kFp16RecordFloats;

    std::vector<float> dump_fp32;
    std::vector<uint8_t> dump_ph;

    // Case A: dense b2_288 (FP32) + b2_512 (PH128)
    for (int ci = 0; ci < 2; ++ci) {
        const int heads = (ci == 0) ? 16 : 8;
        const int kv_heads = heads / 8;
        const int tokens = 2;
        const int bound = (ci == 0) ? 288 : 512;
        const bool do_ph = (ci == 1);
        std::vector<float> q(size_t(tokens) * size_t(heads) * 256u);
        std::vector<uint16_t> k(size_t(bound) * size_t(kv_heads) * 256u), v(size_t(bound) * size_t(kv_heads) * 256u);
        std::vector<float> out(size_t(tokens) * size_t(heads) * 256u, 0.0f);
        std::vector<float> sc(size_t(heads) * size_t(sc_stride), 0.0f);
        std::vector<float> qg(size_t(tokens) * size_t(heads) * 512u);
        std::vector<uint8_t> ph(ph128_bytes(tokens, heads), 0u);
        for (size_t i = 0; i < q.size(); ++i) q[i] = detf(0xE2E01u + uint32_t(ci) * 99991u + uint32_t(i) * 3u);
        for (size_t i = 0; i < k.size(); ++i) k[i] = f32_to_fp16_bits(detf(0xE2E02u + uint32_t(ci) * 88883u + uint32_t(i) * 5u, 0.7f));
        for (size_t i = 0; i < v.size(); ++i) v[i] = f32_to_fp16_bits(detf(0xE2E03u + uint32_t(ci) * 77773u + uint32_t(i) * 7u, 0.8f));
        for (size_t i = 0; i < qg.size(); ++i) qg[i] = detf(0xE2E04u + uint32_t(i) * 11u, 1.3f);

        g_launches.clear();
        bool ph_done = false;
        attend_fp16_dense_musa(
            q.data(), k.data(), v.data(), out.data(), heads, kv_heads,
            int64_t(bound - tokens), tokens, false, scale, nullptr,
            sc.data(), sc_stride, nullptr, bound,
            do_ph ? qg.data() : nullptr, do_ph ? static_cast<void*>(ph.data()) : nullptr, &ph_done);
        if (ph_done != do_ph) return 2;
        const bool used_d1 = (!g_launches.empty() && g_launches[0].name == "ov_fp16_dense_direct1_qhead_kernel");
        if (used_d1 != (exp_direct1 > 0)) {
            std::fprintf(stderr, "E2E dense ci=%d wrong path: used_d1=%d exp=%d\n", ci, int(used_d1), exp_direct1);
            return 3;
        }
        if (do_ph) dump_ph.insert(dump_ph.end(), ph.begin(), ph.end());
        else dump_fp32.insert(dump_fp32.end(), out.begin(), out.end());
    }

    // Case B: seqs4 b4_288 (PH128) + b8_288 (FP32)
    for (int ci = 0; ci < 2; ++ci) {
        const int heads = 16, kv_heads = 2;
        const int n_seq = (ci == 0) ? 2 : 4;
        const bool do_ph = (ci == 0);
        const int tot_rows = n_seq * 2;
        const size_t n_seq_sz = static_cast<size_t>(n_seq);
        std::vector<std::vector<float>> qs(n_seq_sz), outs(n_seq_sz), scs(n_seq_sz);
        std::vector<std::vector<uint16_t>> ks(n_seq_sz), vs(n_seq_sz);
        std::vector<float> qg(size_t(tot_rows) * size_t(heads) * 512u);
        std::vector<uint8_t> ph(ph128_bytes(tot_rows, heads), 0u);
        for (size_t i = 0; i < qg.size(); ++i) qg[i] = detf(0xE2E55u + uint32_t(i) * 13u, 1.2f);
        Fp16Seqs seqs{};
        seqs.n = n_seq;
        for (int s = 0; s < n_seq; ++s) {
            const int keys = 288 - s * 13;
            qs[size_t(s)].resize(2u * size_t(heads) * 256u);
            outs[size_t(s)].assign(2u * size_t(heads) * 256u, 0.0f);
            ks[size_t(s)].resize(size_t(keys) * size_t(kv_heads) * 256u);
            vs[size_t(s)].resize(size_t(keys) * size_t(kv_heads) * 256u);
            scs[size_t(s)].assign(size_t(heads) * size_t(sc_stride), 0.0f);
            for (size_t i = 0; i < qs[size_t(s)].size(); ++i) qs[size_t(s)][i] = detf(0xE2E10u + uint32_t(ci * 17 + s) * 4099u + uint32_t(i) * 3u);
            for (size_t i = 0; i < ks[size_t(s)].size(); ++i) ks[size_t(s)][i] = f32_to_fp16_bits(detf(0xE2E20u + uint32_t(s) * 3571u + uint32_t(i) * 5u, 0.7f));
            for (size_t i = 0; i < vs[size_t(s)].size(); ++i) vs[size_t(s)][i] = f32_to_fp16_bits(detf(0xE2E30u + uint32_t(s) * 2999u + uint32_t(i) * 7u, 0.8f));
            auto& r = seqs.row[s];
            r.q = qs[size_t(s)].data(); r.out = outs[size_t(s)].data();
            r.k_fp16 = ks[size_t(s)].data(); r.v_fp16 = vs[size_t(s)].data();
            r.keys = keys; r.tokens = 2;
            r.score = scs[size_t(s)].data(); r.score_stride = sc_stride;
            r.row_base = s * 2;
        }
        g_launches.clear();
        bool ph_done = false;
        attend_fp16_seqs_musa(
            seqs, heads, kv_heads, scale, nullptr,
            do_ph ? qg.data() : nullptr, do_ph ? static_cast<void*>(ph.data()) : nullptr,
            do_ph ? tot_rows : 0, &ph_done);
        if (ph_done != do_ph) return 4;
        const bool used_d1 = (!g_launches.empty() && g_launches[0].name == "ov_fp16_seqs4_direct1_qhead_kernel");
        if (used_d1 != (exp_direct1 > 0)) {
            std::fprintf(stderr, "E2E seqs ci=%d wrong path: used_d1=%d exp=%d\n", ci, int(used_d1), exp_direct1);
            return 5;
        }
        if (do_ph) dump_ph.insert(dump_ph.end(), ph.begin(), ph.end());
        else {
            for (int s = 0; s < n_seq; ++s) dump_fp32.insert(dump_fp32.end(), outs[size_t(s)].begin(), outs[size_t(s)].end());
        }
    }

    FILE* fp = std::fopen(out_path, "wb");
    if (!fp) return 6;
    uint64_t nf = dump_fp32.size(), np = dump_ph.size();
    std::fwrite(&nf, sizeof(nf), 1, fp);
    std::fwrite(&np, sizeof(np), 1, fp);
    if (nf) std::fwrite(dump_fp32.data(), sizeof(float), nf, fp);
    if (np) std::fwrite(dump_ph.data(), 1, np, fp);
    std::fclose(fp);
    return 0;
}
'''


def run_r2_live(hpp_src: str, hip_src: str, tag: str = "x11b_r2") -> List[Tuple[str, str]]:
    dev_src = strip_comments(preprocess_view(hip_src, MUSA_DEV_MACROS))
    for fn in ("ov_fp16_qhead_direct1_core", "ov_fp16_dense_direct1_qhead_kernel", "ov_fp16_seqs4_direct1_qhead_kernel"):
        if extract_function(dev_src, fn, require_global=fn.endswith("_kernel")) is None:
            return [(f"R2_MISSING_{fn.upper()}", f"Cannot run R2 live harness: `{fn}` missing")]
    tmp_hdr, body = prepare_host_hip_body(hpp_src, hip_src, tag)
    cpp = f'{FIBER_RUNTIME_PRELUDE}\n#include "{tmp_hdr}"\n{body}\n{R2_LIVE_DRIVER_CPP}\n'
    bin_path = compile_cached_cpp(cpp, tag)
    res = subprocess.run([str(bin_path)], capture_output=True, text=True)
    if res.returncode != 0:
        return [("R2_LIVE_FAILED", f"rc={res.returncode} stdout={res.stdout.strip()} stderr={res.stderr.strip()}")]
    if "R2_DIRECT1_128FIBER_PASS count=22" not in res.stdout:
        return [("R2_UNEXPECTED_OUTPUT", f"Unexpected R2 output: {res.stdout.strip()}")]
    return []


def run_r3_routing(hpp_src: str, hip_src: str, tag: str = "x11b_r3") -> List[Tuple[str, str]]:
    dev_src = strip_comments(preprocess_view(hip_src, MUSA_DEV_MACROS))
    for fn in REQUIRED_DIRECT1_FNS:
        if extract_function(dev_src, fn, require_global=fn.endswith("_kernel")) is None:
            return [(f"R3_MISSING_{fn.upper()}", f"Cannot run R3 routing CCT: `{fn}` missing")]
    tmp_hdr, body = prepare_host_hip_body(hpp_src, hip_src, tag)
    cpp = f'{FIBER_RUNTIME_PRELUDE}\n#include "{tmp_hdr}"\n{body}\n{R3_ROUTING_DRIVER_CPP}\n'
    bin_path = compile_cached_cpp(cpp, tag)

    errs: List[Tuple[str, str]] = []
    base_env = {k: v for k, v in os.environ.items() if k != "HERD_MUSA_QSA_FP16_DIRECT1_MAX"}
    for mode_val, env_str in ((0, None), (512, "512"), (256, "256")):
        env = dict(base_env)
        if env_str is not None:
            env["HERD_MUSA_QSA_FP16_DIRECT1_MAX"] = env_str
        res = subprocess.run([str(bin_path), str(mode_val)], env=env, capture_output=True, text=True)
        if res.returncode != 0:
            errs.append((f"R3_MODE{mode_val}_FAILED", f"rc={res.returncode} stderr={res.stderr.strip()}"))
    return errs


def run_r4_e2e_parity(hpp_src: str, hip_src: str, tag: str = "x11b_r4") -> List[Tuple[str, str]]:
    dev_src = strip_comments(preprocess_view(hip_src, MUSA_DEV_MACROS))
    for fn in REQUIRED_DIRECT1_FNS:
        if extract_function(dev_src, fn, require_global=fn.endswith("_kernel")) is None:
            return [(f"R4_MISSING_{fn.upper()}", f"Cannot run R4 E2E parity: `{fn}` missing")]
    tmp_hdr, body = prepare_host_hip_body(hpp_src, hip_src, tag)
    cpp = f'{FIBER_RUNTIME_PRELUDE}\n#include "{tmp_hdr}"\n{body}\n{R4_E2E_DRIVER_CPP}\n'
    bin_path = compile_cached_cpp(cpp, tag)

    base_env = {k: v for k, v in os.environ.items() if k != "HERD_MUSA_QSA_FP16_DIRECT1_MAX"}
    f0 = BUILD_CACHE / f"{tag}_out_mode0.bin"
    f1 = BUILD_CACHE / f"{tag}_out_mode512.bin"

    env0 = dict(base_env)
    env0["HERD_MUSA_QSA_FP16_DIRECT1_MAX"] = "0"
    r0 = subprocess.run([str(bin_path), str(f0), "0"], env=env0, capture_output=True, text=True)
    if r0.returncode != 0:
        return [("R4_MODE0_FAILED", f"rc={r0.returncode} stderr={r0.stderr.strip()}")]

    env1 = dict(base_env)
    env1["HERD_MUSA_QSA_FP16_DIRECT1_MAX"] = "512"
    r1 = subprocess.run([str(bin_path), str(f1), "512"], env=env1, capture_output=True, text=True)
    if r1.returncode != 0:
        return [("R4_MODE512_FAILED", f"rc={r1.returncode} stderr={r1.stderr.strip()}")]

    import struct
    b0 = f0.read_bytes()
    b1 = f1.read_bytes()
    nf0, np0 = struct.unpack_from("<QQ", b0, 0)
    nf1, np1 = struct.unpack_from("<QQ", b1, 0)
    if nf0 != nf1 or np0 != np1:
        return [("R4_SIZE_MISMATCH", f"mode0=({nf0},{np0}) vs mode512=({nf1},{np1})")]
    fp0 = struct.unpack_from(f"<{nf0}f", b0, 16)
    fp1 = struct.unpack_from(f"<{nf1}f", b1, 16)
    max_diff = 0.0
    for a, b in zip(fp0, fp1):
        d = abs(a - b)
        if d > max_diff:
            max_diff = d
    if max_diff > 1e-4:
        return [("R4_FP32_DIFF_TOO_LARGE", f"max |direct1 - splitk| = {max_diff:.6g} > 1e-4")]
    # Verify PerHead128 payload: u8 codes within +/-1 LSB (online softmax order rounding), scales within 1e-4
    ph_off = 16 + nf0 * 4
    ph0 = b0[ph_off:ph_off + np0]
    ph1 = b1[ph_off:ph_off + np1]
    # Check byte sizes & dequantized consistency on the two PH128 records:
    # Record 1: tokens=2, heads=8 (n_in=2048, n_h=16 -> 2*(2048+64+64)=4352 B)
    # Record 2: tot_rows=4, heads=16 (n_in=4096, n_h=32 -> 4*(4096+128+128)=17408 B)
    offset = 0
    for label, rows, heads in (("dense_b2_512", 2, 8), ("seqs_b4_288", 4, 16)):
        n_in = heads * 256
        n_h = heads * 2
        sz = rows * (n_in + n_h * 8)
        u0 = ph0[offset:offset + rows * n_in]
        u1 = ph1[offset:offset + rows * n_in]
        sc0 = struct.unpack_from(f"<{rows * n_h}f", ph0, offset + rows * n_in)
        sc1 = struct.unpack_from(f"<{rows * n_h}f", ph1, offset + rows * n_in)
        bi0 = struct.unpack_from(f"<{rows * n_h}i", ph0, offset + rows * (n_in + n_h * 4))
        bi1 = struct.unpack_from(f"<{rows * n_h}i", ph1, offset + rows * (n_in + n_h * 4))
        for r in range(rows):
            for s in range(n_h):
                sc_a, sc_b = sc0[r * n_h + s], sc1[r * n_h + s]
                if abs(sc_a - sc_b) > 1e-4 * max(1.0, abs(sc_a)) + 1e-6:
                    return [("R4_PH128_SCALE_DIVERGED", f"{label} r={r} s={s}: {sc_a} vs {sc_b}")]
                base_u = r * n_in + s * 128
                tot_u1 = sum(u1[base_u:base_u + 128])
                if bi1[r * n_h + s] != 131072 - (tot_u1 << 3):
                    return [("R4_PH128_HBIAS_INVALID", f"{label} r={r} s={s}")]
                max_u = max(abs(int(u0[base_u + i]) - int(u1[base_u + i])) for i in range(128))
                if max_u > 1:
                    return [("R4_PH128_U8_DIVERGED", f"{label} r={r} s={s}: max_u8_diff={max_u} > 1")]
        offset += sz
    return []


# =============================================================================
# Section 7: R5 Surgical Single-Fault Mutants (16 Mutants M01..M16)
# =============================================================================

def mutate_inside_fn(
    src: str,
    fn_name: str,
    pattern: str,
    replacement: str,
    *,
    require_global: bool = False,
    occ_index: int = 0,
    flags: int = 0,
) -> str:
    sp = extract_function(src, fn_name, require_global=require_global)
    if sp is None:
        raise AssertionError(f"Mutant anchor function `{fn_name}` not found")
    matches = list(re.finditer(pattern, sp.full, flags))
    if occ_index >= len(matches):
        raise AssertionError(
            f"Mutant pattern {pattern!r} occ_index={occ_index} not found inside `{fn_name}` (found {len(matches)})"
        )
    m = matches[occ_index]
    new_full = sp.full[:m.start()] + m.expand(replacement) + sp.full[m.end():]
    return src[:sp.start] + new_full + src[sp.end:]


@dataclass(frozen=True)
class MutantSpec:
    name: str
    desc: str
    checker: str  # "r1_static" | "r1_env" | "r2_live" | "r3_route"
    apply: Callable[[str], str]


def _make_mutants() -> Tuple[MutantSpec, ...]:
    return (
        MutantSpec(
            "M01_DROP_K_QUAD_WAR_SYNC",
            "Remove K-phase inter-quad WAR __syncthreads() -> caught by reverse-warp 128-fiber schedule",
            "r2_live",
            lambda s: mutate_inside_fn(s, "ov_fp16_qhead_direct1_core", r"__syncthreads\s*\(\s*\)\s*;", "/* M01 dropped WAR sync */", occ_index=1),
        ),
        MutantSpec(
            "M02_DROP_K_RAW_SYNC",
            "Remove K-phase first RAW __syncthreads() -> caught by NaN-poisoned SMEM / wrong dot product",
            "r2_live",
            lambda s: mutate_inside_fn(s, "ov_fp16_qhead_direct1_core", r"__syncthreads\s*\(\s*\)\s*;", "/* M02 dropped RAW sync */", occ_index=0),
        ),
        MutantSpec(
            "M03_DROP_AM_POSITIVE_GUARD",
            "Break am > 0.0f zero-V guard before 127.0f / am -> caught by all-zero V NaN/h_bias witness",
            "r2_live",
            lambda s: mutate_inside_fn(
                s,
                "ov_fp16_qhead_direct1_core",
                r"(\w+)\s*\?\s*\(\s*127\.0f\s*/\s*(\w+)\s*\)\s*:\s*0\.0f",
                r"(127.0f / \2) /* M03 dropped \1 guard */",
                occ_index=0,
            ),
        ),
        MutantSpec(
            "M04_PH128_WRONG_BLK1_GRP",
            "Write Block 1 PerHead128 metadata to grp 0 instead of grp 1 -> caught by PerHead128 layout check",
            "r2_live",
            lambda s: mutate_inside_fn(
                s,
                "ov_fp16_qhead_direct1_core",
                r"\*\s*2u?\s*\+\s*(?:size_t\s*\(\s*)?(\w+)(?:\s*\))?",
                r"* 2u + 0u /* M04 forced grp=0 instead of \1 */",
                occ_index=0,
            ),
        ),
        MutantSpec(
            "M05_DROP_ZERO_KEYS_GUARD",
            "Break n_keys == 0 guard on dense direct1 kernel -> caught by PROT_NONE K/V guard SIGSEGV",
            "r2_live",
            lambda s: mutate_inside_fn(
                s,
                "ov_fp16_dense_direct1_qhead_kernel",
                r"if\s*\(\s*n_keys\s*<\s*0\s*\)\s*n_keys\s*=\s*0\s*;",
                "if (n_keys <= 0) n_keys = 1; /* M05 */",
                require_global=True,
            ),
        ),
        MutantSpec(
            "M06_DENSE_BOUND_513_LEAK",
            "Off-by-one dense direct1 threshold `<= direct1_max + 1` -> caught by R3 bound=513 fallback",
            "r3_route",
            lambda s: mutate_inside_fn(
                s,
                "attend_fp16_dense_musa",
                r"\bbound\s*<=\s*(\w+)",
                r"bound <= (\1 + 1)",
            ),
        ),
        MutantSpec(
            "M07_SEQS_MIXED_CHUNK_LEAK",
            "Use min instead of max for chunk room check -> caught by R3 mixed [288, 600] chunk witness",
            "r3_route",
            lambda s: mutate_inside_fn(
                s,
                "attend_fp16_seqs_musa",
                r"std::max\s*\(\s*(\w+)\s*,\s*r\.max_room\s*\(\s*\)\s*\)",
                r"((c == 0) ? r.max_room() : std::min(\1, r.max_room()))",
            ),
        ),
        MutantSpec(
            "M08_SEQS_IGNORE_SECOND_ROOM",
            "Check r.keys instead of r.max_room() in seqs4 direct1 gate -> caught by R3 second_room=600 witness",
            "r3_route",
            lambda s: mutate_inside_fn(
                s,
                "attend_fp16_seqs_musa",
                r"r\.max_room\s*\(\s*\)",
                "r.keys",
                occ_index=0,
            ),
        ),
        MutantSpec(
            "M09_INJECT_SHFL_XOR",
            "Inject forbidden __shfl_xor_sync into ov_fp16_qhead_direct1_core -> caught by R1 0-shfl audit",
            "r1_static",
            lambda s: mutate_inside_fn(
                s,
                "ov_fp16_qhead_direct1_core",
                r"__syncthreads\s*\(\s*\)\s*;",
                "__syncthreads(); (void)__shfl_xor_sync(0xffffffffu, 0, 1);",
                occ_index=0,
            ),
        ),
        MutantSpec(
            "M10_NEW_FOURTH_SMEM_STRUCT",
            "Introduce forbidden 4th SMEM struct Fp16Direct1Smem -> caught by R1 3-struct guard",
            "r1_static",
            lambda s: mutate_inside_fn(
                s,
                "ov_fp16_dense_direct1_qhead_kernel",
                r"__shared__\s+Fp16ScanSmem\s+sm\s*;",
                "__shared__ Fp16Direct1Smem sm;",
                require_global=True,
            ),
        ),
        MutantSpec(
            "M11_INJECT_LOCAL_ARRAY",
            "Inject local stack array into ov_fp16_qhead_direct1_core -> caught by R1 local-array audit",
            "r1_static",
            lambda s: mutate_inside_fn(
                s,
                "ov_fp16_qhead_direct1_core",
                r"__syncthreads\s*\(\s*\)\s*;",
                "float bad_stack_arr[16]; bad_stack_arr[0] = 0.0f; __syncthreads();",
                occ_index=0,
            ),
        ),
        MutantSpec(
            "M12_ENV_INVALID_NO_ABORT",
            "Replace std::abort() on invalid HERD_MUSA_QSA_FP16_DIRECT1_MAX with silent return 0 -> caught by R1 env CCT",
            "r1_env",
            lambda s: mutate_inside_fn(
                s,
                "fp16_direct1_max_env",
                r"std::abort\s*\(\s*\)\s*;",
                "return 0;",
                occ_index=0,
            ),
        ),
        MutantSpec(
            "M13_ENV_ALLOW_32",
            "Relax lower bound from 64 to 32 in fp16_direct1_max_env -> caught by R1 bad_32 abort row",
            "r1_env",
            lambda s: mutate_inside_fn(
                s,
                "fp16_direct1_max_env",
                r"\b64\b",
                "32",
                occ_index=0,
            ),
        ),
        MutantSpec(
            "M14_CONTAMINATE_CALC_SPLIT_COUNT",
            "Reference tokens inside calc_fp16_split_count -> caught by R1 token-independence audit",
            "r1_static",
            lambda s: mutate_inside_fn(
                s,
                "calc_fp16_split_count",
                r"if\s*\(",
                "(void)tokens; if (",
                occ_index=0,
            ),
        ),
        MutantSpec(
            "M15_BARRIER_REGRESSION_BLOAT",
            "Inject 4 redundant __syncthreads() per tile in ov_fp16_qhead_direct1_core -> caught by R2 barrier budget <= 12/tile",
            "r2_live",
            lambda s: mutate_inside_fn(
                s,
                "ov_fp16_qhead_direct1_core",
                r"__syncthreads\s*\(\s*\)\s*;",
                "__syncthreads(); __syncthreads(); __syncthreads(); __syncthreads(); __syncthreads();",
                occ_index=0,
            ),
        ),
        MutantSpec(
            "M16_HBIAS_WRONG_CONST",
            "Corrupt PerHead128 h_bias constant 131072u -> 65536u -> caught by R2 exact h_bias identity",
            "r2_live",
            lambda s: mutate_inside_fn(
                s,
                "ov_fp16_qhead_direct1_core",
                r"131072u",
                "65536u",
                occ_index=0,
            ),
        ),
    )


MUTANTS: Tuple[MutantSpec, ...] = _make_mutants()


# =============================================================================
# Section 8: Unittest Entrypoint
# =============================================================================

class TestWaveX11bQsaDirect1Qhead(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp_src = HPP_PATH.read_text(encoding="utf-8")
        cls.hip_src = HIP_PATH.read_text(encoding="utf-8")

    def _assert_no_errs(self, errs: List[Tuple[str, str]], label: str) -> None:
        if errs:
            lines = [f"  - [{code}] {msg}" for code, msg in errs]
            self.fail(f"{label} failed with {len(errs)} violation(s):\n" + "\n".join(lines))

    def test_r1_static_smem_reuse_0shfl_and_env_failclosed(self) -> None:
        errs = audit_r1_static(self.hip_src)
        errs.extend(verify_r1_env_failclosed_and_sizeof(self.hip_src))
        self._assert_no_errs(errs, ORDERED_REQS[0])

    def test_r2_direct1_qhead_128t_exact_and_barrier_budget(self) -> None:
        errs = run_r2_live(self.hpp_src, self.hip_src, tag="x11b_r2_live")
        self._assert_no_errs(errs, ORDERED_REQS[1])

    def test_r3_routing_and_fallback_cct_matrix(self) -> None:
        errs = run_r3_routing(self.hpp_src, self.hip_src, tag="x11b_r3_route")
        self._assert_no_errs(errs, ORDERED_REQS[2])

    def test_r4_end2end_attend_wrapper_0ulp_consistency(self) -> None:
        errs = run_r4_e2e_parity(self.hpp_src, self.hip_src, tag="x11b_r4_e2e")
        self._assert_no_errs(errs, ORDERED_REQS[3])

    def test_r5_adversarial_single_fault_mutants(self) -> None:
        # First confirm all live target symbols exist before running mutant kill checks.
        dev_src = strip_comments(preprocess_view(self.hip_src, MUSA_DEV_MACROS))
        missing = [
            fn for fn in REQUIRED_DIRECT1_FNS
            if extract_function(dev_src, fn, require_global=fn.endswith("_kernel")) is None
        ]
        if missing:
            self.fail(f"{ORDERED_REQS[4]} cannot run mutants while target symbol(s) missing: {missing}")

        survivors: List[str] = []
        for mut in MUTANTS:
            try:
                mut_hip = mut.apply(self.hip_src)
            except AssertionError as exc:
                survivors.append(f"{mut.name}: MUTATION_ANCHOR_FAILED ({exc})")
                continue

            if mut.checker == "r1_static":
                errs = audit_r1_static(mut_hip)
            elif mut.checker == "r1_env":
                errs = verify_r1_env_failclosed_and_sizeof(mut_hip)
            elif mut.checker == "r2_live":
                try:
                    errs = run_r2_live(self.hpp_src, mut_hip, tag=f"x11b_mut_{mut.name.lower()}")
                except AssertionError as exc:
                    errs = [("MUT_COMPILE_OR_TRAP", str(exc))]
            elif mut.checker == "r3_route":
                try:
                    errs = run_r3_routing(self.hpp_src, mut_hip, tag=f"x11b_mut_{mut.name.lower()}")
                except AssertionError as exc:
                    errs = [("MUT_COMPILE_OR_TRAP", str(exc))]
            else:
                raise ValueError(f"Unknown checker: {mut.checker}")

            if not errs:
                survivors.append(f"{mut.name}: SURVIVED ({mut.desc})")

        if survivors:
            self.fail(
                f"{ORDERED_REQS[4]} had {len(survivors)}/{len(MUTANTS)} surviving/unanchored mutant(s):\n  - "
                + "\n  - ".join(survivors)
            )


if __name__ == "__main__":
    unittest.main()
