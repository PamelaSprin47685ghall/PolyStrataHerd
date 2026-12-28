#!/usr/bin/env python3
"""
Wave X10-B2 Independent Adversarial QA Suite (Constrained Combinatorial Testing + Algorithm G):
  Scope (`features/grouped-moe/src/imma_repack.{hpp,hip}` + `features/grouped-moe/src/seams.cpp`):
    1) Fail-closed env gate `imma_musa_gdn_inline_0shfl_mode()` (`HERD_MUSA_GDN_INLINE_0SHFL`:
       unset/""/"0"->0, "1"->1 [R==2 only], "2"->2 [R==2 + seqs4 R<=4], any other value -> stderr + abort).
    2) `imma_mixed2_u4u8_inline_gdn_conv_192_0shfl_r2_kernel` (192-CTA zero-tail-wave, 0-shfl, 0-ballot,
       0-atomic, 0-LMEM, SFU fast math, SMEM 2,104 B <= 2,400 B << 3 KiB, 0-ULP vs prequant_gdn_conv_r2).
    3) `imma_mixed2_u4u8_inline_gdn_conv_seqs4_192_0shfl_r4_kernel` + host `imma_mixed2_u4u8_inline_gdn_conv_seqs4`
       + `seams.cpp` `herd_imma_gdn_mixed2_conv_gates_seqs4` routing (rows in 1..4, <= 2 lsum regs/thread,
       SMEM 2,128 B <= 2,400 B << 3 KiB, 0-shfl, SFU fast math, 0-ULP vs prequant_gdn_conv_seqs4<4>;
       rows > 4 stays strictly on prequant).
    4) 0-shfl inline quantizers & tile executors for 86-92 CTA `mixed4` / `mixed5`:
       `inline_quant_fp32_2048_0shfl_r2`, `exec_c64_fw256_tile_2048_0shfl_r2`,
       `inline_quant_fp32_2048_0shfl_r4`, `exec_c64_fw256_tile_2048_0shfl_r4`,
       wired into `imma_mixed4_u4u8_rN_kernel<R>` and `imma_mixed5_u4u8_rN_kernel<R>` (R in {2, 4};
       total SMEM 2,080 B <= 2,400 B << 3 KiB, 0-shfl, 0-ULP vs prequant_rN / legacy r2_half0 & r4_qtr0),
       while preserving legacy `inline_quant_fp32_2048_r2_half0` / `r4_qtr0` for 32-CTA router_shgate.

Ordered Requirements (N = 6, preserving precedence & sequence):
  R1: R1_STATIC_THREE_VIEW_SMEM_ZERO_SHFL_SFU_LEGACY
  R2: R2_GDN_INLINE_192_0SHFL_R2_256T_RACEFREE_0ULP
  R3: R3_GDN_INLINE_SEQS4_192_0SHFL_R4_256T_RACEFREE_0ULP
  R4: R4_MIXED45_0SHFL_R2R4_256T_RACEFREE_0ULP
  R5: R5_ENV_FAILCLOSED_DISPATCH_AND_NO_MUTATION_GUARDS
  R6: R6_ADVERSARIAL_SINGLE_FAULT_MUTANTS

100% local CPU verification via g++ -std=c++20 (-ffp-contract=off) + 256-fiber ucontext Byte-Granular
Guarded SMEM race detector + MMU mprotect(PROT_NONE/PROT_READ) hardware bounds traps + real subprocess
env checks. Never edits source files and never touches remote GPUs.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import os
import pathlib
import re
import signal
import subprocess
import tempfile
import threading
import unittest
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
REPACK_HPP = ROOT / "features/grouped-moe/src/imma_repack.hpp"
REPACK_HIP = ROOT / "features/grouped-moe/src/imma_repack.hip"
SEAMS_CPP = ROOT / "features/grouped-moe/src/seams.cpp"
MUSA_COMPAT_INC = ROOT / "features/musa-compat/include"

ENV_INLINE_0SHFL = "HERD_MUSA_GDN_INLINE_0SHFL"
ENV_PREQUANT_R2 = "HERD_MUSA_GDN_PREQUANT_R2"
ENV_INLINE_R2 = "HERD_MUSA_GDN_INLINE_R2"
ENV_SEQS4 = "HERD_MUSA_GDN_FUSE_CONV_SEQS4"
ENV_EPILOGUE = "HERD_MUSA_GDN_FUSE_CONV_EPILOGUE"
ENV_U8_FIRST = "HERD_MUSA_MIXED_U8_FIRST"

K_GDN_R2 = "imma_mixed2_u4u8_inline_gdn_conv_192_0shfl_r2_kernel"
K_GDN_R2_REF = "imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel"
K_GDN_SEQS4 = "imma_mixed2_u4u8_inline_gdn_conv_seqs4_192_0shfl_r4_kernel"
K_GDN_SEQS4_REF = "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel"
K_MIXED4 = "imma_mixed4_u4u8_rN_kernel"
K_MIXED5 = "imma_mixed5_u4u8_rN_kernel"
K_MIXED4_PREQ = "imma_mixed4_u4u8_prequant_rN_kernel"
K_MIXED5_PREQ = "imma_mixed5_u4u8_prequant_rN_kernel"

H_Q_0SHFL_R2 = "inline_quant_fp32_2048_0shfl_r2"
H_E_0SHFL_R2 = "exec_c64_fw256_tile_2048_0shfl_r2"
H_Q_0SHFL_R4 = "inline_quant_fp32_2048_0shfl_r4"
H_E_0SHFL_R4 = "exec_c64_fw256_tile_2048_0shfl_r4"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_STATIC_THREE_VIEW_SMEM_ZERO_SHFL_SFU_LEGACY",
    "R2_GDN_INLINE_192_0SHFL_R2_256T_RACEFREE_0ULP",
    "R3_GDN_INLINE_SEQS4_192_0SHFL_R4_256T_RACEFREE_0ULP",
    "R4_MIXED45_0SHFL_R2R4_256T_RACEFREE_0ULP",
    "R5_ENV_FAILCLOSED_DISPATCH_AND_NO_MUTATION_GUARDS",
    "R6_ADVERSARIAL_SINGLE_FAULT_MUTANTS",
)

# Compact Constrained Combinatorial Testing (CCT) coverage table mapping ordered requirement subsets
# to observable outcome signatures and distinct Algorithm G witness counts.
CCT_COVERAGE_MANIFEST: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    (
        "test_r1_static_three_view_smem_zero_shfl_sfu_legacy",
        (ORDERED_REQS[0],),
        "3-view audit, g++ SMEM <=2400B (<<3072B), 0 shfl/ballot/atomic/stack/signed-dp4a/leak, <=2 lsum regs, legacy intact",
    ),
    (
        "test_r2_gdn_inline_192_0shfl_r2_256t_racefree_0ulp",
        (ORDERED_REQS[0], ORDERED_REQS[1]),
        "12 Algorithm G witnesses: 256-fiber Guarded SMEM (3 scheds) + SFU __MUSA_ARCH__=210 + PROT_NONE tail + 0-ULP vs prequant_r2",
    ),
    (
        "test_r3_gdn_inline_seqs4_192_0shfl_r4_256t_racefree_0ulp",
        (ORDERED_REQS[0], ORDERED_REQS[2]),
        "14 Algorithm G witnesses (rows=1..4, n_seq=1..4, LPT+ba0, zero/extreme/snap/non-fmaf): 0 race, PROT_NONE, 0-ULP vs prequant_seqs4",
    ),
    (
        "test_r4_mixed45_0shfl_r2r4_256t_racefree_0ulp",
        (ORDERED_REQS[0], ORDERED_REQS[3]),
        "16 Algorithm G witnesses (count=4/5, rows=1..8 incl. m5 rem1, U4/U8 mix, non-mult64 tail, zero/ties): 0 race, PROT_NONE, 0-ULP vs prequant_rN",
    ),
    (
        "test_r5_env_failclosed_dispatch_and_no_mutation_guards",
        (ORDERED_REQS[1], ORDERED_REQS[2], ORDERED_REQS[3], ORDERED_REQS[4]),
        "14 env subprocesses + 16 r2 dispatch (incl. 192-CTA prod) + 18 seqs4/seams routing (incl. 192-CTA & d_parity) + 10 mixed45 dispatch + 26 fail-closed guards",
    ),
    (
        "test_r6_adversarial_single_fault_mutants",
        ORDERED_REQS,
        "26/26 surgical single-fault mutants killed with exact failure modes across R1..R5",
    ),
)

SMEM_BUDGET_MAX_B = 2400
SMEM_MIXED45_MAX_B = 2080
SMEM_CLIFF_B = 3072

MUSA_DEV_MACROS: Dict[str, Optional[int]] = {
    "__MUSA_BUILD__": 1,
    "__MUSA_ARCH__": 210,
    "__MUSACC__": 1,
    "__CUDA_ARCH__": None,
    "__HIP_DEVICE_COMPILE__": None,
}
MUSA_HOST_MACROS: Dict[str, Optional[int]] = {
    "__MUSA_BUILD__": 1,
    "__MUSA_ARCH__": None,
    "__MUSACC__": None,
    "__CUDA_ARCH__": None,
    "__HIP_DEVICE_COMPILE__": None,
}
NON_MUSA_MACROS: Dict[str, Optional[int]] = {
    "__MUSA_BUILD__": None,
    "__MUSA_ARCH__": None,
    "__MUSACC__": None,
    "__CUDA_ARCH__": None,
    "__HIP_DEVICE_COMPILE__": None,
}

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x10b2_inline_gdn_mixed45_v1"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)

SHFL_RE = re.compile(r"\b__shfl(?:_xor|_down|_up)?(?:_sync)?\s*\(")
BALLOT_RE = re.compile(r"\b__(?:ballot|any|all)(?:_sync)?\s*\(")
ATOMIC_RE = re.compile(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(")
BARE_EXP_RE = re.compile(r"(?<![A-Za-z0-9_:])(?:__expf|expf)\s*\(")
BARE_LOG_RE = re.compile(r"(?<![A-Za-z0-9_:])(?:__logf|logf)\s*\(")
BARE_RSQRT_RE = re.compile(r"(?<![A-Za-z0-9_:])(?:__rsqrtf|rsqrtf)\s*\(")
MUSA_INTRINSIC_RE = re.compile(r"\b__musa_[A-Za-z0-9_]+\b")
PLUS_R_RE = re.compile(r'"\s*\+R\s*"')


# =============================================================================
# Section 1: Comment Stripping, 3-View Preprocessing, AST Extraction & Build
# =============================================================================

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


def _eval_pp_expr(expr: str, macros: Dict[str, Optional[int]]) -> bool:
    s = strip_comments(expr).strip()
    s = re.sub(
        r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)\b",
        lambda m: "1" if macros.get(m.group(1) or m.group(2)) is not None else "0",
        s,
    )
    s = re.sub(
        r"\b([A-Za-z_]\w*)\b",
        lambda m: m.group(0) if m.group(0) in ("and", "or", "not") else str(macros.get(m.group(1)) or 0),
        s,
    )
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_view(src: str, macros: Dict[str, Optional[int]]) -> str:
    out: List[str] = []
    # stack entries: [parent_active, branch_taken, cur_active]
    stack: List[List[bool]] = []
    for line in src.splitlines(keepends=True):
        st = line.lstrip()
        if st.startswith("#"):
            parent = stack[-1][2] if stack else True
            if (m := re.match(r"#\s*ifdef\s+([A-Za-z_]\w*)", st)):
                c = macros.get(m.group(1)) is not None
                stack.append([parent, parent and c, parent and c])
                out.append("\n")
                continue
            if (m := re.match(r"#\s*ifndef\s+([A-Za-z_]\w*)", st)):
                c = macros.get(m.group(1)) is None
                stack.append([parent, parent and c, parent and c])
                out.append("\n")
                continue
            if (m := re.match(r"#\s*if\b(.*)$", st)):
                c = _eval_pp_expr(m.group(1), macros)
                stack.append([parent, parent and c, parent and c])
                out.append("\n")
                continue
            if (m := re.match(r"#\s*elif\b(.*)$", st)) and stack:
                p, taken, _ = stack[-1]
                c = (not taken) and _eval_pp_expr(m.group(1), macros)
                stack[-1] = [p, taken or (p and c), p and c]
                out.append("\n")
                continue
            if re.match(r"#\s*else\b", st) and stack:
                p, taken, _ = stack[-1]
                stack[-1] = [p, True, p and (not taken)]
                out.append("\n")
                continue
            if re.match(r"#\s*endif\b", st) and stack:
                stack.pop()
                out.append("\n")
                continue
        out.append(line if (not stack or stack[-1][2]) else "\n")
    return "".join(out)


def find_matching_delim(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth, i, n = 0, open_idx, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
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
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function(src: str, name: str, require_global: bool = False) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        p_open = m.end() - 1
        p_close = find_matching_delim(src, p_open, "(", ")")
        if p_close < 0:
            continue
        m_brace = re.match(r"\s*(?:noexcept\s*)?(?:const\s*)?\{", src[p_close + 1 :])
        if not m_brace:
            continue
        b_open = p_close + 1 + m_brace.end() - 1
        b_close = find_matching_delim(src, b_open, "{", "}")
        if b_close < 0:
            continue
        scan_start = max(0, m.start() - 520)
        prefix = src[scan_start : m.start()]
        cut = max(prefix.rfind(";"), prefix.rfind("}"))
        decl_start = scan_start + (cut + 1 if cut >= 0 else 0)
        while decl_start < m.start() and src[decl_start] in " \t\r\n":
            decl_start += 1
        pre_name = src[decl_start : m.start()].strip()
        if not pre_name or pre_name.endswith(("=", "return", "if", "else", "for", "while")):
            continue
        if require_global and "__global__" not in pre_name:
            continue
        return src[decl_start : b_close + 1]
    return None


def extract_body_only(fn_def: str) -> str:
    p_open = fn_def.find("(")
    p_close = find_matching_delim(fn_def, p_open, "(", ")")
    b_open = fn_def.find("{", p_close + 1)
    return fn_def[b_open + 1 : -1]


def index_local_functions(src: str) -> Dict[str, str]:
    funcs: Dict[str, str] = {}
    pat = re.compile(
        r"(?:template\s*<[^>{;]+>\s*)?(?:(?:__device__|__host__|__global__|__forceinline__|static|inline)\s+)+"
        r"(?:__launch_bounds__\s*\([^)]*\)\s*)?[\w:*&<>\s]+?\b([A-Za-z_]\w*)\s*\("
    )
    for m in pat.finditer(src):
        fn = m.group(1)
        if fn in ("if", "for", "while", "switch", "return", "sizeof", "alignas", "static_assert") or fn in funcs:
            continue
        defn = extract_function(src, fn)
        if defn:
            funcs[fn] = defn
    return funcs


def collect_transitive_callees(root_name: str, root_body: str, fn_map: Dict[str, str]) -> List[Tuple[str, str]]:
    visited = {root_name}
    queue = [root_body]
    out: List[Tuple[str, str]] = []
    call_re = re.compile(r"\b([A-Za-z_]\w*)\s*(?:<[^;{}()]*>)?\s*\(")
    while queue:
        cur = queue.pop(0)
        for m in call_re.finditer(cur):
            callee = m.group(1)
            if callee in visited or callee not in fn_map:
                continue
            visited.add(callee)
            body = fn_map[callee]
            out.append((callee, body))
            queue.append(body)
    return out


def find_local_stack_arrays(fn_def: str) -> List[str]:
    body = extract_body_only(fn_def)
    clean, i, n = [], 0, len(body)
    while i < n:
        m = re.search(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+", body[i:])
        if not m:
            clean.append(body[i:])
            break
        clean.append(body[i : i + m.start()])
        j, brace = i + m.end(), 0
        while j < n:
            if body[j] == "{":
                brace += 1
            elif body[j] == "}":
                brace -= 1
            elif body[j] == ";" and brace == 0:
                j += 1
                break
            j += 1
        i = j
    txt = "".join(clean)
    pat = re.compile(
        r"(?m)^\s*(?!static\b|constexpr\b|const\s+constexpr\b|extern\b|typedef\b|using\b)"
        r"(?:(?:const|volatile|unsigned|signed|long|short)\s+)*"
        r"(?:float|double|int|int8_t|int16_t|int32_t|int64_t|uint8_t|uint16_t|uint32_t|uint64_t|"
        r"size_t|char|bool|float2|float4|uint2|uint4|__half|__half2)\s+"
        r"([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]"
    )
    return [f"{m.group(1)}[{m.group(2).strip()}]" for m in pat.finditer(txt)]


def extract_shared_decls(fn_def: str) -> List[str]:
    body = extract_body_only(fn_def)
    decls, i, n = [], 0, len(body)
    while i < n:
        m = re.search(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+", body[i:])
        if not m:
            break
        j, brace, end_semi = i + m.end(), 0, -1
        while j < n:
            if body[j] == "{":
                brace += 1
            elif body[j] == "}":
                brace -= 1
            elif body[j] == ";" and brace == 0:
                end_semi = j
                break
            j += 1
        assert end_semi > 0, "Unclosed __shared__ declaration"
        decl = body[i + m.end() : end_semi + 1].strip()
        am = re.search(r"alignas\s*\([^)]*\)", body[i + m.start() : i + m.end()])
        if am:
            decl = f"{am.group(0)} {decl}"
        decls.append(decl)
        i = end_semi + 1
    return decls


def compile_cached_cpp(cpp_src: str, tag: str, extra_flags: Sequence[str] = ()) -> pathlib.Path:
    h = hashlib.sha256((cpp_src + "|" + " ".join(extra_flags)).encode("utf-8")).hexdigest()[:16]
    exe = BUILD_CACHE / f"{tag}_{h}"
    if exe.exists():
        return exe
    src_path = BUILD_CACHE / f"{tag}_{h}.cpp"
    tmp_exe = BUILD_CACHE / f"{tag}_{h}.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp_src = BUILD_CACHE / f"{tag}_{h}.{os.getpid()}.{threading.get_ident()}.cpp"
    tmp_src.write_text(cpp_src, encoding="utf-8")
    os.replace(tmp_src, src_path)
    cmd = [
        "g++", "-O2", "-std=c++20", "-ffp-contract=off",
        f"-I{MUSA_COMPAT_INC}", *extra_flags,
        str(src_path), "-o", str(tmp_exe), "-lm",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(f"g++ compile failed for {tag} ({src_path}):\n{res.stderr[:4000]}")
    os.replace(tmp_exe, exe)
    return exe


def measure_smem_bytes_gpp(decls: Sequence[str], static_asserts: Sequence[str], tag: str) -> int:
    """Measure exact raw SMEM byte total via real g++ sizeof() over extracted __shared__ declarations."""
    names: List[str] = []
    renamed_decls: List[str] = []
    for idx, d in enumerate(decls):
        m = re.search(r"\b([A-Za-z_]\w*)\s*(?:\[[^\]]*\])*\s*;\s*$", d)
        assert m, f"Cannot parse __shared__ var name from: {d}"
        vname = m.group(1)
        if vname in names:
            vnew = f"{vname}_{idx}"
            d = d[: m.start(1)] + vnew + d[m.end(1) :]
            vname = vnew
        names.append(vname)
        renamed_decls.append(d)
    sum_expr = " + ".join(f"sizeof({nm})" for nm in names) if names else "0u"
    sa_block = "\n    ".join(static_asserts)
    cpp = f"""
#include <cstddef>
#include <cstdint>
#include <cstdio>
struct alignas(16) uint4 {{ uint32_t x, y, z, w; }};
struct alignas(16) float4 {{ float x, y, z, w; }};
int main() {{
    {chr(10).join("    " + x for x in renamed_decls)}
    {sa_block}
    std::printf("%zu\\n", size_t({sum_expr}));
    return 0;
}}
"""
    exe = compile_cached_cpp(cpp, tag)
    p = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    return int(p.stdout.strip())


def extract_smem_static_asserts(fn_def: str) -> List[str]:
    body = extract_body_only(fn_def)
    out: List[str] = []
    for m in re.finditer(r"static_assert\s*\(", body):
        close = find_matching_delim(body, m.end() - 1, "(", ")")
        if close < 0:
            continue
        semi = body.find(";", close)
        if semi < 0:
            continue
        stmt = body[m.start() : semi + 1]
        if "sizeof(" in stmt:
            out.append(stmt)
    return out


# =============================================================================
# Section 2: R1 Three-View Static, SMEM, Zero-Shfl, SFU, Reg-Budget & Legacy Audit
# =============================================================================

def audit_r1_x10b2_static(hpp_raw: str, hip_raw: str, seams_raw: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    hpp_musa = strip_comments(preprocess_view(hpp_raw, MUSA_DEV_MACROS))
    hip_dev = strip_comments(preprocess_view(hip_raw, MUSA_DEV_MACROS))
    hip_host = strip_comments(preprocess_view(hip_raw, MUSA_HOST_MACROS))
    hip_non = strip_comments(preprocess_view(hip_raw, NON_MUSA_MACROS))
    seams_dev = strip_comments(preprocess_view(seams_raw, MUSA_DEV_MACROS))

    # 1. Header declaration & host wiring
    if not re.search(r"\bbool\s+imma_mixed2_u4u8_inline_gdn_conv_seqs4\s*\(", hpp_musa):
        errs.append(("R1_HPP_INLINE_SEQS4_MISSING", "imma_repack.hpp missing imma_mixed2_u4u8_inline_gdn_conv_seqs4"))

    env_fn = extract_function(hip_dev, "imma_musa_gdn_inline_0shfl_mode")
    if env_fn is None:
        errs.append(("R1_ENV_FN_MISSING", "missing imma_musa_gdn_inline_0shfl_mode()"))
    else:
        if f'"{ENV_INLINE_0SHFL}"' not in env_fn:
            errs.append(("R1_ENV_NAME_MISSING", f"imma_musa_gdn_inline_0shfl_mode must read {ENV_INLINE_0SHFL}"))
        if "std::abort()" not in env_fn and "abort()" not in env_fn:
            errs.append(("R1_ENV_NOT_FAIL_CLOSED", "imma_musa_gdn_inline_0shfl_mode must std::abort() on invalid value"))

    # 2. Dispatcher & seams.cpp wiring checks
    r2_disp = extract_function(hip_dev, "imma_mixed2_gdn_conv_gates_r2")
    if r2_disp is None:
        errs.append(("R1_R2_DISP_MISSING", "missing imma_mixed2_gdn_conv_gates_r2"))
    else:
        if K_GDN_R2 not in r2_disp:
            errs.append(("R1_R2_DISP_MISSING_0SHFL", f"imma_mixed2_gdn_conv_gates_r2 missing {K_GDN_R2}"))
        if not re.search(rf"{K_GDN_R2}\s*<<<\s*unsigned\s*\(\s*nb_wqkv\s*\)\s*,\s*256", r2_disp):
            errs.append(("R1_R2_GRID_NOT_NB_WQKV", f"{K_GDN_R2} must launch with exact grid unsigned(nb_wqkv), 256"))

    seqs4_disp = extract_function(hip_dev, "imma_mixed2_u4u8_inline_gdn_conv_seqs4")
    if seqs4_disp is None:
        errs.append(("R1_SEQS4_HOST_MISSING", "missing imma_mixed2_u4u8_inline_gdn_conv_seqs4"))
    else:
        if "imma_musa_gdn_inline_0shfl_mode() < 2" not in re.sub(r"\s+", " ", seqs4_disp):
            errs.append(("R1_SEQS4_MODE_GATE_WRONG", "imma_mixed2_u4u8_inline_gdn_conv_seqs4 must require mode >= 2"))
        if not re.search(rf"{K_GDN_SEQS4}\s*<<<\s*unsigned\s*\(\s*nb_wqkv\s*\)\s*,\s*256", seqs4_disp):
            errs.append(("R1_SEQS4_GRID_NOT_NB_WQKV", f"{K_GDN_SEQS4} must launch with exact grid unsigned(nb_wqkv), 256"))

    seams_seqs4 = extract_function(seams_dev, "herd_imma_gdn_mixed2_conv_gates_seqs4")
    if seams_seqs4 is None:
        errs.append(("R1_SEAMS_SEQS4_MISSING", "seams.cpp missing herd_imma_gdn_mixed2_conv_gates_seqs4"))
    else:
        if not re.search(r"rows\s*<=\s*4\s*&&\s*gm::imma_mixed2_u4u8_inline_gdn_conv_seqs4\s*\(", seams_seqs4):
            errs.append(("R1_SEAMS_SEQS4_ROWS4_GUARD_MISSING", "seams.cpp must gate inline seqs4 behind rows <= 4"))
        if "gm::imma_mixed2_u4u8_prequant_gdn_conv_seqs4" not in seams_seqs4:
            errs.append(("R1_SEAMS_SEQS4_PREQ_FALLBACK_MISSING", "seams.cpp must keep prequant seqs4 fallback"))

    # 3. Legacy preservation (router_shgate_inline_rN still uses r2_half0 / r4_qtr0 untouched; prequant untouched)
    for leg_fn in (
        "inline_quant_fp32_2048_r2_half0",
        "inline_quant_fp32_2048_r4_qtr0",
        "exec_c64_fw256_tile_2048_r2_2pass",
        "exec_c64_fw256_tile_2048_r4_4pass",
        K_GDN_R2_REF,
        K_GDN_SEQS4_REF,
    ):
        if extract_function(hip_dev, leg_fn) is None:
            errs.append(("R1_LEGACY_MISSING", f"legacy symbol `{leg_fn}` must remain intact"))
    router_rN = extract_function(hip_dev, "imma_u8_router_shgate_inline_rN_kernel", require_global=True)
    if router_rN is None or "inline_quant_fp32_2048_r2_half0" not in router_rN or "inline_quant_fp32_2048_r4_qtr0" not in router_rN:
        errs.append(("R1_ROUTER_LEGACY_BROKEN", "32-CTA router_shgate_inline_rN must retain r2_half0/r4_qtr0"))

    # 4. Target kernels & helpers: transitive 0-shfl/0-ballot/0-atomic/0-stack, SFU, SMEM, 3-view isolation
    hip_funcs = index_local_functions(hip_dev)
    target_kernels = (
        (K_GDN_R2, True, ("herd::musa_math::sigmoidf_fast", "herd::musa_math::expf_fast", "herd::musa_math::softplusf_fast")),
        (K_GDN_SEQS4, True, ("herd::musa_math::sigmoidf_fast", "herd::musa_math::expf_fast", "herd::musa_math::softplusf_fast")),
        (K_MIXED4, False, ()),
        (K_MIXED5, False, ()),
    )

    for kname, require_sfu, sfu_syms in target_kernels:
        kdev = extract_function(hip_dev, kname, require_global=True)
        if kdev is None:
            errs.append(("R1_KERNEL_MISSING", f"{kname} missing"))
            continue
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", kdev):
            errs.append(("R1_LAUNCH_BOUNDS", f"{kname} must declare __launch_bounds__(256, 4)"))

        callees = collect_transitive_callees(kname, kdev, hip_funcs)
        for fn, body in [(kname, kdev)] + callees:
            if SHFL_RE.search(body):
                errs.append(("R1_SHFL_FORBIDDEN", f"{kname} (via {fn}) contains forbidden __shfl*"))
            if BALLOT_RE.search(body):
                errs.append(("R1_BALLOT_FORBIDDEN", f"{kname} (via {fn}) contains forbidden ballot/any/all"))
            if ATOMIC_RE.search(body):
                errs.append(("R1_ATOMIC_FORBIDDEN", f"{kname} (via {fn}) contains forbidden atomic*()"))
            if (larr := find_local_stack_arrays(body)):
                errs.append(("R1_LOCAL_STACK_ARRAY", f"{kname} (via {fn}) local stack arrays: {larr}"))

        if require_sfu:
            if BARE_EXP_RE.search(kdev) or BARE_LOG_RE.search(kdev) or BARE_RSQRT_RE.search(kdev):
                errs.append(("R1_SLOW_SFU_FORBIDDEN", f"{kname} calls bare expf/logf/rsqrtf under __MUSA_ARCH__=210"))
            for sym in sfu_syms:
                if sym not in kdev:
                    errs.append(("R1_SFU_HELPER_MISSING", f"{kname} missing {sym}"))
            if "pack4_u8_from_f4" not in kdev:
                errs.append(("R1_PACK4_MISSING", f"{kname} missing pack4_u8_from_f4"))
            if "imma_reduce4_u32_pair_smem" not in kdev:
                errs.append(("R1_PAIR_SMEM_MISSING", f"{kname} missing imma_reduce4_u32_pair_smem"))

        # Check mixed4/mixed5 strictly wire 0shfl r2 & r4 helpers (and never legacy r2_half0 / r4_qtr0)
        if kname in (K_MIXED4, K_MIXED5):
            for req_h in (H_Q_0SHFL_R2, H_E_0SHFL_R2, H_Q_0SHFL_R4, H_E_0SHFL_R4):
                if req_h not in kdev:
                    errs.append(("R1_MIXED45_MISSING_0SHFL_HELPER", f"{kname} missing {req_h}"))
            for bad_h in ("inline_quant_fp32_2048_r2_half0", "inline_quant_fp32_2048_r4_qtr0",
                          "exec_c64_fw256_tile_2048_r2_2pass", "exec_c64_fw256_tile_2048_r4_4pass"):
                if bad_h in kdev:
                    errs.append(("R1_MIXED45_LEGACY_SHFL_HELPER", f"{kname} still calls legacy shfl helper {bad_h}"))

        # Non-device views must never leak __musa_*, "+R", or herd::musa_math:: SFU intrinsics
        for view_tag, vsrc in (("host", hip_host), ("non_musa", hip_non)):
            kv = extract_function(vsrc, kname, require_global=True)
            if kv is None:
                continue
            if MUSA_INTRINSIC_RE.search(kv):
                errs.append(("R1_VIEW_MUSA_INTRINSIC_LEAK", f"{kname} leaks __musa_* in {view_tag} view"))
            if PLUS_R_RE.search(kv):
                errs.append(("R1_VIEW_PLUS_R_LEAK", f"{kname} leaks +R asm constraint in {view_tag} view"))
            if "herd::musa_math::" in kv:
                errs.append(("R1_VIEW_MUSA_MATH_LEAK", f"{kname} leaks herd::musa_math:: in {view_tag} view"))

        # Exact g++ sizeof() SMEM measurement (including active callee __shared__ declarations!)
        if kname in (K_GDN_R2, K_GDN_SEQS4):
            decls = list(extract_shared_decls(kdev))
            for _, cb in callees:
                decls.extend(extract_shared_decls(cb))
            sa_list = extract_smem_static_asserts(kdev)
            if not sa_list:
                errs.append(("R1_SMEM_STATIC_ASSERT_MISSING", f"{kname} missing sizeof static_assert"))
            try:
                sb = measure_smem_bytes_gpp(decls, sa_list, tag=f"smem_{kname}")
                if sb > SMEM_BUDGET_MAX_B or sb >= SMEM_CLIFF_B:
                    errs.append(("R1_SMEM_EXCEEDED", f"{kname} SMEM {sb} B > {SMEM_BUDGET_MAX_B} B (cliff {SMEM_CLIFF_B} B)"))
            except AssertionError as exc:
                errs.append(("R1_SMEM_PROBE_FAILED", f"{kname}: {exc}"))
        else:
            for branch_tag, q_name in (("R2", H_Q_0SHFL_R2), ("R4", H_Q_0SHFL_R4)):
                decls = list(extract_shared_decls(kdev))
                q_def = hip_funcs.get(q_name, "")
                decls.extend(extract_shared_decls(q_def))
                try:
                    sb = measure_smem_bytes_gpp(decls, (), tag=f"smem_{kname}_{branch_tag}")
                    if sb > SMEM_MIXED45_MAX_B or sb >= SMEM_CLIFF_B:
                        errs.append(("R1_SMEM_EXCEEDED", f"{kname}<{branch_tag}> SMEM {sb} B > {SMEM_MIXED45_MAX_B} B"))
                except AssertionError as exc:
                    errs.append(("R1_SMEM_PROBE_FAILED", f"{kname}<{branch_tag}>: {exc}"))

    # 5. Guard 64-VGPR 2-wave cliff in seqs4_192_0shfl_r4: <= 2 per-thread lsum registers
    seqs4_k = extract_function(hip_dev, K_GDN_SEQS4, require_global=True)
    if seqs4_k is not None:
        lsum_vars: List[str] = []
        for m in re.finditer(r"\buint32_t\s+([^;]*\blsum\w*[^;]*);", extract_body_only(seqs4_k)):
            lsum_vars.extend(re.findall(r"\b(lsum\w*)\b", m.group(1)))
        if len(lsum_vars) == 0 or len(lsum_vars) > 2:
            errs.append(("R1_SEQS4_LSUM_REG_BUDGET", f"{K_GDN_SEQS4} must use <=2 lsum registers/thread, got {lsum_vars}"))

    return errs


# =============================================================================
# Section 3: 256-Fiber Byte-Granular SMEM Race Detector + SFU Emu + MMU Guards
# =============================================================================

FIBER_RUNTIME_CPP = r'''
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <type_traits>
#include <ucontext.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__ __restrict

// Simulate MTT S80 (__MUSA_ARCH__ == 210) SFU intrinsics with live counters so tests
// execute the ACTUAL #if defined(__MUSA_ARCH__) branches and prove SFU usage + 0-ULP!
#define __MUSA_ARCH__ 210
static uint64_t g_sfu_exp2_calls = 0;
static uint64_t g_sfu_log_calls = 0;
static uint64_t g_sfu_rcp_calls = 0;
static inline float __musa_exp2_f(float x) { ++g_sfu_exp2_calls; return std::exp2(x); }
static inline float __musa_fast_log_f(float x) { ++g_sfu_log_calls; return std::log(x); }
static inline float __musa_rcp_rn_f(float x) { ++g_sfu_rcp_calls; return 1.0f / x; }
static inline float __musa_rsqrt_rn_f(float x) { return 1.0f / std::sqrt(x); }
static inline float __musa_sqrt_f(float x) { return std::sqrt(x); }

#include "herd_musa_fast_math.cuh"

using ::expf;
using ::fabsf;
using ::fmaf;
using ::fmaxf;
using ::fminf;
using ::logf;
using ::sqrtf;
using std::max;
using std::min;

static inline uint32_t __float_as_uint(float f) { uint32_t u = 0u; std::memcpy(&u, &f, 4); return u; }
static inline float __uint_as_float(uint32_t u) { float f = 0.0f; std::memcpy(&f, &u, 4); return f; }
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline int __float2int_rn(float x) { return int(std::nearbyint(x)); }
static inline unsigned int __popc(unsigned int x) { return unsigned(__builtin_popcount(x)); }

struct alignas(8) uint2 { uint32_t x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

// Strictly unsigned __dp4a (MUSA mp_21 forbids signed __dp4a).
static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t acc = c;
    for (int i = 0; i < 4; ++i) acc += ((a >> (8 * i)) & 0xFFu) * ((b >> (8 * i)) & 0xFFu);
    return acc;
}

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
static dim3 blockIdx{0, 0, 0}, threadIdx{0, 0, 0};

static void require(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }

// Hardware-guarded mmap buffer with trailing PROT_NONE pages and optional PROT_READ lock.
struct GuardedMmapBuf {
    void* base = nullptr;
    size_t total_map = 0;
    size_t rw_bytes = 0;
    size_t payload_bytes = 0;
    uint8_t* ptr = nullptr;

    GuardedMmapBuf() = default;
    GuardedMmapBuf(const GuardedMmapBuf&) = delete;
    GuardedMmapBuf& operator=(const GuardedMmapBuf&) = delete;
    GuardedMmapBuf(GuardedMmapBuf&& o) noexcept
        : base(o.base), total_map(o.total_map), rw_bytes(o.rw_bytes), payload_bytes(o.payload_bytes), ptr(o.ptr) {
        o.base = nullptr; o.ptr = nullptr;
    }
    ~GuardedMmapBuf() { release(); }

    void release() {
        if (base) {
            munmap(base, total_map);
            base = nullptr;
            ptr = nullptr;
        }
    }

    void alloc_tail_guarded(size_t bytes, size_t align_req = 16u, size_t guard_pages = 8u) {
        release();
        const size_t ps = size_t(sysconf(_SC_PAGESIZE));
        const size_t padded = (bytes + align_req - 1u) & ~(align_req - 1u);
        rw_bytes = ((padded + ps - 1u) / ps) * ps;
        if (rw_bytes == 0u) rw_bytes = ps;
        const size_t guard_bytes = guard_pages * ps;
        total_map = rw_bytes + guard_bytes;
        void* p = mmap(nullptr, total_map, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        require(p != MAP_FAILED, "mmap failed");
        require(mprotect(static_cast<uint8_t*>(p) + rw_bytes, guard_bytes, PROT_NONE) == 0, "mprotect PROT_NONE failed");
        base = p;
        payload_bytes = bytes;
        const size_t off = (rw_bytes - padded) & ~(align_req - 1u);
        ptr = static_cast<uint8_t*>(p) + off;
    }

    void set_readonly(bool ro) {
        if (!base) return;
        require(mprotect(base, rw_bytes, ro ? PROT_READ : (PROT_READ | PROT_WRITE)) == 0, "mprotect toggle failed");
    }
};

constexpr int kThreads = 256;
constexpr int kWarpSize = 32;
constexpr int kWarps = kThreads / kWarpSize;

enum class Phase { ready, barrier, shuffle, done };
struct Lane {
    ucontext_t ctx{};
    alignas(std::max_align_t) char stack[32768];
    Phase phase = Phase::ready;
    uint32_t sent = 0, recv = 0;
    int key = 0;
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
            if (((i == word) ? (mask[i] & ~bit) : mask[i]) != 0u) return true;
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
            if (r_epoch[b] != epoch) { r_epoch[b] = epoch; r_mask[b] = {0, 0, 0, 0}; }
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
                os << "SMEM_WAR_RACE(" << label << "[" << b << "] epoch=" << epoch << " writer=" << tid << ")";
                throw std::runtime_error(os.str());
            }
            data[b] = tmp[k];
            init[b] = 1u;
            w_epoch[b] = epoch;
            w_tid[b] = int16_t(tid);
        }
    }
};

struct CtaRuntime {
    std::array<Lane, kThreads> lanes;
    ucontext_t host{};
    std::function<void()> step;
    std::exception_ptr error;
    int epoch = 0;
    int barrier_count = 0;
    int sched_mode = 0; // 0=rotating, 1=strict-reverse, 2=forward
    std::unordered_map<std::string, ByteArena> arenas;
    void reset_all() { epoch = 0; barrier_count = 0; arenas.clear(); }
    ByteArena* named_slot(const char* lbl, int nbytes) {
        auto it = arenas.find(lbl);
        if (it == arenas.end()) {
            ByteArena& a = arenas[lbl];
            a.reset(lbl, nbytes);
            return &a;
        }
        return &it->second;
    }
};
static CtaRuntime g_cta_storage;
static CtaRuntime* cta = &g_cta_storage;

template <typename T> struct BPtr;
template <typename T> struct BRef {
    ByteArena* arena; int byte_off; int logical_end_bytes;
    operator T() const {
        if (byte_off < 0 || byte_off + int(sizeof(T)) > logical_end_bytes)
            throw std::runtime_error("SMEM_LOGICAL_OOB_READ(" + arena->label + ")");
        return arena->read_at<T>(byte_off, int(threadIdx.x), cta->epoch);
    }
    BRef& operator=(T v) {
        if (byte_off < 0 || byte_off + int(sizeof(T)) > logical_end_bytes)
            throw std::runtime_error("SMEM_LOGICAL_OOB_WRITE(" + arena->label + ")");
        arena->write_at<T>(byte_off, v, int(threadIdx.x), cta->epoch);
        return *this;
    }
    BRef& operator=(const BRef& rhs) { return (*this = T(rhs)); }
    BRef& operator+=(T v) { return (*this = T(*this) + v); }
    BPtr<T> operator&() const;
};
template <typename T> struct BPtr {
    ByteArena* arena; int byte_off; int logical_end_bytes;
    BPtr operator+(int d) const { return {arena, byte_off + d * int(sizeof(T)), logical_end_bytes}; }
    BPtr operator+(size_t d) const { return {arena, byte_off + int(d) * int(sizeof(T)), logical_end_bytes}; }
    BRef<T> operator[](int d) const { return {arena, byte_off + d * int(sizeof(T)), logical_end_bytes}; }
    BRef<T> operator[](size_t d) const { return {arena, byte_off + int(d) * int(sizeof(T)), logical_end_bytes}; }
    BRef<T> operator*() const { return {arena, byte_off, logical_end_bytes}; }
};
template <typename T> BPtr<T> BRef<T>::operator&() const { return {arena, byte_off, logical_end_bytes}; }

template <typename T, int N> struct TrackedSmem1D {
    ByteArena* arena; int base_bytes;
    TrackedSmem1D(ByteArena* a, int b = 0) : arena(a), base_bytes(b) {}
    BRef<T> operator[](int i) const { return {arena, base_bytes + i * int(sizeof(T)), base_bytes + N * int(sizeof(T))}; }
    BRef<T> operator[](size_t i) const { return {arena, base_bytes + int(i) * int(sizeof(T)), base_bytes + N * int(sizeof(T))}; }
    operator BPtr<T>() const { return {arena, base_bytes, base_bytes + N * int(sizeof(T))}; }
    BPtr<T> operator+(int d) const { return {arena, base_bytes + d * int(sizeof(T)), base_bytes + N * int(sizeof(T))}; }
    BPtr<T> operator+(size_t d) const { return {arena, base_bytes + int(d) * int(sizeof(T)), base_bytes + N * int(sizeof(T))}; }
};
template <typename T, int M, int N> struct TrackedSmem2D {
    ByteArena* arena; int base_bytes;
    TrackedSmem2D(ByteArena* a, int b = 0) : arena(a), base_bytes(b) {}
    TrackedSmem1D<T, N> operator[](int r) const {
        if (r < 0 || r >= M) throw std::runtime_error("SMEM_2D_ROW_OOB(" + arena->label + ")");
        return TrackedSmem1D<T, N>(arena, base_bytes + r * N * int(sizeof(T)));
    }
};
template <typename DstPtr, typename Src>
static inline auto smem_ptr_cast(Src p) {
    using BaseDst = std::remove_const_t<std::remove_pointer_t<DstPtr>>;
    if constexpr (std::is_pointer_v<Src>) return reinterpret_cast<DstPtr>(p);
    else return BPtr<BaseDst>{p.arena, p.byte_off, p.logical_end_bytes};
}
template <typename DstPtr, typename T, int N>
static inline auto smem_ptr_cast(const TrackedSmem1D<T, N>& arr) {
    using BaseDst = std::remove_const_t<std::remove_pointer_t<DstPtr>>;
    return BPtr<BaseDst>{arr.arena, arr.base_bytes, arr.base_bytes + N * int(sizeof(T))};
}

static void suspend(Phase p, int key) {
    auto& l = cta->lanes[threadIdx.x];
    l.phase = p;
    l.key = key;
    require(swapcontext(&l.ctx, &cta->host) == 0, "swapcontext failed");
}
#define __syncthreads() suspend(Phase::barrier, __LINE__)

static void lane_entry() {
    try { cta->step(); } catch (...) { cta->error = std::current_exception(); }
    cta->lanes[threadIdx.x].phase = Phase::done;
}

static int execute_cta(dim3 bx, std::function<void()> fn) {
    blockIdx = bx;
    cta->reset_all();
    cta->error = {};
    cta->step = std::move(fn);
    for (int i = 0; i < kThreads; ++i) {
        auto& l = cta->lanes[i];
        require(getcontext(&l.ctx) == 0, "getcontext failed");
        l.phase = Phase::ready;
        l.ctx.uc_stack.ss_sp = l.stack;
        l.ctx.uc_stack.ss_size = sizeof(l.stack);
        l.ctx.uc_link = &cta->host;
        makecontext(&l.ctx, lane_entry, 0);
    }
    static constexpr int kOrders[4][kWarps] = {
        {7, 6, 5, 4, 3, 2, 1, 0},
        {1, 3, 5, 7, 0, 2, 4, 6},
        {0, 7, 1, 6, 2, 5, 3, 4},
        {3, 4, 2, 5, 1, 6, 0, 7},
    };
    static constexpr int kRevOrder[kWarps] = {7, 6, 5, 4, 3, 2, 1, 0};
    static constexpr int kFwdOrder[kWarps] = {0, 1, 2, 3, 4, 5, 6, 7};
    for (;;) {
        bool progressed = false;
        const int* order = (cta->sched_mode == 1) ? kRevOrder
                         : (cta->sched_mode == 2) ? kFwdOrder
                                                  : kOrders[cta->epoch & 3];
        for (int wi = 0; wi < kWarps; ++wi) {
            const int w = order[wi];
            auto* lanes = cta->lanes.data() + w * kWarpSize;
            bool warp_ran = false;
            for (;;) {
                bool stepped = false;
                for (int li = 0; li < kWarpSize; ++li) {
                    const int l = (cta->sched_mode == 1) ? (kWarpSize - 1 - li) : li;
                    if (lanes[l].phase != Phase::ready) continue;
                    threadIdx.x = unsigned(w * kWarpSize + l);
                    require(swapcontext(&cta->host, &lanes[l].ctx) == 0, "swapcontext resume failed");
                    if (cta->error) std::rethrow_exception(cta->error);
                    stepped = true;
                    warp_ran = true;
                }
                if (!stepped) break;
            }
            if (warp_ran) progressed = true;
        }
        if (progressed) continue;
        bool all_done = true;
        for (const auto& l : cta->lanes) if (l.phase != Phase::done) { all_done = false; break; }
        if (all_done) return cta->barrier_count;
        const int key = cta->lanes[0].key;
        for (auto& l : cta->lanes) {
            require(l.phase == Phase::barrier && l.key == key, "DIVERGENT_BARRIER");
            l.phase = Phase::ready;
        }
        ++cta->epoch;
        ++cta->barrier_count;
    }
}

template <typename P> static inline uint32_t imma_tree32_sum_u(P p) {
    uint32_t s = 0u;
    for (int i = 0; i < 32; ++i) s += uint32_t(p[i]);
    return s;
}
template <typename P> static inline void imma_reduce4_u32_pair_smem(unsigned int& a, unsigned int& b, P s512) {
    const int tid = int(threadIdx.x);
    s512[tid] = a; s512[256 + tid] = b;
    __syncthreads();
    if ((tid & 3) == 0) {
        a = (uint32_t(s512[tid]) + uint32_t(s512[tid + 1])) + (uint32_t(s512[tid + 2]) + uint32_t(s512[tid + 3]));
        const int o = 256 + tid;
        b = (uint32_t(s512[o]) + uint32_t(s512[o + 1])) + (uint32_t(s512[o + 2]) + uint32_t(s512[o + 3]));
    }
    __syncthreads();
}
static inline uint32_t pack4_u8_from_f4(float4 v, float inv, uint32_t& lsum) {
    if (!std::isfinite(inv) || !std::isfinite(v.x * inv) || !std::isfinite(v.y * inv) ||
        !std::isfinite(v.z * inv) || !std::isfinite(v.w * inv)) {
        throw std::runtime_error("FP_NAN_OR_INF_IN_PACK4_U8");
    }
    int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
    int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
    int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
    const uint32_t u0 = uint32_t(q0 + 128), u1 = uint32_t(q1 + 128), u2 = uint32_t(q2 + 128), u3 = uint32_t(q3 + 128);
    lsum += u0 + u1 + u2 + u3;
    return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
}

struct ImmaGdnSeqConv4 {
    int n_seq = 0;
    int first0 = 0, rows0 = 0;
    int first1 = 0, rows1 = 0;
    int first2 = 0, rows2 = 0;
    int first3 = 0, rows3 = 0;
    float* past0 = nullptr; float* snap0 = nullptr;
    float* past1 = nullptr; float* snap1 = nullptr;
    float* past2 = nullptr; float* snap2 = nullptr;
    float* past3 = nullptr; float* snap3 = nullptr;
    const uint8_t* d_parity = nullptr;
};

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * float(double(next() >> 11) * (1.0 / double(1ULL << 53)));
    }
};

static inline size_t align16(size_t n) { return (n + 15u) & ~size_t(15u); }

// Bit-exact reference CompactX quantizer matching fast_quant_compact_u8_kernel(n_in=2048).
static void ref_quant_compact_u8_2048(const float* x, int rows,
                                      std::vector<uint32_t>& x_u32,
                                      std::vector<float>& x_scales,
                                      std::vector<uint32_t>& x_sums) {
    x_u32.assign(size_t(rows) * 512u, 0x80808080u);
    x_scales.assign(size_t(rows), 0.0f);
    x_sums.assign(size_t(rows), 0u);
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + size_t(r) * 2048u;
        float amax = 0.0f;
        for (int k = 0; k < 2048; ++k) amax = fmaxf(amax, fabsf(xr[k]));
        const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        x_scales[r] = sc;
        uint32_t sum = 0u;
        if (amax > 0.0f) {
            const float4* x4 = reinterpret_cast<const float4*>(xr);
            for (int u = 0; u < 512; ++u) {
                uint32_t lsum = 0u;
                x_u32[size_t(r) * 512u + size_t(u)] = pack4_u8_from_f4(x4[u], inv, lsum);
                sum += lsum;
            }
        } else {
            sum = 2048u * 128u;
        }
        x_sums[r] = sum;
    }
}

// Tail-guarded Contig64 U4 or U8 weight builder (exact layout matching imma_repack.hip).
struct PackedWeight {
    GuardedMmapBuf buf;
    size_t scales_off = 0;
    size_t wsums_off = 0;
    int n_out = 0;
    int n_pad = 0;
    int nb = 0;
    bool is_u4 = false;
    float out_scale = 1.0f;

    void build(int n_out_, bool is_u4_, float out_scale_, uint64_t seed) {
        n_out = n_out_;
        n_pad = ((n_out_ + 63) / 64) * 64;
        nb = n_pad >> 6;
        is_u4 = is_u4_;
        out_scale = out_scale_;
        const size_t codes_b = is_u4 ? (size_t(n_pad) * 1024u) : (size_t(n_pad) * 2048u);
        scales_off = align16(codes_b);
        wsums_off = align16(scales_off + size_t(n_pad) * sizeof(float));
        const size_t total = align16(wsums_off + size_t(n_pad) * sizeof(uint32_t));
        buf.alloc_tail_guarded(total, 16u);
        std::memset(buf.ptr, 0, total);
        SplitMix64 rng(seed);
        auto* sc = reinterpret_cast<float*>(buf.ptr + scales_off);
        auto* su = reinterpret_cast<uint32_t*>(buf.ptr + wsums_off);
        auto* w4 = reinterpret_cast<uint4*>(buf.ptr);
        for (int r = 0; r < n_pad; ++r) {
            sc[r] = (r < n_out) ? rng.uniform(0.002f, 0.04f) : 999.0f;
            su[r] = 0u;
        }
        if (is_u4) {
            for (int b = 0; b < nb; ++b) {
                for (int kt = 0; kt < 16; ++kt) {
                    for (int tid = 0; tid < 256; ++tid) {
                        const int mr = b * 64 + (tid >> 2);
                        uint32_t words[4];
                        for (int j = 0; j < 4; ++j) {
                            uint32_t ww = 0u;
                            for (int by = 0; by < 4; ++by) {
                                uint32_t lo = uint32_t(rng.next() & 15u);
                                uint32_t hi = uint32_t(rng.next() & 15u);
                                ww |= ((lo | (hi << 4)) << (8 * by));
                                su[mr] += lo + hi;
                            }
                            words[j] = ww;
                        }
                        w4[(size_t(b) * 16u + size_t(kt)) * 256u + size_t(tid)] =
                            make_uint4(words[0], words[1], words[2], words[3]);
                    }
                }
            }
        } else {
            for (int b = 0; b < nb; ++b) {
                for (int kt = 0; kt < 32; ++kt) {
                    for (int tid = 0; tid < 256; ++tid) {
                        const int mr = b * 64 + (tid >> 2);
                        uint32_t words[4];
                        for (int j = 0; j < 4; ++j) {
                            uint32_t ww = 0u;
                            for (int by = 0; by < 4; ++by) {
                                uint32_t v = uint32_t(rng.next() & 255u);
                                ww |= (v << (8 * by));
                                su[mr] += v;
                            }
                            words[j] = ww;
                        }
                        w4[(size_t(b) * 32u + size_t(kt)) * 256u + size_t(tid)] =
                            make_uint4(words[0], words[1], words[2], words[3]);
                    }
                }
            }
        }
        buf.set_readonly(true);
    }
};

static void fill_x_pattern(float* dst, int rows, int mode, uint64_t seed) {
    SplitMix64 rng(seed);
    for (int r = 0; r < rows; ++r) {
        float* xr = dst + size_t(r) * 2048u;
        if (mode == 1 && (r == 0 || r == rows - 1)) {
            std::memset(xr, 0, 2048u * sizeof(float));
        } else if (mode == 2) {
            // Exact half-integer rounding ties + alternating signs + subnormals
            const float peak = 127.0f;
            for (int k = 0; k < 2048; ++k) {
                if (k == 0) xr[k] = peak;
                else if (k == 1) xr[k] = -peak;
                else if ((k & 7) == 0) xr[k] = ((k & 8) ? 1.0f : -1.0f) * (float((k % 126) + 0.5f));
                else if ((k & 7) == 1) xr[k] = 1e-30f * ((k & 16) ? 1.0f : -1.0f);
                else xr[k] = rng.uniform(-127.0f, 127.0f);
            }
        } else if (mode == 3) {
            // Extreme magnitude to exercise softplus g > 20.0f & g < -20.0f saturation branches
            const float mag = (r & 1) ? 40.0f : 0.0005f;
            for (int k = 0; k < 2048; ++k) xr[k] = rng.uniform(-mag, mag);
        } else if (mode == 4) {
            // All rows strictly zero
            std::memset(xr, 0, 2048u * sizeof(float));
        } else {
            for (int k = 0; k < 2048; ++k) xr[k] = rng.uniform(-3.5f, 3.5f);
        }
    }
}

static void require_bit_eq(const float* a, const float* b, size_t n, const std::string& ctx, const char* tag) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            std::ostringstream os;
            os << ctx << ": " << tag << "[" << i << "] non-finite output: got=" << a[i] << " ref=" << b[i];
            throw std::runtime_error(os.str());
        }
        uint32_t ua = 0u, ub = 0u;
        std::memcpy(&ua, a + i, 4);
        std::memcpy(&ub, b + i, 4);
        if (ua != ub) {
            std::ostringstream os;
            os << ctx << ": " << tag << "[" << i << "] bit mismatch: got=" << a[i] << " (0x" << std::hex << ua
               << ") ref=" << b[i] << " (0x" << ub << ")";
            throw std::runtime_error(os.str());
        }
    }
}
'''

# =============================================================================
# Section 4: Source-to-Fiber Guarded SMEM Rewriters & Launch Recorder
# =============================================================================

def _strip_smem_static_asserts(src: str) -> str:
    out: List[str] = []
    i = 0
    while i < len(src):
        m = re.search(r"static_assert\s*\(", src[i:])
        if not m:
            out.append(src[i:])
            break
        start = i + m.start()
        open_p = i + m.end() - 1
        close_p = find_matching_delim(src, open_p, "(", ")")
        semi = src.find(";", close_p) if close_p >= 0 else -1
        if semi < 0:
            out.append(src[i:])
            break
        stmt = src[start : semi + 1]
        if "sizeof(" in stmt:
            out.append(src[i:start])
            out.append("/* smem static_assert verified in R1 */")
            i = semi + 1
        else:
            out.append(src[i : semi + 1])
            i = semi + 1
    return "".join(out)


def rewrite_union_and_array_smem(fn_src: str, prefix: str) -> str:
    """Rewrite `__shared__` unions & arrays in target kernels/helpers into ByteArena-tracked wrappers."""
    s = _strip_smem_static_asserts(fn_src)
    # 1. Replace `__shared__ union { ... } var;` -> struct sharing one ByteArena*
    out: List[str] = []
    i = 0
    uid = 0
    while i < len(s):
        m = re.search(r"__shared__\s+union\s*\{", s[i:])
        if not m:
            out.append(s[i:])
            break
        out.append(s[i : i + m.start()])
        b_open = i + m.end() - 1
        b_close = find_matching_delim(s, b_open, "{", "}")
        assert b_close > b_open, "Unclosed __shared__ union"
        m_var = re.match(r"\s*([A-Za-z_]\w*)\s*;", s[b_close + 1 :])
        assert m_var, f"Cannot find union var name near: {s[b_close:b_close+40]}"
        vname = m_var.group(1)
        ubody = s[b_open + 1 : b_close]
        members: List[Tuple[str, str, List[int]]] = []
        max_bytes = 0
        for decl in [x.strip() for x in ubody.split(";") if x.strip()]:
            dm = re.match(r"^([A-Za-z_]\w*(?:\s+[A-Za-z_]\w*)?)\s+([A-Za-z_]\w*)((?:\s*\[\s*[^\]]+\s*\])+)$", decl)
            assert dm, f"Unsupported union member decl: {decl}"
            mtype = dm.group(1).strip()
            mname = dm.group(2).strip()
            dims = [d.strip() for d in re.findall(r"\[\s*([^\]]+)\s*\]", dm.group(3))]
            esz = 4  # float / uint32_t / unsigned int
            if mtype == "uint8_t":
                esz = 1
            elif mtype in ("uint16_t", "int16_t"):
                esz = 2
            elif mtype in ("uint64_t", "int64_t", "double"):
                esz = 8
            prod = esz
            for d in dims:
                prod *= int(d) if d.isdigit() else 8  # R<=8 safe upper bound
            max_bytes = max(max_bytes, prod)
            members.append((mtype, mname, dims))
        uid += 1
        arena_lbl = f"{prefix}_{vname}_{uid}"
        f_decls: List[str] = []
        f_inits: List[str] = []
        for mtype, mname, dims in members:
            if len(dims) == 1:
                f_decls.append(f"TrackedSmem1D<{mtype}, {dims[0]}> {mname};")
                f_inits.append(f"{mname}(_a, 0)")
            elif len(dims) == 2:
                f_decls.append(f"TrackedSmem2D<{mtype}, {dims[0]}, {dims[1]}> {mname};")
                f_inits.append(f"{mname}(_a, 0)")
            else:
                raise AssertionError(f"Unsupported dim rank: {dims}")
        repl = (
            f"struct _SmemU_{uid} {{ ByteArena* _a; {' '.join(f_decls)} "
            f"explicit _SmemU_{uid}(ByteArena* a) : _a(a), {', '.join(f_inits)} {{}} "
            f"}} {vname}(cta->named_slot(\"{arena_lbl}\", {max_bytes}));"
        )
        out.append(repl)
        i = b_close + 1 + m_var.end()
    s = "".join(out)

    # 2. Replace remaining `__shared__ T name[N];`
    def _repl_arr(m: re.Match[str]) -> str:
        nonlocal uid
        uid += 1
        mtype = m.group(1).strip()
        mname = m.group(2).strip()
        dim_s = m.group(3).strip()
        esz = 1 if mtype == "uint8_t" else 2 if mtype in ("uint16_t", "int16_t") else 4
        nbytes = f"({dim_s}) * {esz}"
        return f"TrackedSmem1D<{mtype}, {dim_s}> {mname}(cta->named_slot(\"{prefix}_{mname}_{uid}\", int({nbytes})));"

    s = re.sub(
        r"__shared__\s+([A-Za-z_]\w*(?:\s+[A-Za-z_]\w*)?)\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]\s*;",
        _repl_arr,
        s,
    )

    # 3. Rewrite pointer views into TrackedSmem so BPtr propagates without losing race checks
    s = re.sub(r"\bfloat\s*\*\s*red_f\s*=\s*reinterpret_cast<float\*>\s*\(\s*sx\s*\)\s*;",
               "auto red_f = smem_ptr_cast<float*>(sx);", s)
    s = re.sub(r"\bconst\s+float\s*\*\s*p\s*=\s*(sm\.red_f|red_f)\b", r"auto p = \1", s)
    s = re.sub(r"\bconst\s+uint32_t\s*\*\s*p\s*=\s*(sm\.red_u|sx)\b", r"auto p = \1", s)
    s = re.sub(r"\bconst\s+uint32_t\s*\*\s*(xp[01])\s*=\s*sx\b", r"auto \1 = sx", s)
    # 4. Generalize `uint32_t* sx` parameter in 0shfl/prequant helpers to template SxPtr
    s = re.sub(
        r"(inline_quant_fp32_2048_0shfl_r[24]\s*\([^)]*?)\buint32_t\*\s*sx\b",
        r"\1auto sx",
        s,
        flags=re.DOTALL,
    )
    s = re.sub(
        r"(exec_c64_fw256_tile_2048_0shfl_r[24]\s*\([^)]*?)\buint32_t\*\s*sx\b",
        r"\1auto sx",
        s,
        flags=re.DOTALL,
    )
    s = re.sub(
        r"(exec_c64_fw256_tile_2048_prequant_rN\s*\([^)]*?)\buint32_t\*\s*sx\b",
        r"\1auto sx",
        s,
        flags=re.DOTALL,
    )
    # Remove any cuda asm memory barrier hint that is harmless on x86 (keep intact — valid GCC asm)
    return s


# =============================================================================
# Section 5: R2 / R3 / R4 Live 256-Fiber Guarded SMEM + MMU + 0-ULP Runners
# =============================================================================

def build_gdn_r2_fiber_exe(hip_raw: str, tag: str = "x10b2_gdn_r2_fiber") -> pathlib.Path:
    hip_dev = strip_comments(preprocess_view(hip_raw, MUSA_DEV_MACROS))
    k_inline = extract_function(hip_dev, K_GDN_R2, require_global=True)
    k_ref = extract_function(hip_dev, K_GDN_R2_REF, require_global=True)
    assert k_inline is not None, f"Missing {K_GDN_R2}"
    assert k_ref is not None, f"Missing {K_GDN_R2_REF}"

    k_inline_rw = rewrite_union_and_array_smem(k_inline, "in_r2")
    k_ref_rw = rewrite_union_and_array_smem(k_ref, "ref_r2")

    driver = r'''
struct GdnR2Case {
    const char* name;
    int k_heads;
    int v_heads;
    int x_mode;
    unsigned snaps;
    bool has_snap_buf;
    int sched_mode;
    float wqkv_os;
    float ba_os;
    uint64_t seed;
    int ba_extra_rows; // >0 forces z_start + ba_n_out > nb_wqkv -> true ba_start==0 fallback + ba_row<2*v_heads guard!
};

static const GdnR2Case kCases[] = {
    // 12 Algorithm G coordinates covering LPT z-only AND true ba_start==0 fallback (with ba_row>=2*v_heads guard),
    // snaps bitmasks, zero/tie/extreme/all-zero x regimes, negative/non-unit scales, and all 3 adversarial schedules!
    {"lpt_normal_s0_rot",   2, 4, 0, 0u, false, 0, 1.0f,   1.0f,  101, 0},
    {"lpt_normal_s1_rev",   2, 4, 0, 1u, true,  1, 0.75f,  1.25f, 102, 0},
    {"lpt_normal_s2_fwd",   2, 4, 0, 2u, true,  2, 1.15f,  0.65f, 103, 0},
    {"lpt_normal_s3_rot",   2, 4, 0, 3u, true,  0, -0.85f, 0.9f,  104, 0},
    {"lpt_nullsnap_mask3",  2, 4, 0, 3u, false, 1, 1.0f,   1.0f,  105, 0},
    {"ba0_fallback_s3_rev", 1, 4, 0, 3u, true,  1, 1.0f,   1.0f,  106, 1},
    {"ba0_v8_s2_rot",       1, 8, 2, 2u, true,  0, 0.5f,   2.0f,  107, 2},
    {"lpt_zero_row0_rev",   2, 4, 1, 3u, true,  1, 1.0f,   1.0f,  108, 0},
    {"lpt_all_zero_rot",    2, 4, 4, 3u, true,  0, 1.0f,   1.0f,  109, 0},
    {"lpt_ties_subnorm",    2, 4, 2, 1u, true,  2, 1.3f,   0.8f,  110, 0},
    {"lpt_extreme_sfu",     2, 4, 3, 3u, true,  1, 1.0f,   1.0f,  111, 0},
    {"lpt_v1_tiny_rev",     1, 1, 2, 3u, true,  1, 0.9f,   1.1f,  112, 0},
};

int main(int argc, char** argv) {
    int only_idx = (argc > 1) ? std::atoi(argv[1]) : -1;
    int ran = 0;
    for (int ci = 0; ci < int(sizeof(kCases) / sizeof(kCases[0])); ++ci) {
        if (only_idx >= 0 && ci != only_idx) continue;
        const auto& c = kCases[ci];
        const int conv_dim = (2 * c.k_heads + c.v_heads) * 128;
        const int d_inner = c.v_heads * 128;
        const int wqkv_n_out = conv_dim + d_inner;
        const int ba_n_out = 2 * c.v_heads + c.ba_extra_rows;
        const int nb_wqkv = wqkv_n_out >> 6;

        PackedWeight wqkv, ba;
        wqkv.build(wqkv_n_out, true, c.wqkv_os, c.seed * 17 + 1);
        ba.build(ba_n_out, false, c.ba_os, c.seed * 17 + 2);
        // Verify ba_n_out <= nb_wqkv (contract precondition)
        require(nb_wqkv >= ba_n_out && ba.n_pad == 64, "bad GDN test shape");

        GuardedMmapBuf x_buf;
        x_buf.alloc_tail_guarded(2u * 2048u * sizeof(float), 16u);
        fill_x_pattern(reinterpret_cast<float*>(x_buf.ptr), 2, c.x_mode, c.seed * 17 + 3);
        x_buf.set_readonly(true);
        const float* x = reinterpret_cast<const float*>(x_buf.ptr);

        SplitMix64 rng(c.seed * 17 + 4);
        std::vector<float> conv_w(size_t(conv_dim) * 4u);
        for (auto& v : conv_w) v = rng.uniform(-0.9f, 0.9f);
        std::vector<float> dt(size_t(c.v_heads)), a_vec(size_t(c.v_heads));
        for (int h = 0; h < c.v_heads; ++h) {
            dt[h] = (c.x_mode == 3) ? ((h & 1) ? 25.0f : -25.0f) : rng.uniform(-1.5f, 1.5f);
            a_vec[h] = rng.uniform(-1.2f, -0.05f);
        }
        std::vector<float> past_init(size_t(conv_dim) * 3u);
        for (auto& v : past_init) v = rng.uniform(-2.0f, 2.0f);

        const float kSent = -13579.25f;
        const size_t snap_stride = size_t(conv_dim) * 3u;
        const size_t snap_slots = 3u; // extra slot 2 sentinel must NEVER be touched!

        // Outputs for inline 0shfl r2 (+ trailing sentinels on alpha/beta to trap ba_row>=2*v_heads OOB!)
        const size_t ab_logical = 2u * size_t(c.v_heads);
        std::vector<float> qg_in(2u * size_t(wqkv_n_out), kSent);
        std::vector<float> qkv_in(2u * size_t(conv_dim), kSent);
        std::vector<float> past_in = past_init;
        std::vector<float> alpha_in(ab_logical + 16u, kSent);
        std::vector<float> beta_in(ab_logical + 16u, kSent);
        std::vector<float> snap_in(snap_slots * snap_stride, kSent);

        // Outputs for reference prequant r2
        std::vector<float> qg_ref(2u * size_t(wqkv_n_out), kSent);
        std::vector<float> qkv_ref(2u * size_t(conv_dim), kSent);
        std::vector<float> past_ref = past_init;
        std::vector<float> alpha_ref(ab_logical + 16u, kSent);
        std::vector<float> beta_ref(ab_logical + 16u, kSent);
        std::vector<float> snap_ref(snap_slots * snap_stride, kSent);

        std::vector<uint32_t> x_u32, x_sums;
        std::vector<float> x_scales;
        ref_quant_compact_u8_2048(x, 2, x_u32, x_scales, x_sums);

        cta->sched_mode = c.sched_mode;
        g_sfu_exp2_calls = g_sfu_log_calls = g_sfu_rcp_calls = 0;

        // Include one out-of-range CTA (blk == nb_wqkv) to verify early-exit guard & zero OOB/mutation!
        for (int blk = 0; blk <= nb_wqkv; ++blk) {
            execute_cta(dim3(unsigned(blk), 0u, 0u), [&]() {
                imma_mixed2_u4u8_inline_gdn_conv_192_0shfl_r2_kernel(
                    x,
                    wqkv.buf.ptr, wqkv.scales_off, wqkv.wsums_off, wqkv_n_out, nb_wqkv, c.wqkv_os,
                    ba.buf.ptr, ba.scales_off, ba.wsums_off, ba_n_out, c.ba_os,
                    qg_in.data(), conv_w.data(), past_in.data(), qkv_in.data(),
                    dt.data(), a_vec.data(), alpha_in.data(), beta_in.data(),
                    conv_dim, c.v_heads,
                    c.has_snap_buf ? snap_in.data() : nullptr, snap_stride, c.snaps);
            });
        }
        require(g_sfu_exp2_calls > 0 && g_sfu_rcp_calls > 0, "SFU fast-math intrinsics were not executed");
        if (c.x_mode == 0 || c.x_mode == 4) {
            require(g_sfu_log_calls > 0, "SFU softplus logf_fast was not executed");
        }

        // Run real reference prequant_gdn_conv_r2_kernel across all nb_wqkv CTAs
        for (int blk = 0; blk < nb_wqkv; ++blk) {
            execute_cta(dim3(unsigned(blk), 0u, 0u), [&]() {
                imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel(
                    x_u32.data(), x_scales.data(), x_sums.data(),
                    wqkv.buf.ptr, wqkv.scales_off, wqkv.wsums_off, wqkv_n_out, nb_wqkv, c.wqkv_os,
                    ba.buf.ptr, ba.scales_off, ba.wsums_off, ba_n_out, c.ba_os,
                    qg_ref.data(), conv_w.data(), past_ref.data(), qkv_ref.data(),
                    dt.data(), a_vec.data(), alpha_ref.data(), beta_ref.data(),
                    conv_dim, c.v_heads,
                    c.has_snap_buf ? snap_ref.data() : nullptr, snap_stride, c.snaps);
            });
        }

        require_bit_eq(qg_in.data(), qg_ref.data(), qg_in.size(), c.name, "qkv_gate_out");
        require_bit_eq(qkv_in.data(), qkv_ref.data(), qkv_in.size(), c.name, "qkv_out");
        require_bit_eq(past_in.data(), past_ref.data(), past_in.size(), c.name, "past");
        require_bit_eq(alpha_in.data(), alpha_ref.data(), alpha_in.size(), c.name, "alpha_out");
        require_bit_eq(beta_in.data(), beta_ref.data(), beta_in.size(), c.name, "beta_out");
        require_bit_eq(snap_in.data(), snap_ref.data(), snap_in.size(), c.name, "snap_past");

        // Sentinel contract: conv_dim columns of qkv_gate_out are NOT touched; unused snap slots untouched!
        for (int r = 0; r < 2; ++r) {
            for (int col = 0; col < conv_dim; ++col) {
                require(qg_in[size_t(r) * size_t(wqkv_n_out) + size_t(col)] == kSent,
                        "qkv_gate_out[0..conv_dim) unexpectedly overwritten");
            }
        }
        for (size_t k = ab_logical; k < alpha_in.size(); ++k) {
            require(alpha_in[k] == kSent && beta_in[k] == kSent, "r2 overwrote alpha/beta trailing sentinel");
        }
        const unsigned used_slots = c.has_snap_buf ? __popc(c.snaps & 3u) : 0u;
        for (size_t sl = used_slots; sl < snap_slots; ++sl) {
            for (size_t k = 0; k < snap_stride; ++k) {
                require(snap_in[sl * snap_stride + k] == kSent, "unused snap_past slot overwritten");
            }
        }
        ++ran;
    }
    std::printf("R2_GDN_0SHFL_R2_PASS cases=%d\n", ran);
    return 0;
}
'''
    cpp = FIBER_RUNTIME_CPP + "\n" + k_inline_rw + "\n" + k_ref_rw + "\n" + driver
    return compile_cached_cpp(cpp, tag)


def build_gdn_seqs4_fiber_exe(hip_raw: str, tag: str = "x10b2_gdn_seqs4_fiber") -> pathlib.Path:
    hip_dev = strip_comments(preprocess_view(hip_raw, MUSA_DEV_MACROS))
    k_inline = extract_function(hip_dev, K_GDN_SEQS4, require_global=True)
    k_ref = extract_function(hip_dev, K_GDN_SEQS4_REF, require_global=True)
    assert k_inline is not None, f"Missing {K_GDN_SEQS4}"
    assert k_ref is not None, f"Missing {K_GDN_SEQS4_REF}"

    k_inline_rw = rewrite_union_and_array_smem(k_inline, "in_s4")
    k_ref_rw = rewrite_union_and_array_smem(k_ref, "ref_s4")

    driver = r'''
struct SeqSpec { int first; int rows; bool has_snap; };
struct GdnSeqs4Case {
    const char* name;
    int rows;
    int n_seq;
    SeqSpec seq[4];
    int k_heads;
    int v_heads;
    int x_mode;
    int sched_mode;
    float wqkv_os;
    float ba_os;
    uint64_t seed;
    bool use_dparity;
    uint8_t parity[4];
    int ba_extra_rows; // >0 forces true ba_start==0 fallback + ba_row<2*v_heads OOB guard
};

static const GdnSeqs4Case kCases[] = {
    // 14 distinct Algorithm G coordinates: rows=1..4, n_seq=1..4, reversed/permuted first offsets,
    // partial/all/none snap pointers, d_parity=null/0/1 bank-flip, LPT z-only vs true ba_start=0,
    // zero/tie/extreme/all-zero x, and all 3 adversarial schedules!
    {"r1_s1_single_prot",   1, 1, {{0,1,true},  {0,0,false},{0,0,false},{0,0,false}}, 2, 4, 0, 1, 1.0f,   1.0f,  201, false, {0,0,0,0}, 0},
    {"r1_s1_parity_flip",   1, 1, {{0,1,true},  {0,0,false},{0,0,false},{0,0,false}}, 1, 4, 4, 1, 0.8f,   1.2f,  202, true,  {1,0,0,0}, 0},
    {"r2_s1_r2_snap",       2, 1, {{0,2,true},  {0,0,false},{0,0,false},{0,0,false}}, 2, 4, 0, 0, 1.0f,   1.0f,  203, false, {0,0,0,0}, 0},
    {"r2_s2_r1_1_perm",     2, 2, {{1,1,true},  {0,1,false},{0,0,false},{0,0,false}}, 2, 4, 2, 1, 1.1f,   0.9f,  204, true,  {1,1,0,0}, 0},
    {"r3_s2_r2_1_lpt",      3, 2, {{0,2,true},  {2,1,false},{0,0,false},{0,0,false}}, 2, 4, 0, 2, 0.7f,   1.3f,  205, false, {0,0,0,0}, 0},
    {"r3_s2_r1_2_perm",     3, 2, {{1,2,false}, {0,1,true}, {0,0,false},{0,0,false}}, 1, 4, 1, 1, -0.9f,  0.6f,  206, true,  {1,1,0,0}, 1},
    {"r3_s3_all1_ties",     3, 3, {{2,1,true},  {0,1,true}, {1,1,false},{0,0,false}}, 2, 4, 2, 0, 1.0f,   1.0f,  207, true,  {0,1,1,0}, 0},
    {"r4_s2_b4hit_lpt",     4, 2, {{0,2,true},  {2,2,true}, {0,0,false},{0,0,false}}, 2, 4, 0, 1, 1.0f,   1.0f,  208, false, {0,0,0,0}, 0},
    {"r4_s2_b4hit_dpar",    4, 2, {{0,2,true},  {2,2,true}, {0,0,false},{0,0,false}}, 1, 4, 0, 0, 0.6f,   1.4f,  209, true,  {1,0,0,0}, 2},
    {"r4_s4_b4nodraft_rev", 4, 4, {{3,1,true},  {1,1,false},{0,1,true}, {2,1,false}}, 2, 4, 0, 1, 1.25f,  0.75f, 210, true,  {1,1,0,1}, 0},
    {"r4_s4_zero_ends",     4, 4, {{0,1,true},  {1,1,true}, {2,1,true}, {3,1,true}},  2, 4, 1, 2, 1.0f,   1.0f,  211, false, {0,0,0,0}, 0},
    {"r4_s2_all_zero",      4, 2, {{0,2,true},  {2,2,false},{0,0,false},{0,0,false}}, 2, 4, 4, 1, 1.0f,   1.0f,  212, false, {0,0,0,0}, 0},
    {"r4_s4_extreme_sfu",   4, 4, {{0,1,false}, {1,1,true}, {2,1,false},{3,1,true}},  1, 8, 3, 1, 0.85f,  1.15f, 213, true,  {0,1,1,0}, 0},
    {"r4_s2_v1_tiny",       4, 2, {{2,2,true},  {0,2,true}, {0,0,false},{0,0,false}}, 1, 1, 2, 0, 1.0f,   1.0f,  214, true,  {1,1,0,0}, 0},
};

// Independent CPU ground-truth oracle for rows==1 (where prequant_gdn_conv_seqs4 is gated to rows>=2).
static void cpu_oracle_gdn_seqs4_r1(
    const PackedWeight& wqkv, const PackedWeight& ba,
    const std::vector<uint32_t>& x_u32, const std::vector<float>& x_scales, const std::vector<uint32_t>& x_sums,
    const float* conv_w, float* past0, float* snap0, const uint8_t* d_parity,
    float* qg_out, float* qkv_out, const float* dt, const float* a_vec,
    float* alpha_out, float* beta_out, int conv_dim, int v_heads) {
    const bool flip = (d_parity != nullptr) && (d_parity[0] != 0u);
    float* cur_past = (flip && snap0) ? snap0 : past0;
    const int wqkv_n_out = wqkv.n_out;
    const auto* wq_sc = reinterpret_cast<const float*>(wqkv.buf.ptr + wqkv.scales_off);
    const auto* wq_su = reinterpret_cast<const uint32_t*>(wqkv.buf.ptr + wqkv.wsums_off);
    const auto* wq_u4 = reinterpret_cast<const uint4*>(wqkv.buf.ptr);
    for (int blk = 0; blk < wqkv.nb; ++blk) {
        for (int r64 = 0; r64 < 64; ++r64) {
            const int mr = blk * 64 + r64;
            if (mr >= wqkv_n_out) continue;
            uint32_t dot = 0u;
            for (int kt = 0; kt < 16; ++kt) {
                for (int k4 = 0; k4 < 4; ++k4) {
                    const int tid = r64 * 4 + k4;
                    const uint4 wv = wq_u4[(size_t(blk) * 16u + size_t(kt)) * 256u + size_t(tid)];
                    uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
                    for (int j = 0; j < 4; ++j) {
                        const int ko = kt * 32 + j * 8 + k4;
                        dot = __dp4a(ww[j] & 0x0F0F0F0Fu, x_u32[ko], dot);
                        dot = __dp4a((ww[j] >> 4) & 0x0F0F0F0Fu, x_u32[ko + 4], dot);
                    }
                }
            }
            const int32_t sd = int32_t(dot - (wq_su[mr] << 7) - (x_sums[0] << 3) + (2048u << 10));
            const float val = float(sd) * ((wq_sc[mr] * wqkv.out_scale) * x_scales[0]);
            if (mr < conv_dim) {
                const float* wc = conv_w + size_t(mr) * 4u;
                float* p = cur_past + size_t(mr) * 3u;
                const float s0 = p[0], s1 = p[1], s2 = p[2];
                const float sum = s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + val * wc[3];
                p[0] = s1; p[1] = s2; p[2] = val;
                // cnt == 1 never overwrites alt_past!
                qkv_out[mr] = sum * herd::musa_math::sigmoidf_fast(sum);
            } else {
                qg_out[mr] = val;
            }
        }
    }
    const auto* ba_sc = reinterpret_cast<const float*>(ba.buf.ptr + ba.scales_off);
    const auto* ba_su = reinterpret_cast<const uint32_t*>(ba.buf.ptr + ba.wsums_off);
    const auto* ba_u4 = reinterpret_cast<const uint4*>(ba.buf.ptr);
    for (int br = 0; br < 2 * v_heads; ++br) {
        uint32_t dot = 0u;
        for (int kt = 0; kt < 32; ++kt) {
            for (int k4 = 0; k4 < 4; ++k4) {
                const uint4 bw = ba_u4[size_t(kt) * 256u + size_t(br * 4 + k4)];
                const int ko = kt * 16 + k4;
                dot = __dp4a(bw.x, x_u32[ko + 0], dot);
                dot = __dp4a(bw.y, x_u32[ko + 4], dot);
                dot = __dp4a(bw.z, x_u32[ko + 8], dot);
                dot = __dp4a(bw.w, x_u32[ko + 12], dot);
            }
        }
        const float vb = float(int32_t(dot - ((ba_su[br] + x_sums[0]) << 7) + 2048u * 16384u)) *
                         ((ba_sc[br] * ba.out_scale) * x_scales[0]);
        if (br < v_heads) {
            beta_out[br] = herd::musa_math::sigmoidf_fast(vb);
        } else {
            const int h = br - v_heads;
            alpha_out[h] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(vb + dt[h]) * a_vec[h]);
        }
    }
}

int main(int argc, char** argv) {
    int only_idx = (argc > 1) ? std::atoi(argv[1]) : -1;
    int ran = 0;
    for (int ci = 0; ci < int(sizeof(kCases) / sizeof(kCases[0])); ++ci) {
        if (only_idx >= 0 && ci != only_idx) continue;
        const auto& c = kCases[ci];
        const int conv_dim = (2 * c.k_heads + c.v_heads) * 128;
        const int d_inner = c.v_heads * 128;
        const int wqkv_n_out = conv_dim + d_inner;
        const int ba_n_out = 2 * c.v_heads + c.ba_extra_rows;
        const int nb_wqkv = wqkv_n_out >> 6;

        PackedWeight wqkv, ba;
        wqkv.build(wqkv_n_out, true, c.wqkv_os, c.seed * 19 + 1);
        ba.build(ba_n_out, false, c.ba_os, c.seed * 19 + 2);
        require(nb_wqkv >= ba_n_out && ba.n_pad == 64, "bad seqs4 test shape");

        // Tightly allocate ONLY c.rows * 2048 floats flush against PROT_NONE guard page!
        // Any stray OOB read on rows < 4 immediately triggers SIGSEGV!
        GuardedMmapBuf x_buf;
        x_buf.alloc_tail_guarded(size_t(c.rows) * 2048u * sizeof(float), 16u);
        fill_x_pattern(reinterpret_cast<float*>(x_buf.ptr), c.rows, c.x_mode, c.seed * 19 + 3);
        x_buf.set_readonly(true);
        const float* x = reinterpret_cast<const float*>(x_buf.ptr);

        SplitMix64 rng(c.seed * 19 + 4);
        std::vector<float> conv_w(size_t(conv_dim) * 4u);
        for (auto& v : conv_w) v = rng.uniform(-0.85f, 0.85f);
        std::vector<float> dt(size_t(c.v_heads)), a_vec(size_t(c.v_heads));
        for (int h = 0; h < c.v_heads; ++h) {
            dt[h] = (c.x_mode == 3) ? ((h & 1) ? 24.0f : -24.0f) : rng.uniform(-1.5f, 1.5f);
            a_vec[h] = rng.uniform(-1.1f, -0.05f);
        }

        const float kSent = -24680.5f;
        std::array<std::vector<float>, 4> past_in, past_ref, snap_in, snap_ref;
        for (int s = 0; s < 4; ++s) {
            past_in[s].resize(size_t(conv_dim) * 3u, kSent);
            snap_in[s].assign(size_t(conv_dim) * 3u, kSent);
            if (s < c.n_seq) {
                for (auto& v : past_in[s]) v = rng.uniform(-2.5f, 2.5f);
                if (c.use_dparity && c.parity[s] != 0u && c.seq[s].has_snap) {
                    for (auto& v : snap_in[s]) v = rng.uniform(-2.5f, 2.5f);
                }
            }
            past_ref[s] = past_in[s];
            snap_ref[s] = snap_in[s];
        }
        auto make_sc = [&](std::array<std::vector<float>, 4>& p, std::array<std::vector<float>, 4>& sn) {
            ImmaGdnSeqConv4 sc{};
            sc.n_seq = c.n_seq;
            if (c.n_seq > 0) { sc.first0 = c.seq[0].first; sc.rows0 = c.seq[0].rows; sc.past0 = p[0].data(); sc.snap0 = c.seq[0].has_snap ? sn[0].data() : nullptr; }
            if (c.n_seq > 1) { sc.first1 = c.seq[1].first; sc.rows1 = c.seq[1].rows; sc.past1 = p[1].data(); sc.snap1 = c.seq[1].has_snap ? sn[1].data() : nullptr; }
            if (c.n_seq > 2) { sc.first2 = c.seq[2].first; sc.rows2 = c.seq[2].rows; sc.past2 = p[2].data(); sc.snap2 = c.seq[2].has_snap ? sn[2].data() : nullptr; }
            if (c.n_seq > 3) { sc.first3 = c.seq[3].first; sc.rows3 = c.seq[3].rows; sc.past3 = p[3].data(); sc.snap3 = c.seq[3].has_snap ? sn[3].data() : nullptr; }
            sc.d_parity = c.use_dparity ? c.parity : nullptr;
            return sc;
        };

        const size_t ab_logical = size_t(c.rows) * size_t(c.v_heads);
        std::vector<float> qg_in(size_t(c.rows) * size_t(wqkv_n_out), kSent);
        std::vector<float> qkv_in(size_t(c.rows) * size_t(conv_dim), kSent);
        std::vector<float> alpha_in(ab_logical + 16u, kSent);
        std::vector<float> beta_in(ab_logical + 16u, kSent);

        std::vector<float> qg_ref = qg_in, qkv_ref = qkv_in, alpha_ref = alpha_in, beta_ref = beta_in;

        ImmaGdnSeqConv4 sc_in = make_sc(past_in, snap_in);
        ImmaGdnSeqConv4 sc_ref = make_sc(past_ref, snap_ref);

        cta->sched_mode = c.sched_mode;
        g_sfu_exp2_calls = g_sfu_log_calls = g_sfu_rcp_calls = 0;

        // Include one out-of-range CTA (blk == nb_wqkv) to verify early-exit guard & zero OOB/mutation!
        for (int blk = 0; blk <= nb_wqkv; ++blk) {
            execute_cta(dim3(unsigned(blk), 0u, 0u), [&]() {
                imma_mixed2_u4u8_inline_gdn_conv_seqs4_192_0shfl_r4_kernel(
                    x, c.rows,
                    wqkv.buf.ptr, wqkv.scales_off, wqkv.wsums_off, wqkv_n_out, nb_wqkv, c.wqkv_os,
                    ba.buf.ptr, ba.scales_off, ba.wsums_off, ba_n_out, c.ba_os,
                    qg_in.data(), conv_w.data(), sc_in, qkv_in.data(),
                    dt.data(), a_vec.data(), alpha_in.data(), beta_in.data(),
                    conv_dim, c.v_heads);
            });
        }
        require(g_sfu_exp2_calls > 0 && g_sfu_rcp_calls > 0, "SFU fast-math not executed in seqs4");

        std::vector<uint32_t> x_u32, x_sums;
        std::vector<float> x_scales;
        ref_quant_compact_u8_2048(x, c.rows, x_u32, x_scales, x_sums);
        if (c.rows == 1) {
            cpu_oracle_gdn_seqs4_r1(
                wqkv, ba, x_u32, x_scales, x_sums, conv_w.data(),
                sc_ref.past0, sc_ref.snap0, sc_ref.d_parity, qg_ref.data(), qkv_ref.data(),
                dt.data(), a_vec.data(), alpha_ref.data(), beta_ref.data(), conv_dim, c.v_heads);
        } else {
            for (int blk = 0; blk < nb_wqkv; ++blk) {
                execute_cta(dim3(unsigned(blk), 0u, 0u), [&]() {
                    imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<4>(
                        x_u32.data(), x_scales.data(), x_sums.data(), c.rows,
                        wqkv.buf.ptr, wqkv.scales_off, wqkv.wsums_off, wqkv_n_out, nb_wqkv, c.wqkv_os,
                        ba.buf.ptr, ba.scales_off, ba.wsums_off, ba_n_out, c.ba_os,
                        qg_ref.data(), conv_w.data(), sc_ref, qkv_ref.data(),
                        dt.data(), a_vec.data(), alpha_ref.data(), beta_ref.data(),
                        conv_dim, c.v_heads);
                });
            }
        }

        require_bit_eq(qg_in.data(), qg_ref.data(), qg_in.size(), c.name, "qkv_gate_out");
        require_bit_eq(qkv_in.data(), qkv_ref.data(), qkv_in.size(), c.name, "qkv_out");
        require_bit_eq(alpha_in.data(), alpha_ref.data(), alpha_in.size(), c.name, "alpha_out");
        require_bit_eq(beta_in.data(), beta_ref.data(), beta_in.size(), c.name, "beta_out");
        for (int s = 0; s < 4; ++s) {
            require_bit_eq(past_in[s].data(), past_ref[s].data(), past_in[s].size(), std::string(c.name) + " seq" + std::to_string(s), "past");
            require_bit_eq(snap_in[s].data(), snap_ref[s].data(), snap_in[s].size(), std::string(c.name) + " seq" + std::to_string(s), "snap");
        }
        // Sentinel: conv_dim columns of qkv_gate_out & trailing alpha/beta slots untouched
        for (int r = 0; r < c.rows; ++r) {
            for (int col = 0; col < conv_dim; ++col) {
                require(qg_in[size_t(r) * size_t(wqkv_n_out) + size_t(col)] == kSent,
                        "seqs4 overwrote qkv_gate_out[0..conv_dim)");
            }
        }
        for (size_t k = ab_logical; k < alpha_in.size(); ++k) {
            require(alpha_in[k] == kSent && beta_in[k] == kSent, "seqs4 overwrote alpha/beta trailing sentinel");
        }
        ++ran;
    }
    std::printf("R3_GDN_0SHFL_SEQS4_PASS cases=%d\n", ran);
    return 0;
}
'''
    cpp = FIBER_RUNTIME_CPP + "\n" + k_inline_rw + "\n" + k_ref_rw + "\n" + driver
    return compile_cached_cpp(cpp, tag)


def build_mixed45_fiber_exe(hip_raw: str, tag: str = "x10b2_mixed45_fiber") -> pathlib.Path:
    hip_dev = strip_comments(preprocess_view(hip_raw, MUSA_DEV_MACROS))
    parts: List[str] = []
    for name, req_g in (
        (H_Q_0SHFL_R2, False),
        (H_E_0SHFL_R2, False),
        (H_Q_0SHFL_R4, False),
        (H_E_0SHFL_R4, False),
        ("exec_c64_fw256_tile_2048_prequant_rN", False),
        (K_MIXED4, True),
        (K_MIXED5, True),
        (K_MIXED4_PREQ, True),
        (K_MIXED5_PREQ, True),
    ):
        fn = extract_function(hip_dev, name, require_global=req_g)
        assert fn is not None, f"Missing {name}"
        parts.append(rewrite_union_and_array_smem(fn, name))

    driver = r'''
struct MixedCase {
    const char* name;
    int count;          // 4 or 5
    int rows;           // 1..8
    int n_out[5];       // includes non-multiple-of-64 logical tail!
    bool is_u4[5];
    float out_scale[5];
    int x_mode;
    int sched_mode;
    uint64_t seed;
};

static const MixedCase kCases[] = {
    // 14 distinct Algorithm G coordinates: count={4,5}, rows={1,2,3,4,5,6,7,8}, mixed U4/U8 + all-U4 + all-U8,
    // non-multiple-of-64 tail rows (e.g. 65, 129, 191), zero/all-zero/ties/extreme x, all 3 warp schedules!
    {"m4_r1_tail_rev",   4, 1, {65, 128, 63, 191, 0},   {false, true,  false, true,  false}, {1.0f, 0.8f, -0.5f, 1.3f, 0.0f}, 0, 1, 301},
    {"m4_r2_qsa_mix",    4, 2, {128, 256, 64, 128, 0},  {false, false, false, true,  false}, {1.0f, 1.1f,  0.9f, 0.7f, 0.0f}, 0, 0, 302},
    {"m4_r2_zero_rev",   4, 2, {64, 129, 64, 65, 0},    {true,  false, true,  false, false}, {0.5f, 1.5f,  1.0f, 0.6f, 0.0f}, 1, 1, 303},
    {"m4_r3_rem3_fwd",   4, 3, {63, 127, 130, 64, 0},   {false, true,  false, true,  false}, {1.2f, 0.4f,  0.9f, 1.0f, 0.0f}, 2, 2, 304},
    {"m4_r4_allu4_rev",  4, 4, {128, 64, 64, 192, 0},   {true,  true,  true,  true,  false}, {1.0f, 0.7f,  1.3f, 0.8f, 0.0f}, 0, 1, 305},
    {"m4_r5_by1_rem1",   4, 5, {65, 128, 64, 129, 0},   {false, false, true,  true,  false}, {1.0f, 0.9f, -1.1f, 0.8f, 0.0f}, 0, 1, 306},
    {"m4_r7_by1_rem3",   4, 7, {64, 63, 128, 65, 0},    {false, true,  true,  false, false}, {0.8f, 1.2f,  0.6f, 1.4f, 0.0f}, 2, 0, 307},
    {"m4_r8_allzero",    4, 8, {64, 64, 64, 64, 0},     {false, true,  false, true,  false}, {1.0f, 1.0f,  1.0f, 1.0f, 0.0f}, 4, 1, 308},
    {"m5_r2_qsa5_rot",   5, 2, {128, 256, 64, 64, 128}, {false, false, false, true,  true},  {1.0f, 0.8f,  1.2f, 0.7f, 1.1f}, 0, 0, 309},
    {"m5_r2_allu8_rev",  5, 2, {63, 65, 127, 64, 129},  {false, false, false, false, false}, {1.0f, 0.5f,  1.5f, 0.9f, 1.1f}, 2, 1, 310},
    {"m5_r3_zero_rev",   5, 3, {64, 128, 65, 64, 63},   {false, true,  false, true,  false}, {0.9f, 1.1f, -0.7f, 1.3f, 0.6f}, 1, 1, 311},
    {"m5_r4_extreme",    5, 4, {128, 64, 129, 64, 64},  {true,  false, true,  false, true},  {1.0f, 1.0f,  1.0f, 1.0f, 1.0f}, 3, 2, 312},
    {"m5_r6_by1_rem2",   5, 6, {64, 65, 128, 63, 128},  {false, false, true,  true,  true},  {0.7f, 1.2f,  0.8f, 1.4f, 0.9f}, 0, 1, 313},
    {"m5_r8_ties_rot",   5, 8, {64, 64, 128, 64, 65},   {false, true,  false, true,  false}, {1.1f, 0.9f,  0.8f, 1.2f, 0.7f}, 2, 0, 314},
    {"m5_r1_tail_rev",   5, 1, {65, 63, 128, 129, 64},  {false, true,  false, true,  false}, {1.0f, 0.6f, -0.8f, 1.2f, 0.9f}, 0, 1, 315},
    {"m5_r5_by1_rem1",   5, 5, {63, 128, 65, 64, 127},  {true,  false, false, true,  true},  {0.8f, 1.1f, -0.9f, 0.7f, 1.3f}, 1, 1, 316},
};

int main(int argc, char** argv) {
    int only_idx = (argc > 1) ? std::atoi(argv[1]) : -1;
    int ran = 0;
    for (int ci = 0; ci < int(sizeof(kCases) / sizeof(kCases[0])); ++ci) {
        if (only_idx >= 0 && ci != only_idx) continue;
        const auto& c = kCases[ci];

        PackedWeight w[5];
        int total_nb = 0;
        for (int i = 0; i < c.count; ++i) {
            w[i].build(c.n_out[i], c.is_u4[i], c.out_scale[i], c.seed * 23 + uint64_t(i + 1));
            total_nb += w[i].nb;
        }

        // Tightly allocate ONLY c.rows * 2048 floats flush against PROT_NONE guard page!
        GuardedMmapBuf x_buf;
        x_buf.alloc_tail_guarded(size_t(c.rows) * 2048u * sizeof(float), 16u);
        fill_x_pattern(reinterpret_cast<float*>(x_buf.ptr), c.rows, c.x_mode, c.seed * 23 + 9);
        x_buf.set_readonly(true);
        const float* x = reinterpret_cast<const float*>(x_buf.ptr);

        const float kSent = -98765.25f;
        std::vector<float> y_in[5], y_ref[5];
        for (int i = 0; i < c.count; ++i) {
            // Add trailing sentinel elements past logical rows*n_out to detect any OOB write!
            const size_t sz = size_t(c.rows) * size_t(c.n_out[i]) + 128u;
            y_in[i].assign(sz, kSent);
            y_ref[i].assign(sz, kSent);
        }

        cta->sched_mode = c.sched_mode;
        if (c.rows <= 2) {
            // Include blk == total_nb to verify early-exit CTA-uniformity & zero OOB!
            for (int blk = 0; blk <= total_nb; ++blk) {
                execute_cta(dim3(unsigned(blk), 0u, 0u), [&]() {
                    if (c.count == 4) {
                        imma_mixed4_u4u8_rN_kernel<2>(
                            x, c.rows,
                            w[0].buf.ptr, w[0].scales_off, w[0].wsums_off, y_in[0].data(), w[0].n_out, w[0].nb, w[0].out_scale, w[0].is_u4,
                            w[1].buf.ptr, w[1].scales_off, w[1].wsums_off, y_in[1].data(), w[1].n_out, w[1].nb, w[1].out_scale, w[1].is_u4,
                            w[2].buf.ptr, w[2].scales_off, w[2].wsums_off, y_in[2].data(), w[2].n_out, w[2].nb, w[2].out_scale, w[2].is_u4,
                            w[3].buf.ptr, w[3].scales_off, w[3].wsums_off, y_in[3].data(), w[3].n_out, w[3].nb, w[3].out_scale, w[3].is_u4);
                    } else {
                        imma_mixed5_u4u8_rN_kernel<2>(
                            x, c.rows,
                            w[0].buf.ptr, w[0].scales_off, w[0].wsums_off, y_in[0].data(), w[0].n_out, w[0].nb, w[0].out_scale, w[0].is_u4,
                            w[1].buf.ptr, w[1].scales_off, w[1].wsums_off, y_in[1].data(), w[1].n_out, w[1].nb, w[1].out_scale, w[1].is_u4,
                            w[2].buf.ptr, w[2].scales_off, w[2].wsums_off, y_in[2].data(), w[2].n_out, w[2].nb, w[2].out_scale, w[2].is_u4,
                            w[3].buf.ptr, w[3].scales_off, w[3].wsums_off, y_in[3].data(), w[3].n_out, w[3].nb, w[3].out_scale, w[3].is_u4,
                            w[4].buf.ptr, w[4].scales_off, w[4].wsums_off, y_in[4].data(), w[4].n_out, w[4].nb, w[4].out_scale, w[4].is_u4);
                    }
                });
            }
        } else {
            const unsigned gy = unsigned((c.rows + 3) >> 2);
            // Include by == gy (rem_rows <= 0) & blk == total_nb to verify CTA-uniform guards!
            for (unsigned by = 0; by <= gy; ++by) {
                for (int blk = 0; blk <= total_nb; ++blk) {
                    execute_cta(dim3(unsigned(blk), by, 0u), [&]() {
                        if (c.count == 4) {
                            imma_mixed4_u4u8_rN_kernel<4>(
                                x, c.rows,
                                w[0].buf.ptr, w[0].scales_off, w[0].wsums_off, y_in[0].data(), w[0].n_out, w[0].nb, w[0].out_scale, w[0].is_u4,
                                w[1].buf.ptr, w[1].scales_off, w[1].wsums_off, y_in[1].data(), w[1].n_out, w[1].nb, w[1].out_scale, w[1].is_u4,
                                w[2].buf.ptr, w[2].scales_off, w[2].wsums_off, y_in[2].data(), w[2].n_out, w[2].nb, w[2].out_scale, w[2].is_u4,
                                w[3].buf.ptr, w[3].scales_off, w[3].wsums_off, y_in[3].data(), w[3].n_out, w[3].nb, w[3].out_scale, w[3].is_u4);
                        } else {
                            imma_mixed5_u4u8_rN_kernel<4>(
                                x, c.rows,
                                w[0].buf.ptr, w[0].scales_off, w[0].wsums_off, y_in[0].data(), w[0].n_out, w[0].nb, w[0].out_scale, w[0].is_u4,
                                w[1].buf.ptr, w[1].scales_off, w[1].wsums_off, y_in[1].data(), w[1].n_out, w[1].nb, w[1].out_scale, w[1].is_u4,
                                w[2].buf.ptr, w[2].scales_off, w[2].wsums_off, y_in[2].data(), w[2].n_out, w[2].nb, w[2].out_scale, w[2].is_u4,
                                w[3].buf.ptr, w[3].scales_off, w[3].wsums_off, y_in[3].data(), w[3].n_out, w[3].nb, w[3].out_scale, w[3].is_u4,
                                w[4].buf.ptr, w[4].scales_off, w[4].wsums_off, y_in[4].data(), w[4].n_out, w[4].nb, w[4].out_scale, w[4].is_u4);
                        }
                    });
                }
            }
        }

        // Reference: real prequant_rN_kernel<2/4/8>
        std::vector<uint32_t> x_u32, x_sums;
        std::vector<float> x_scales;
        ref_quant_compact_u8_2048(x, c.rows, x_u32, x_scales, x_sums);
        for (int blk = 0; blk < total_nb; ++blk) {
            execute_cta(dim3(unsigned(blk), 0u, 0u), [&]() {
                if (c.count == 4) {
                    if (c.rows <= 2) {
                        imma_mixed4_u4u8_prequant_rN_kernel<2>(
                            x_u32.data(), x_scales.data(), x_sums.data(), c.rows,
                            w[0].buf.ptr, w[0].scales_off, w[0].wsums_off, y_ref[0].data(), w[0].n_out, w[0].nb, w[0].out_scale, w[0].is_u4,
                            w[1].buf.ptr, w[1].scales_off, w[1].wsums_off, y_ref[1].data(), w[1].n_out, w[1].nb, w[1].out_scale, w[1].is_u4,
                            w[2].buf.ptr, w[2].scales_off, w[2].wsums_off, y_ref[2].data(), w[2].n_out, w[2].nb, w[2].out_scale, w[2].is_u4,
                            w[3].buf.ptr, w[3].scales_off, w[3].wsums_off, y_ref[3].data(), w[3].n_out, w[3].nb, w[3].out_scale, w[3].is_u4);
                    } else if (c.rows <= 4) {
                        imma_mixed4_u4u8_prequant_rN_kernel<4>(
                            x_u32.data(), x_scales.data(), x_sums.data(), c.rows,
                            w[0].buf.ptr, w[0].scales_off, w[0].wsums_off, y_ref[0].data(), w[0].n_out, w[0].nb, w[0].out_scale, w[0].is_u4,
                            w[1].buf.ptr, w[1].scales_off, w[1].wsums_off, y_ref[1].data(), w[1].n_out, w[1].nb, w[1].out_scale, w[1].is_u4,
                            w[2].buf.ptr, w[2].scales_off, w[2].wsums_off, y_ref[2].data(), w[2].n_out, w[2].nb, w[2].out_scale, w[2].is_u4,
                            w[3].buf.ptr, w[3].scales_off, w[3].wsums_off, y_ref[3].data(), w[3].n_out, w[3].nb, w[3].out_scale, w[3].is_u4);
                    } else {
                        imma_mixed4_u4u8_prequant_rN_kernel<8>(
                            x_u32.data(), x_scales.data(), x_sums.data(), c.rows,
                            w[0].buf.ptr, w[0].scales_off, w[0].wsums_off, y_ref[0].data(), w[0].n_out, w[0].nb, w[0].out_scale, w[0].is_u4,
                            w[1].buf.ptr, w[1].scales_off, w[1].wsums_off, y_ref[1].data(), w[1].n_out, w[1].nb, w[1].out_scale, w[1].is_u4,
                            w[2].buf.ptr, w[2].scales_off, w[2].wsums_off, y_ref[2].data(), w[2].n_out, w[2].nb, w[2].out_scale, w[2].is_u4,
                            w[3].buf.ptr, w[3].scales_off, w[3].wsums_off, y_ref[3].data(), w[3].n_out, w[3].nb, w[3].out_scale, w[3].is_u4);
                    }
                } else {
                    if (c.rows <= 2) {
                        imma_mixed5_u4u8_prequant_rN_kernel<2>(
                            x_u32.data(), x_scales.data(), x_sums.data(), c.rows,
                            w[0].buf.ptr, w[0].scales_off, w[0].wsums_off, y_ref[0].data(), w[0].n_out, w[0].nb, w[0].out_scale, w[0].is_u4,
                            w[1].buf.ptr, w[1].scales_off, w[1].wsums_off, y_ref[1].data(), w[1].n_out, w[1].nb, w[1].out_scale, w[1].is_u4,
                            w[2].buf.ptr, w[2].scales_off, w[2].wsums_off, y_ref[2].data(), w[2].n_out, w[2].nb, w[2].out_scale, w[2].is_u4,
                            w[3].buf.ptr, w[3].scales_off, w[3].wsums_off, y_ref[3].data(), w[3].n_out, w[3].nb, w[3].out_scale, w[3].is_u4,
                            w[4].buf.ptr, w[4].scales_off, w[4].wsums_off, y_ref[4].data(), w[4].n_out, w[4].nb, w[4].out_scale, w[4].is_u4);
                    } else if (c.rows <= 4) {
                        imma_mixed5_u4u8_prequant_rN_kernel<4>(
                            x_u32.data(), x_scales.data(), x_sums.data(), c.rows,
                            w[0].buf.ptr, w[0].scales_off, w[0].wsums_off, y_ref[0].data(), w[0].n_out, w[0].nb, w[0].out_scale, w[0].is_u4,
                            w[1].buf.ptr, w[1].scales_off, w[1].wsums_off, y_ref[1].data(), w[1].n_out, w[1].nb, w[1].out_scale, w[1].is_u4,
                            w[2].buf.ptr, w[2].scales_off, w[2].wsums_off, y_ref[2].data(), w[2].n_out, w[2].nb, w[2].out_scale, w[2].is_u4,
                            w[3].buf.ptr, w[3].scales_off, w[3].wsums_off, y_ref[3].data(), w[3].n_out, w[3].nb, w[3].out_scale, w[3].is_u4,
                            w[4].buf.ptr, w[4].scales_off, w[4].wsums_off, y_ref[4].data(), w[4].n_out, w[4].nb, w[4].out_scale, w[4].is_u4);
                    } else {
                        imma_mixed5_u4u8_prequant_rN_kernel<8>(
                            x_u32.data(), x_scales.data(), x_sums.data(), c.rows,
                            w[0].buf.ptr, w[0].scales_off, w[0].wsums_off, y_ref[0].data(), w[0].n_out, w[0].nb, w[0].out_scale, w[0].is_u4,
                            w[1].buf.ptr, w[1].scales_off, w[1].wsums_off, y_ref[1].data(), w[1].n_out, w[1].nb, w[1].out_scale, w[1].is_u4,
                            w[2].buf.ptr, w[2].scales_off, w[2].wsums_off, y_ref[2].data(), w[2].n_out, w[2].nb, w[2].out_scale, w[2].is_u4,
                            w[3].buf.ptr, w[3].scales_off, w[3].wsums_off, y_ref[3].data(), w[3].n_out, w[3].nb, w[3].out_scale, w[3].is_u4,
                            w[4].buf.ptr, w[4].scales_off, w[4].wsums_off, y_ref[4].data(), w[4].n_out, w[4].nb, w[4].out_scale, w[4].is_u4);
                    }
                }
            });
        }

        for (int i = 0; i < c.count; ++i) {
            const size_t logical = size_t(c.rows) * size_t(c.n_out[i]);
            require_bit_eq(y_in[i].data(), y_ref[i].data(), logical, std::string(c.name) + " m" + std::to_string(i), "y");
            for (size_t k = logical; k < y_in[i].size(); ++k) {
                require(y_in[i][k] == kSent, "mixed45 overwrote trailing sentinel past rows*logical_n_out");
            }
        }
        ++ran;
    }
    std::printf("R4_MIXED45_0SHFL_PASS cases=%d\n", ran);
    return 0;
}
'''
    cpp = FIBER_RUNTIME_CPP + "\n" + "\n".join(parts) + "\n" + driver
    return compile_cached_cpp(cpp, tag)

# =============================================================================
# Section 6: R5 Env Fail-Closed, Dispatch & Seams Routing, No-Mutation Guards
# =============================================================================

def rewrite_launches_to_recorder(host_src: str) -> str:
    """Rewrite CUDA `kernel<T><<<grid, block, ...>>>(args)` into `record_launch("kernel<T>", as_dim3(grid), blk, args)`."""
    out: List[str] = []
    i = 0
    pat = re.compile(r"\b([A-Za-z_]\w*)(?:\s*<([^>;(){}=\n]+)>)?\s*<<<")
    while i < len(host_src):
        m = pat.search(host_src, i)
        if not m:
            out.append(host_src[i:])
            break
        out.append(host_src[i : m.start()])
        kname = m.group(1)
        targs = (m.group(2) or "").strip()
        j = m.end()
        paren = 0
        chev = -1
        while j < len(host_src) - 2:
            c = host_src[j]
            if c == "(":
                paren += 1
            elif c == ")":
                paren -= 1
            elif paren == 0 and host_src[j : j + 3] == ">>>":
                chev = j
                break
            j += 1
        assert chev > 0, f"Unclosed <<< launch for {kname}"
        cfg = host_src[m.end() : chev]
        parts: List[str] = []
        cur: List[str] = []
        dp = 0
        for ch in cfg:
            if ch == "(":
                dp += 1
            elif ch == ")":
                dp -= 1
            if ch == "," and dp == 0:
                parts.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        if cur:
            parts.append("".join(cur).strip())
        grid_expr = parts[0] if len(parts) >= 1 else "1u"
        blk_expr = parts[1] if len(parts) >= 2 else "256u"
        call_open = host_src.find("(", chev + 3)
        assert call_open > 0, f"Missing call paren after >>> for {kname}"
        call_close = find_matching_delim(host_src, call_open, "(", ")")
        assert call_close > call_open, f"Unclosed call paren for {kname}"
        args_str = host_src[call_open + 1 : call_close].strip()
        label = f"{kname}<{targs}>" if targs else kname
        if targs:
            # Handle template param R inside label cleanly at runtime if R is a constexpr template var
            out.append(f"record_launch_tpl<{targs}>(\"{kname}\", as_dim3({grid_expr}), unsigned({blk_expr}), {args_str})")
        else:
            out.append(f"record_launch(\"{label}\", as_dim3({grid_expr}), unsigned({blk_expr}), {args_str})")
        i = call_close + 1
    return "".join(out)


DISPATCH_PRELUDE_CPP = r'''
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
static inline dim3 as_dim3(dim3 d) { return d; }
static inline dim3 as_dim3(unsigned x) { return dim3(x, 1u, 1u); }
static inline dim3 as_dim3(int x) { return dim3(unsigned(x), 1u, 1u); }
using cudaStream_t = void*;

struct ImmaCompactX {
    const uint32_t* x_u32 = nullptr;
    const float* x_scales = nullptr;
    const uint32_t* x_sums = nullptr;
    int n_in = 0;
    int rows = 0;
};
struct ImmaGrMatDesc {
    const void* base = nullptr;
    size_t scales_off = 0;
    size_t wsums_off = 0;
    int n_in = 0;
    int n_out = 0;
    int n_out_padded = 0;
    bool is_u4 = false;
    float out_scale = 1.0f;
    bool is_u3 = false;
    size_t smooth_off = 0;
};
struct ImmaGdnSeqConv4 {
    int n_seq = 0;
    int first0 = 0, rows0 = 0;
    int first1 = 0, rows1 = 0;
    int first2 = 0, rows2 = 0;
    int first3 = 0, rows3 = 0;
    float* past0 = nullptr; float* snap0 = nullptr;
    float* past1 = nullptr; float* snap1 = nullptr;
    float* past2 = nullptr; float* snap2 = nullptr;
    float* past3 = nullptr; float* snap3 = nullptr;
    const uint8_t* d_parity = nullptr;
};

struct LaunchRec {
    std::string name;
    dim3 grid;
    unsigned blk;
    std::string extra;
};
static std::vector<LaunchRec> g_launches;

static std::string collect_launch_extra() { return ""; }
template <typename First, typename... Rest>
static std::string collect_launch_extra(const First& f, const Rest&... r) {
    std::string s;
    using T = std::decay_t<First>;
    if constexpr (std::is_same_v<T, bool>) {
        s.push_back(f ? '4' : '8');
    } else if constexpr (std::is_same_v<T, ImmaGdnSeqConv4>) {
        s += (f.d_parity != nullptr) ? "dp=1" : "dp=0";
    }
    return s + collect_launch_extra(r...);
}

// Specialized capture for mixed4/mixed5 u4_i ordering & seqs4 d_parity verification
template <int R, typename... Args>
static void record_launch_tpl(const char* name, dim3 g, unsigned blk, Args&&... args) {
    std::string full = std::string(name) + "<" + std::to_string(R) + ">";
    g_launches.push_back({full, g, blk, collect_launch_extra(args...)});
}

#define record_launch(name, g, blk, ...) \
    g_launches.push_back({(name), (g), (blk), collect_launch_extra(__VA_ARGS__)})
'''


ENV_TEST_MATRIX: Tuple[Tuple[str, Optional[str], Optional[int]], ...] = (
    ("unset",      None,   0),
    ("empty",      "",     0),
    ("zero",       "0",    0),
    ("one_r2",     "1",    1),
    ("two_r2s4",   "2",    2),
    ("bad_3",      "3",    None),
    ("bad_neg1",   "-1",   None),
    ("bad_00",     "00",   None),
    ("bad_01",     "01",   None),
    ("bad_10",     "10",   None),
    ("bad_sp1",    " 1",   None),
    ("bad_1sp",    "1 ",   None),
    ("bad_true",   "true", None),
    ("bad_yes",    "yes",  None),
)


def build_env_probe_exe(hip_raw: str, tag: str = "x10b2_env_probe") -> pathlib.Path:
    hip_dev = strip_comments(preprocess_view(hip_raw, MUSA_DEV_MACROS))
    env_fn = extract_function(hip_dev, "imma_musa_gdn_inline_0shfl_mode")
    assert env_fn is not None, "Missing imma_musa_gdn_inline_0shfl_mode"
    cpp = f"""
#include <cstdio>
#include <cstdlib>
{env_fn}
int main() {{
    int m = imma_musa_gdn_inline_0shfl_mode();
    std::printf("MODE=%d\\n", m);
    return 0;
}}
"""
    return compile_cached_cpp(cpp, tag)


def build_r2_dispatch_exe(hip_raw: str, tag: str = "x10b2_r2_dispatch") -> pathlib.Path:
    hip_dev = strip_comments(preprocess_view(hip_raw, MUSA_DEV_MACROS))
    fns = [
        extract_function(hip_dev, "imma_musa_gdn_prequant_r2_enabled"),
        extract_function(hip_dev, "imma_musa_gdn_inline_r2_enabled"),
        extract_function(hip_dev, "imma_musa_gdn_inline_0shfl_mode"),
        extract_function(hip_dev, "imma_mixed2_u4u8_prequant_gdn_conv_r2"),
        extract_function(hip_dev, "imma_mixed2_gdn_conv_gates_r2"),
    ]
    for idx, fn in enumerate(fns):
        assert fn is not None, f"Missing R2 dispatch function idx={idx}"
    rewritten = "\n".join(rewrite_launches_to_recorder(fn) for fn in fns if fn)
    stubs = r'''
static bool g_scratch_ok = true;
static bool g_serp_ok = true;
static uint32_t g_cx_u32[16]{};
static float g_cx_sc[4]{};
static uint32_t g_cx_su[4]{};

static bool imma_quant_compact_u8_gdn_scratch(const float* x, int n_in, int rows, void* stream, ImmaCompactX* out) noexcept {
    if (!g_scratch_ok || !x || !stream || !out) return false;
    g_launches.push_back({"imma_quant_compact_u8_gdn_scratch", dim3(unsigned(rows), 1u, 1u), 256u, ""});
    out->x_u32 = g_cx_u32; out->x_scales = g_cx_sc; out->x_sums = g_cx_su;
    out->n_in = n_in; out->rows = rows;
    return true;
}
static bool imma_launch_gdn_mixed2_conv_gates_serp_r2(
    const ImmaGrMatDesc&, const ImmaGrMatDesc&, int nb_wqkv,
    const float*, float*, const float*, float*, float*,
    const float*, const float*, float*, float*, int, int,
    float*, size_t, unsigned, cudaStream_t) {
    if (!g_serp_ok) return false;
    g_launches.push_back({"serp_r2_fallback", dim3(unsigned(nb_wqkv), 1u, 1u), 256u, ""});
    return true;
}
'''
    driver = r'''
int main(int argc, char** argv) {
    // Args: mode_cmd [aligned=1] [scratch_ok=1] [serp_ok=1] [stream_ok=1] [prod192=0]
    std::string cmd = (argc > 1) ? argv[1] : "dispatch";
    bool aligned = (argc > 2) ? (std::atoi(argv[2]) != 0) : true;
    g_scratch_ok = (argc > 3) ? (std::atoi(argv[3]) != 0) : true;
    g_serp_ok = (argc > 4) ? (std::atoi(argv[4]) != 0) : true;
    bool stream_ok = (argc > 5) ? (std::atoi(argv[5]) != 0) : true;
    bool prod192 = (argc > 6) ? (std::atoi(argv[6]) != 0) : false;

    alignas(16) float x_raw[4096 + 4]{};
    const float* x_ptr = aligned ? x_raw : (x_raw + 1); // +4 B misaligned
    alignas(16) uint8_t wq_buf[64]{}, ba_buf[64]{};
    float conv_w[16]{}, dt[16]{}, a_v[16]{};
    const uint8_t kFill = 0x5Au;
    std::vector<uint8_t> qg(128, kFill), past(128, kFill), qkv(128, kFill), alpha(128, kFill), beta(128, kFill), snap(128, kFill);

    // prod192=1: real Qwen3.5 GDN geometry (k=16, v=32 -> conv=8192, d_inner=4096, wqkv=12288 -> nb=192, ba=64)
    const int k_heads = prod192 ? 16 : 2;
    const int v_heads = prod192 ? 32 : 4;
    const int wqkv_no = prod192 ? 12288 : 1536;
    const int ba_no = 2 * v_heads;
    ImmaGrMatDesc wqkv{wq_buf, 16u, 32u, 2048, wqkv_no, wqkv_no, true, 1.0f, false, 0u};
    ImmaGrMatDesc ba{ba_buf, 16u, 32u, 2048, ba_no, 64, false, 1.0f, false, 0u};
    int dummy_stream = 1;
    void* st = stream_ok ? static_cast<void*>(&dummy_stream) : nullptr;

    if (cmd == "dispatch") {
        g_launches.clear();
        bool ok = imma_mixed2_gdn_conv_gates_r2(
            wqkv, ba, x_ptr,
            reinterpret_cast<float*>(qg.data()), conv_w, reinterpret_cast<float*>(past.data()),
            reinterpret_cast<float*>(qkv.data()), dt, a_v,
            reinterpret_cast<float*>(alpha.data()), reinterpret_cast<float*>(beta.data()),
            k_heads, v_heads, reinterpret_cast<float*>(snap.data()), 32u, 3u, st);
        std::printf("OK=%d COUNT=%zu", ok ? 1 : 0, g_launches.size());
        for (const auto& l : g_launches) {
            std::printf(" | %s:%u,%u,%u", l.name.c_str(), l.grid.x, l.grid.y, l.blk);
        }
        std::printf("\n");
        return 0;
    }

    // Guard cases (6 invalid R2 configurations -> false, 0 launches, 0 byte mutation)
    int bad_passed = 0;
    auto check_bad = [&](const char* label, ImmaGrMatDesc wq, ImmaGrMatDesc b, const float* xp, int kh, int vh) {
        g_launches.clear();
        bool ok = imma_mixed2_gdn_conv_gates_r2(
            wq, b, xp,
            reinterpret_cast<float*>(qg.data()), conv_w, reinterpret_cast<float*>(past.data()),
            reinterpret_cast<float*>(qkv.data()), dt, a_v,
            reinterpret_cast<float*>(alpha.data()), reinterpret_cast<float*>(beta.data()),
            kh, vh, reinterpret_cast<float*>(snap.data()), 32u, 3u, st);
        if (ok || !g_launches.empty()) {
            std::fprintf(stderr, "R2_GUARD_FAIL:%s ok=%d launches=%zu\n", label, int(ok), g_launches.size());
            std::exit(2);
        }
        for (auto* v : {&qg, &past, &qkv, &alpha, &beta, &snap}) {
            for (uint8_t by : *v) if (by != kFill) {
                std::fprintf(stderr, "R2_GUARD_MUTATED:%s\n", label);
                std::exit(3);
            }
        }
        ++bad_passed;
    };
    { auto w = wqkv; w.n_in = 1024; check_bad("wqkv_nin_1024", w, ba, x_raw, k_heads, v_heads); }
    { auto w = wqkv; w.is_u4 = false; check_bad("wqkv_not_u4", w, ba, x_raw, k_heads, v_heads); }
    { auto w = wqkv; w.is_u3 = true; check_bad("wqkv_u3", w, ba, x_raw, k_heads, v_heads); }
    { auto b = ba; b.is_u4 = true; check_bad("ba_is_u4", wqkv, b, x_raw, k_heads, v_heads); }
    { auto b = ba; b.n_out_padded = 128; check_bad("ba_np_128", wqkv, b, x_raw, k_heads, v_heads); }
    { check_bad("null_x", wqkv, ba, nullptr, k_heads, v_heads); }
    std::printf("R2_GUARDS_PASS=%d\n", bad_passed);
    return 0;
}
'''
    cpp = DISPATCH_PRELUDE_CPP + "\n" + stubs + "\n" + rewritten + "\n" + driver
    return compile_cached_cpp(cpp, tag)


def build_seqs4_seams_dispatch_exe(hip_raw: str, seams_raw: str, tag: str = "x10b2_seqs4_seams") -> pathlib.Path:
    hip_dev = strip_comments(preprocess_view(hip_raw, MUSA_DEV_MACROS))
    seams_dev = strip_comments(preprocess_view(seams_raw, MUSA_DEV_MACROS))

    fn_env = extract_function(hip_dev, "imma_musa_gdn_inline_0shfl_mode")
    fn_inline = extract_function(hip_dev, "imma_mixed2_u4u8_inline_gdn_conv_seqs4")
    fn_preq = extract_function(hip_dev, "imma_mixed2_u4u8_prequant_gdn_conv_seqs4")
    fn_seams_env = extract_function(seams_dev, "musa_gdn_fuse_conv_seqs4_enabled")
    fn_seams = extract_function(seams_dev, "herd_imma_gdn_mixed2_conv_gates_seqs4")
    for nm, f in (
        ("imma_musa_gdn_inline_0shfl_mode", fn_env),
        ("imma_mixed2_u4u8_inline_gdn_conv_seqs4", fn_inline),
        ("imma_mixed2_u4u8_prequant_gdn_conv_seqs4", fn_preq),
        ("musa_gdn_fuse_conv_seqs4_enabled", fn_seams_env),
        ("herd_imma_gdn_mixed2_conv_gates_seqs4", fn_seams),
    ):
        assert f is not None, f"Missing {nm}"

    gm_block = "\n".join([
        "namespace gm {",
        "using ::ImmaCompactX;",
        "using ::ImmaGrMatDesc;",
        "using ::ImmaGdnSeqConv4;",
        "struct ImmaU4DenseMeta { const void* base; size_t scales_off; size_t wsums_off; int n_in; int n_out; int n_out_padded; bool is_u3; };",
        "struct ImmaU8Meta { const void* base; size_t scales_off; size_t wsums_off; int n_in; int n_out; int n_out_padded; };",
        "static bool g_tp2_hit = false;",
        "static bool g_wqkv_is_u3 = false;",
        "static bool g_scratch_ok = true;",
        "static ImmaU4DenseMeta g_u4_meta{};",
        "static ImmaU8Meta g_u8_meta{};",
        "static uint32_t g_cx_u32[16]{}; static float g_cx_sc[8]{}; static uint32_t g_cx_su[8]{};",
        "static const void* tp2_lookup_dense(const void*) { return g_tp2_hit ? reinterpret_cast<const void*>(1) : nullptr; }",
        "static const ImmaU4DenseMeta* imma_lookup_u4_dense(const void* p) { if (!p) return nullptr; g_u4_meta.is_u3 = g_wqkv_is_u3; return &g_u4_meta; }",
        "static const ImmaU8Meta* imma_lookup_u8(const void* p) { return p ? &g_u8_meta : nullptr; }",
        "static bool imma_quant_compact_u8_gdn_scratch(const float* x, int n_in, int rows, void* stream, ImmaCompactX* out) noexcept {",
        "    if (!g_scratch_ok || !x || !stream || !out) return false;",
        "    g_launches.push_back({\"imma_quant_compact_u8_gdn_scratch\", dim3(unsigned(rows), 1u, 1u), 256u, \"\"});",
        "    out->x_u32 = g_cx_u32; out->x_scales = g_cx_sc; out->x_sums = g_cx_su; out->n_in = n_in; out->rows = rows;",
        "    return true;",
        "}",
        rewrite_launches_to_recorder(fn_env),
        rewrite_launches_to_recorder(fn_inline),
        rewrite_launches_to_recorder(fn_preq),
        "} // namespace gm",
    ])
    seams_clean = (
        "static struct { bool active = false; const uint8_t* d_parity = nullptr; } g_packed_dparity{};\n"
        + re.sub(r'extern\s+"C"\s+__attribute__\s*\(\(\s*visibility\s*\(\s*"default"\s*\)\s*\)\)\s*', "", fn_seams)
    )

    driver = r'''
int main(int argc, char** argv) {
    std::string cmd = (argc > 1) ? argv[1] : "seams";
    int rows = (argc > 2) ? std::atoi(argv[2]) : 4;
    bool aligned = (argc > 3) ? (std::atoi(argv[3]) != 0) : true;
    gm::g_wqkv_is_u3 = (argc > 4) ? (std::atoi(argv[4]) != 0) : false;
    gm::g_tp2_hit = (argc > 5) ? (std::atoi(argv[5]) != 0) : false;
    gm::g_scratch_ok = (argc > 6) ? (std::atoi(argv[6]) != 0) : true;
    int dparity_mode = (argc > 7) ? std::atoi(argv[7]) : 0; // 0=off/null, 1=active+ptr, 2=inactive+nonnull_ptr
    bool prod192 = (argc > 8) ? (std::atoi(argv[8]) != 0) : false;

    static const uint8_t kParity[4] = {1u, 0u, 1u, 0u};
    g_packed_dparity.active = (dparity_mode == 1);
    g_packed_dparity.d_parity = (dparity_mode > 0) ? kParity : nullptr;

    alignas(16) float x_raw[8 * 2048 + 4]{};
    const float* x_ptr = aligned ? x_raw : (x_raw + 1);
    alignas(16) uint8_t wq_buf[64]{}, ba_buf[64]{};
    const int k_heads = prod192 ? 16 : 2;
    const int v_heads = prod192 ? 32 : 4;
    const int wqkv_no = prod192 ? 12288 : 1536;
    const int ba_no = 2 * v_heads;
    gm::g_u4_meta = {wq_buf, 16u, 32u, 2048, wqkv_no, wqkv_no, false};
    gm::g_u8_meta = {ba_buf, 16u, 32u, 2048, ba_no, 64};

    float conv_w[16]{}, dt[16]{}, a_v[16]{};
    const uint8_t kFill = 0xA3u;
    std::vector<uint8_t> qg(256, kFill), qkv(256, kFill), alpha(256, kFill), beta(256, kFill);
    std::vector<uint8_t> p0(64, kFill), p1(64, kFill), p2(64, kFill), p3(64, kFill);
    std::vector<uint8_t> s0(64, kFill), s1(64, kFill), s2(64, kFill), s3(64, kFill);
    int dummy_stream = 1;
    void* st = &dummy_stream;

    if (cmd == "seams") {
        int sf[4]{}, sr[4]{};
        float* sp[4] = {reinterpret_cast<float*>(p0.data()), reinterpret_cast<float*>(p1.data()),
                        reinterpret_cast<float*>(p2.data()), reinterpret_cast<float*>(p3.data())};
        float* ss[4] = {reinterpret_cast<float*>(s0.data()), reinterpret_cast<float*>(s1.data()),
                        reinterpret_cast<float*>(s2.data()), reinterpret_cast<float*>(s3.data())};
        int n_seq = 0;
        if (rows == 2) { n_seq = 2; sf[0] = 0; sr[0] = 1; sf[1] = 1; sr[1] = 1; }
        else if (rows == 3) { n_seq = 2; sf[0] = 0; sr[0] = 2; sf[1] = 2; sr[1] = 1; }
        else if (rows == 4) { n_seq = 2; sf[0] = 0; sr[0] = 2; sf[1] = 2; sr[1] = 2; }
        else if (rows == 5) { n_seq = 3; sf[0] = 0; sr[0] = 2; sf[1] = 2; sr[1] = 2; sf[2] = 4; sr[2] = 1; }
        else { n_seq = 4; sf[0] = 0; sr[0] = 2; sf[1] = 2; sr[1] = 2; sf[2] = 4; sr[2] = 2; sf[3] = 6; sr[3] = 2; }

        g_launches.clear();
        bool ok = herd_imma_gdn_mixed2_conv_gates_seqs4(
            wq_buf, 1.0f, 2048, wqkv_no, ba_buf, 1.0f, 2048, ba_no,
            x_ptr, rows, reinterpret_cast<float*>(qg.data()), conv_w,
            n_seq, sf, sr, sp, ss,
            reinterpret_cast<float*>(qkv.data()), dt, a_v,
            reinterpret_cast<float*>(alpha.data()), reinterpret_cast<float*>(beta.data()),
            k_heads, v_heads, st);
        std::printf("OK=%d COUNT=%zu", ok ? 1 : 0, g_launches.size());
        for (const auto& l : g_launches) {
            if (!l.extra.empty()) {
                std::printf(" | %s:%u,%u,%u:%s", l.name.c_str(), l.grid.x, l.grid.y, l.blk, l.extra.c_str());
            } else {
                std::printf(" | %s:%u,%u,%u", l.name.c_str(), l.grid.x, l.grid.y, l.blk);
            }
        }
        std::printf("\n");
        return 0;
    }

    // Direct fail-closed no-mutation guards on imma_mixed2_u4u8_inline_gdn_conv_seqs4 (requires mode=2 in env)
    ImmaGrMatDesc wqkv{wq_buf, 16u, 32u, 2048, 1536, 1536, true, 1.0f, false, 0u};
    ImmaGrMatDesc ba{ba_buf, 16u, 32u, 2048, 8, 64, false, 1.0f, false, 0u};
    ImmaGdnSeqConv4 sc_ok{};
    sc_ok.n_seq = 2;
    sc_ok.first0 = 0; sc_ok.rows0 = 2; sc_ok.past0 = reinterpret_cast<float*>(p0.data()); sc_ok.snap0 = reinterpret_cast<float*>(s0.data());
    sc_ok.first1 = 2; sc_ok.rows1 = 2; sc_ok.past1 = reinterpret_cast<float*>(p1.data()); sc_ok.snap1 = reinterpret_cast<float*>(s1.data());

    int passed = 0;
    auto check_bad = [&](const char* label, ImmaGrMatDesc wq, ImmaGrMatDesc b, const float* xp, int r, ImmaGdnSeqConv4 sc, int kh, int vh, void* stm) {
        g_launches.clear();
        bool ok = gm::imma_mixed2_u4u8_inline_gdn_conv_seqs4(
            wq, b, xp, r, reinterpret_cast<float*>(qg.data()), conv_w, sc,
            reinterpret_cast<float*>(qkv.data()), dt, a_v,
            reinterpret_cast<float*>(alpha.data()), reinterpret_cast<float*>(beta.data()),
            kh, vh, stm);
        if (ok || !g_launches.empty()) {
            std::fprintf(stderr, "SEQS4_GUARD_FAIL:%s ok=%d launches=%zu\n", label, int(ok), g_launches.size());
            std::exit(2);
        }
        for (auto* v : {&qg, &qkv, &alpha, &beta, &p0, &p1, &p2, &p3, &s0, &s1, &s2, &s3}) {
            for (uint8_t by : *v) if (by != kFill) {
                std::fprintf(stderr, "SEQS4_GUARD_MUTATED:%s\n", label);
                std::exit(3);
            }
        }
        ++passed;
    };

    check_bad("null_stream", wqkv, ba, x_raw, 4, sc_ok, k_heads, v_heads, nullptr);
    check_bad("misaligned_x", wqkv, ba, x_raw + 1, 4, sc_ok, k_heads, v_heads, st);
    check_bad("rows_0", wqkv, ba, x_raw, 0, sc_ok, k_heads, v_heads, st);
    check_bad("rows_5", wqkv, ba, x_raw, 5, sc_ok, k_heads, v_heads, st);
    { auto sc = sc_ok; sc.n_seq = 0; check_bad("nseq_0", wqkv, ba, x_raw, 4, sc, k_heads, v_heads, st); }
    { auto sc = sc_ok; sc.n_seq = 5; check_bad("nseq_5", wqkv, ba, x_raw, 4, sc, k_heads, v_heads, st); }
    { auto w = wqkv; w.n_in = 1024; check_bad("wq_nin_1024", w, ba, x_raw, 4, sc_ok, k_heads, v_heads, st); }
    { auto w = wqkv; w.is_u4 = false; check_bad("wq_not_u4", w, ba, x_raw, 4, sc_ok, k_heads, v_heads, st); }
    { auto w = wqkv; w.is_u3 = true; check_bad("wq_is_u3", w, ba, x_raw, 4, sc_ok, k_heads, v_heads, st); }
    { auto b = ba; b.is_u4 = true; check_bad("ba_is_u4", wqkv, b, x_raw, 4, sc_ok, k_heads, v_heads, st); }
    { auto b = ba; b.n_out_padded = 128; check_bad("ba_np_128", wqkv, b, x_raw, 4, sc_ok, k_heads, v_heads, st); }
    { check_bad("vh_33", wqkv, ba, x_raw, 4, sc_ok, k_heads, 33, st); }
    { auto w = wqkv; w.n_out = 1024; check_bad("wq_nout_mismatch", w, ba, x_raw, 4, sc_ok, k_heads, v_heads, st); }
    { auto sc = sc_ok; sc.first1 = 1; check_bad("sc_overlap", wqkv, ba, x_raw, 4, sc, k_heads, v_heads, st); }
    { auto sc = sc_ok; sc.rows1 = 1; check_bad("sc_hole", wqkv, ba, x_raw, 4, sc, k_heads, v_heads, st); }
    { auto sc = sc_ok; sc.rows0 = 3; sc.first1 = 3; sc.rows1 = 1; check_bad("sc_rows_gt2", wqkv, ba, x_raw, 4, sc, k_heads, v_heads, st); }
    { auto sc = sc_ok; sc.past1 = nullptr; check_bad("sc_null_past", wqkv, ba, x_raw, 4, sc, k_heads, v_heads, st); }
    { auto sc = sc_ok; sc.past1 = sc.past0; check_bad("sc_past_alias", wqkv, ba, x_raw, 4, sc, k_heads, v_heads, st); }

    // Also verify valid rows==1 single-seq succeeds at mode=2 with exact grid=nb_wqkv (24)!
    {
        ImmaGdnSeqConv4 sc1{};
        sc1.n_seq = 1; sc1.first0 = 0; sc1.rows0 = 1;
        sc1.past0 = reinterpret_cast<float*>(p0.data()); sc1.snap0 = nullptr;
        g_launches.clear();
        bool ok1 = gm::imma_mixed2_u4u8_inline_gdn_conv_seqs4(
            wqkv, ba, x_raw, 1, reinterpret_cast<float*>(qg.data()), conv_w, sc1,
            reinterpret_cast<float*>(qkv.data()), dt, a_v,
            reinterpret_cast<float*>(alpha.data()), reinterpret_cast<float*>(beta.data()),
            k_heads, v_heads, st);
        if (!ok1 || g_launches.size() != 1u || g_launches[0].grid.x != 24u) {
            std::fprintf(stderr, "SEQS4_R1_VALID_FAIL ok=%d launches=%zu\n", int(ok1), g_launches.size());
            std::exit(4);
        }
    }
    std::printf("SEQS4_GUARDS_PASS=%d\n", passed);
    return 0;
}
'''
    cpp = DISPATCH_PRELUDE_CPP + "\n" + gm_block + "\n" + fn_seams_env + "\n" + seams_clean + "\n" + driver
    return compile_cached_cpp(cpp, tag)


def build_mixed45_dispatch_exe(hip_raw: str, tag: str = "x10b2_mixed45_dispatch") -> pathlib.Path:
    hip_dev = strip_comments(preprocess_view(hip_raw, MUSA_DEV_MACROS))
    fn_dec = extract_function(hip_dev, "imma_mixed_u4u8_decode")
    assert fn_dec is not None, "Missing imma_mixed_u4u8_decode"
    rw = rewrite_launches_to_recorder(fn_dec)
    driver = r'''
int main(int argc, char** argv) {
    std::string cmd = (argc > 1) ? argv[1] : "dispatch";
    int count = (argc > 2) ? std::atoi(argv[2]) : 4;
    int rows = (argc > 3) ? std::atoi(argv[3]) : 2;

    alignas(16) float x_raw[8 * 2048 + 4]{};
    alignas(16) uint8_t wb[5][64]{};
    float ybuf[5][64]{};
    float* ys[5] = {ybuf[0], ybuf[1], ybuf[2], ybuf[3], ybuf[4]};
    // Interleaved U4, U8, U4, U8, U4 so U8-first reordering is unambiguously observable!
    ImmaGrMatDesc mats[5] = {
        {wb[0], 16u, 32u, 2048, 128, 128, true,  1.0f, false, 0u}, // nb=2
        {wb[1], 16u, 32u, 2048, 64,  64,  false, 1.0f, false, 0u}, // nb=1
        {wb[2], 16u, 32u, 2048, 192, 192, true,  1.0f, false, 0u}, // nb=3
        {wb[3], 16u, 32u, 2048, 128, 128, false, 1.0f, false, 0u}, // nb=2
        {wb[4], 16u, 32u, 2048, 64,  64,  true,  1.0f, false, 0u}, // nb=1
    };
    int dummy_stream = 1;
    void* st = &dummy_stream;

    if (cmd == "dispatch") {
        g_launches.clear();
        bool ok = imma_mixed_u4u8_decode(mats, ys, count, x_raw, rows, st);
        std::printf("OK=%d COUNT=%zu", ok ? 1 : 0, g_launches.size());
        for (const auto& l : g_launches) {
            std::printf(" | %s:%u,%u,%u:%s", l.name.c_str(), l.grid.x, l.grid.y, l.blk, l.extra.c_str());
        }
        std::printf("\n");
        return 0;
    }

    // 8 fail-closed guards on imma_mixed_u4u8_decode
    int passed = 0;
    auto check_bad = [&](const char* lbl, const ImmaGrMatDesc* ms, int cnt, const float* xp, int r, void* stm) {
        g_launches.clear();
        bool ok = imma_mixed_u4u8_decode(ms, ys, cnt, xp, r, stm);
        if (ok || !g_launches.empty()) {
            std::fprintf(stderr, "MIXED_GUARD_FAIL:%s ok=%d launches=%zu\n", lbl, int(ok), g_launches.size());
            std::exit(2);
        }
        ++passed;
    };
    check_bad("rows_0", mats, 4, x_raw, 0, st);
    check_bad("rows_9", mats, 4, x_raw, 9, st);
    check_bad("count_1", mats, 1, x_raw, 2, st);
    check_bad("count_6", mats, 6, x_raw, 2, st);
    check_bad("misaligned_x", mats, 4, x_raw + 1, 2, st);
    check_bad("null_stream", mats, 4, x_raw, 2, nullptr);
    { ImmaGrMatDesc m[4]; std::memcpy(m, mats, sizeof(m)); m[2].n_out_padded = 100; check_bad("np_not_mult64", m, 4, x_raw, 2, st); }
    { ImmaGrMatDesc m[4]; std::memcpy(m, mats, sizeof(m)); m[0].is_u3 = true; check_bad("u3_count4_reject", m, 4, x_raw, 2, st); }
    std::printf("MIXED_GUARDS_PASS=%d\n", passed);
    return 0;
}
'''
    cpp = DISPATCH_PRELUDE_CPP + "\n" + rw + "\n" + driver
    return compile_cached_cpp(cpp, tag)


def _run_with_env(exe: pathlib.Path, args: Sequence[str], env_overrides: Dict[str, Optional[str]]) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    for k in (ENV_INLINE_0SHFL, ENV_PREQUANT_R2, ENV_INLINE_R2, ENV_SEQS4, ENV_EPILOGUE, ENV_U8_FIRST):
        env.pop(k, None)
    for k, v in env_overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    return subprocess.run([str(exe), *args], env=env, capture_output=True, text=True, timeout=30)


# =============================================================================
# Section 7: R6 Adversarial Single-Fault Mutant Killing Matrix (20 Mutants)
# =============================================================================

def _replace_once_in_fn(src: str, fn_name: str, old: str, new: str, require_global: bool = False) -> str:
    fn = extract_function(src, fn_name, require_global=require_global)
    assert fn is not None, f"Mutant target fn not found: {fn_name}"
    assert old in fn, f"Mutant anchor not found inside {fn_name}: {old!r}"
    mut_fn = fn.replace(old, new, 1)
    idx = src.find(fn)
    assert idx >= 0
    return src[:idx] + mut_fn + src[idx + len(fn) :]


def run_single_mutant(
    mid: str, hpp_raw: str, hip_raw: str, seams_raw: str
) -> Tuple[str, bool, str]:
    """Apply one surgical single-fault mutation and assert our suite kills it with the expected signature."""
    if mid == "M01_R2_SMEM_OVERFLOW":
        mhip = _replace_once_in_fn(hip_raw, K_GDN_R2, "__shared__ float s_inv[2];", "__shared__ float s_inv[2]; __shared__ uint32_t s_bloat[128];", True)
        errs = audit_r1_x10b2_static(hpp_raw, mhip, seams_raw)
        codes = {c for c, _ in errs}
        killed = bool(codes & {"R1_SMEM_EXCEEDED", "R1_SMEM_PROBE_FAILED"})
        return (mid, killed, f"codes={sorted(codes)}")

    if mid == "M02_SEQS4_SMEM_OVERFLOW":
        mhip = _replace_once_in_fn(hip_raw, K_GDN_SEQS4, "__shared__ float s_inv[4];", "__shared__ float s_inv[4]; __shared__ uint32_t s_bloat[128];", True)
        errs = audit_r1_x10b2_static(hpp_raw, mhip, seams_raw)
        codes = {c for c, _ in errs}
        killed = bool(codes & {"R1_SMEM_EXCEEDED", "R1_SMEM_PROBE_FAILED"})
        return (mid, killed, f"codes={sorted(codes)}")

    if mid == "M03_MIXED45_SHFL_REGRESS":
        mhip = _replace_once_in_fn(hip_raw, H_Q_0SHFL_R2, "const int tid = int(threadIdx.x);", "const int tid = int(threadIdx.x); (void)__shfl_xor_sync(0xffffffffu, tid, 1);")
        errs = audit_r1_x10b2_static(hpp_raw, mhip, seams_raw)
        codes = {c for c, _ in errs}
        return (mid, "R1_SHFL_FORBIDDEN" in codes, f"codes={sorted(codes)}")

    if mid == "M04_GDN_R2_SLOW_EXPF":
        mhip = _replace_once_in_fn(hip_raw, K_GDN_R2, "qkv_out[mr] = sum0 * herd::musa_math::sigmoidf_fast(sum0);", "qkv_out[mr] = sum0 * (1.0f / (1.0f + expf(-sum0)));", True)
        errs = audit_r1_x10b2_static(hpp_raw, mhip, seams_raw)
        codes = {c for c, _ in errs}
        return (mid, "R1_SLOW_SFU_FORBIDDEN" in codes, f"codes={sorted(codes)}")

    if mid == "M05_SEQS4_LSUM_SPILL":
        mhip = _replace_once_in_fn(hip_raw, K_GDN_SEQS4, "uint32_t lsum_a = 0u, lsum_b = 0u;", "uint32_t lsum_a = 0u, lsum_b = 0u, lsum_c = 0u, lsum_d = 0u;", True)
        errs = audit_r1_x10b2_static(hpp_raw, mhip, seams_raw)
        codes = {c for c, _ in errs}
        return (mid, "R1_SEQS4_LSUM_REG_BUDGET" in codes, f"codes={sorted(codes)}")

    if mid == "M06_ROUTER_LEGACY_POLLUTED":
        mhip = _replace_once_in_fn(hip_raw, "imma_u8_router_shgate_inline_rN_kernel", "inline_quant_fp32_2048_r2_half0(", "inline_quant_fp32_2048_0shfl_r2(", True)
        errs = audit_r1_x10b2_static(hpp_raw, mhip, seams_raw)
        codes = {c for c, _ in errs}
        return (mid, "R1_ROUTER_LEGACY_BROKEN" in codes, f"codes={sorted(codes)}")

    if mid == "M07_R2_GRID_TAIL_WAVE":
        mhip = _replace_once_in_fn(hip_raw, "imma_mixed2_gdn_conv_gates_r2", f"{K_GDN_R2}<<<unsigned(nb_wqkv), 256, 0, s>>>(", f"{K_GDN_R2}<<<unsigned(nb_wqkv + 1), 256, 0, s>>>(")
        errs = audit_r1_x10b2_static(hpp_raw, mhip, seams_raw)
        codes = {c for c, _ in errs}
        return (mid, "R1_R2_GRID_NOT_NB_WQKV" in codes, f"codes={sorted(codes)}")

    if mid == "M08_SEQS4_MODE_GATE_LEAK":
        mhip = _replace_once_in_fn(hip_raw, "imma_mixed2_u4u8_inline_gdn_conv_seqs4", "if (imma_musa_gdn_inline_0shfl_mode() < 2) return false;", "if (imma_musa_gdn_inline_0shfl_mode() < 1) return false;")
        errs = audit_r1_x10b2_static(hpp_raw, mhip, seams_raw)
        exe = build_seqs4_seams_dispatch_exe(mhip, seams_raw, tag="mut_m08")
        p = _run_with_env(exe, ["seams", "4", "1", "0", "0", "1"], {ENV_INLINE_0SHFL: "1"})
        leaked_inline = K_GDN_SEQS4 in p.stdout
        return (mid, ("R1_SEQS4_MODE_GATE_WRONG" in {c for c, _ in errs}) and leaked_inline, f"r1={errs[:1]} out={p.stdout.strip()}")

    if mid == "M09_R2_MISSING_WAR_BEFORE_LSUM":
        mhip = _replace_once_in_fn(hip_raw, K_GDN_R2, "__syncthreads(); // WAR barrier before reducing lsum0/lsum1 in sm.red_u.", "/* removed WAR barrier */", True)
        exe = build_gdn_r2_fiber_exe(mhip, tag="mut_m09")
        p = subprocess.run([str(exe), "0"], capture_output=True, text=True, timeout=30)
        killed = p.returncode != 0 and any(tok in p.stderr for tok in ("SMEM_WAR_RACE", "SMEM_RAW_RACE", "SMEM_WAW_RACE"))
        return (mid, killed, f"rc={p.returncode} err={p.stderr.strip()[:180]}")

    if mid == "M10_R2_MISSING_BARRIER_BETWEEN_PASSES":
        mhip = _replace_once_in_fn(hip_raw, K_GDN_R2, "load_chunk(p + 1);\n            __syncthreads();", "load_chunk(p + 1);", True)
        exe = build_gdn_r2_fiber_exe(mhip, tag="mut_m10")
        p = subprocess.run([str(exe), "0"], capture_output=True, text=True, timeout=30)
        killed = p.returncode != 0 and any(tok in p.stderr for tok in ("SMEM_RAW_RACE", "SMEM_WAR_RACE", "SMEM_WAW_RACE", "bit mismatch"))
        return (mid, killed, f"rc={p.returncode} err={p.stderr.strip()[:180]}")

    if mid == "M11_R2_NON_FMAF_CONV_DRIFT":
        mhip = _replace_once_in_fn(
            hip_raw, K_GDN_R2,
            "const float sum0 = fmaf(v0, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))));",
            "const float sum0 = s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + v0 * wc[3];",
            True,
        )
        exe = build_gdn_r2_fiber_exe(mhip, tag="mut_m11")
        p = subprocess.run([str(exe), "0"], capture_output=True, text=True, timeout=30)
        killed = p.returncode != 0 and "bit mismatch" in p.stderr
        return (mid, killed, f"rc={p.returncode} err={p.stderr.strip()[:180]}")

    if mid == "M12_R2_ZERO_ROW_SIGN_LSUM":
        # Over-summing zero-row lsum flips sd negative -> IEEE-754 -0.0f vs +0.0f bit mismatch!
        mhip = _replace_once_in_fn(hip_raw, K_GDN_R2, "lsum0 += 4u * 128u;", "lsum0 += 8u * 128u;", True)
        exe = build_gdn_r2_fiber_exe(mhip, tag="mut_m12")
        p = subprocess.run([str(exe), "7"], capture_output=True, text=True, timeout=30)  # case 7: lpt_zero_row0_rev
        killed = p.returncode != 0 and "bit mismatch" in p.stderr
        return (mid, killed, f"rc={p.returncode} err={p.stderr.strip()[:180]}")

    if mid == "M13_R2_SNAP_SLOT_BUG":
        mhip = _replace_once_in_fn(hip_raw, K_GDN_R2, "const size_t slot1 = size_t(__popc(snaps & 1u)) * snap_stride;", "const size_t slot1 = size_t(1u) * snap_stride;", True)
        exe = build_gdn_r2_fiber_exe(mhip, tag="mut_m13")
        p = subprocess.run([str(exe), "2"], capture_output=True, text=True, timeout=30)  # case 2: snaps=2
        killed = p.returncode != 0 and ("snap_past" in p.stderr or "bit mismatch" in p.stderr)
        return (mid, killed, f"rc={p.returncode} err={p.stderr.strip()[:160]}")

    if mid == "M14_SEQS4_MISSING_BARRIER_IN_AMAX":
        mhip = _replace_once_in_fn(hip_raw, K_GDN_SEQS4, "s_red.wmax[tid] = m;\n            }\n            __syncthreads();", "s_red.wmax[tid] = m;\n            }", True)
        exe = build_gdn_seqs4_fiber_exe(mhip, tag="mut_m14")
        p = subprocess.run([str(exe), "7"], capture_output=True, text=True, timeout=30)
        killed = p.returncode != 0 and ("SMEM_RAW_RACE" in p.stderr or "SMEM_UNINIT_READ" in p.stderr)
        return (mid, killed, f"rc={p.returncode} err={p.stderr.strip()[:160]}")

    if mid == "M15_SEQS4_WRONG_LSUM_PAIR_SPLIT":
        mhip = _replace_once_in_fn(
            hip_raw, K_GDN_SEQS4,
            "s_xsu[r_hi] = (s_red.wsum[4] + s_red.wsum[5]) + (s_red.wsum[6] + s_red.wsum[7]);",
            "s_xsu[r_hi] = (s_red.wsum[0] + s_red.wsum[1]) + (s_red.wsum[2] + s_red.wsum[3]);",
            True,
        )
        exe = build_gdn_seqs4_fiber_exe(mhip, tag="mut_m15")
        p = subprocess.run([str(exe), "7"], capture_output=True, text=True, timeout=30)
        killed = p.returncode != 0 and "bit mismatch" in p.stderr
        return (mid, killed, f"rc={p.returncode} err={p.stderr.strip()[:160]}")

    if mid == "M16_SEQS4_FMAF_CONV_DRIFT":
        mhip = _replace_once_in_fn(
            hip_raw, K_GDN_SEQS4,
            "const float sum = s0 * wc0 + s1 * wc1 + s2 * wc2 + vr * wc3;",
            "const float sum = fmaf(vr, wc3, fmaf(s2, wc2, fmaf(s1, wc1, s0 * wc0)));",
            True,
        )
        exe = build_gdn_seqs4_fiber_exe(mhip, tag="mut_m16")
        p = subprocess.run([str(exe), "7"], capture_output=True, text=True, timeout=30)
        killed = p.returncode != 0 and "bit mismatch" in p.stderr
        return (mid, killed, f"rc={p.returncode} err={p.stderr.strip()[:160]}")

    if mid == "M17_MIXED4_R2_MISSING_SX_WAR":
        mhip = _replace_once_in_fn(hip_raw, H_E_0SHFL_R2, "__syncthreads(); // WAR barrier before reusing sx[512] for 0-shuffle 4-lane reduction.", "/* dropped WAR */")
        exe = build_mixed45_fiber_exe(mhip, tag="mut_m17")
        p = subprocess.run([str(exe), "1"], capture_output=True, text=True, timeout=30)
        killed = p.returncode != 0 and any(tok in p.stderr for tok in ("SMEM_WAR_RACE", "SMEM_RAW_RACE", "SMEM_WAW_RACE"))
        return (mid, killed, f"rc={p.returncode} err={p.stderr.strip()[:180]}")

    if mid == "M18_MIXED5_R4_WRONG_QTR_SWAP":
        mhip = _replace_once_in_fn(hip_raw, H_E_0SHFL_R4, "sx[0 * 128 + tid] = q_a0; sx[1 * 128 + tid] = q_a1;", "sx[0 * 128 + tid] = q_b0; sx[1 * 128 + tid] = q_a1;")
        exe = build_mixed45_fiber_exe(mhip, tag="mut_m18")
        p = subprocess.run([str(exe), "11"], capture_output=True, text=True, timeout=30)  # m5_r4_extreme
        killed = p.returncode != 0 and "bit mismatch" in p.stderr
        return (mid, killed, f"rc={p.returncode} err={p.stderr.strip()[:160]}")

    if mid == "M19_ENV_SILENT_FALLBACK":
        mhip = _replace_once_in_fn(hip_raw, "imma_musa_gdn_inline_0shfl_mode", "std::abort();", "return 0;")
        errs = audit_r1_x10b2_static(hpp_raw, mhip, seams_raw)
        exe = build_env_probe_exe(mhip, tag="mut_m19")
        p = _run_with_env(exe, [], {ENV_INLINE_0SHFL: "3"})
        # Mutant fails to abort (rc == 0) AND R1 static catches missing abort
        killed = ("R1_ENV_NOT_FAIL_CLOSED" in {c for c, _ in errs}) and (p.returncode == 0)
        return (mid, killed, f"r1={errs[:1]} bad_env_rc={p.returncode}")

    if mid == "M20_SEQS4_PAST_ALIAS_DROP":
        mhip = _replace_once_in_fn(hip_raw, "imma_mixed2_u4u8_inline_gdn_conv_seqs4", "if (seen_past[prev] == p) return false;", "/* dropped alias guard */")
        exe = build_seqs4_seams_dispatch_exe(mhip, seams_raw, tag="mut_m20")
        p = _run_with_env(exe, ["guards"], {ENV_INLINE_0SHFL: "2"})
        killed = p.returncode != 0 and "SEQS4_GUARD_FAIL:sc_past_alias" in p.stderr
        return (mid, killed, f"rc={p.returncode} err={p.stderr.strip()[:180]}")

    if mid == "M21_MIXED4_QUANT_MISSING_LOOP_END_BARRIER":
        # Dropping the end-of-row barrier in 0-extra-SMEM sx[256..263] reuse causes cross-epoch SMEM race!
        mhip = _replace_once_in_fn(
            hip_raw, H_Q_0SHFL_R2,
            "else         { xsc1 = r_sc; xsu1 = r_su; q1_lo = v_lo; q1_hi = v_hi; }\n            __syncthreads();",
            "else         { xsc1 = r_sc; xsu1 = r_su; q1_lo = v_lo; q1_hi = v_hi; }",
        )
        exe = build_mixed45_fiber_exe(mhip, tag="mut_m21")
        p = subprocess.run([str(exe), "1"], capture_output=True, text=True, timeout=30)
        killed = p.returncode != 0 and any(tok in p.stderr for tok in ("SMEM_WAR_RACE", "SMEM_RAW_RACE", "SMEM_WAW_RACE"))
        return (mid, killed, f"rc={p.returncode} err={p.stderr.strip()[:180]}")

    if mid == "M22_MIXED4_R4_ZERO_ROW_SIGN_LSUM":
        # Over-summing zero-row lsum in 0shfl_r4 flips sd negative -> IEEE-754 -0.0f vs +0.0f bit mismatch!
        mhip = _replace_once_in_fn(hip_raw, H_Q_0SHFL_R4, "lsum = 8u * 128u;", "lsum = 16u * 128u;")
        exe = build_mixed45_fiber_exe(mhip, tag="mut_m22")
        p = subprocess.run([str(exe), "7"], capture_output=True, text=True, timeout=30)  # m4_r8_allzero
        killed = p.returncode != 0 and "bit mismatch" in p.stderr
        return (mid, killed, f"rc={p.returncode} err={p.stderr.strip()[:180]}")

    if mid == "M23_MIXED4_SMEM_BLOAT":
        # Adding extra __shared__ inside 0shfl quantizer busts the tight 2,080 B mixed4/5 SMEM budget!
        mhip = _replace_once_in_fn(hip_raw, H_Q_0SHFL_R2, "const int tid = int(threadIdx.x);", "const int tid = int(threadIdx.x); __shared__ float s_extra[16];")
        errs = audit_r1_x10b2_static(hpp_raw, mhip, seams_raw)
        codes = {c for c, _ in errs}
        return (mid, "R1_SMEM_EXCEEDED" in codes, f"codes={sorted(codes)}")

    if mid == "M24_SEAMS_DPARITY_LOST_BEFORE_INLINE":
        # Simulates DevOps placing inline seqs4 dispatch BEFORE wiring g_packed_dparity.d_parity!
        mseams = _replace_once_in_fn(
            seams_raw, "herd_imma_gdn_mixed2_conv_gates_seqs4",
            "if (g_packed_dparity.active && g_packed_dparity.d_parity) {\n        sc.d_parity = g_packed_dparity.d_parity;\n    }",
            "/* dropped d_parity propagation */",
        )
        exe = build_seqs4_seams_dispatch_exe(hip_raw, mseams, tag="mut_m24")
        p = _run_with_env(exe, ["seams", "4", "1", "0", "0", "1", "1", "1"], {ENV_INLINE_0SHFL: "2"})
        killed = p.returncode == 0 and ":dp=0" in p.stdout
        return (mid, killed, f"rc={p.returncode} out={p.stdout.strip()}")

    if mid == "M25_NON_MUSA_SFU_LEAK":
        # Calling herd::musa_math:: outside #if defined(__MUSA_ARCH__) leaks into non-MUSA/host views!
        mhip = _replace_once_in_fn(
            hip_raw, K_GDN_R2,
            "qkv_out[mr] = sum0 * (1.0f / (1.0f + expf(-sum0)));",
            "qkv_out[mr] = sum0 * herd::musa_math::sigmoidf_fast(sum0);",
            True,
        )
        errs = audit_r1_x10b2_static(hpp_raw, mhip, seams_raw)
        codes = {c for c, _ in errs}
        return (mid, "R1_VIEW_MUSA_MATH_LEAK" in codes, f"codes={sorted(codes)}")

    if mid == "M26_SEQS4_DPARITY_SWAP_BUG":
        # Ignoring sc.d_parity bank-flip in seqs4_192_0shfl_r4 silently corrupts ping-pong past/snap!
        mhip = _replace_once_in_fn(
            hip_raw, K_GDN_SEQS4,
            "float* cur_past = (flip && snap_s) ? snap_s : past_s;",
            "float* cur_past = past_s;",
            True,
        )
        exe = build_gdn_seqs4_fiber_exe(mhip, tag="mut_m26")
        p = subprocess.run([str(exe), "8"], capture_output=True, text=True, timeout=30)  # case 8: r4_s2_b4hit_dpar
        killed = p.returncode != 0 and "bit mismatch" in p.stderr
        return (mid, killed, f"rc={p.returncode} err={p.stderr.strip()[:180]}")

    raise AssertionError(f"Unknown mutant id: {mid}")


MUTANT_IDS: Tuple[str, ...] = (
    "M01_R2_SMEM_OVERFLOW",
    "M02_SEQS4_SMEM_OVERFLOW",
    "M03_MIXED45_SHFL_REGRESS",
    "M04_GDN_R2_SLOW_EXPF",
    "M05_SEQS4_LSUM_SPILL",
    "M06_ROUTER_LEGACY_POLLUTED",
    "M07_R2_GRID_TAIL_WAVE",
    "M08_SEQS4_MODE_GATE_LEAK",
    "M09_R2_MISSING_WAR_BEFORE_LSUM",
    "M10_R2_MISSING_BARRIER_BETWEEN_PASSES",
    "M11_R2_NON_FMAF_CONV_DRIFT",
    "M12_R2_ZERO_ROW_SIGN_LSUM",
    "M13_R2_SNAP_SLOT_BUG",
    "M14_SEQS4_MISSING_BARRIER_IN_AMAX",
    "M15_SEQS4_WRONG_LSUM_PAIR_SPLIT",
    "M16_SEQS4_FMAF_CONV_DRIFT",
    "M17_MIXED4_R2_MISSING_SX_WAR",
    "M18_MIXED5_R4_WRONG_QTR_SWAP",
    "M19_ENV_SILENT_FALLBACK",
    "M20_SEQS4_PAST_ALIAS_DROP",
    "M21_MIXED4_QUANT_MISSING_LOOP_END_BARRIER",
    "M22_MIXED4_R4_ZERO_ROW_SIGN_LSUM",
    "M23_MIXED4_SMEM_BLOAT",
    "M24_SEAMS_DPARITY_LOST_BEFORE_INLINE",
    "M25_NON_MUSA_SFU_LEAK",
    "M26_SEQS4_DPARITY_SWAP_BUG",
)


# =============================================================================
# Section 8: Unittest Suite (6 Ordered CCT Requirement Groups)
# =============================================================================

class WaveX10B2InlineGdnAndMixed45Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp_raw = REPACK_HPP.read_text(encoding="utf-8")
        cls.hip_raw = REPACK_HIP.read_text(encoding="utf-8")
        cls.seams_raw = SEAMS_CPP.read_text(encoding="utf-8")

    def test_r1_static_three_view_smem_zero_shfl_sfu_legacy(self) -> None:
        # Verify CCT manifest covers every ordered requirement in sequence
        covered = set()
        for _, reqs, _ in CCT_COVERAGE_MANIFEST:
            covered.update(reqs)
        self.assertEqual(covered, set(ORDERED_REQS))

        errs = audit_r1_x10b2_static(self.hpp_raw, self.hip_raw, self.seams_raw)
        self.assertEqual(errs, [], f"R1 static/SMEM/0-shfl/SFU/legacy violations: {errs}")

    def test_r2_gdn_inline_192_0shfl_r2_256t_racefree_0ulp(self) -> None:
        exe = build_gdn_r2_fiber_exe(self.hip_raw)
        p = subprocess.run([str(exe)], capture_output=True, text=True, timeout=180)
        self.assertEqual(p.returncode, 0, f"R2 256-fiber GDN r2 failed:\nSTDOUT:{p.stdout}\nSTDERR:{p.stderr}")
        self.assertIn("R2_GDN_0SHFL_R2_PASS cases=12", p.stdout)

    def test_r3_gdn_inline_seqs4_192_0shfl_r4_256t_racefree_0ulp(self) -> None:
        exe = build_gdn_seqs4_fiber_exe(self.hip_raw)
        p = subprocess.run([str(exe)], capture_output=True, text=True, timeout=180)
        self.assertEqual(p.returncode, 0, f"R3 256-fiber GDN seqs4 failed:\nSTDOUT:{p.stdout}\nSTDERR:{p.stderr}")
        self.assertIn("R3_GDN_0SHFL_SEQS4_PASS cases=14", p.stdout)

    def test_r4_mixed45_0shfl_r2r4_256t_racefree_0ulp(self) -> None:
        exe = build_mixed45_fiber_exe(self.hip_raw)
        p = subprocess.run([str(exe)], capture_output=True, text=True, timeout=180)
        self.assertEqual(p.returncode, 0, f"R4 256-fiber mixed4/5 failed:\nSTDOUT:{p.stdout}\nSTDERR:{p.stderr}")
        self.assertIn("R4_MIXED45_0SHFL_PASS cases=16", p.stdout)

    def test_r5_env_failclosed_dispatch_and_no_mutation_guards(self) -> None:
        # --- R5a: 14-row real subprocess fail-closed HERD_MUSA_GDN_INLINE_0SHFL matrix ---
        env_exe = build_env_probe_exe(self.hip_raw)
        for lbl, val, exp_mode in ENV_TEST_MATRIX:
            p = _run_with_env(env_exe, [], {ENV_INLINE_0SHFL: val})
            if exp_mode is not None:
                self.assertEqual(p.returncode, 0, f"env[{lbl}]={val!r} unexpectedly failed: {p.stderr}")
                self.assertEqual(p.stdout.strip(), f"MODE={exp_mode}", f"env[{lbl}] wrong mode")
            else:
                self.assertNotEqual(p.returncode, 0, f"env[{lbl}]={val!r} MUST abort, got rc=0 stdout={p.stdout!r}")
                self.assertIn(f"invalid {ENV_INLINE_0SHFL}=", p.stderr, f"env[{lbl}] missing error diagnostic")

        # --- R5b: 16-row imma_mixed2_gdn_conv_gates_r2 dispatch CCT matrix (incl. 192-CTA prod) + 6 guards ---
        r2_exe = build_r2_dispatch_exe(self.hip_raw)
        # (label, env_dict, aligned, scratch_ok, serp_ok, stream_ok, prod192, expected_ok, expected_seq_substr)
        r2_rows: Tuple[Tuple[str, Dict[str, Optional[str]], int, int, int, int, int, int, str], ...] = (
            ("def_prequant_192",     {ENV_PREQUANT_R2: None, ENV_INLINE_0SHFL: None, ENV_INLINE_R2: None}, 1, 1, 1, 1, 0, 1,
             f"COUNT=2 | imma_quant_compact_u8_gdn_scratch:2,1,256 | {K_GDN_R2_REF}:24,1,256"),
            ("mode0_explicit",       {ENV_PREQUANT_R2: "1",  ENV_INLINE_0SHFL: "0",  ENV_INLINE_R2: "0"},  1, 1, 1, 1, 0, 1,
             f"COUNT=2 | imma_quant_compact_u8_gdn_scratch:2,1,256 | {K_GDN_R2_REF}:24,1,256"),
            ("mode1_0shfl_192",      {ENV_PREQUANT_R2: "1",  ENV_INLINE_0SHFL: "1",  ENV_INLINE_R2: "0"},  1, 1, 1, 1, 0, 1,
             f"COUNT=1 | {K_GDN_R2}:24,1,256"),
            ("mode2_0shfl_192",      {ENV_PREQUANT_R2: "1",  ENV_INLINE_0SHFL: "2",  ENV_INLINE_R2: "0"},  1, 1, 1, 1, 0, 1,
             f"COUNT=1 | {K_GDN_R2}:24,1,256"),
            ("mode1_beats_old_in",   {ENV_PREQUANT_R2: "1",  ENV_INLINE_0SHFL: "1",  ENV_INLINE_R2: "1"},  1, 1, 1, 1, 0, 1,
             f"COUNT=1 | {K_GDN_R2}:24,1,256"),
            ("mode2_beats_old_in",   {ENV_PREQUANT_R2: "1",  ENV_INLINE_0SHFL: "2",  ENV_INLINE_R2: "1"},  1, 1, 1, 1, 0, 1,
             f"COUNT=1 | {K_GDN_R2}:24,1,256"),
            ("mode1_misaligned_fb",  {ENV_PREQUANT_R2: "1",  ENV_INLINE_0SHFL: "1",  ENV_INLINE_R2: "0"},  0, 1, 1, 1, 0, 1,
             f"COUNT=2 | imma_quant_compact_u8_gdn_scratch:2,1,256 | {K_GDN_R2_REF}:24,1,256"),
            ("mode2_misaligned_fb",  {ENV_PREQUANT_R2: "1",  ENV_INLINE_0SHFL: "2",  ENV_INLINE_R2: "1"},  0, 1, 1, 1, 0, 1,
             f"COUNT=2 | imma_quant_compact_u8_gdn_scratch:2,1,256 | {K_GDN_R2_REF}:24,1,256"),
            ("mode0_legacy_in193",   {ENV_PREQUANT_R2: "1",  ENV_INLINE_0SHFL: "0",  ENV_INLINE_R2: "1"},  1, 1, 1, 1, 0, 1,
             "COUNT=1 | imma_mixed2_u4u8_inline_gdn_conv_r2_kernel:25,1,256"),
            ("preq0_kills_mode2",    {ENV_PREQUANT_R2: "0",  ENV_INLINE_0SHFL: "2",  ENV_INLINE_R2: "1"},  1, 1, 1, 1, 0, 1,
             "COUNT=1 | serp_r2_fallback:24,1,256"),
            ("preq0_no_serp_legacy", {ENV_PREQUANT_R2: "0",  ENV_INLINE_0SHFL: "2",  ENV_INLINE_R2: "0"},  1, 1, 0, 1, 0, 1,
             "COUNT=1 | imma_mixed2_gdn_conv_gates_r2_kernel:24,1,256"),
            ("mode0_scratch_fail",   {ENV_PREQUANT_R2: "1",  ENV_INLINE_0SHFL: "0",  ENV_INLINE_R2: "0"},  1, 0, 1, 1, 0, 1,
             "COUNT=1 | serp_r2_fallback:24,1,256"),
            ("mode1_scratch_ok0_ok", {ENV_PREQUANT_R2: "1",  ENV_INLINE_0SHFL: "1",  ENV_INLINE_R2: "0"},  1, 0, 1, 1, 0, 1,
             f"COUNT=1 | {K_GDN_R2}:24,1,256"),
            ("mode1_null_stream_ok", {ENV_PREQUANT_R2: "1",  ENV_INLINE_0SHFL: "1",  ENV_INLINE_R2: "0"},  1, 1, 1, 0, 0, 1,
             f"COUNT=1 | {K_GDN_R2}:24,1,256"),
            # Real Qwen3.5 192-CTA production geometry (k=16, v=32 -> 192 CTAs = 6x32MP exact 0 tail wave vs legacy 193)
            ("prod192_mode1_exact",  {ENV_PREQUANT_R2: "1",  ENV_INLINE_0SHFL: "1",  ENV_INLINE_R2: "1"},  1, 1, 1, 1, 1, 1,
             f"COUNT=1 | {K_GDN_R2}:192,1,256"),
            ("prod192_legacy_193",   {ENV_PREQUANT_R2: "1",  ENV_INLINE_0SHFL: "0",  ENV_INLINE_R2: "1"},  1, 1, 1, 1, 1, 1,
             "COUNT=1 | imma_mixed2_u4u8_inline_gdn_conv_r2_kernel:193,1,256"),
        )
        for lbl, env_d, al, sc_ok, sp_ok, st_ok, p192, exp_ok, exp_sig in r2_rows:
            p = _run_with_env(r2_exe, ["dispatch", str(al), str(sc_ok), str(sp_ok), str(st_ok), str(p192)], env_d)
            self.assertEqual(p.returncode, 0, f"r2[{lbl}] failed: {p.stderr}")
            self.assertEqual(p.stdout.strip(), f"OK={exp_ok} {exp_sig}", f"r2[{lbl}] mismatch: {p.stdout.strip()}")

        p_r2g = _run_with_env(r2_exe, ["guards"], {ENV_INLINE_0SHFL: "2"})
        self.assertEqual(p_r2g.returncode, 0, f"r2 guards failed: {p_r2g.stderr}")
        self.assertIn("R2_GUARDS_PASS=6", p_r2g.stdout)

        # --- R5c: 18-row seams.cpp seqs4 routing CCT matrix (incl. 192-CTA prod & d_parity propagation) + 18 guards ---
        s4_exe = build_seqs4_seams_dispatch_exe(self.hip_raw, self.seams_raw)
        # (label, env_d, rows, aligned, is_u3, tp2, scratch_ok, dparity_mode, prod192, exp_ok, exp_sig)
        s4_rows: Tuple[Tuple[str, Dict[str, Optional[str]], int, int, int, int, int, int, int, int, str], ...] = (
            ("mode0_r2_preq4",      {ENV_INLINE_0SHFL: "0"}, 2, 1, 0, 0, 1, 0, 0, 1,
             f"COUNT=2 | imma_quant_compact_u8_gdn_scratch:2,1,256 | {K_GDN_SEQS4_REF}<4>:24,1,256:dp=0"),
            ("mode0_r4_preq4",      {ENV_INLINE_0SHFL: "0"}, 4, 1, 0, 0, 1, 0, 0, 1,
             f"COUNT=2 | imma_quant_compact_u8_gdn_scratch:4,1,256 | {K_GDN_SEQS4_REF}<4>:24,1,256:dp=0"),
            ("mode1_r2_stays_preq", {ENV_INLINE_0SHFL: "1"}, 2, 1, 0, 0, 1, 0, 0, 1,
             f"COUNT=2 | imma_quant_compact_u8_gdn_scratch:2,1,256 | {K_GDN_SEQS4_REF}<4>:24,1,256:dp=0"),
            ("mode1_r4_stays_preq", {ENV_INLINE_0SHFL: "1"}, 4, 1, 0, 0, 1, 0, 0, 1,
             f"COUNT=2 | imma_quant_compact_u8_gdn_scratch:4,1,256 | {K_GDN_SEQS4_REF}<4>:24,1,256:dp=0"),
            ("mode2_r2_inline192",  {ENV_INLINE_0SHFL: "2"}, 2, 1, 0, 0, 1, 0, 0, 1,
             f"COUNT=1 | {K_GDN_SEQS4}:24,1,256:dp=0"),
            ("mode2_r3_inline192",  {ENV_INLINE_0SHFL: "2"}, 3, 1, 0, 0, 1, 0, 0, 1,
             f"COUNT=1 | {K_GDN_SEQS4}:24,1,256:dp=0"),
            ("mode2_r4_inline192",  {ENV_INLINE_0SHFL: "2"}, 4, 1, 0, 0, 1, 0, 0, 1,
             f"COUNT=1 | {K_GDN_SEQS4}:24,1,256:dp=0"),
            ("mode2_r4_no_scratch", {ENV_INLINE_0SHFL: "2"}, 4, 1, 0, 0, 0, 0, 0, 1,
             f"COUNT=1 | {K_GDN_SEQS4}:24,1,256:dp=0"),
            ("mode2_r5_stays_preq", {ENV_INLINE_0SHFL: "2"}, 5, 1, 0, 0, 1, 0, 0, 1,
             f"COUNT=2 | imma_quant_compact_u8_gdn_scratch:5,1,256 | {K_GDN_SEQS4_REF}<8>:24,1,256:dp=0"),
            ("mode2_r8_stays_preq", {ENV_INLINE_0SHFL: "2"}, 8, 1, 0, 0, 1, 0, 0, 1,
             f"COUNT=2 | imma_quant_compact_u8_gdn_scratch:8,1,256 | {K_GDN_SEQS4_REF}<8>:24,1,256:dp=0"),
            ("mode2_r4_misal_fb",   {ENV_INLINE_0SHFL: "2"}, 4, 0, 0, 0, 1, 0, 0, 1,
             f"COUNT=2 | imma_quant_compact_u8_gdn_scratch:4,1,256 | {K_GDN_SEQS4_REF}<4>:24,1,256:dp=0"),
            ("fuse_seqs4_off",      {ENV_INLINE_0SHFL: "2", ENV_SEQS4: "0"}, 4, 1, 0, 0, 1, 0, 0, 0, "COUNT=0"),
            ("epilogue_off",        {ENV_INLINE_0SHFL: "2", ENV_EPILOGUE: "0"}, 4, 1, 0, 0, 1, 0, 0, 0, "COUNT=0"),
            ("u3_or_tp2_reject",    {ENV_INLINE_0SHFL: "2"}, 4, 1, 1, 0, 1, 0, 0, 0, "COUNT=0"),
            # Real 192-CTA production geometry + d_parity propagation & inactive-stale-pointer guard!
            ("prod192_r4_dpar_on",  {ENV_INLINE_0SHFL: "2"}, 4, 1, 0, 0, 1, 1, 1, 1,
             f"COUNT=1 | {K_GDN_SEQS4}:192,1,256:dp=1"),
            ("prod192_r4_dpar_inact", {ENV_INLINE_0SHFL: "2"}, 4, 1, 0, 0, 1, 2, 1, 1,
             f"COUNT=1 | {K_GDN_SEQS4}:192,1,256:dp=0"),
            ("prod192_r5_dpar_fb",  {ENV_INLINE_0SHFL: "2"}, 5, 1, 0, 0, 1, 1, 1, 1,
             f"COUNT=2 | imma_quant_compact_u8_gdn_scratch:5,1,256 | {K_GDN_SEQS4_REF}<8>:192,1,256:dp=1"),
            ("prod192_tp2_reject",  {ENV_INLINE_0SHFL: "2"}, 4, 1, 0, 1, 1, 1, 1, 0, "COUNT=0"),
        )
        for lbl, env_d, r, al, u3, tp2, sc_ok, dp_m, p192, exp_ok, exp_sig in s4_rows:
            p = _run_with_env(s4_exe, ["seams", str(r), str(al), str(u3), str(tp2), str(sc_ok), str(dp_m), str(p192)], env_d)
            self.assertEqual(p.returncode, 0, f"seqs4[{lbl}] failed: {p.stderr}")
            self.assertEqual(p.stdout.strip(), f"OK={exp_ok} {exp_sig}", f"seqs4[{lbl}] mismatch: {p.stdout.strip()}")

        p_s4g = _run_with_env(s4_exe, ["guards"], {ENV_INLINE_0SHFL: "2"})
        self.assertEqual(p_s4g.returncode, 0, f"seqs4 guards failed: {p_s4g.stderr}")
        self.assertIn("SEQS4_GUARDS_PASS=18", p_s4g.stdout)

        # --- R5d: 10-row imma_mixed_u4u8_decode dispatch CCT matrix + 8 guards ---
        m_exe = build_mixed45_dispatch_exe(self.hip_raw)
        # count=4 total_nb = 2+1+3+2 = 8 (mats u4=[4,8,4,8] -> u8_first='8844', orig='4848')
        # count=5 total_nb = 8+1 = 9     (mats u4=[4,8,4,8,4] -> u8_first='88444', orig='48484')
        m_rows: Tuple[Tuple[str, Dict[str, Optional[str]], int, int, str], ...] = (
            ("m4_r1_u8f",  {ENV_U8_FIRST: None}, 4, 1, "OK=1 COUNT=1 | imma_mixed4_u4u8_r1_kernel:8,1,256:8844"),
            ("m4_r2_u8f",  {ENV_U8_FIRST: "1"},  4, 2, "OK=1 COUNT=1 | imma_mixed4_u4u8_rN_kernel<2>:8,1,256:8844"),
            ("m4_r2_orig", {ENV_U8_FIRST: "0"},  4, 2, "OK=1 COUNT=1 | imma_mixed4_u4u8_rN_kernel<2>:8,1,256:4848"),
            ("m4_r3_u8f",  {ENV_U8_FIRST: "1"},  4, 3, "OK=1 COUNT=1 | imma_mixed4_u4u8_rN_kernel<4>:8,1,256:8844"),
            ("m4_r5_gy2",  {ENV_U8_FIRST: "1"},  4, 5, "OK=1 COUNT=1 | imma_mixed4_u4u8_rN_kernel<4>:8,2,256:8844"),
            ("m5_r1_u8f",  {ENV_U8_FIRST: "1"},  5, 1, "OK=1 COUNT=1 | imma_mixed5_u4u8_r1_kernel:9,1,256:88444"),
            ("m5_r2_u8f",  {ENV_U8_FIRST: "1"},  5, 2, "OK=1 COUNT=1 | imma_mixed5_u4u8_rN_kernel<2>:9,1,256:88444"),
            ("m5_r4_orig", {ENV_U8_FIRST: "0"},  5, 4, "OK=1 COUNT=1 | imma_mixed5_u4u8_rN_kernel<4>:9,1,256:48484"),
            ("m5_r7_gy2",  {ENV_U8_FIRST: "1"},  5, 7, "OK=1 COUNT=1 | imma_mixed5_u4u8_rN_kernel<4>:9,2,256:88444"),
            ("m5_r8_gy2",  {ENV_U8_FIRST: "1"},  5, 8, "OK=1 COUNT=1 | imma_mixed5_u4u8_rN_kernel<4>:9,2,256:88444"),
        )
        for lbl, env_d, cnt, r, exp_line in m_rows:
            p = _run_with_env(m_exe, ["dispatch", str(cnt), str(r)], env_d)
            self.assertEqual(p.returncode, 0, f"mixed[{lbl}] failed: {p.stderr}")
            self.assertEqual(p.stdout.strip(), exp_line, f"mixed[{lbl}] mismatch: {p.stdout.strip()}")

        p_mg = _run_with_env(m_exe, ["guards"], {})
        self.assertEqual(p_mg.returncode, 0, f"mixed guards failed: {p_mg.stderr}")
        self.assertIn("MIXED_GUARDS_PASS=8", p_mg.stdout)

    def test_r6_adversarial_single_fault_mutants(self) -> None:
        survivors: List[Tuple[str, str]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 2)) as pool:
            futs = [
                pool.submit(run_single_mutant, mid, self.hpp_raw, self.hip_raw, self.seams_raw)
                for mid in MUTANT_IDS
            ]
            for fut in concurrent.futures.as_completed(futs):
                mid, killed, detail = fut.result()
                if not killed:
                    survivors.append((mid, detail))
        self.assertEqual(survivors, [], f"Adversarial mutants SURVIVED ({len(survivors)}/{len(MUTANT_IDS)}): {survivors}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

