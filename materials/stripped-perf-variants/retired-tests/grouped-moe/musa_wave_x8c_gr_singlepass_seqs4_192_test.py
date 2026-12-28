#!/usr/bin/env python3
"""
Wave X8-C Independent Adversarial QA Suite (Constrained Combinatorial Testing + Algorithm G):
  Scope:
    1) GR Single-Pass 3-Launch (`imma_gr_singlepass_norm_down_and_up_gate_mean`):
         - `imma_gr_prep_norm_quant_kernel`
         - `imma_gr_down_singlepass_rN_kernel<R, IS_U4>` (hc_lr/8 CTAs zero-tail-wave + b8<4 out_inj piggyback)
         - `imma_gr_up_inline_lo_128cta_rN_kernel<R, IS_U4_UP>` (128-CTA 0-shfl 64T float4 inline gr_lo quant)
       + sibling preservation (`imma_gr_fused_norm_down_and_up_gate_mean` untouched)
       + fail-closed `HERD_MUSA_GR_SINGLEPASS_DOWN` switch + rollback state machine in `seams.cpp`
       + bonus: `imma_gr_up_gate_mean_128cta_rN_kernel` pair_smem barrier halving + `s_red[512]` race safety
    2) GDN Multi-Seq `seqs4` 192-CTA Zero-Tail-Wave:
         - `imma_mixed2_u4u8_prequant_gdn_conv_seqs4` launches `nb_wqkv` CTAs (never `nb_wqkv + 1`)
         - `imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<4/8>` LPT z-only `ba` piggyback + `ba_start=0` fallback

Ordered Requirements (preserving precedence & sequence):
  R1: R1_STATIC_CONTRACT_SMEM_SFU_ZERO_SHFL_SIBLING
  R2: R2_GR_SINGLEPASS_256T_RACEFREE_0ULP
  R3: R3_SEQS4_192CTA_ZERO_TAIL_RACEFREE_0ULP
  R4: R4_FAIL_CLOSED_ENV_AND_NO_MUTATION_GUARDS
  R5: R5_SEAMS_ROUTING_AND_FALLBACK_STATE_MACHINE
  R6: R6_ADVERSARIAL_SINGLE_FAULT_MUTANTS

100% local verification via g++ -std=c++20 + byte-granular 256-fiber ucontext SMEM race detector.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import os
import pathlib
import re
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

ENV_SINGLEPASS = "HERD_MUSA_GR_SINGLEPASS_DOWN"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_STATIC_CONTRACT_SMEM_SFU_ZERO_SHFL_SIBLING",
    "R2_GR_SINGLEPASS_256T_RACEFREE_0ULP",
    "R3_SEQS4_192CTA_ZERO_TAIL_RACEFREE_0ULP",
    "R4_FAIL_CLOSED_ENV_AND_NO_MUTATION_GUARDS",
    "R5_SEAMS_ROUTING_AND_FALLBACK_STATE_MACHINE",
    "R6_ADVERSARIAL_SINGLE_FAULT_MUTANTS",
)

# Compact CCT coverage map: ordered requirement subsets (singletons + error-prone interactions)
# with distinct witnesses across Algorithm G coordinates.
CCT_COVERAGE_MANIFEST: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("test_r1_static_contract_smem_sfu_zero_shfl_sibling", (ORDERED_REQS[0],), "0 static/SMEM/SFU/shfl/sibling violations"),
    ("test_r2_gr_singlepass_256t_racefree_0ulp", (ORDERED_REQS[0], ORDERED_REQS[1]), "18 distinct GR coordinates: 3-launch, 0 race, 0-ULP, 0 tail OOB, 0 FP-NaN"),
    ("test_r3_seqs4_192cta_zero_tail_racefree_0ulp", (ORDERED_REQS[0], ORDERED_REQS[2]), "13 distinct seqs4 coordinates: nb_wqkv grid, LPT+fallback, 0 race, 0-ULP"),
    ("test_r4_fail_closed_env_and_no_mutation_guards", (ORDERED_REQS[1], ORDERED_REQS[2], ORDERED_REQS[3]), "14 env values + 28 invalid GR/seqs4 guards: fail-closed, 0-launch, 0-mutation"),
    ("test_r5_seams_routing_and_fallback_state_machine", (ORDERED_REQS[3], ORDERED_REQS[4]), "12 feasible (env x pending x sp_ok x fused_ok) transitions match contract"),
    ("test_r6_adversarial_single_fault_mutants", ORDERED_REQS, "20/20 surgical single-fault mutants killed across R1..R5"),
)

SMEM_SINGLEPASS_MAX_B = 2700
SMEM_CLIFF_MAX_B = 3072
SEQS4_SMEM_EXACT_B = 2048

MUSA_DEV_MACROS = {"__MUSA_BUILD__": 1, "__MUSA_ARCH__": 210}
MUSA_HOST_MACROS = {"__MUSA_BUILD__": 1}

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x8c_gr_sp_seqs4_v2_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)

SHFL_RE = re.compile(r"\b__shfl(?:_xor|_down|_up)?(?:_sync)?\s*\(")
BALLOT_RE = re.compile(r"\b__(?:ballot|any|all)_sync\s*\(")
ATOMIC_RE = re.compile(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(")
BARE_EXP_RE = re.compile(r"(?<![A-Za-z0-9_:])(?:__expf|expf)\s*\(")
BARE_LOG_RE = re.compile(r"(?<![A-Za-z0-9_:])(?:__logf|logf)\s*\(")
MUSA_INTRINSIC_RE = re.compile(r"\b__musa_[A-Za-z0-9_]+\s*\(")


# =============================================================================
# Section 1: Preprocessor Slicing, AST Extraction & Build Helpers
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


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    e = expr.strip()
    e = re.sub(
        r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)\b",
        lambda m: "1" if (m.group(1) or m.group(2)) in macros else "0",
        e,
    )
    e = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(macros.get(m.group(1), 0)), e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_view(src: str, macros: Dict[str, int]) -> str:
    out: List[str] = []
    stack: List[List[bool]] = []
    for line in src.splitlines(keepends=True):
        s = line.lstrip()
        if s.startswith("#"):
            parent_on = all(st[1] for st in stack) if stack else True
            if (m := re.match(r"#\s*ifdef\s+(\w+)", s)):
                c = m.group(1) in macros
                stack.append([parent_on, parent_on and c, c])
                out.append("\n")
                continue
            if (m := re.match(r"#\s*ifndef\s+(\w+)", s)):
                c = m.group(1) not in macros
                stack.append([parent_on, parent_on and c, c])
                out.append("\n")
                continue
            if (m := re.match(r"#\s*if\b(.*)", s)):
                c = _eval_pp_expr(m.group(1), macros)
                stack.append([parent_on, parent_on and c, c])
                out.append("\n")
                continue
            if (m := re.match(r"#\s*elif\b(.*)", s)) and stack:
                top = stack[-1]
                c = (not top[2]) and _eval_pp_expr(m.group(1), macros)
                top[1] = top[0] and c
                top[2] = top[2] or c
                out.append("\n")
                continue
            if re.match(r"#\s*else\b", s) and stack:
                top = stack[-1]
                top[1] = top[0] and (not top[2])
                top[2] = True
                out.append("\n")
                continue
            if re.match(r"#\s*endif\b", s) and stack:
                stack.pop()
                out.append("\n")
                continue
        out.append(line if (not stack or stack[-1][1]) else "\n")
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
        scan_start = max(0, m.start() - 500)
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


def extract_body_only(fn_def: str) -> str:
    p_open = fn_def.find("(")
    p_close = find_matching_delim(fn_def, p_open, "(", ")")
    b_open = fn_def.find("{", p_close + 1)
    return fn_def[b_open + 1 : -1]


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


def extract_constexpr_lines(fn_def: str) -> List[str]:
    lines: List[str] = []
    for ln in extract_body_only(fn_def).splitlines():
        s = ln.strip()
        if s.startswith("constexpr ") and s.endswith(";"):
            if not re.search(r"\b(?:n_in|n_out|rows|hc_lr|tid|blk|b8|b16|b64|blockIdx|threadIdx)\b", s):
                lines.append(s)
    return lines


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
        "g++", "-O2", "-std=c++20", f"-I{MUSA_COMPAT_INC}", *extra_flags,
        str(src_path), "-o", str(tmp_exe), "-lm",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(f"g++ compile failed for {tag} ({src_path}):\n{res.stderr[:4000]}")
    os.replace(tmp_exe, exe)
    return exe


def measure_kernel_smem_bytes_gpp(
    fn_def: str,
    template_params_and_vals: Sequence[Tuple[str, Sequence[str]]],
    tag: str,
) -> Dict[Tuple[str, ...], int]:
    decls = extract_shared_decls(fn_def)
    cexprs = extract_constexpr_lines(fn_def)
    assert decls, f"No __shared__ declarations found in {tag}"
    var_names: List[str] = []
    for d in decls:
        s = d.rstrip(";").strip()
        m_arr = re.search(r"(\w+)\s*(?:\[[^\]]+\]\s*)+$", s)
        m_var = re.search(r"(\w+)\s*$", s)
        if m_arr:
            var_names.append(m_arr.group(1))
        elif m_var:
            var_names.append(m_var.group(1))
        else:
            raise AssertionError(f"Cannot identify __shared__ var in: {d!r}")
    combos: List[Tuple[str, ...]] = [()]
    for _, vals in template_params_and_vals:
        combos = [c + (v,) for c in combos for v in vals]
    tpl_head = f"template <{', '.join(p for p, _ in template_params_and_vals)}>\n" if template_params_and_vals else ""
    sum_expr = " + ".join(f"sizeof({vn})" for vn in var_names)
    body_lines = "\n    ".join(cexprs + decls)
    calls = [
        f'    std::printf("{",".join(c)}=%zu\\n", probe_smem{"<" + ", ".join(c) + ">" if c else ""}());'
        for c in combos
    ]
    cpp = f"""
#include <cstddef>
#include <cstdint>
#include <cstdio>
struct alignas(16) uint4 {{ uint32_t x, y, z, w; }};
struct alignas(16) float4 {{ float x, y, z, w; }};
struct alignas(8) uint2 {{ uint32_t x, y; }};
struct alignas(8) float2 {{ float x, y; }};
{tpl_head}static size_t probe_smem() {{
    {body_lines}
    return {sum_expr};
}}
int main() {{
{chr(10).join(calls)}
    return 0;
}}
"""
    exe = compile_cached_cpp(cpp, tag)
    p = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    out: Dict[Tuple[str, ...], int] = {}
    for ln in p.stdout.strip().splitlines():
        k, v = ln.split("=", 1)
        out[tuple(k.split(",")) if k else ()] = int(v)
    return out


# =============================================================================
# Section 2: R1 & R3 Static Audits
# =============================================================================

def audit_r1_gr_singlepass_and_seams(hpp_raw: str, hip_raw: str, seams_raw: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    hpp_musa = strip_comments(preprocess_view(hpp_raw, MUSA_DEV_MACROS))
    hip_musa = strip_comments(preprocess_view(hip_raw, MUSA_DEV_MACROS))
    hip_host = strip_comments(preprocess_view(hip_raw, MUSA_HOST_MACROS))
    seams_musa = strip_comments(preprocess_view(seams_raw, MUSA_DEV_MACROS))

    if not re.search(r"\bbool\s+imma_gr_singlepass_norm_down_and_up_gate_mean\s*\(", hpp_musa):
        errs.append(("R1_HPP_SINGLEPASS_DECL_MISSING", "imma_repack.hpp missing singlepass declaration"))

    fused_fn = extract_function(hip_musa, "imma_gr_fused_norm_down_and_up_gate_mean")
    if fused_fn is None:
        errs.append(("R1_FUSED_ENTRY_MISSING", "imma_gr_fused_norm_down_and_up_gate_mean missing"))
    else:
        for forbidden in ("imma_gr_down_singlepass_rN_kernel", "imma_gr_up_inline_lo_128cta_rN_kernel", ENV_SINGLEPASS):
            if forbidden in fused_fn:
                errs.append(("R1_FUSED_ENTRY_POLLUTED", f"imma_gr_fused must stay untouched, found `{forbidden}`"))

    sp_host = extract_function(hip_musa, "imma_gr_singlepass_norm_down_and_up_gate_mean")
    if sp_host is None:
        errs.append(("R1_HIP_SINGLEPASS_ENTRY_MISSING", "imma_repack.hip missing singlepass host entry"))
    else:
        for req_sym, code in (
            ("imma_gr_prep_norm_quant_kernel", "R1_SP_HOST_MISSING_PREP"),
            ("imma_gr_down_singlepass_rN_kernel", "R1_SP_HOST_MISSING_DOWN"),
            ("imma_gr_up_inline_lo_128cta_rN_kernel", "R1_SP_HOST_MISSING_UP"),
        ):
            if req_sym not in sp_host:
                errs.append((code, f"singlepass host missing {req_sym}"))
        if "imma_gr_finish_lo_quant_kernel" in sp_host:
            errs.append(("R1_SP_HOST_STILL_LAUNCHES_FINISH_LO", "singlepass host must NOT launch finish_lo_quant"))

    q4_gr_fn = extract_function(seams_musa, "q4_gr_try_seg_fused")
    if q4_gr_fn is None:
        errs.append(("R1_SEAMS_GR_FN_MISSING", "q4_gr_try_seg_fused missing in seams.cpp"))
    else:
        m_env = re.search(rf'std::getenv\s*\(\s*"{ENV_SINGLEPASS}"\s*\)', q4_gr_fn)
        if not m_env:
            errs.append(("R1_SEAMS_ENV_MISSING", f"q4_gr_try_seg_fused missing {ENV_SINGLEPASS}"))
        else:
            b_open = q4_gr_fn.rfind("{", 0, m_env.start())
            b_close = find_matching_delim(q4_gr_fn, b_open) if b_open >= 0 else -1
            eb = q4_gr_fn[b_open : b_close + 1] if b_close > b_open else ""
            if not ("'0'" in eb and "'1'" in eb and re.search(r"\b(?:std::)?abort\s*\(\s*\)", eb)):
                errs.append(("R1_SEAMS_ENV_NOT_FAIL_CLOSED", f"{ENV_SINGLEPASS} must check '0'/'1' and abort()"))
        if "imma_gr_singlepass_norm_down_and_up_gate_mean" not in q4_gr_fn:
            errs.append(("R1_SEAMS_MISSING_SINGLEPASS_CALL", "q4_gr_try_seg_fused missing singlepass call"))
        if "imma_gr_fused_norm_down_and_up_gate_mean" not in q4_gr_fn:
            errs.append(("R1_SEAMS_MISSING_FUSED_FALLBACK", "q4_gr_try_seg_fused missing fused fallback"))

    hip_funcs = index_local_functions(hip_musa)
    for kname, tpl_spec in (
        ("imma_gr_down_singlepass_rN_kernel", (("int R", ("2", "4", "8")), ("bool IS_U4", ("false", "true")))),
        ("imma_gr_up_inline_lo_128cta_rN_kernel", (("int R", ("2", "4", "8")), ("bool IS_U4_UP", ("false", "true")))),
    ):
        kdef = extract_function(hip_musa, kname, require_global=True)
        if kdef is None:
            errs.append(("R1_KERNEL_MISSING", f"{kname} missing"))
            continue
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", kdef):
            errs.append(("R1_LAUNCH_BOUNDS", f"{kname} must declare __launch_bounds__(256, 4)"))
        for fn, body in [(kname, kdef)] + collect_transitive_callees(kname, kdef, hip_funcs):
            if SHFL_RE.search(body):
                errs.append(("R1_SHFL_FORBIDDEN", f"{kname} (via {fn}) contains forbidden __shfl*"))
            if BALLOT_RE.search(body):
                errs.append(("R1_BALLOT_FORBIDDEN", f"{kname} (via {fn}) contains forbidden ballot/any/all"))
            if ATOMIC_RE.search(body):
                errs.append(("R1_ATOMIC_FORBIDDEN", f"{kname} (via {fn}) contains forbidden atomic*()"))
        if BARE_EXP_RE.search(kdef) or BARE_LOG_RE.search(kdef):
            errs.append(("R1_SLOW_SFU_FORBIDDEN", f"{kname} calls bare expf/logf under __MUSA_ARCH__=210"))
        if "herd::musa_math::sigmoidf_fast" not in kdef:
            errs.append(("R1_SFU_SIGMOID_MISSING", f"{kname} missing herd::musa_math::sigmoidf_fast"))
        if (larr := find_local_stack_arrays(kdef)):
            errs.append(("R1_LOCAL_STACK_ARRAY", f"{kname} local stack arrays: {larr}"))
        khost = extract_function(hip_host, kname, require_global=True)
        if khost and MUSA_INTRINSIC_RE.search(khost):
            errs.append(("R1_HOST_MUSA_LEAK", f"{kname} leaks __musa_* into host view"))
        try:
            for combo, sb in measure_kernel_smem_bytes_gpp(kdef, tpl_spec, tag=f"smem_{kname}").items():
                if sb > SMEM_SINGLEPASS_MAX_B:
                    errs.append(("R1_SMEM_EXCEEDED", f"{kname}<{','.join(combo)}> SMEM {sb} B > {SMEM_SINGLEPASS_MAX_B} B"))
        except AssertionError as exc:
            errs.append(("R1_SMEM_PROBE_FAILED", f"{kname}: {exc}"))
        if kname == "imma_gr_down_singlepass_rN_kernel" and ("out_inj" not in kdef or "gr_lo" not in kdef):
            errs.append(("R1_DOWN_SP_MISSING_OUTPUTS", f"{kname} missing gr_lo/out_inj"))
        if kname == "imma_gr_up_inline_lo_128cta_rN_kernel":
            if "gr_lo" not in kdef or "pack4_u8_from_f4" not in kdef:
                errs.append(("R1_UP_INLINE_LO_MISSING_QUANT", f"{kname} missing inline gr_lo pack4_u8_from_f4"))
            if "lo_u32" in kdef.split("{", 1)[0]:
                errs.append(("R1_UP_INLINE_LO_TAKES_LO_U32", f"{kname} must not take external lo_u32"))

    up_fn = extract_function(hip_musa, "imma_gr_up_gate_mean_128cta_rN_kernel", require_global=True)
    if up_fn is None:
        errs.append(("R1_UP_128CTA_MISSING", "imma_gr_up_gate_mean_128cta_rN_kernel missing"))
    else:
        if "imma_reduce4_u32_smem(" in up_fn:
            errs.append(("R1_UP_128CTA_STILL_SINGLE_REDUCE", "up_128cta still calls imma_reduce4_u32_smem"))
        if "imma_reduce4_u32_pair_smem(" not in up_fn:
            errs.append(("R1_UP_128CTA_MISSING_PAIR_REDUCE", "up_128cta missing imma_reduce4_u32_pair_smem"))
        if re.search(r"s_red\s*\[\s*\(\s*R\s*==\s*8\s*\)\s*\?\s*512\s*:\s*256\s*\]", up_fn):
            errs.append(("R1_UP_128CTA_SRED_TOO_SMALL_FOR_PAIR", "up_128cta s_red[256] OOB for pair_smem"))
        try:
            up_sm = measure_kernel_smem_bytes_gpp(
                up_fn,
                (("int R", ("2", "4", "8")), ("bool IS_U4_UP", ("false", "true")), ("bool UPDATE_R", ("false", "true"))),
                tag="smem_up_128cta",
            )
            for combo, sb in up_sm.items():
                if sb >= SMEM_CLIFF_MAX_B:
                    errs.append(("R1_UP_128CTA_SMEM_CLIFF", f"up_128cta<{','.join(combo)}> SMEM {sb} B >= {SMEM_CLIFF_MAX_B} B"))
        except AssertionError as exc:
            errs.append(("R1_UP_128CTA_SMEM_PROBE_FAILED", str(exc)))

    return errs


def audit_r3_seqs4_192cta_static(hip_raw: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    hip_musa = strip_comments(preprocess_view(hip_raw, MUSA_DEV_MACROS))
    hip_host = strip_comments(preprocess_view(hip_raw, MUSA_HOST_MACROS))

    launcher = extract_function(hip_musa, "imma_mixed2_u4u8_prequant_gdn_conv_seqs4")
    if launcher is None:
        errs.append(("R3_SEQS4_LAUNCHER_MISSING", "imma_mixed2_u4u8_prequant_gdn_conv_seqs4 missing"))
    else:
        if re.search(r"<<<[^,]*nb_wqkv\s*\+\s*1", launcher):
            errs.append(("R3_SEQS4_LAUNCHER_TAIL_193", "seqs4 launcher still launches nb_wqkv + 1"))
        if not re.search(r"<<<\s*unsigned\s*\(\s*nb_wqkv\s*\)\s*,\s*256", launcher):
            errs.append(("R3_SEQS4_LAUNCHER_GRID_NOT_NB_WQKV", "seqs4 launcher must launch unsigned(nb_wqkv), 256"))

    kname = "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel"
    kdef = extract_function(hip_musa, kname, require_global=True)
    if kdef is None:
        errs.append(("R3_SEQS4_KERNEL_MISSING", f"{kname} missing"))
        return errs

    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", kdef):
        errs.append(("R3_SEQS4_LAUNCH_BOUNDS", f"{kname} must declare __launch_bounds__(256, 4)"))
    hip_funcs = index_local_functions(hip_musa)
    for fn, body in [(kname, kdef)] + collect_transitive_callees(kname, kdef, hip_funcs):
        if SHFL_RE.search(body):
            errs.append(("R3_SEQS4_SHFL_FORBIDDEN", f"{kname} (via {fn}) contains forbidden __shfl*"))
        if BALLOT_RE.search(body):
            errs.append(("R3_SEQS4_BALLOT_FORBIDDEN", f"{kname} (via {fn}) contains forbidden ballot/any/all"))
        if ATOMIC_RE.search(body):
            errs.append(("R3_SEQS4_ATOMIC_FORBIDDEN", f"{kname} (via {fn}) contains forbidden atomic*()"))
    if BARE_EXP_RE.search(kdef) or BARE_LOG_RE.search(kdef):
        errs.append(("R3_SEQS4_SLOW_SFU_FORBIDDEN", f"{kname} calls bare expf/logf under __MUSA_ARCH__=210"))
    for sfu in ("sigmoidf_fast", "expf_fast", "softplusf_fast"):
        if f"herd::musa_math::{sfu}" not in kdef:
            errs.append(("R3_SEQS4_SFU_MISSING", f"{kname} missing herd::musa_math::{sfu}"))
    if (larr := find_local_stack_arrays(kdef)):
        errs.append(("R3_SEQS4_LOCAL_STACK_ARRAY", f"{kname} local stack arrays: {larr}"))
    if "static_assert(sizeof(sm) == 2048u" not in kdef:
        errs.append(("R3_SEQS4_MISSING_STATIC_ASSERT_2048", f"{kname} missing static_assert(sizeof(sm) == 2048u)"))
    if not re.search(r"conv_dim\s*>>\s*6", kdef):
        errs.append(("R3_SEQS4_MISSING_LPT_Z_START", f"{kname} missing LPT z-only mapping (conv_dim >> 6)"))
    if not re.search(r"z_start\s*\+\s*ba_n_out\s*<=\s*nb_wqkv", kdef):
        errs.append(("R3_SEQS4_MISSING_BA_FALLBACK_GUARD", f"{kname} missing z_start + ba_n_out <= nb_wqkv fallback"))
    if "is_ba" in kdef:
        errs.append(("R3_SEQS4_STILL_HAS_IS_BA_TAIL", f"{kname} still has legacy is_ba tail branch"))
    khost = extract_function(hip_host, kname, require_global=True)
    if khost and MUSA_INTRINSIC_RE.search(khost):
        errs.append(("R3_SEQS4_HOST_MUSA_LEAK", f"{kname} leaks __musa_* into host view"))
    try:
        for combo, sb in measure_kernel_smem_bytes_gpp(kdef, (("int R", ("4", "8")),), tag="smem_seqs4_192").items():
            if sb != SEQS4_SMEM_EXACT_B:
                errs.append(("R3_SEQS4_SMEM_NOT_2048", f"{kname}<{','.join(combo)}> SMEM {sb} B != {SEQS4_SMEM_EXACT_B} B"))
    except AssertionError as exc:
        errs.append(("R3_SEQS4_SMEM_PROBE_FAILED", str(exc)))
    return errs


# =============================================================================
# Section 3: 256-Fiber Byte-Granular SMEM Race Detector Runtime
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
#include <type_traits>
#include <ucontext.h>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__ __restrict

using std::expf;
using std::fabsf;
using std::fmaf;
using std::fmaxf;
using std::fminf;
using std::logf;
using std::max;
using std::min;
using std::sqrtf;

static inline float herd_expf_emu(float x) { return std::exp(x); }
static inline float herd_rsqrtf_emu(float x) { return 1.0f / std::sqrt(x); }
#define __expf herd_expf_emu
#define rsqrtf herd_rsqrtf_emu

static inline float __fmul_rn(float a, float b) { return a * b; }
static inline int __float2int_rn(float x) { return int(std::nearbyint(x)); }
static inline unsigned int __popc(unsigned int x) { return unsigned(__builtin_popcount(x)); }

struct alignas(8) uint2 { uint32_t x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

struct __half { uint16_t bits; };
static inline uint16_t f32_to_f16_bits(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int e = int((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = (u >> 13) & 0x3FFu;
    if (e <= 0) return uint16_t(s);
    if (e >= 31) return uint16_t(s | 0x7C00u);
    return uint16_t(s | (uint32_t(e) << 10) | m);
}
static inline float __half2float(__half h) {
    uint32_t s = (uint32_t(h.bits) & 0x8000u) << 16;
    uint32_t e = (uint32_t(h.bits) >> 10) & 0x1Fu;
    uint32_t m = uint32_t(h.bits) & 0x3FFu;
    uint32_t out = 0u;
    if (e == 0u) {
        if (m == 0u) out = s;
        else {
            while ((m & 0x400u) == 0u) { m <<= 1; e--; }
            out = s | ((127u - 14u + e) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (e == 31u) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t acc = c;
    for (int i = 0; i < 4; ++i) acc += ((a >> (8 * i)) & 0xFFu) * ((b >> (8 * i)) & 0xFFu);
    return acc;
}
static inline int32_t __dp4a(int32_t a, int32_t b, int32_t c) {
    int32_t acc = c;
    for (int i = 0; i < 4; ++i) {
        int8_t ba = static_cast<int8_t>((uint32_t(a) >> (8 * i)) & 0xFFu);
        int8_t bb = static_cast<int8_t>((uint32_t(b) >> (8 * i)) & 0xFFu);
        acc += int32_t(ba) * int32_t(bb);
    }
    return acc;
}

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
static dim3 blockIdx{0, 0, 0}, threadIdx{0, 0, 0};
using cudaStream_t = void*;
enum cudaError_t { cudaSuccess = 0 };
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0 };
using cudaEvent_t = void*;
static inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* st) { *st = cudaStreamCaptureStatusNone; return cudaSuccess; }
static inline cudaError_t cudaEventCreate(cudaEvent_t*) { return cudaSuccess; }
static inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
static inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
static inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 0.0f; return cudaSuccess; }
static inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }

static void require(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }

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
    std::array<ByteArena, 32> arenas;
    std::array<bool, 32> arena_ready{};
    void reset_all() { epoch = 0; barrier_count = 0; arena_ready.fill(false); }
    ByteArena* slot(int id, const char* lbl, int nbytes) {
        require(id >= 0 && id < 32, "too many __shared__ arenas");
        if (!arena_ready[id]) { arenas[id].reset(lbl, nbytes); arena_ready[id] = true; }
        return &arenas[id];
    }
};
static CtaRuntime g_cta_storage;
static CtaRuntime* cta = &g_cta_storage;

template <typename T> struct BPtr;
template <typename T> struct BRef {
    ByteArena* arena; int byte_off; int logical_end_bytes;
    operator T() const {
        if (byte_off < 0 || byte_off + int(sizeof(T)) > logical_end_bytes) throw std::runtime_error("SMEM_LOGICAL_OOB_READ(" + arena->label + ")");
        return arena->read_at<T>(byte_off, int(threadIdx.x), cta->epoch);
    }
    BRef& operator=(T v) {
        if (byte_off < 0 || byte_off + int(sizeof(T)) > logical_end_bytes) throw std::runtime_error("SMEM_LOGICAL_OOB_WRITE(" + arena->label + ")");
        arena->write_at<T>(byte_off, v, int(threadIdx.x), cta->epoch);
        return *this;
    }
    BRef& operator=(const BRef& rhs) { return (*this = T(rhs)); }
    BRef& operator+=(T v) { return (*this = T(*this) + v); }
    BRef& operator-=(T v) { return (*this = T(*this) - v); }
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
template <typename T> struct TrackedSmemScalar {
    ByteArena* arena; int base_bytes;
    TrackedSmemScalar(ByteArena* a, int b = 0) : arena(a), base_bytes(b) {}
    operator T() const { return arena->read_at<T>(base_bytes, int(threadIdx.x), cta->epoch); }
    TrackedSmemScalar& operator=(T v) { arena->write_at<T>(base_bytes, v, int(threadIdx.x), cta->epoch); return *this; }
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

template <class T>
static T __shfl_xor_sync(uint32_t mask, T value, int off) {
    static_assert(sizeof(T) == 4);
    require(mask == 0xffffffffu && off > 0 && off < kWarpSize, "invalid __shfl_xor_sync");
    auto& l = cta->lanes[threadIdx.x];
    std::memcpy(&l.sent, &value, 4);
    suspend(Phase::shuffle, off);
    std::memcpy(&value, &l.recv, 4);
    return value;
}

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
    for (;;) {
        bool progressed = false;
        const int* order = kOrders[cta->epoch & 3];
        for (int wi = 0; wi < kWarps; ++wi) {
            const int w = order[wi];
            auto* lanes = cta->lanes.data() + w * kWarpSize;
            bool warp_ran = false;
            for (;;) {
                bool stepped = false;
                for (int l = 0; l < kWarpSize; ++l) {
                    if (lanes[l].phase != Phase::ready) continue;
                    threadIdx.x = unsigned(w * kWarpSize + l);
                    require(swapcontext(&cta->host, &lanes[l].ctx) == 0, "swapcontext resume failed");
                    if (cta->error) std::rethrow_exception(cta->error);
                    stepped = true;
                    warp_ran = true;
                }
                if (lanes[0].phase == Phase::shuffle) {
                    const int off = lanes[0].key;
                    for (int l = 0; l < kWarpSize; ++l) {
                        require(lanes[l].phase == Phase::shuffle && lanes[l].key == off, "divergent warp shuffle");
                        lanes[l].recv = lanes[l ^ off].sent;
                        lanes[l].phase = Phase::ready;
                    }
                    warp_ran = true;
                    continue;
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

struct LaunchRec { std::string name; dim3 grid; unsigned block; };
static std::vector<LaunchRec> g_launches;
static inline dim3 as_dim3(dim3 d) { return d; }
static inline dim3 as_dim3(unsigned x) { return dim3(x, 1u, 1u); }
static inline dim3 as_dim3(int x) { return dim3(unsigned(x), 1u, 1u); }

template <typename Fn>
static void run_grid(const char* name, dim3 g, unsigned blk, Fn&& fn) {
    require(blk == 256u, "expected 256 threads/CTA");
    g_launches.push_back({name, g, blk});
    for (unsigned bz = 0; bz < g.z; ++bz)
        for (unsigned by = 0; by < g.y; ++by)
            for (unsigned bx = 0; bx < g.x; ++bx)
                execute_cta(dim3(bx, by, bz), fn);
}

template <typename P> static inline uint32_t imma_tree32_sum_u(P p) {
    uint32_t s = 0u; for (int i = 0; i < 32; ++i) s += uint32_t(p[i]); return s;
}
template <typename P> static inline void imma_reduce4_u32_smem(unsigned int& v, P s256) {
    const int tid = int(threadIdx.x);
    s256[tid] = v;
    __syncthreads();
    if ((tid & 3) == 0) v = (uint32_t(s256[tid]) + uint32_t(s256[tid + 1])) + (uint32_t(s256[tid + 2]) + uint32_t(s256[tid + 3]));
    __syncthreads();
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
template <typename P> static inline float imma_block_max_256_shfl(float v, P sw) {
    const int tid = int(threadIdx.x);
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16)); v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    return fmaxf(fmaxf(fmaxf(float(sw[0]), float(sw[1])), fmaxf(float(sw[2]), float(sw[3]))),
                 fmaxf(fmaxf(float(sw[4]), float(sw[5])), fmaxf(float(sw[6]), float(sw[7]))));
}
template <typename P> static inline uint32_t imma_block_sum_u_256_shfl(uint32_t v, P sw) {
    const int tid = int(threadIdx.x);
    v += __shfl_xor_sync(0xffffffffu, v, 16); v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);  v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    return ((uint32_t(sw[0]) + uint32_t(sw[1])) + (uint32_t(sw[2]) + uint32_t(sw[3])))
         + ((uint32_t(sw[4]) + uint32_t(sw[5])) + (uint32_t(sw[6]) + uint32_t(sw[7])));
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
static inline float4 imma_apply_smooth_f4(float4 x, const uint16_t* __restrict__ sm_ptr, int idx4) {
    const uint2 p = reinterpret_cast<const uint2*>(sm_ptr)[idx4];
    auto h2f = [](uint16_t b) { __half hh{b}; return __half2float(hh); };
    return make_float4(x.x * h2f(uint16_t(p.x & 0xffffu)), x.y * h2f(uint16_t(p.x >> 16)),
                       x.z * h2f(uint16_t(p.y & 0xffffu)), x.w * h2f(uint16_t(p.y >> 16)));
}
inline size_t imma_align16(size_t n) noexcept { return (n + 15u) & ~size_t(15u); }

struct ImmaGrMatDesc {
    const void* base = nullptr;
    size_t scales_off = 0, wsums_off = 0;
    int n_in = 0, n_out = 0, n_out_padded = 0;
    bool is_u4 = false;
    float out_scale = 1.0f;
    bool is_u3 = false;
    size_t smooth_off = 0;
};
struct ImmaGrFusedMoeCombine {
    const float* fo = nullptr; const float* sg = nullptr; const float* d = nullptr;
    const float* w = nullptr;  const float* inject = nullptr; int n_used = 0;
};
struct ImmaCompactX {
    const uint32_t* x_u32 = nullptr; const float* x_scales = nullptr; const uint32_t* x_sums = nullptr;
    int n_in = 0, rows = 0;
};
struct ImmaGdnSeqConv4 {
    int n_seq = 0;
    int first0 = 0, rows0 = 0, first1 = 0, rows1 = 0, first2 = 0, rows2 = 0, first3 = 0, rows3 = 0;
    float* past0 = nullptr; float* snap0 = nullptr;
    float* past1 = nullptr; float* snap1 = nullptr;
    float* past2 = nullptr; float* snap2 = nullptr;
    float* past3 = nullptr; float* snap3 = nullptr;
    const uint8_t* d_parity = nullptr;
};
'''


def _parse_union_or_struct_members(body: str) -> List[Tuple[str, str, Tuple[str, ...]]]:
    res, parts, depth, start = [], [], 0, 0
    for idx, ch in enumerate(body):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif ch == ";" and depth == 0:
            if (s := body[start:idx].strip()):
                parts.append(s)
            start = idx + 1
    for mem in parts:
        mem = re.sub(r"^alignas\s*\([^)]*\)\s*", "", mem)
        if (m2 := re.match(r"^([A-Za-z_][\w\s]*?)\s+(\w+)\s*\[\s*([^\]]+)\s*\]\s*\[\s*([^\]]+)\s*\]$", mem)):
            res.append((m2.group(1).strip(), m2.group(2), (m2.group(3).strip(), m2.group(4).strip())))
        elif (m1 := re.match(r"^([A-Za-z_][\w\s]*?)\s+(\w+)\s*\[\s*([^\]]+)\s*\]$", mem)):
            res.append((m1.group(1).strip(), m1.group(2), (m1.group(3).strip(),)))
        elif (m0 := re.match(r"^([A-Za-z_][\w\s]*?)\s+(\w+)$", mem)):
            res.append((m0.group(1).strip(), m0.group(2), ()))
        else:
            raise AssertionError(f"Unsupported __shared__ member: {mem!r}")
    return res


def instrument_kernel_for_byte_arena(kernel_src: str) -> str:
    s = re.sub(r"(?m)^\s*#pragma\s+unroll[^\n]*\n", "", kernel_src)
    s = re.sub(r"static_assert\s*\(\s*sizeof\s*\([^)]*\)\s*[^;]*\)\s*;", "", s)
    s = re.sub(r"reinterpret_cast\s*<\s*([^<>]+?)\s*>\s*\(", r"smem_ptr_cast<\1>(", s)

    smem_names: List[str] = []
    slot_id, out, i, n = 0, [], 0, len(s)
    while i < n:
        m = re.search(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+", s[i:])
        if not m:
            out.append(s[i:])
            break
        out.append(s[i : i + m.start()])
        j, brace, end_semi = i + m.end(), 0, -1
        while j < n:
            if s[j] == "{":
                brace += 1
            elif s[j] == "}":
                brace -= 1
            elif s[j] == ";" and brace == 0:
                end_semi = j
                break
            j += 1
        assert end_semi > 0, "Unclosed __shared__ declaration"
        decl = s[i + m.end() : end_semi].strip()
        i = end_semi + 1

        if (m_u := re.match(r"^union\s*\{(.*)\}\s*(\w+)$", decl, flags=re.DOTALL)):
            body_u, uname = m_u.group(1), m_u.group(2)
            smem_names.append(uname)
            sizes, fields, inits = [], [], []
            for ty, fn, dims in _parse_union_or_struct_members(body_u):
                if len(dims) == 2:
                    sizes.append(f"int(sizeof({ty}) * ({dims[0]}) * ({dims[1]}))")
                    fields.append(f"TrackedSmem2D<{ty}, ({dims[0]}), ({dims[1]})> {fn};")
                elif len(dims) == 1:
                    sizes.append(f"int(sizeof({ty}) * ({dims[0]}))")
                    fields.append(f"TrackedSmem1D<{ty}, ({dims[0]})> {fn};")
                else:
                    sizes.append(f"int(sizeof({ty}))")
                    fields.append(f"TrackedSmemScalar<{ty}> {fn};")
                inits.append(f"{fn}(a)")
            max_sz = sizes[0]
            for sz in sizes[1:]:
                max_sz = f"std::max({max_sz}, {sz})"
            sname = f"_TrackedUnion_{slot_id}"
            out.append(
                f"struct {sname} {{ {' '.join(fields)} explicit {sname}(ByteArena* a) : {', '.join(inits)} {{}} }} "
                f'{uname}(cta->slot({slot_id}, "{uname}", {max_sz}));'
            )
            slot_id += 1
            continue
        if (m2 := re.match(r"^([A-Za-z_][\w\s]*?)\s+(\w+)\s*\[\s*([^\]]+)\s*\]\s*\[\s*([^\]]+)\s*\]$", decl)):
            ty, vname, d1, d2 = m2.group(1).strip(), m2.group(2), m2.group(3), m2.group(4)
            smem_names.append(vname)
            out.append(f'TrackedSmem2D<{ty}, ({d1}), ({d2})> {vname}(cta->slot({slot_id}, "{vname}", int(sizeof({ty}) * ({d1}) * ({d2}))));')
            slot_id += 1
            continue
        if (m1 := re.match(r"^([A-Za-z_][\w\s]*?)\s+(\w+)\s*\[\s*([^\]]+)\s*\]$", decl)):
            ty, vname, d1 = m1.group(1).strip(), m1.group(2), m1.group(3)
            smem_names.append(vname)
            out.append(f'TrackedSmem1D<{ty}, ({d1})> {vname}(cta->slot({slot_id}, "{vname}", int(sizeof({ty}) * ({d1}))));')
            slot_id += 1
            continue
        if (m0 := re.match(r"^([A-Za-z_][\w\s]*?)\s+(\w+)$", decl)):
            ty, vname = m0.group(1).strip(), m0.group(2)
            smem_names.append(vname)
            out.append(f'TrackedSmemScalar<{ty}> {vname}(cta->slot({slot_id}, "{vname}", int(sizeof({ty}))));')
            slot_id += 1
            continue
        raise AssertionError(f"Unsupported __shared__ decl: {decl!r}")

    res = "".join(out)
    if smem_names:
        names_pat = "|".join(re.escape(x) for x in smem_names)
        res = re.sub(
            rf"\b(?:const\s+)?(?:unsigned\s+int|uint32_t|int32_t|float|uint8_t|uint16_t)\s*\*\s*(?:const\s+)?(\w+)\s*=\s*(&?\s*(?:{names_pat})\b[^;]*;)",
            r"auto \1 = \2",
            res,
        )
        res = re.sub(
            r"(\[\s*[^\]]*\]\s*\([^)]*?)\bconst\s+(?:uint32_t|unsigned\s+int|float)\s*\*\s*(\w+)",
            r"\1auto \2",
            res,
        )
    return re.sub(r"asm\s+volatile\s*\([^;]*\)\s*;", "", res)


def rewrite_cuda_launches(host_src: str) -> str:
    out, i, n = [], 0, len(host_src)
    pat = re.compile(r"\b([A-Za-z_]\w*)(\s*<[^;{}()]*>)?\s*<<<")
    while i < n:
        m = pat.search(host_src, i)
        if not m:
            out.append(host_src[i:])
            break
        out.append(host_src[i : m.start()])
        kname, targs = m.group(1), (m.group(2) or "").strip()
        cfg_end = host_src.find(">>>", m.end())
        cfg_str = host_src[m.end() : cfg_end]
        cfg_parts, dp, s0 = [], 0, 0
        for idx, ch in enumerate(cfg_str):
            if ch == "(":
                dp += 1
            elif ch == ")":
                dp -= 1
            elif ch == "," and dp == 0:
                cfg_parts.append(cfg_str[s0:idx].strip())
                s0 = idx + 1
        cfg_parts.append(cfg_str[s0:].strip())
        p_open = host_src.find("(", cfg_end + 3)
        p_close = find_matching_delim(host_src, p_open, "(", ")")
        call_args = host_src[p_open + 1 : p_close]
        out.append(
            f'run_grid("{kname}", as_dim3({cfg_parts[0]}), unsigned({cfg_parts[1]}), '
            f'[&]() {{ {kname}{targs}({call_args}); }})'
        )
        i = p_close + 1
    return "".join(out)


# =============================================================================
# Section 4: R2 GR Single-Pass 256-Fiber 0-ULP + R4 Fail-Closed Guards
# =============================================================================

GR_SIM_COMMON_CPP = r'''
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

struct GrWeightBuf {
    std::vector<uint8_t> mem;
    ImmaGrMatDesc desc{};
};

static GrWeightBuf make_contig64_weight(int n_in, int n_out, bool is_u4, float out_scale, bool with_smooth, uint64_t seed) {
    SplitMix64 rng(seed);
    const int n_pad = ((n_out + 63) / 64) * 64;
    const size_t data_bytes = is_u4 ? (size_t(n_pad) * size_t(n_in) / 2u) : (size_t(n_pad) * size_t(n_in));
    const size_t sc_off = imma_align16(data_bytes);
    const size_t su_off = imma_align16(sc_off + size_t(n_pad) * sizeof(float));
    const size_t sm_off = with_smooth ? imma_align16(su_off + size_t(n_pad) * sizeof(uint32_t)) : 0u;
    const size_t tot = with_smooth ? imma_align16(sm_off + size_t(n_in) * sizeof(uint16_t))
                                   : imma_align16(su_off + size_t(n_pad) * sizeof(uint32_t));
    GrWeightBuf wb;
    wb.mem.assign(tot, 0u);
    auto* u4p = reinterpret_cast<uint4*>(wb.mem.data());
    auto* scp = reinterpret_cast<float*>(wb.mem.data() + sc_off);
    auto* sup = reinterpret_cast<uint32_t*>(wb.mem.data() + su_off);
    const int n_b64 = n_pad >> 6;
    if (is_u4) {
        const int k128 = n_in >> 7;
        for (int b64 = 0; b64 < n_b64; ++b64)
            for (int kt = 0; kt < k128; ++kt)
                for (int sub = 0; sub < 4; ++sub)
                    for (int l64 = 0; l64 < 64; ++l64) {
                        const int row = b64 * 64 + sub * 16 + (l64 >> 2);
                        const size_t idx = (size_t(b64) * size_t(k128) + size_t(kt)) * 256u + size_t(sub) * 64u + size_t(l64);
                        uint4 wv{0u, 0u, 0u, 0u};
                        if (row < n_out) {
                            auto p8 = [&]() -> uint32_t {
                                uint32_t w = 0u;
                                for (int nb = 0; nb < 8; ++nb) {
                                    const uint32_t q = uint32_t(3u + (rng.next() % 11u));
                                    w |= (q << (nb * 4));
                                    sup[row] += q;
                                }
                                return w;
                            };
                            wv = make_uint4(p8(), p8(), p8(), p8());
                        }
                        u4p[idx] = wv;
                    }
    } else {
        const int k64 = n_in >> 6;
        for (int b64 = 0; b64 < n_b64; ++b64)
            for (int kt = 0; kt < k64; ++kt)
                for (int sub = 0; sub < 4; ++sub)
                    for (int l64 = 0; l64 < 64; ++l64) {
                        const int row = b64 * 64 + sub * 16 + (l64 >> 2);
                        const size_t idx = (size_t(b64) * size_t(k64) + size_t(kt)) * 256u + size_t(sub) * 64u + size_t(l64);
                        uint4 wv{0u, 0u, 0u, 0u};
                        if (row < n_out) {
                            auto p4 = [&]() -> uint32_t {
                                uint32_t w = 0u;
                                for (int by = 0; by < 4; ++by) {
                                    const uint32_t q = uint32_t(96u + (rng.next() % 65u));
                                    w |= (q << (by * 8));
                                    sup[row] += q;
                                }
                                return w;
                            };
                            wv = make_uint4(p4(), p4(), p4(), p4());
                        }
                        u4p[idx] = wv;
                    }
    }
    for (int r = 0; r < n_out; ++r) scp[r] = rng.uniform(0.0005f, 0.0025f);
    if (with_smooth) {
        auto* smp = reinterpret_cast<uint16_t*>(wb.mem.data() + sm_off);
        for (int c = 0; c < n_in; ++c) smp[c] = f32_to_f16_bits(rng.uniform(0.55f, 1.45f));
    }
    wb.desc = {wb.mem.data(), sc_off, su_off, n_in, n_out, n_pad, is_u4, out_scale, false, sm_off};
    return wb;
}

static bool bit_eq_f32(const std::vector<float>& a, const std::vector<float>& b, const char* tag, const char* cid) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4); std::memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            std::fprintf(stderr, "[%s] %s 0-ULP mismatch at [%zu]: ref=%g (0x%08x) got=%g (0x%08x)\n", cid, tag, i, a[i], ua, b[i], ub);
            return false;
        }
        if (std::isnan(b[i])) {
            std::fprintf(stderr, "[%s] %s NaN at [%zu]\n", cid, tag, i);
            return false;
        }
    }
    return true;
}
'''

GR_SIM_R2_MAIN_CPP = GR_SIM_COMMON_CPP + r'''
struct GrCase {
    const char* cid;
    int rows;
    bool u4_down, u4_up, with_smooth;
    float down_scale, up_scale;
    bool fused_inj, pass_null_out_inj;
    int hc_lr;
    int mode; // 0=readonly, 1=write_prev, 2=do_moe
    int n_used;
    bool null_gr_lo;
    int zero_row_mask;
    bool high_dynamic_ks;
};

static int run_gr_case(const GrCase& tc, uint64_t seed) {
    SplitMix64 rng(seed);
    constexpr int n_embd = 2048, hc = 4, kGuard = 64;
    const float kSent = -98765.25f;
    const int n_out_down = tc.fused_inj ? (tc.hc_lr + 4) : tc.hc_lr;

    auto wd = make_contig64_weight(8192, n_out_down, tc.u4_down, tc.down_scale, tc.with_smooth, seed + 101);
    auto wu = make_contig64_weight(tc.hc_lr, 8192, tc.u4_up, tc.up_scale, false, seed + 202);

    std::vector<float> r_init(size_t(tc.rows) * 4u * n_embd);
    const float ks_scale[4] = {12.0f, -12.0f, 1.2e-4f, 3.7e-5f};
    for (int r = 0; r < tc.rows; ++r) {
        const bool is_zero = ((tc.zero_row_mask >> r) & 1) != 0;
        for (int ks = 0; ks < 4; ++ks) {
            const float sc = tc.high_dynamic_ks ? ks_scale[ks] : 1.0f;
            for (int d = 0; d < n_embd; ++d)
                r_init[(size_t(r) * 4u + size_t(ks)) * n_embd + d] = is_zero ? 0.0f : (rng.uniform(-1.5f, 1.5f) * sc);
        }
    }
    // IMPORTANT: w_norm is [hc, n_embd] = 8192 floats!
    std::vector<float> w_norm(4u * n_embd);
    for (auto& v : w_norm) v = rng.uniform(0.5f, 1.5f);

    std::vector<float> block_out(size_t(tc.rows) * n_embd, 0.0f);
    std::vector<float> prev_inj(size_t(tc.rows) * 4u, 0.0f);
    for (int r = 0; r < tc.rows; ++r) {
        const bool is_zero = ((tc.zero_row_mask >> r) & 1) != 0;
        for (int d = 0; d < n_embd; ++d) block_out[size_t(r) * n_embd + d] = is_zero ? 0.0f : rng.uniform(-0.8f, 0.8f);
        for (int c = 0; c < 4; ++c) prev_inj[size_t(r) * 4u + c] = rng.uniform(-1.0f, 1.0f);
    }

    const int nu = std::max(1, tc.n_used);
    std::vector<float> fo(size_t(tc.rows) * n_embd, 0.0f), sg(size_t(tc.rows), 0.0f);
    std::vector<float> d_exp(size_t(tc.rows) * size_t(nu) * n_embd, 0.0f), w_moe(size_t(tc.rows) * size_t(nu), 0.0f);
    for (int r = 0; r < tc.rows; ++r) {
        const bool is_zero = ((tc.zero_row_mask >> r) & 1) != 0;
        sg[r] = rng.uniform(-1.0f, 1.0f);
        for (int d = 0; d < n_embd; ++d) fo[size_t(r) * n_embd + d] = is_zero ? 0.0f : rng.uniform(-0.5f, 0.5f);
        for (int k = 0; k < nu; ++k) {
            w_moe[size_t(r) * nu + k] = rng.uniform(0.05f, 0.4f);
            for (int d = 0; d < n_embd; ++d) d_exp[(size_t(r) * nu + k) * n_embd + d] = is_zero ? 0.0f : rng.uniform(-0.5f, 0.5f);
        }
    }
    ImmaGrFusedMoeCombine mc{fo.data(), sg.data(), d_exp.data(), w_moe.data(), prev_inj.data(), nu};

    auto run_path = [&](bool use_sp, std::vector<float>& r_io, std::vector<float>& gr_xn,
                        std::vector<float>& gr_lo, std::vector<float>& out_inj,
                        std::vector<float>& out_mixed, std::vector<LaunchRec>& l_out) -> bool {
        r_io = r_init; r_io.resize(r_init.size() + kGuard, kSent);
        gr_xn.assign(size_t(tc.rows) * 4u * n_embd + kGuard, kSent);
        gr_lo.assign(size_t(tc.rows) * size_t(tc.hc_lr) + kGuard, kSent);
        out_inj.assign(size_t(tc.rows) * 4u + kGuard, kSent);
        out_mixed.assign(size_t(tc.rows) * n_embd + kGuard, kSent);

        alignas(16) std::vector<uint8_t> work(256u * 1024u, 0x5Au);
        const bool wp = (tc.mode == 1);
        const ImmaGrFusedMoeCombine* mcp = (tc.mode == 2) ? &mc : nullptr;
        float* gr_lo_arg = (use_sp && tc.null_gr_lo) ? nullptr : gr_lo.data();
        float* out_inj_arg = tc.pass_null_out_inj ? nullptr : out_inj.data();

        g_launches.clear();
        bool ok = use_sp
            ? imma_gr_singlepass_norm_down_and_up_gate_mean(
                wd.desc, wu.desc, r_io.data(), wp ? block_out.data() : nullptr, wp ? prev_inj.data() : nullptr,
                w_norm.data(), gr_xn.data(), gr_lo_arg, out_inj_arg, out_mixed.data(),
                tc.hc_lr, n_embd, hc, tc.rows, 1e-6f, wp, tc.fused_inj, mcp, work.data(), work.size(), reinterpret_cast<void*>(0x1000))
            : imma_gr_fused_norm_down_and_up_gate_mean(
                wd.desc, wu.desc, r_io.data(), wp ? block_out.data() : nullptr, wp ? prev_inj.data() : nullptr,
                w_norm.data(), gr_xn.data(), gr_lo.data(), out_inj_arg, out_mixed.data(),
                tc.hc_lr, n_embd, hc, tc.rows, 1e-6f, wp, tc.fused_inj, mcp, work.data(), work.size(), reinterpret_cast<void*>(0x1000));
        l_out = g_launches;
        return ok;
    };

    std::vector<float> r_ref, xn_ref, lo_ref, inj_ref, mix_ref, r_got, xn_got, lo_got, inj_got, mix_got;
    std::vector<LaunchRec> l_ref, l_got;
    if (!run_path(false, r_ref, xn_ref, lo_ref, inj_ref, mix_ref, l_ref)) {
        std::fprintf(stderr, "[%s] baseline 4-launch returned false\n", tc.cid); return 1;
    }
    if (!run_path(true, r_got, xn_got, lo_got, inj_got, mix_got, l_got)) {
        std::fprintf(stderr, "[%s] singlepass 3-launch returned false\n", tc.cid); return 1;
    }

    if (l_got.size() != 3u ||
        l_got[0].name != "imma_gr_prep_norm_quant_kernel" ||
        l_got[1].name != "imma_gr_down_singlepass_rN_kernel" ||
        l_got[2].name != "imma_gr_up_inline_lo_128cta_rN_kernel" ||
        l_got[0].grid.x != 4u || l_got[0].grid.y != unsigned(tc.rows) ||
        l_got[1].grid.x != unsigned(tc.hc_lr >> 3) || l_got[1].grid.y != 1u ||
        l_got[2].grid.x != 128u || l_got[2].grid.y != 1u) {
        std::fprintf(stderr, "[%s] launch topology mismatch (n=%zu)\n", tc.cid, l_got.size()); return 1;
    }

    auto check_tail = [&](const std::vector<float>& v, size_t valid_n, const char* nm) -> bool {
        for (size_t i = valid_n; i < v.size(); ++i)
            if (v[i] != kSent) { std::fprintf(stderr, "[%s] OOB overwrite %s[%zu]\n", tc.cid, nm, i); return false; }
        return true;
    };
    const bool expect_inj = tc.fused_inj && !tc.pass_null_out_inj;
    if (!check_tail(r_got, size_t(tc.rows) * 4u * n_embd, "r_io")) return 1;
    if (!check_tail(xn_got, size_t(tc.rows) * 4u * n_embd, "gr_xn")) return 1;
    if (!check_tail(mix_got, size_t(tc.rows) * n_embd, "out_mixed")) return 1;
    if (!check_tail(inj_got, expect_inj ? (size_t(tc.rows) * 4u) : 0u, "out_inj")) return 1;
    if (!check_tail(lo_got, tc.null_gr_lo ? 0u : (size_t(tc.rows) * size_t(tc.hc_lr)), "gr_lo")) return 1;

    if (!bit_eq_f32(r_ref, r_got, "r_io", tc.cid)) return 1;
    if (!bit_eq_f32(xn_ref, xn_got, "gr_xn", tc.cid)) return 1;
    if (!bit_eq_f32(mix_ref, mix_got, "out_mixed", tc.cid)) return 1;
    if (expect_inj && !bit_eq_f32(inj_ref, inj_got, "out_inj", tc.cid)) return 1;
    if (!tc.null_gr_lo && !bit_eq_f32(lo_ref, lo_got, "gr_lo", tc.cid)) return 1;
    return 0;
}

int main() {
    setenv("HERD_MUSA_GR_FAST_MIN_ROWS", "1", 1);
    setenv("HERD_MUSA_GR_FAST", "1", 1);
    setenv("HERD_MUSA_GR_FUSE_FINISH", "0", 1);
    setenv("HERD_MUSA_GR_INPLACE_R", "1", 1);

    static const GrCase kCases[] = {
        // cid, rows, u4d, u4u, smooth, d_sc, u_sc, fused_inj, null_inj, hc_lr, mode, n_used, null_lo, zmask, dynks
        {"c01_r2_u8u8_prod_moe_dynks",     2, false, false, false, 1.00f, 0.90f, true,  false, 256, 2, 4, false, 0x0,  true},
        {"c02_r4_u8u8_prod_prev_dynks",    4, false, false, false, 0.73f, 1.17f, true,  false, 256, 1, 1, false, 0x0,  true},
        {"c03_r8_u8u8_prod_moe_dynks",     8, false, false, false, 1.25f, 0.85f, true,  false, 256, 2, 4, false, 0x0,  true},
        {"c04_r1_u4u4_readonly_minrow",    1, true,  true,  true,  0.67f, 1.33f, true,  false, 256, 0, 1, false, 0x0,  true},
        {"c05_r3_u4u8_partial_r4_smooth",  3, true,  false, true,  0.91f, 1.09f, true,  false, 256, 1, 1, false, 0x0,  false},
        {"c06_r5_u8u4_partial_r8_moe8",    5, false, true,  false, 1.00f, 0.77f, true,  false, 256, 2, 8, false, 0x0,  false},
        {"c07_r6_u4u4_partial_r8_smooth",  6, true,  true,  true,  0.88f, 0.92f, true,  false, 256, 1, 1, false, 0x0,  true},
        {"c08_r7_u4u4_partial_r8_dynks",   7, true,  true,  false, 1.13f, 0.81f, true,  false, 256, 2, 2, false, 0x0,  true},
        {"c09_r4_unfused_inj_sentinel",    4, false, false, false, 1.00f, 1.00f, false, false, 256, 1, 1, false, 0x0,  false},
        {"c10_r2_fused_inj_null_ptr",      2, true,  false, false, 0.75f, 1.25f, true,  true,  256, 0, 1, false, 0x0,  false},
        {"c11_r2_hclr128_16cta_u4u8",      2, true,  false, true,  0.83f, 1.19f, true,  false, 128, 2, 4, false, 0x0,  true},
        {"c12_r4_hclr128_unfused_u8u4",    4, false, true,  false, 1.00f, 0.95f, false, false, 128, 0, 1, false, 0x0,  false},
        {"c13_r8_hclr128_u4u4_null_lo",    8, true,  true,  true,  0.61f, 1.41f, true,  false, 128, 1, 1, true,  0x0,  false},
        {"c14_r4_null_gr_lo_scratch",      4, false, false, false, 0.79f, 1.07f, true,  false, 256, 2, 4, true,  0x0,  true},
        {"c15_r2_all_zero_amax0_nan",      2, false, false, false, 1.00f, 1.00f, true,  false, 256, 0, 1, false, 0x3,  false},
        {"c16_r4_mixed_zero_nonzero",      4, true,  true,  true,  0.90f, 0.90f, true,  false, 256, 1, 1, false, 0x5,  false},
        {"c17_r8_null_gr_lo_zero_edges",   8, false, false, false, 1.00f, 1.00f, true,  false, 256, 0, 1, true,  0x81, false},
        {"c18_nonzero_xn_zero_grlo_amax0", 4, false, false, false, 0.00f, 1.00f, true,  false, 256, 1, 1, false, 0x0,  false},
    };
    uint64_t seed = 0x51A8C001ULL;
    for (const auto& tc : kCases) {
        try {
            if (run_gr_case(tc, seed) != 0) return 1;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[%s] EXCEPTION: %s\n", tc.cid, ex.what());
            return 1;
        }
        seed += 997ULL;
    }
    std::printf("GR_SINGLEPASS_ALL_OK count=%zu\n", sizeof(kCases) / sizeof(kCases[0]));
    return 0;
}
'''

GR_FAIL_CLOSED_MAIN_CPP = GR_SIM_COMMON_CPP + r'''
// Verifies every fail-closed guard of imma_gr_singlepass_norm_down_and_up_gate_mean returns false
// with 0 kernel launches and 0 bytes mutated in r_io / gr_xn / gr_lo / out_inj / out_mixed.
int main() {
    auto wd_ok = make_contig64_weight(8192, 260, false, 1.0f, false, 11);
    auto wu_ok = make_contig64_weight(256, 8192, false, 1.0f, false, 22);
    const size_t n_r = 4u * 4u * 2048u;
    std::vector<float> r0(n_r, 1.25f), xn0(n_r, -2.5f), lo0(4u * 256u, 3.75f), inj0(16u, -4.5f), mix0(4u * 2048u, 5.25f);
    std::vector<float> wn(4u * 2048u, 1.0f), bout(4u * 2048u, 0.5f), pinj(16u, 0.25f);
    std::vector<float> fo(4u * 2048u, 0.1f), sg(4u, 0.2f), dexp(4u * 4u * 2048u, 0.3f), wmoe(16u, 0.25f);
    alignas(16) std::vector<uint8_t> ws(128u * 1024u, 0x5Au);
    void* st = reinterpret_cast<void*>(0x1000);

    const size_t min_ws_nonnull_lo = imma_align16(4u * 8u * 512u * 4u) + imma_align16(4u * 8u * 8u);
    const size_t min_ws_null_lo_r4 = min_ws_nonnull_lo + imma_align16(4u * 256u * 4u);

    auto check_reject = [&](const char* cid, const ImmaGrMatDesc& wd, const ImmaGrMatDesc& wu,
                            float* r_p, const float* bo_p, const float* pi_p, const float* wn_p,
                            float* xn_p, float* lo_p, float* inj_p, float* mix_p,
                            int hc_lr, int n_embd, int hc, int rows, bool wp, bool fi,
                            const ImmaGrFusedMoeCombine* mcp, void* wsp, size_t wsb, void* stm) {
        auto r_snap = r0, xn_snap = xn0, lo_snap = lo0, inj_snap = inj0, mix_snap = mix0;
        g_launches.clear();
        bool ok = imma_gr_singlepass_norm_down_and_up_gate_mean(
            wd, wu, r_p, bo_p, pi_p, wn_p, xn_p, lo_p, inj_p, mix_p,
            hc_lr, n_embd, hc, rows, 1e-6f, wp, fi, mcp, wsp, wsb, stm);
        if (ok || !g_launches.empty() || r0 != r_snap || xn0 != xn_snap || lo0 != lo_snap || inj0 != inj_snap || mix0 != mix_snap) {
            std::fprintf(stderr, "[%s] fail-closed violated: ok=%d launches=%zu\n", cid, int(ok), g_launches.size());
            std::exit(1);
        }
    };

    ImmaGrFusedMoeCombine mc_ok{fo.data(), sg.data(), dexp.data(), wmoe.data(), pinj.data(), 4};
    ImmaGrFusedMoeCombine mc_alias{fo.data(), sg.data(), dexp.data(), wmoe.data(), inj0.data(), 4};
    ImmaGrFusedMoeCombine mc_nused0{fo.data(), sg.data(), dexp.data(), wmoe.data(), pinj.data(), 0};
    ImmaGrFusedMoeCombine mc_nused17{fo.data(), sg.data(), dexp.data(), wmoe.data(), pinj.data(), 17};

    ImmaGrMatDesc wd_short_inj = wd_ok.desc; wd_short_inj.n_out = 256;
    ImmaGrMatDesc wd_bad_pad = wd_ok.desc;   wd_bad_pad.n_out_padded = 192;
    ImmaGrMatDesc wu_bad_nin = wu_ok.desc;   wu_bad_nin.n_in = 128;

    check_reject("g01_rows_0", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 0, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g02_rows_9", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 9, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g03_hclr_64", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 64, 2048, 4, 4, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g04_hclr_192", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 192, 2048, 4, 4, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g05_hc_2", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 2, 4, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g06_nembd_1024", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 1024, 4, 4, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g07_wd_short_for_inj", wd_short_inj, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g08_wd_pad_lt_nout", wd_bad_pad, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g09_wu_nin_mismatch", wd_ok.desc, wu_bad_nin, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g10_ws_exact_minus_1_nonnull_lo", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, nullptr, ws.data(), min_ws_nonnull_lo - 1u, st);
    check_reject("g11_ws_exact_minus_1_null_lo", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), nullptr, inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, nullptr, ws.data(), min_ws_null_lo_r4 - 1u, st);
    check_reject("g12_misaligned_gr_lo_4B", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data() + 1, inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g13_misaligned_r_io_4B", wd_ok.desc, wu_ok.desc, r0.data() + 1, nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g14_write_prev_and_moe_conflict", wd_ok.desc, wu_ok.desc, r0.data(), bout.data(), pinj.data(), wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, true, true, &mc_ok, ws.data(), ws.size(), st);
    check_reject("g15_alias_prev_inj_eq_out_inj", wd_ok.desc, wu_ok.desc, r0.data(), bout.data(), inj0.data(), wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, true, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g16_alias_moe_inj_eq_out_inj", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, &mc_alias, ws.data(), ws.size(), st);
    check_reject("g17_alias_block_out_eq_out_mixed", wd_ok.desc, wu_ok.desc, r0.data(), mix0.data(), pinj.data(), wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, true, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g18_moe_nused_0", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, &mc_nused0, ws.data(), ws.size(), st);
    check_reject("g19_moe_nused_17", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, &mc_nused17, ws.data(), ws.size(), st);
    check_reject("g20_null_stream", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, nullptr, ws.data(), ws.size(), nullptr);

    std::printf("GR_FAIL_CLOSED_ALL_OK count=20\n");
    return 0;
}
'''


def build_gr_sim_cpp(hip_raw: str, main_cpp: str) -> str:
    hip_host = strip_comments(preprocess_view(hip_raw, MUSA_HOST_MACROS))
    needed_kernels = (
        "imma_gr_prep_norm_quant_kernel",
        "imma_gr_down_prequant_rN_kernel",
        "imma_gr_finish_lo_quant_kernel",
        "imma_gr_up_gate_mean_128cta_rN_kernel",
        "imma_gr_down_singlepass_rN_kernel",
        "imma_gr_up_inline_lo_128cta_rN_kernel",
    )
    parts: List[str] = [FIBER_RUNTIME_CPP]
    for kn in needed_kernels:
        kdef = extract_function(hip_host, kn, require_global=True)
        if kdef is None:
            raise AssertionError(f"Missing required kernel `{kn}`")
        parts.append(instrument_kernel_for_byte_arena(kdef))
    parts.append(r'''
template <int T, typename... Args> static void imma_gr_moe_combine_only_kernel(Args...) { throw std::runtime_error("unexpected legacy kernel"); }
template <bool A, bool B, typename... Args> static void imma_gr_fused_norm_down_20x4x256_r4_kernel(Args...) { throw std::runtime_error("unexpected legacy kernel"); }
template <bool A, bool B, typename... Args> static void imma_gr_fused_norm_down_20x4x256_r2_kernel(Args...) { throw std::runtime_error("unexpected legacy kernel"); }
template <bool A, bool B, typename... Args> static void imma_gr_fused_norm_down_20x4x256_kernel(Args...) { throw std::runtime_error("unexpected legacy kernel"); }
template <bool A, typename... Args> static void imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel(Args...) { throw std::runtime_error("unexpected legacy kernel"); }
template <bool A, typename... Args> static void imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel(Args...) { throw std::runtime_error("unexpected legacy kernel"); }
template <bool A, typename... Args> static void imma_gr_fused_moe_combine_norm_down_10x4x512_kernel(Args...) { throw std::runtime_error("unexpected legacy kernel"); }
template <int R, bool A, bool B, typename... Args> static void imma_gr_finish_up_128cta_rN_kernel(Args...) { throw std::runtime_error("unexpected legacy kernel"); }
template <int R, bool A, bool B, typename... Args> static void imma_gr_finish_up_gate_mean_32x256_rN_kernel(Args...) { throw std::runtime_error("unexpected legacy kernel"); }
template <bool A, bool B, typename... Args> static void imma_gr_finish_up_gate_mean_32x256_kernel(Args...) { throw std::runtime_error("unexpected legacy kernel"); }
''')
    for hfn in ("imma_gr_fused_norm_down_and_up_gate_mean", "imma_gr_singlepass_norm_down_and_up_gate_mean"):
        hdef = extract_function(hip_host, hfn)
        if hdef is None:
            raise AssertionError(f"Missing required host function `{hfn}`")
        parts.append(rewrite_cuda_launches(hdef))
    parts.append(main_cpp)
    return "\n\n".join(parts)


# =============================================================================
# Section 5: R3 Seqs4 192-CTA Zero-Tail-Wave 256-Fiber 0-ULP + Fail-Closed
# =============================================================================

SEQS4_SIM_MAIN_CPP = r'''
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

struct SeqWeightBuf { std::vector<uint8_t> mem; ImmaGrMatDesc desc{}; };

static SeqWeightBuf make_seq_weight(int n_in, int n_out, bool is_u4, float out_scale, uint64_t seed) {
    SplitMix64 rng(seed);
    const int n_pad = ((n_out + 63) / 64) * 64;
    const size_t data_bytes = is_u4 ? (size_t(n_pad) * size_t(n_in) / 2u) : (size_t(n_pad) * size_t(n_in));
    const size_t sc_off = imma_align16(data_bytes);
    const size_t su_off = imma_align16(sc_off + size_t(n_pad) * sizeof(float));
    const size_t tot = imma_align16(su_off + size_t(n_pad) * sizeof(uint32_t));
    SeqWeightBuf wb; wb.mem.assign(tot, 0u);
    auto* u4p = reinterpret_cast<uint4*>(wb.mem.data());
    auto* scp = reinterpret_cast<float*>(wb.mem.data() + sc_off);
    auto* sup = reinterpret_cast<uint32_t*>(wb.mem.data() + su_off);
    const int n_b64 = n_pad >> 6;
    if (is_u4) {
        const int k128 = n_in >> 7;
        for (int b64 = 0; b64 < n_b64; ++b64)
            for (int kt = 0; kt < k128; ++kt)
                for (int tid = 0; tid < 256; ++tid) {
                    const int row = b64 * 64 + (tid >> 2);
                    uint4 wv{0u, 0u, 0u, 0u};
                    if (row < n_out) {
                        auto p8 = [&]() -> uint32_t {
                            uint32_t w = 0u;
                            for (int nb = 0; nb < 8; ++nb) {
                                const uint32_t q = uint32_t(2u + (rng.next() % 13u));
                                w |= (q << (nb * 4)); sup[row] += q;
                            }
                            return w;
                        };
                        wv = make_uint4(p8(), p8(), p8(), p8());
                    }
                    u4p[size_t(b64) * size_t(k128) * 256u + size_t(kt) * 256u + size_t(tid)] = wv;
                }
    } else {
        const int k64 = n_in >> 6;
        for (int b64 = 0; b64 < n_b64; ++b64)
            for (int kt = 0; kt < k64; ++kt)
                for (int tid = 0; tid < 256; ++tid) {
                    const int row = b64 * 64 + (tid >> 2);
                    uint4 wv{0u, 0u, 0u, 0u};
                    if (row < n_out) {
                        auto p4 = [&]() -> uint32_t {
                            uint32_t w = 0u;
                            for (int by = 0; by < 4; ++by) {
                                const uint32_t q = uint32_t(80u + (rng.next() % 97u));
                                w |= (q << (by * 8)); sup[row] += q;
                            }
                            return w;
                        };
                        wv = make_uint4(p4(), p4(), p4(), p4());
                    }
                    u4p[size_t(b64) * size_t(k64) * 256u + size_t(kt) * 256u + size_t(tid)] = wv;
                }
    }
    for (int r = 0; r < n_out; ++r) scp[r] = rng.uniform(0.0004f, 0.002f);
    wb.desc = {wb.mem.data(), sc_off, su_off, n_in, n_out, n_pad, is_u4, out_scale, false, 0u};
    return wb;
}

static bool bit_eq(const std::vector<float>& a, const std::vector<float>& b, const char* tag, const char* cid) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0; std::memcpy(&ua, &a[i], 4); std::memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            std::fprintf(stderr, "[%s] %s mismatch at [%zu]: ref=%g (0x%08x) got=%g (0x%08x)\n", cid, tag, i, a[i], ua, b[i], ub);
            return false;
        }
        if (std::isnan(b[i])) { std::fprintf(stderr, "[%s] %s NaN at [%zu]\n", cid, tag, i); return false; }
    }
    return true;
}

static void ref_seqs4(
    const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
    const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums, int rows,
    int conv_dim, int v_heads, int nb_wqkv, const float* conv_w, const ImmaGdnSeqConv4& sc,
    const float* dt, const float* a,
    std::vector<float>& qkv_gate_out, std::vector<float>& qkv_out,
    std::vector<float>& beta_out, std::vector<float>& alpha_out) {
    const auto* wqb = static_cast<const uint8_t*>(wqkv.base);
    const auto* wqu4 = reinterpret_cast<const uint4*>(wqb);
    const auto* wqsc = reinterpret_cast<const float*>(wqb + wqkv.scales_off);
    const auto* wqsu = reinterpret_cast<const uint32_t*>(wqb + wqkv.wsums_off);
    std::vector<float> proj(size_t(rows) * size_t(wqkv.n_out), 0.0f);
    for (int blk = 0; blk < nb_wqkv; ++blk)
        for (int r64 = 0; r64 < 64; ++r64) {
            const int mr = blk * 64 + r64;
            if (mr >= wqkv.n_out) continue;
            const float ws = wqsc[mr] * wqkv.out_scale;
            const uint32_t wsu = wqsu[mr];
            for (int r = 0; r < rows; ++r) {
                uint32_t dot = 0u;
                for (int kt = 0; kt < 16; ++kt)
                    for (int k4 = 0; k4 < 4; ++k4) {
                        const uint4 wv = wqu4[size_t(blk) * 16u * 256u + size_t(kt) * 256u + size_t(r64 * 4 + k4)];
                        const uint32_t ws4[4] = {wv.x, wv.y, wv.z, wv.w};
                        for (int wi = 0; wi < 4; ++wi) {
                            const int off = kt * 32 + wi * 8 + k4;
                            dot = __dp4a(ws4[wi] & 0x0F0F0F0Fu, x_u32[size_t(r) * 512u + off], dot);
                            dot = __dp4a((ws4[wi] >> 4) & 0x0F0F0F0Fu, x_u32[size_t(r) * 512u + off + 4], dot);
                        }
                    }
                proj[size_t(r) * size_t(wqkv.n_out) + mr] = float(int32_t(dot - (wsu << 7) - (x_sums[r] << 3) + (2048u << 10))) * (ws * x_scales[r]);
            }
        }
    for (int r = 0; r < rows; ++r)
        for (int mr = conv_dim; mr < wqkv.n_out; ++mr)
            qkv_gate_out[size_t(r) * size_t(wqkv.n_out) + mr] = proj[size_t(r) * size_t(wqkv.n_out) + mr];
    for (int s = 0; s < sc.n_seq; ++s) {
        const int first = (s == 0) ? sc.first0 : (s == 1) ? sc.first1 : (s == 2) ? sc.first2 : sc.first3;
        const int cnt   = (s == 0) ? sc.rows0  : (s == 1) ? sc.rows1  : (s == 2) ? sc.rows2  : sc.rows3;
        float* past_s   = (s == 0) ? sc.past0  : (s == 1) ? sc.past1  : (s == 2) ? sc.past2  : sc.past3;
        float* snap_s   = (s == 0) ? sc.snap0  : (s == 1) ? sc.snap1  : (s == 2) ? sc.snap2  : sc.snap3;
        for (int mr = 0; mr < conv_dim; ++mr) {
            const float* wc = conv_w + size_t(mr) * 4u;
            float* p = past_s + size_t(mr) * 3u;
            float s0 = p[0], s1 = p[1], s2 = p[2];
            for (int ri = 0; ri < cnt; ++ri) {
                const int row = first + ri;
                const float vr = proj[size_t(row) * size_t(wqkv.n_out) + mr];
                const float sum = s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + vr * wc[3];
                s0 = s1; s1 = s2; s2 = vr;
                if (ri == 0 && snap_s) { float* ps = snap_s + size_t(mr) * 3u; ps[0] = s0; ps[1] = s1; ps[2] = s2; }
                qkv_out[size_t(row) * size_t(conv_dim) + mr] = sum * (1.0f / (1.0f + expf(-sum)));
            }
            p[0] = s0; p[1] = s1; p[2] = s2;
        }
    }
    const auto* bab = static_cast<const uint8_t*>(ba.base);
    const auto* bau4 = reinterpret_cast<const uint4*>(bab);
    const auto* basc = reinterpret_cast<const float*>(bab + ba.scales_off);
    const auto* basu = reinterpret_cast<const uint32_t*>(bab + ba.wsums_off);
    for (int ba_row = 0; ba_row < ba.n_out && ba_row < 2 * v_heads; ++ba_row) {
        const float ws = basc[ba_row] * ba.out_scale;
        const uint32_t wsu = basu[ba_row];
        for (int r = 0; r < rows; ++r) {
            uint32_t dot = 0u;
            for (int kt = 0; kt < 32; ++kt)
                for (int k4 = 0; k4 < 4; ++k4) {
                    const uint4 wv = bau4[size_t(kt) * 256u + size_t(ba_row * 4 + k4)];
                    const uint32_t ws4[4] = {wv.x, wv.y, wv.z, wv.w};
                    for (int wi = 0; wi < 4; ++wi)
                        dot = __dp4a(ws4[wi], x_u32[size_t(r) * 512u + kt * 16 + wi * 4 + k4], dot);
                }
            const float v = float(int32_t(dot - ((wsu + x_sums[r]) << 7) + 2048u * 16384u)) * (ws * x_scales[r]);
            if (ba_row < v_heads) beta_out[size_t(r) * size_t(v_heads) + ba_row] = 1.0f / (1.0f + expf(-v));
            else {
                const int h = ba_row - v_heads;
                const float g = v + dt[h];
                alpha_out[size_t(r) * size_t(v_heads) + h] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
            }
        }
    }
}

struct Seqs4Case {
    const char* cid;
    int k_heads, v_heads, rows, n_seq;
    int first[4], cnt[4];
    bool has_snap[4];
    bool direct_fallback_geom;
    bool extreme_dt_gt20; // exercise softplus g > 20 linear branch & g < -10 tail
};

static int run_seqs4_case(const Seqs4Case& tc, uint64_t seed) {
    SplitMix64 rng(seed);
    constexpr int kGuard = 64;
    const float kSent = -54321.5f;
    const int conv_dim = tc.direct_fallback_geom ? 1024 : ((2 * tc.k_heads + tc.v_heads) * 128);
    const int d_inner = tc.direct_fallback_geom ? 256 : (tc.v_heads * 128);
    const int wqkv_n_out = conv_dim + d_inner;
    const int nb_wqkv = wqkv_n_out >> 6;
    const int ba_n_out = 2 * tc.v_heads;

    auto wqkv = make_seq_weight(2048, wqkv_n_out, true, 1.0f, seed + 11);
    auto ba = make_seq_weight(2048, ba_n_out, false, 0.85f, seed + 22);

    std::vector<uint32_t> x_u32(size_t(tc.rows) * 512u);
    std::vector<float> x_scales(size_t(tc.rows));
    std::vector<uint32_t> x_sums(size_t(tc.rows), 0u);
    for (int r = 0; r < tc.rows; ++r) {
        x_scales[r] = rng.uniform(0.005f, 0.02f);
        for (int w = 0; w < 512; ++w) {
            uint32_t word = 0u;
            for (int b = 0; b < 4; ++b) {
                uint32_t q = uint32_t(64u + (rng.next() % 129u));
                word |= (q << (b * 8)); x_sums[r] += q;
            }
            x_u32[size_t(r) * 512u + w] = word;
        }
    }
    std::vector<float> conv_w(size_t(conv_dim) * 4u);
    for (auto& v : conv_w) v = rng.uniform(-0.4f, 0.4f);
    std::vector<float> dt(size_t(tc.v_heads)), a_vec(size_t(tc.v_heads));
    for (int h = 0; h < tc.v_heads; ++h) {
        if (tc.extreme_dt_gt20) dt[h] = (h % 3 == 0) ? 25.5f : ((h % 3 == 1) ? -12.0f : 0.2f);
        else dt[h] = rng.uniform(-1.0f, 1.0f);
        a_vec[h] = rng.uniform(-0.8f, -0.05f);
    }

    std::array<std::vector<float>, 4> past_ref, past_got, snap_ref, snap_got;
    ImmaGdnSeqConv4 sc_ref{}, sc_got{};
    sc_ref.n_seq = sc_got.n_seq = tc.n_seq;
    for (int s = 0; s < tc.n_seq; ++s) {
        past_ref[s].resize(size_t(conv_dim) * 3u + kGuard, kSent);
        for (size_t i = 0; i < size_t(conv_dim) * 3u; ++i) past_ref[s][i] = rng.uniform(-1.0f, 1.0f);
        past_got[s] = past_ref[s];
        if (tc.has_snap[s]) {
            snap_ref[s].assign(size_t(conv_dim) * 3u + kGuard, kSent);
            snap_got[s].assign(size_t(conv_dim) * 3u + kGuard, kSent);
        }
        auto set_s = [&](ImmaGdnSeqConv4& sc, float* pp, float* sp) {
            if (s == 0) { sc.first0 = tc.first[s]; sc.rows0 = tc.cnt[s]; sc.past0 = pp; sc.snap0 = sp; }
            if (s == 1) { sc.first1 = tc.first[s]; sc.rows1 = tc.cnt[s]; sc.past1 = pp; sc.snap1 = sp; }
            if (s == 2) { sc.first2 = tc.first[s]; sc.rows2 = tc.cnt[s]; sc.past2 = pp; sc.snap2 = sp; }
            if (s == 3) { sc.first3 = tc.first[s]; sc.rows3 = tc.cnt[s]; sc.past3 = pp; sc.snap3 = sp; }
        };
        set_s(sc_ref, past_ref[s].data(), tc.has_snap[s] ? snap_ref[s].data() : nullptr);
        set_s(sc_got, past_got[s].data(), tc.has_snap[s] ? snap_got[s].data() : nullptr);
    }

    std::vector<float> qg_ref(size_t(tc.rows) * size_t(wqkv_n_out) + kGuard, kSent), qg_got = qg_ref;
    std::vector<float> qkv_ref(size_t(tc.rows) * size_t(conv_dim) + kGuard, kSent), qkv_got = qkv_ref;
    std::vector<float> beta_ref(size_t(tc.rows) * size_t(tc.v_heads) + kGuard, kSent), beta_got = beta_ref;
    std::vector<float> alpha_ref(size_t(tc.rows) * size_t(tc.v_heads) + kGuard, kSent), alpha_got = alpha_ref;

    ref_seqs4(wqkv.desc, ba.desc, x_u32.data(), x_scales.data(), x_sums.data(), tc.rows,
              conv_dim, tc.v_heads, nb_wqkv, conv_w.data(), sc_ref, dt.data(), a_vec.data(),
              qg_ref, qkv_ref, beta_ref, alpha_ref);

    g_launches.clear();
    if (tc.direct_fallback_geom || tc.rows == 1) {
        auto launch = [&]<int R>() {
            run_grid("imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel", dim3(unsigned(nb_wqkv), 1u, 1u), 256u, [&]() {
                imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<R>(
                    x_u32.data(), x_scales.data(), x_sums.data(), tc.rows,
                    wqkv.desc.base, wqkv.desc.scales_off, wqkv.desc.wsums_off, wqkv_n_out, nb_wqkv, wqkv.desc.out_scale,
                    ba.desc.base, ba.desc.scales_off, ba.desc.wsums_off, ba_n_out, ba.desc.out_scale,
                    qg_got.data(), conv_w.data(), sc_got, qkv_got.data(), dt.data(), a_vec.data(),
                    alpha_got.data(), beta_got.data(), conv_dim, tc.v_heads);
            });
        };
        if (tc.rows <= 4) launch.template operator()<4>(); else launch.template operator()<8>();
    } else {
        ImmaCompactX cx{x_u32.data(), x_scales.data(), x_sums.data(), 2048, tc.rows};
        bool ok = imma_mixed2_u4u8_prequant_gdn_conv_seqs4(
            wqkv.desc, ba.desc, cx, qg_got.data(), conv_w.data(), sc_got, qkv_got.data(),
            dt.data(), a_vec.data(), alpha_got.data(), beta_got.data(),
            tc.k_heads, tc.v_heads, reinterpret_cast<void*>(0x2000));
        if (!ok || g_launches.size() != 1u || g_launches[0].grid.x != unsigned(nb_wqkv)) {
            std::fprintf(stderr, "[%s] launcher failed or grid.x=%u != nb_wqkv=%d\n",
                         tc.cid, g_launches.empty() ? 0u : g_launches[0].grid.x, nb_wqkv);
            return 1;
        }
    }

    auto check_tail = [&](const std::vector<float>& v, size_t valid_n, const char* nm) -> bool {
        for (size_t i = valid_n; i < v.size(); ++i)
            if (v[i] != kSent) { std::fprintf(stderr, "[%s] OOB overwrite %s[%zu]\n", tc.cid, nm, i); return false; }
        return true;
    };
    if (!check_tail(qg_got, size_t(tc.rows) * size_t(wqkv_n_out), "qkv_gate_out")) return 1;
    if (!check_tail(qkv_got, size_t(tc.rows) * size_t(conv_dim), "qkv_out")) return 1;
    if (!check_tail(beta_got, size_t(tc.rows) * size_t(tc.v_heads), "beta_out")) return 1;
    if (!check_tail(alpha_got, size_t(tc.rows) * size_t(tc.v_heads), "alpha_out")) return 1;
    if (!bit_eq(qg_ref, qg_got, "qkv_gate_out", tc.cid)) return 1;
    if (!bit_eq(qkv_ref, qkv_got, "qkv_out", tc.cid)) return 1;
    if (!bit_eq(beta_ref, beta_got, "beta_out", tc.cid)) return 1;
    if (!bit_eq(alpha_ref, alpha_got, "alpha_out", tc.cid)) return 1;
    for (int s = 0; s < tc.n_seq; ++s) {
        if (!check_tail(past_got[s], size_t(conv_dim) * 3u, "past")) return 1;
        if (!bit_eq(past_ref[s], past_got[s], "past", tc.cid)) return 1;
        if (tc.has_snap[s]) {
            if (!check_tail(snap_got[s], size_t(conv_dim) * 3u, "snap")) return 1;
            if (!bit_eq(snap_ref[s], snap_got[s], "snap", tc.cid)) return 1;
        }
    }
    return 0;
}

int main() {
    static const Seqs4Case kCases[] = {
        // cid, kh, vh, rows, n_seq, first, cnt, has_snap, fallback, extreme_dt
        {"s01_b4_prod_192cta_2x2",        16, 32, 4, 2, {0,2,0,0}, {2,2,0,0}, {true,true,false,false},  false, true},
        {"s02_b8_prod_192cta_4x2",        16, 32, 8, 4, {0,2,4,6}, {2,2,2,2}, {true,true,true,true},    false, true},
        {"s03_r4_asym_3seq_odd_first",     2,  4, 4, 3, {0,1,3,0}, {1,2,1,0}, {true,false,true,false},  false, false},
        {"s04_r4_non_monotonic_seqs",      2,  4, 4, 2, {2,0,0,0}, {2,2,0,0}, {true,true,false,false},  false, true},
        {"s05_r3_partial_r4_2seq",         2,  4, 3, 2, {0,1,0,0}, {1,2,0,0}, {false,true,false,false}, false, false},
        {"s06_r2_partial_r4_1seq",         2,  4, 2, 1, {0,0,0,0}, {2,0,0,0}, {true,false,false,false}, false, false},
        {"s07_r5_partial_r8_3seq",         2,  4, 5, 3, {0,2,4,0}, {2,2,1,0}, {true,false,false,false}, false, false},
        {"s08_r6_partial_r8_3seq_mid",     4,  8, 6, 3, {0,2,4,0}, {2,2,2,0}, {true,true,false,false},  false, true},
        {"s09_r7_partial_r8_4seq_tail1",   2,  4, 7, 4, {0,2,4,6}, {2,2,2,1}, {false,true,false,true},  false, false},
        {"s10_r8_non_monotonic_4seq",      2,  4, 8, 4, {6,2,0,4}, {2,2,2,2}, {false,false,true,true},  false, true},
        {"s11_r1_direct_oob_guard",        2,  4, 1, 1, {0,0,0,0}, {1,0,0,0}, {true,false,false,false}, false, false},
        {"s12_ba_fallback_to_0_r4",        2,  4, 4, 2, {0,2,0,0}, {2,2,0,0}, {true,true,false,false},  true,  true},
        {"s13_ba_fallback_to_0_r8_part7",  2,  4, 7, 4, {0,2,4,6}, {2,2,2,1}, {true,false,true,false},  true,  false},
    };
    uint64_t seed = 0x8C5E001ULL;
    for (const auto& tc : kCases) {
        try {
            if (run_seqs4_case(tc, seed) != 0) return 1;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[%s] EXCEPTION: %s\n", tc.cid, ex.what()); return 1;
        }
        seed += 1337ULL;
    }

    // Also verify seqs4 launcher fail-closed guards (7 invalid cases: 0 launches & 0 mutation)
    {
        auto wqkv = make_seq_weight(2048, 1536, true, 1.0f, 901);
        auto ba = make_seq_weight(2048, 8, false, 1.0f, 902);
        std::vector<uint32_t> xu(8 * 512, 0x80808080u), xsu(8, 2048u * 128u);
        std::vector<float> xsc(8, 0.01f), qg(8 * 1536, -1.0f), cw(1024 * 4, 0.1f), qkv(8 * 1024, -2.0f);
        std::vector<float> dt(4, 0.0f), av(4, -0.1f), al(8 * 4, -3.0f), be(8 * 4, -4.0f);
        std::vector<float> p0(1024 * 3, 7.0f), p1(1024 * 3, 8.0f);
        auto check_bad = [&](const char* cid, ImmaGrMatDesc wq, ImmaGrMatDesc bd, int rows, ImmaGdnSeqConv4 sc) {
            auto p0s = p0, qgs = qg, qkvs = qkv, als = al, bes = be;
            ImmaCompactX cx{xu.data(), xsc.data(), xsu.data(), 2048, rows};
            g_launches.clear();
            bool ok = imma_mixed2_u4u8_prequant_gdn_conv_seqs4(
                wq, bd, cx, qg.data(), cw.data(), sc, qkv.data(), dt.data(), av.data(), al.data(), be.data(),
                2, 4, reinterpret_cast<void*>(0x2000));
            if (ok || !g_launches.empty() || p0 != p0s || qg != qgs || qkv != qkvs || al != als || be != bes) {
                std::fprintf(stderr, "[%s] seqs4 fail-closed violated: ok=%d launches=%zu\n", cid, int(ok), g_launches.size());
                std::exit(1);
            }
        };
        ImmaGdnSeqConv4 sc_ok{2, 0, 2, 2, 2, 0, 0, 0, 0, p0.data(), nullptr, p1.data(), nullptr, nullptr, nullptr, nullptr, nullptr};
        ImmaGdnSeqConv4 sc_ov{2, 0, 2, 1, 2, 0, 0, 0, 0, p0.data(), nullptr, p1.data(), nullptr, nullptr, nullptr, nullptr, nullptr};
        ImmaGdnSeqConv4 sc_gap{2, 0, 1, 2, 2, 0, 0, 0, 0, p0.data(), nullptr, p1.data(), nullptr, nullptr, nullptr, nullptr, nullptr};
        ImmaGdnSeqConv4 sc_dup{2, 0, 2, 2, 2, 0, 0, 0, 0, p0.data(), nullptr, p0.data(), nullptr, nullptr, nullptr, nullptr, nullptr};
        ImmaGrMatDesc wq_u8 = wqkv.desc; wq_u8.is_u4 = false;
        ImmaGrMatDesc ba_u4 = ba.desc;   ba_u4.is_u4 = true;
        ImmaGrMatDesc ba_u3 = ba.desc;   ba_u3.is_u3 = true;

        check_bad("sf01_rows_1", wqkv.desc, ba.desc, 1, sc_ok);
        check_bad("sf02_rows_9", wqkv.desc, ba.desc, 9, sc_ok);
        check_bad("sf03_overlap_rows", wqkv.desc, ba.desc, 4, sc_ov);
        check_bad("sf04_gap_rows", wqkv.desc, ba.desc, 4, sc_gap);
        check_bad("sf05_dup_past_ptr", wqkv.desc, ba.desc, 4, sc_dup);
        check_bad("sf06_wqkv_not_u4", wq_u8, ba.desc, 4, sc_ok);
        check_bad("sf07_ba_is_u4_or_u3", wqkv.desc, ba_u4, 4, sc_ok);
        check_bad("sf08_ba_is_u3", wqkv.desc, ba_u3, 4, sc_ok);
    }

    std::printf("SEQS4_192CTA_ALL_OK count=%zu\n", sizeof(kCases) / sizeof(kCases[0]));
    return 0;
}
'''


def build_seqs4_sim_cpp(hip_raw: str) -> str:
    hip_host = strip_comments(preprocess_view(hip_raw, MUSA_HOST_MACROS))
    kdef = extract_function(hip_host, "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel", require_global=True)
    kdef_slc = extract_function(hip_host, "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_slc_rN_kernel", require_global=True)
    env_slc = extract_function(hip_host, "imma_musa_gdn_slc_direct_enabled")
    hdef = extract_function(hip_host, "imma_mixed2_u4u8_prequant_gdn_conv_seqs4")
    if kdef is None or hdef is None:
        raise AssertionError("Missing seqs4 kernel or launcher")
    parts = [FIBER_RUNTIME_CPP, instrument_kernel_for_byte_arena(kdef)]
    if env_slc is not None:
        parts.append(env_slc)
    if kdef_slc is not None:
        parts.append(instrument_kernel_for_byte_arena(kdef_slc))
    parts.extend([rewrite_cuda_launches(hdef), SEQS4_SIM_MAIN_CPP])
    return "\n\n".join(parts)


# =============================================================================
# Section 6: R4 Env Fail-Closed & R5 Seams Routing/Rollback State Machine
# =============================================================================

def extract_seams_env_lambda(seams_raw: str) -> str:
    seams_musa = strip_comments(preprocess_view(seams_raw, MUSA_DEV_MACROS))
    fn = extract_function(seams_musa, "q4_gr_try_seg_fused")
    if fn is None:
        raise AssertionError("q4_gr_try_seg_fused missing in seams.cpp")
    m = re.search(rf'std::getenv\s*\(\s*"{ENV_SINGLEPASS}"\s*\)', fn)
    if not m:
        raise AssertionError(f"{ENV_SINGLEPASS} missing in q4_gr_try_seg_fused")
    b_open = fn.rfind("{", 0, m.start())
    b_close = find_matching_delim(fn, b_open)
    if b_open < 0 or b_close < 0:
        raise AssertionError(f"Cannot isolate {ENV_SINGLEPASS} block")
    return fn[b_open : b_close + 1]


ENV_FAIL_CLOSED_TABLE = (
    (None, "0"), ("0", "0"), ("1", "1"),
    ("", "ABORT"), ("2", "ABORT"), ("true", "ABORT"), ("false", "ABORT"),
    ("yes", "ABORT"), ("10", "ABORT"), ("01", "ABORT"), (" 1", "ABORT"),
    ("1 ", "ABORT"), ("-1", "ABORT"), ("0\n", "ABORT"),
)


def evaluate_r4_env_fail_closed(seams_raw: str, tag: str = "r4_env") -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    try:
        blk = extract_seams_env_lambda(seams_raw)
        cpp = f"#include <cstdio>\n#include <cstdlib>\nstatic bool parse_env() {blk}\nint main() {{ std::printf(\"%d\\n\", parse_env() ? 1 : 0); return 0; }}\n"
        exe = compile_cached_cpp(cpp, tag)
    except AssertionError as exc:
        return [("R4_ENV_EXTRACT_OR_COMPILE_FAILED", str(exc))]

    for val, expected in ENV_FAIL_CLOSED_TABLE:
        env = dict(os.environ)
        env.pop(ENV_SINGLEPASS, None)
        if val is not None:
            env[ENV_SINGLEPASS] = val
        p = subprocess.run([str(exe)], env=env, capture_output=True, text=True)
        if expected == "ABORT":
            if p.returncode == 0:
                errs.append(("R4_ENV_INVALID_NOT_ABORTED", f"{ENV_SINGLEPASS}={val!r} exited 0 (out={p.stdout!r})"))
            elif ENV_SINGLEPASS not in p.stderr:
                errs.append(("R4_ENV_ABORT_MISSING_DIAG", f"{ENV_SINGLEPASS}={val!r} aborted without naming {ENV_SINGLEPASS}"))
        else:
            if p.returncode != 0 or p.stdout.strip() != expected:
                errs.append(("R4_ENV_VALID_MISMATCH", f"{ENV_SINGLEPASS}={val!r}: rc={p.returncode} out={p.stdout!r} != {expected!r}"))
    return errs


def evaluate_r5_seams_routing_state_machine(seams_raw: str) -> List[Tuple[str, str]]:
    """Extract the live Wave X8-C dispatch block from seams.cpp and exhaustively verify all 12 feasible transitions."""
    seams_musa = strip_comments(preprocess_view(seams_raw, MUSA_DEV_MACROS))
    fn = extract_function(seams_musa, "q4_gr_try_seg_fused")
    if fn is None:
        return [("R5_SEAMS_FN_MISSING", "q4_gr_try_seg_fused missing")]
    m_env = re.search(r"static\s+const\s+bool\s+gr_singlepass_on\s*=", fn)
    if not m_env:
        return [("R5_SEAMS_SINGLEPASS_BLOCK_MISSING", "gr_singlepass_on declaration missing")]
    m_if = re.search(r"if\s*\(\s*ds\s*&&\s*n\s*>=\s*1\s*&&\s*n\s*<=\s*(?:8|16)", fn[m_env.start() :])
    if not m_if:
        return [("R5_SEAMS_FUSED_DISPATCH_IF_MISSING", "rows 1..8 dispatch block missing")]
    if_start = m_env.start() + m_if.start()
    b_open = fn.find("{", if_start)
    b_close = find_matching_delim(fn, b_open)
    if b_open < 0 or b_close < 0:
        return [("R5_SEAMS_DISPATCH_UNCLOSED", "unclosed rows 1..8 dispatch block")]
    dispatch_blk = fn[if_start : b_close + 1]

    cpp = f"""
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

struct Dev {{ const void* p = reinterpret_cast<const void*>(1); }};
struct GrW {{ Dev norm; }};
struct Qwen4 {{
    float* gr_xn_ = nullptr; float* gr_lo_ = nullptr;
    int hc_lr_ = 256, n_embd_ = 2048, hc_ = 4; float rms_eps_ = 1e-6f;
    void* st_ = reinterpret_cast<void*>(1);
}};
struct PendingMoe {{
    bool valid = false;
    const float* fo = nullptr; const float* sg = nullptr; const float* d = nullptr;
    const float* w = nullptr; const float* inject = nullptr; int n_used = 4;
}};
static PendingMoe g_pending_moe_combine;
static bool g_sp_ret = false, g_fused_ret = false;
static int g_sp_calls = 0, g_fused_calls = 0, g_flush_calls = 0, g_quant_calls = 0;

static void flush_pending_moe_combine() {{ ++g_flush_calls; g_pending_moe_combine.valid = false; }}
static bool q4_gr_should_skip_out_xq(Qwen4*, const GrW&, float*, void*, int) {{ return false; }}
static void original_quantize(float*, void*, int, int, void*) {{ ++g_quant_calls; }}
static bool musa_gr_r16_single_launch_enabled() {{ return true; }}

namespace gm {{
struct ImmaGrMatDesc {{}};
struct ImmaGrFusedMoeCombine {{
    const float* fo; const float* sg; const float* d; const float* w; const float* inject; int n_used;
}};
static bool imma_gr_singlepass_norm_down_and_up_gate_mean(
    const ImmaGrMatDesc&, const ImmaGrMatDesc&, float*, const float*, const float*, const float*,
    float*, float*, float*, float*, int, int, int, int, float, bool, bool,
    const ImmaGrFusedMoeCombine*, void*, size_t, void*) {{ ++g_sp_calls; return g_sp_ret; }}
static bool imma_gr_64cta_fused_norm_down_and_up_gate_mean(
    const ImmaGrMatDesc&, const ImmaGrMatDesc&, float*, const float*, const float*, const float*,
    float*, float*, float*, float*, int, int, int, int, float, bool, bool,
    const ImmaGrFusedMoeCombine*, void*, size_t, void*) {{ return false; }}
static bool imma_gr_r16_single_launch_norm_down_and_up_gate_mean(
    const ImmaGrMatDesc&, const ImmaGrMatDesc&, float*, const float*, const float*, const float*,
    float*, float*, float*, float*, int, int, int, int, float, bool, bool,
    const ImmaGrFusedMoeCombine*, void*, size_t, void*) {{ return false; }}
static bool imma_gr_fused_norm_down_and_up_gate_mean(
    const ImmaGrMatDesc&, const ImmaGrMatDesc&, float*, const float*, const float*, const float*,
    float*, float*, float*, float*, int, int, int, int, float, bool, bool,
    const ImmaGrFusedMoeCombine*, void*, size_t, void*) {{ ++g_fused_calls; return g_fused_ret; }}
static bool quantize_q8_1_musa(float*, void*, int, int, void*) {{ ++g_quant_calls; return true; }}
}}

static bool run_dispatch_under_test(bool gr_singlepass_on, bool fuse_pending_combine) {{
    const bool gr_64cta_fuse_on = false;
    Qwen4 q; Qwen4* e = &q; GrW w;
    gm::ImmaGrMatDesc wd, wu;
    float* r_io = nullptr; const float* block_out = nullptr; const float* prev_inj = nullptr;
    float* out_inj = nullptr; float* out_mixed = nullptr; void* out_xq = reinterpret_cast<void*>(1);
    void* ds = reinterpret_cast<void*>(1); size_t work_bytes = 65536;
    int n = 4; bool write_prev = false; bool fused_inj = true;
    {dispatch_blk}
    return false;
}}

int main() {{
    // 12 feasible transitions: (env_on x pending x sp_ok x fused_ok), excluding impossible sp_ok=1 when env_on=0
    struct Row {{
        int env_on, pending, sp_ret, fused_ret;
        int exp_ret, exp_sp_calls, exp_fused_calls, exp_flush, exp_pending_after, exp_quant;
    }};
    static const Row kTable[] = {{
        // env=0: singlepass NEVER called; fallback directly to fused; rollback pending iff fused fails
        {{0, 0, 0, 1,  1, 0, 1, 1, 0, 1}},
        {{0, 0, 0, 0,  0, 0, 1, 1, 0, 0}},
        {{0, 1, 0, 1,  1, 0, 1, 0, 0, 1}},
        {{0, 1, 0, 0,  0, 0, 1, 0, 1, 0}},
        // env=1: singlepass tried first; if sp succeeds -> fused NOT called; if sp fails -> fused called;
        // if BOTH fail under pending -> g_pending_moe_combine restored (valid=1) without flushing!
        {{1, 0, 1, 0,  1, 1, 0, 1, 0, 1}},
        {{1, 0, 1, 1,  1, 1, 0, 1, 0, 1}},
        {{1, 0, 0, 1,  1, 1, 1, 1, 0, 1}},
        {{1, 0, 0, 0,  0, 1, 1, 1, 0, 0}},
        {{1, 1, 1, 0,  1, 1, 0, 0, 0, 1}},
        {{1, 1, 1, 1,  1, 1, 0, 0, 0, 1}},
        {{1, 1, 0, 1,  1, 1, 1, 0, 0, 1}},
        {{1, 1, 0, 0,  0, 1, 1, 0, 1, 0}},
    }};
    for (size_t i = 0; i < sizeof(kTable)/sizeof(kTable[0]); ++i) {{
        const auto& tc = kTable[i];
        g_sp_ret = tc.sp_ret != 0; g_fused_ret = tc.fused_ret != 0;
        g_sp_calls = g_fused_calls = g_flush_calls = g_quant_calls = 0;
        g_pending_moe_combine = {{}};
        g_pending_moe_combine.valid = (tc.pending != 0);
        const int got_ret = run_dispatch_under_test(tc.env_on != 0, tc.pending != 0) ? 1 : 0;
        const int got_pend = g_pending_moe_combine.valid ? 1 : 0;
        if (got_ret != tc.exp_ret || g_sp_calls != tc.exp_sp_calls || g_fused_calls != tc.exp_fused_calls ||
            g_flush_calls != tc.exp_flush || got_pend != tc.exp_pending_after || g_quant_calls != tc.exp_quant) {{
            std::fprintf(stderr, "row %zu mismatch: got(ret=%d,sp=%d,fu=%d,fl=%d,pend=%d,q=%d) exp(%d,%d,%d,%d,%d,%d)\\n",
                         i, got_ret, g_sp_calls, g_fused_calls, g_flush_calls, got_pend, g_quant_calls,
                         tc.exp_ret, tc.exp_sp_calls, tc.exp_fused_calls, tc.exp_flush, tc.exp_pending_after, tc.exp_quant);
            return 1;
        }}
    }}
    std::printf("SEAMS_STATE_MACHINE_ALL_OK count=12\\n");
    return 0;
}}
"""
    try:
        exe = compile_cached_cpp(cpp, "x8c_r5_seams_sm")
    except AssertionError as exc:
        return [("R5_SEAMS_SM_COMPILE_FAILED", str(exc))]
    p = subprocess.run([str(exe)], capture_output=True, text=True)
    if p.returncode != 0 or "SEAMS_STATE_MACHINE_ALL_OK" not in p.stdout:
        return [("R5_SEAMS_SM_FAILED", f"rc={p.returncode} out={p.stdout!r} err={p.stderr!r}")]
    return []


# =============================================================================
# Section 7: R6 Adversarial Single-Fault Mutants (18 Surgical Mutants)
# =============================================================================

def _replace_in_function(src: str, fn_name: str, replacer, require_global: bool = False) -> Optional[str]:
    fn = extract_function(src, fn_name, require_global=require_global)
    if fn is None:
        return None
    new_fn = replacer(fn)
    if new_fn is None or new_fn == fn:
        return None
    return src.replace(fn, new_fn, 1)


def apply_mutant(name: str, hpp: str, hip: str, seams: str) -> Optional[Tuple[str, str, str]]:
    if name == "M01_down_sp_ks_order_flipped":
        m = _replace_in_function(hip, "imma_gr_down_singlepass_rN_kernel",
            lambda fn: re.sub(r"for\s*\(\s*int\s+ks\s*=\s*0\s*;\s*ks\s*<\s*4\s*;\s*\+\+ks\s*\)", "for (int ks = 3; ks >= 0; --ks)", fn, count=1), True)
        return (hpp, m, seams) if m else None

    if name == "M02_down_sp_drop_out_inj_piggyback":
        m = _replace_in_function(hip, "imma_gr_down_singlepass_rN_kernel",
            lambda fn: re.sub(r"\bout_inj\s*\[", "if (false) out_inj[", fn, count=1), True)
        return (hpp, m, seams) if m else None

    if name == "M03_down_sp_oob_out_inj_when_unfused":
        m = _replace_in_function(hip, "imma_gr_down_singlepass_rN_kernel",
            lambda fn: fn.replace("const bool do_inj = fused_inj &&", "const bool do_inj = true &&", 1), True)
        return (hpp, m, seams) if m else None

    if name == "M04_down_sp_inject_shfl":
        m = _replace_in_function(hip, "imma_gr_down_singlepass_rN_kernel",
            lambda fn: fn.replace("{", "{\n    (void)__shfl_xor_sync(0xffffffffu, int(threadIdx.x), 1);", 1), True)
        return (hpp, m, seams) if m else None

    if name == "M05_up_inline_lo_drop_amax_guard":
        m = _replace_in_function(hip, "imma_gr_up_inline_lo_128cta_rN_kernel",
            lambda fn: fn.replace("if (row_amax > 0.0f) {", "if (true) {", 1), True)
        return (hpp, m, seams) if m else None

    if name == "M06_up_inline_lo_drop_war_sync":
        def drop_war(fn: str) -> str:
            idx = fn.find("imma_reduce4_u32_pair_smem")
            s_idx = fn.rfind("__syncthreads();", 0, idx) if idx >= 0 else -1
            return fn if s_idx < 0 else (fn[:s_idx] + "/* MUTANT_NO_WAR */" + fn[s_idx + len("__syncthreads();"):])
        m = _replace_in_function(hip, "imma_gr_up_inline_lo_128cta_rN_kernel", drop_war, True)
        return (hpp, m, seams) if m else None

    if name == "M07a_up_inline_lo_inject_shfl":
        m = _replace_in_function(hip, "imma_gr_up_inline_lo_128cta_rN_kernel",
            lambda fn: fn.replace("{", "{\n    (void)__shfl_xor_sync(0xffffffffu, int(threadIdx.x), 1);", 1), True)
        return (hpp, m, seams) if m else None

    if name == "M07b_up_inline_lo_smem_exceed_cliff":
        m = _replace_in_function(hip, "imma_gr_up_inline_lo_128cta_rN_kernel",
            lambda fn: fn.replace("{", "{\n    __shared__ float s_mutant_bloat[512];", 1), True)
        return (hpp, m, seams) if m else None

    if name == "M08_seams_env_not_fail_closed":
        def weaken_env(fn: str) -> str:
            m_e = re.search(rf'std::getenv\s*\(\s*"{ENV_SINGLEPASS}"\s*\)', fn)
            if not m_e:
                return fn
            bo = fn.rfind("{", 0, m_e.start())
            bc = find_matching_delim(fn, bo)
            return fn[:bo] + re.sub(r"\b(?:std::)?abort\s*\(\s*\)\s*;", "return false;", fn[bo : bc + 1]) + fn[bc + 1 :]
        m = _replace_in_function(seams, "q4_gr_try_seg_fused", weaken_env)
        return (hpp, hip, m) if m else None

    if name == "M09_seqs4_launcher_grid_plus1":
        m = _replace_in_function(hip, "imma_mixed2_u4u8_prequant_gdn_conv_seqs4",
            lambda fn: fn.replace("<<<unsigned(nb_wqkv),", "<<<unsigned(nb_wqkv + 1),", 1))
        return (hpp, m, seams) if m else None

    if name == "M10_seqs4_do_ba_drop_war_sync":
        def drop_ba_sync(fn: str) -> str:
            idx = fn.find("imma_reduce4_u32_pair_smem")
            s_idx = fn.rfind("__syncthreads();", 0, idx) if idx >= 0 else -1
            return fn if s_idx < 0 else (fn[:s_idx] + "/* MUTANT_NO_BA_SYNC */" + fn[s_idx + len("__syncthreads();"):])
        m = _replace_in_function(hip, "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel", drop_ba_sync, True)
        return (hpp, m, seams) if m else None

    if name == "M11_seqs4_ba_oob_rows":
        m = _replace_in_function(hip, "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel",
            lambda fn: fn.replace("if (tid < R && tid < rows && ba_row < 2 * v_heads)", "if (tid < R && ba_row < 2 * v_heads)", 1), True)
        return (hpp, m, seams) if m else None

    if name == "M12_seqs4_drop_ba_fallback_to_0":
        m = _replace_in_function(hip, "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel",
            lambda fn: re.sub(r"\(\s*z_start\s*\+\s*ba_n_out\s*<=\s*nb_wqkv\s*\)\s*\?\s*z_start\s*:\s*0", "z_start", fn), True)
        return (hpp, m, seams) if m else None

    if name == "M13_up_128cta_pair_smem_sred256_oob":
        m = _replace_in_function(hip, "imma_gr_up_gate_mean_128cta_rN_kernel",
            lambda fn: re.sub(r"uint32_t\s+s_red\s*\[\s*512\s*\]\s*;", "uint32_t s_red[(R == 8) ? 512 : 256];", fn), True)
        return (hpp, m, seams) if m else None

    if name == "M14_up_inline_lo_drop_r_loop_sync":
        m = _replace_in_function(hip, "imma_gr_up_inline_lo_128cta_rN_kernel",
            lambda fn: fn.replace("if (r + 1 < rows) __syncthreads();", "/* MUTANT_NO_RLOOP_SYNC */", 1), True)
        return (hpp, m, seams) if m else None

    if name == "M15_down_sp_drop_do_inj_war_sync":
        m = _replace_in_function(hip, "imma_gr_down_singlepass_rN_kernel",
            lambda fn: fn.replace("if (do_inj) {\n        __syncthreads();", "if (do_inj) {\n        /* MUTANT_NO_INJ_SYNC */", 1), True)
        return (hpp, m, seams) if m else None

    if name == "M16_seqs4_wrong_ba_row_offset":
        m = _replace_in_function(hip, "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel",
            lambda fn: fn.replace("const int ba_row = blk - ba_start;", "const int ba_row = blk - ba_start + 1;", 1), True)
        return (hpp, m, seams) if m else None

    if name == "M17_seqs4_inject_bare_expf_musa":
        m = _replace_in_function(hip, "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel",
            lambda fn: fn.replace("herd::musa_math::sigmoidf_fast(vb)", "1.0f / (1.0f + expf(-vb))", 1), True)
        return (hpp, m, seams) if m else None

    if name == "M18_seams_skip_pending_rollback":
        def drop_x8c_rollback(fn: str) -> str:
            idx = fn.find("gr_singlepass_on")
            if idx < 0:
                return fn
            return fn[:idx] + fn[idx:].replace("g_pending_moe_combine = pm;", "/* MUTANT_LOST_ROLLBACK */", 1)
        m = _replace_in_function(seams, "q4_gr_try_seg_fused", drop_x8c_rollback)
        return (hpp, hip, m) if m else None

    if name == "M19_fused_entry_polluted":
        m = _replace_in_function(hip, "imma_gr_fused_norm_down_and_up_gate_mean",
            lambda fn: fn.replace("{", "{\n    (void)\"HERD_MUSA_GR_SINGLEPASS_DOWN\";", 1))
        return (hpp, m, seams) if m else None

    raise ValueError(f"Unknown mutant: {name}")


MUTANT_SPECS: Tuple[Tuple[str, str], ...] = (
    ("M01_down_sp_ks_order_flipped", "r2"),
    ("M02_down_sp_drop_out_inj_piggyback", "r2"),
    ("M03_down_sp_oob_out_inj_when_unfused", "r2"),
    ("M04_down_sp_inject_shfl", "r1"),
    ("M05_up_inline_lo_drop_amax_guard", "r2"),
    ("M06_up_inline_lo_drop_war_sync", "r2"),
    ("M07a_up_inline_lo_inject_shfl", "r1"),
    ("M07b_up_inline_lo_smem_exceed_cliff", "r1"),
    ("M08_seams_env_not_fail_closed", "r4"),
    ("M09_seqs4_launcher_grid_plus1", "r3_static"),
    ("M10_seqs4_do_ba_drop_war_sync", "r3_sim"),
    ("M11_seqs4_ba_oob_rows", "r3_sim"),
    ("M12_seqs4_drop_ba_fallback_to_0", "r3_sim"),
    ("M13_up_128cta_pair_smem_sred256_oob", "r1"),
    ("M14_up_inline_lo_drop_r_loop_sync", "r2"),
    ("M15_down_sp_drop_do_inj_war_sync", "r2"),
    ("M16_seqs4_wrong_ba_row_offset", "r3_sim"),
    ("M17_seqs4_inject_bare_expf_musa", "r3_static"),
    ("M18_seams_skip_pending_rollback", "r5"),
    ("M19_fused_entry_polluted", "r1"),
)


# =============================================================================
# Section 8: unittest Suite (R1..R6)
# =============================================================================

class TestWaveX8cGrSinglepassAndSeqs4192(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp = REPACK_HPP.read_text(encoding="utf-8")
        cls.hip = REPACK_HIP.read_text(encoding="utf-8")
        cls.seams = SEAMS_CPP.read_text(encoding="utf-8")

    def _assert_no_errs(self, errs: List[Tuple[str, str]], label: str) -> None:
        if errs:
            msg = "\n".join(f"  - [{code}] {detail}" for code, detail in errs)
            self.fail(f"{label} failed with {len(errs)} violation(s):\n{msg}")

    def test_r1_static_contract_smem_sfu_zero_shfl_sibling(self) -> None:
        covered = set()
        for mname, req_subset, _ in CCT_COVERAGE_MANIFEST:
            self.assertTrue(hasattr(self, mname), f"CCT manifest references missing method {mname}")
            covered.update(req_subset)
        self.assertEqual(covered, set(ORDERED_REQS))
        self._assert_no_errs(audit_r1_gr_singlepass_and_seams(self.hpp, self.hip, self.seams), ORDERED_REQS[0])

    def test_r2_gr_singlepass_256t_racefree_0ulp(self) -> None:
        exe = compile_cached_cpp(build_gr_sim_cpp(self.hip, GR_SIM_R2_MAIN_CPP), "x8c_r2_gr_sp")
        p = subprocess.run([str(exe)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, f"R2 failed rc={p.returncode}:\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
        self.assertIn("GR_SINGLEPASS_ALL_OK count=18", p.stdout)

    def test_r3_seqs4_192cta_zero_tail_racefree_0ulp(self) -> None:
        self._assert_no_errs(audit_r3_seqs4_192cta_static(self.hip), ORDERED_REQS[2])
        exe = compile_cached_cpp(build_seqs4_sim_cpp(self.hip), "x8c_r3_seqs4_192")
        p = subprocess.run([str(exe)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, f"R3 failed rc={p.returncode}:\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
        self.assertIn("SEQS4_192CTA_ALL_OK count=13", p.stdout)

    def test_r4_fail_closed_env_and_no_mutation_guards(self) -> None:
        self._assert_no_errs(evaluate_r4_env_fail_closed(self.seams, tag="x8c_r4_env"), ORDERED_REQS[3])
        exe = compile_cached_cpp(build_gr_sim_cpp(self.hip, GR_FAIL_CLOSED_MAIN_CPP), "x8c_r4_gr_fc")
        p = subprocess.run([str(exe)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, f"R4 GR fail-closed failed rc={p.returncode}:\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
        self.assertIn("GR_FAIL_CLOSED_ALL_OK count=20", p.stdout)

    def test_r5_seams_routing_and_fallback_state_machine(self) -> None:
        self._assert_no_errs(evaluate_r5_seams_routing_state_machine(self.seams), ORDERED_REQS[4])

    def test_r6_adversarial_single_fault_mutants(self) -> None:
        def run_one(spec: Tuple[str, str]) -> Tuple[str, str]:
            mname, kind = spec
            mutated = apply_mutant(mname, self.hpp, self.hip, self.seams)
            if mutated is None:
                return (mname, "na")
            m_hpp, m_hip, m_seams = mutated
            if kind == "r1":
                killed = bool(audit_r1_gr_singlepass_and_seams(m_hpp, m_hip, m_seams))
            elif kind == "r2":
                try:
                    exe = compile_cached_cpp(build_gr_sim_cpp(m_hip, GR_SIM_R2_MAIN_CPP), f"mut_{mname}")
                    killed = subprocess.run([str(exe)], capture_output=True, text=True).returncode != 0
                except AssertionError:
                    killed = True
            elif kind == "r3_static":
                killed = bool(audit_r3_seqs4_192cta_static(m_hip))
            elif kind == "r3_sim":
                try:
                    exe = compile_cached_cpp(build_seqs4_sim_cpp(m_hip), f"mut_{mname}")
                    killed = subprocess.run([str(exe)], capture_output=True, text=True).returncode != 0
                except AssertionError:
                    killed = True
            elif kind == "r4":
                killed = bool(evaluate_r4_env_fail_closed(m_seams, tag=f"mut_{mname}"))
            elif kind == "r5":
                killed = bool(evaluate_r5_seams_routing_state_machine(m_seams))
            else:
                raise ValueError(f"Unknown kind: {kind}")
            return (mname, "killed" if killed else "survived")

        workers = min(8, os.cpu_count() or 4)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_one, MUTANT_SPECS))

        not_applicable = [m for m, st in results if st == "na"]
        survived = [m for m, st in results if st == "survived"]
        if not_applicable:
            self.fail(f"R6 mutants failed to inject: {not_applicable}")
        if survived:
            self.fail(f"R6 SURVIVED MUTANTS: {survived}")


if __name__ == "__main__":
    unittest.main()
