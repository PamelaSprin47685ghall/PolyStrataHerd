#!/usr/bin/env python3
"""
Wave X10-A Independent Adversarial QA Suite (Constrained Combinatorial Testing + Algorithm G):
  Scope (`features/grouped-moe/src/imma_repack.{hpp,hip}`):
    1) `imma_gr_down_prequant_64cta_rN_kernel<R, IS_U4>`
       - Zero-tail-wave grid `dim3(hc_lr >> 4, 4, 1)` (64 CTA for hc_lr=256, 32 CTA for hc_lr=128)
       - LPT `out_inj` piggyback on `sub_g < 4 && lane64 < 4` via `sr_inj[R][16]` + `sr_inj_w[16]`
       - 0-ULP bit-identical `partials` vs legacy 68/36-CTA `imma_gr_down_prequant_rN_kernel`
    2) `imma_gr_finish_up_0shfl_128cta_rN_kernel<R, IS_U4_UP>`
       - 64T (`tid < n4`) float4 SLC-hot `partials` reader + strict left-assoc `((p0+p1)+p2)+p3`
       - `herd::musa_math::sigmoidf_fast` + double-buffered `s_qf`/`s_qu` (<= 2*rows+2 Phase-1 barriers)
       - `b16 == 0`-only `out_inj` and 16B-aligned `gr_lo` writes + Phase-2 0-shfl `up_gate_mean`
       - 0-ULP bit-identical vs legacy `finish_lo_quant + up_gate_mean_128cta`
    3) `imma_gr_64cta_fused_norm_down_and_up_gate_mean`
       - Standalone 3-launch entry (`prep -> down_64cta -> finish_up_0shfl_128cta`, NEVER `finish_lo_quant`)
       - Strict fail-closed guards (`rows in [2..8]`, 16B alignment incl. `gr_lo`, scratch bounds, anti-alias)
       - Legacy `imma_gr_fused_norm_down_and_up_gate_mean` and old kernels remain untouched.

Ordered Requirements (N = 5, preserving precedence & sequence):
  R1: R1_STATIC_SMEM_0SHFL_SFU_AND_LEGACY_UNTOUCHED
  R2: R2_DOWN_64CTA_256T_0ULP_VS_LEGACY_68CTA
  R3: R3_FINISH_UP_0SHFL_128CTA_256T_0ULP_AND_DOUBLEBUF_RACE
  R4: R4_END2END_3LAUNCH_VS_4LAUNCH_AND_FAILCLOSED_CCT
  R5: R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS

100% local verification via g++ -std=c++20 + byte-granular 256-fiber ucontext SMEM race detector
+ MMU `mprotect(PROT_NONE / PROT_READ)` hardware guards. Never touches remote GPU.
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
MUSA_COMPAT_INC = ROOT / "features/musa-compat/include"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_STATIC_SMEM_0SHFL_SFU_AND_LEGACY_UNTOUCHED",
    "R2_DOWN_64CTA_256T_0ULP_VS_LEGACY_68CTA",
    "R3_FINISH_UP_0SHFL_128CTA_256T_0ULP_AND_DOUBLEBUF_RACE",
    "R4_END2END_3LAUNCH_VS_4LAUNCH_AND_FAILCLOSED_CCT",
    "R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS",
)

CCT_COVERAGE_MANIFEST: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    (
        "test_r1_static_smem_0shfl_sfu_and_legacy_untouched",
        (ORDERED_REQS[0],),
        "3-view static audit, g++ sizeof SMEM <=2944/<=2700 B, 0 shfl/ballot/atomic/stack/leak, legacy intact",
    ),
    (
        "test_r2_down_64cta_256t_0ulp_vs_legacy_68cta",
        (ORDERED_REQS[0], ORDERED_REQS[1]),
        "15 Algorithm G coordinates: 256-fiber Guarded SMEM + PROT_NONE weight tail + padding-col sentinels + memcmp==0 vs 68/36-CTA",
    ),
    (
        "test_r3_finish_up_0shfl_128cta_256t_0ulp_and_doublebuf_race",
        (ORDERED_REQS[0], ORDERED_REQS[2]),
        "14 Algorithm G coordinates: cancel4sum left-assoc + b16>0 PROT_READ + double-buf race + barrier budget + 0-ULP",
    ),
    (
        "test_r4_end2end_3launch_vs_4launch_and_failclosed_cct",
        (ORDERED_REQS[0], ORDERED_REQS[1], ORDERED_REQS[2], ORDERED_REQS[3]),
        "12 end-to-end 3-launch vs 4-launch 0-ULP witnesses + 22 fail-closed guards (0 launch, 0 mutation)",
    ),
    (
        "test_r5_adversarial_single_fault_mutants",
        ORDERED_REQS,
        "16/16 surgical single-fault mutants killed with exact failure modes across R1..R4",
    ),
)

SMEM_DOWN_64CTA_MAX_B = 2944
SMEM_FINISH_UP_MAX_B = 2700
SMEM_CLIFF_B = 3072

MUSA_DEV_MACROS = {"__MUSA_BUILD__": 1, "__MUSA_ARCH__": 210}
MUSA_HOST_MACROS = {"__MUSA_BUILD__": 1}
NON_MUSA_MACROS: Dict[str, int] = {}

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x10a_gr_64cta_v1_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)

SHFL_RE = re.compile(r"\b__shfl(?:_xor|_down|_up)?(?:_sync)?\s*\(")
BALLOT_RE = re.compile(r"\b__(?:ballot|any|all)_sync\s*\(")
ATOMIC_RE = re.compile(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(")
BARE_EXP_RE = re.compile(r"(?<![A-Za-z0-9_:])(?:__expf|expf)\s*\(")
BARE_LOG_RE = re.compile(r"(?<![A-Za-z0-9_:])(?:__logf|logf)\s*\(")
BARE_RSQRT_RE = re.compile(r"(?<![A-Za-z0-9_:])(?:__rsqrtf|rsqrtf)\s*\(")
MUSA_INTRINSIC_RE = re.compile(r"\b__musa_[A-Za-z0-9_]+\s*\(")
PLUS_R_RE = re.compile(r'"\s*\+R\s*"')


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
# Section 2: R1 Three-View Static, SMEM, Zero-Shfl, SFU & Legacy Audit
# =============================================================================

def audit_r1_x10a_static(hpp_raw: str, hip_raw: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    hpp_musa = strip_comments(preprocess_view(hpp_raw, MUSA_DEV_MACROS))
    hip_dev = strip_comments(preprocess_view(hip_raw, MUSA_DEV_MACROS))
    hip_host = strip_comments(preprocess_view(hip_raw, MUSA_HOST_MACROS))
    hip_non = strip_comments(preprocess_view(hip_raw, NON_MUSA_MACROS))

    if not re.search(r"\bbool\s+imma_gr_64cta_fused_norm_down_and_up_gate_mean\s*\(", hpp_musa):
        errs.append(("R1_HPP_64CTA_DECL_MISSING", "imma_repack.hpp missing imma_gr_64cta_fused_norm_down_and_up_gate_mean declaration"))

    # Legacy preservation checks
    legacy_fused = extract_function(hip_dev, "imma_gr_fused_norm_down_and_up_gate_mean")
    if legacy_fused is None:
        errs.append(("R1_LEGACY_FUSED_MISSING", "imma_gr_fused_norm_down_and_up_gate_mean missing"))
    else:
        for forbidden in (
            "imma_gr_down_prequant_64cta_rN_kernel",
            "imma_gr_finish_up_0shfl_128cta_rN_kernel",
            "imma_gr_64cta_fused_norm_down_and_up_gate_mean",
        ):
            if forbidden in legacy_fused:
                errs.append(("R1_LEGACY_FUSED_POLLUTED", f"legacy imma_gr_fused must stay untouched, found `{forbidden}`"))

    if extract_function(hip_dev, "imma_gr_down_prequant_rN_kernel", require_global=True) is None:
        errs.append(("R1_LEGACY_DOWN_MISSING", "legacy imma_gr_down_prequant_rN_kernel missing"))
    if extract_function(hip_dev, "imma_gr_finish_lo_quant_kernel", require_global=True) is None:
        errs.append(("R1_LEGACY_FINISH_LO_MISSING", "legacy imma_gr_finish_lo_quant_kernel missing"))

    # New launcher checks
    host_64 = extract_function(hip_dev, "imma_gr_64cta_fused_norm_down_and_up_gate_mean")
    if host_64 is None:
        errs.append(("R1_HIP_64CTA_ENTRY_MISSING", "imma_repack.hip missing imma_gr_64cta_fused_norm_down_and_up_gate_mean"))
    else:
        for req_sym, code in (
            ("imma_gr_prep_norm_quant_kernel", "R1_64CTA_HOST_MISSING_PREP"),
            ("imma_gr_down_prequant_64cta_rN_kernel", "R1_64CTA_HOST_MISSING_DOWN64"),
            ("imma_gr_finish_up_0shfl_128cta_rN_kernel", "R1_64CTA_HOST_MISSING_FINISH_UP"),
        ):
            if req_sym not in host_64:
                errs.append((code, f"64cta host missing {req_sym}"))
        if "imma_gr_finish_lo_quant_kernel" in host_64:
            errs.append(("R1_64CTA_HOST_LAUNCHES_FINISH_LO", "64cta host MUST NOT call imma_gr_finish_lo_quant_kernel"))
        if not re.search(r"hc_lr\s*>>\s*4", host_64):
            errs.append(("R1_64CTA_HOST_GRID_NOT_HCLR_SHR4", "64cta host must compute down grid via hc_lr >> 4"))
        if not re.search(r"<<<\s*128u?\s*,\s*256", host_64):
            errs.append(("R1_64CTA_HOST_UP_GRID_NOT_128", "64cta host must launch finish_up_0shfl with 128 CTAs"))

    hip_funcs = index_local_functions(hip_dev)
    kernel_specs = (
        (
            "imma_gr_down_prequant_64cta_rN_kernel",
            (("int R", ("2", "4", "8")), ("bool IS_U4", ("false", "true"))),
            SMEM_DOWN_64CTA_MAX_B,
            False,
        ),
        (
            "imma_gr_finish_up_0shfl_128cta_rN_kernel",
            (("int R", ("2", "4", "8")), ("bool IS_U4_UP", ("false", "true"))),
            SMEM_FINISH_UP_MAX_B,
            True,
        ),
    )

    for kname, tpl_spec, max_smem, require_sfu in kernel_specs:
        kdev = extract_function(hip_dev, kname, require_global=True)
        if kdev is None:
            errs.append(("R1_KERNEL_MISSING", f"{kname} missing"))
            continue
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", kdev):
            errs.append(("R1_LAUNCH_BOUNDS", f"{kname} must declare __launch_bounds__(256, 4)"))

        for fn, body in [(kname, kdev)] + collect_transitive_callees(kname, kdev, hip_funcs):
            if SHFL_RE.search(body):
                errs.append(("R1_SHFL_FORBIDDEN", f"{kname} (via {fn}) contains forbidden __shfl*"))
            if BALLOT_RE.search(body):
                errs.append(("R1_BALLOT_FORBIDDEN", f"{kname} (via {fn}) contains forbidden ballot/any/all"))
            if ATOMIC_RE.search(body):
                errs.append(("R1_ATOMIC_FORBIDDEN", f"{kname} (via {fn}) contains forbidden atomic*()"))

        if require_sfu:
            if BARE_EXP_RE.search(kdev) or BARE_LOG_RE.search(kdev) or BARE_RSQRT_RE.search(kdev):
                errs.append(("R1_SLOW_SFU_FORBIDDEN", f"{kname} calls bare expf/logf/rsqrtf under __MUSA_ARCH__=210"))
            if "herd::musa_math::sigmoidf_fast" not in kdev:
                errs.append(("R1_SFU_SIGMOID_MISSING", f"{kname} missing herd::musa_math::sigmoidf_fast"))
            if "pack4_u8_from_f4" not in kdev:
                errs.append(("R1_FINISH_UP_MISSING_PACK4", f"{kname} missing pack4_u8_from_f4"))
            if "imma_reduce4_u32_pair_smem" not in kdev:
                errs.append(("R1_FINISH_UP_MISSING_PAIR_SMEM", f"{kname} missing imma_reduce4_u32_pair_smem"))

        if (larr := find_local_stack_arrays(kdev)):
            errs.append(("R1_LOCAL_STACK_ARRAY", f"{kname} local stack arrays: {larr}"))

        for view_tag, vsrc in (("host", hip_host), ("non_musa", hip_non)):
            kv = extract_function(vsrc, kname, require_global=True)
            if kv is None:
                continue
            if MUSA_INTRINSIC_RE.search(kv):
                errs.append(("R1_VIEW_MUSA_INTRINSIC_LEAK", f"{kname} leaks __musa_* in {view_tag} view"))
            if PLUS_R_RE.search(kv):
                errs.append(("R1_VIEW_PLUS_R_LEAK", f"{kname} leaks +R asm constraint in {view_tag} view"))

        try:
            sm_map = measure_kernel_smem_bytes_gpp(kdev, tpl_spec, tag=f"smem_{kname}")
            for combo, sb in sm_map.items():
                if sb > max_smem or sb >= SMEM_CLIFF_B:
                    errs.append((
                        "R1_SMEM_EXCEEDED",
                        f"{kname}<{','.join(combo)}> SMEM {sb} B > limit {max_smem} B (cliff {SMEM_CLIFF_B} B)",
                    ))
        except AssertionError as exc:
            errs.append(("R1_SMEM_PROBE_FAILED", f"{kname}: {exc}"))

    return errs


# =============================================================================
# Section 3: 256-Fiber Byte-Granular SMEM Race Detector + MMU PROT Guards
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

// Hardware-guarded mmap buffer with trailing PROT_NONE guard pages and optional PROT_READ locking.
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

    // Allocates payload flush against the end of the RW pages so +16B OOB immediately hits PROT_NONE!
    void alloc_tail_guarded(size_t bytes, size_t align_req = 16u, size_t guard_pages = 16u) {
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
        // Align payload end strictly against the PROT_NONE page boundary (keeping align_req alignment)!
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

struct LaunchRec { std::string name; dim3 grid; unsigned block; int last_barriers; };
static std::vector<LaunchRec> g_launches;
static inline dim3 as_dim3(dim3 d) { return d; }
static inline dim3 as_dim3(unsigned x) { return dim3(x, 1u, 1u); }
static inline dim3 as_dim3(int x) { return dim3(unsigned(x), 1u, 1u); }

template <typename Fn>
static void run_grid(const char* name, dim3 g, unsigned blk, Fn&& fn) {
    require(blk == 256u, "expected 256 threads/CTA");
    int bars = 0;
    for (unsigned bz = 0; bz < g.z; ++bz)
        for (unsigned by = 0; by < g.y; ++by)
            for (unsigned bx = 0; bx < g.x; ++bx)
                bars = execute_cta(dim3(bx, by, bz), fn);
    g_launches.push_back({name, g, blk, bars});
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
                                    const uint32_t q = uint32_t(2u + (rng.next() % 13u));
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
                                    const uint32_t q = uint32_t(64u + (rng.next() % 129u));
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

static bool bit_eq_f32(const float* a, const float* b, size_t n, const char* tag, const char* cid) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            std::fprintf(stderr, "[%s] %s 0-ULP mismatch at [%zu]: ref=%g (0x%08x) got=%g (0x%08x)\n",
                         cid, tag, i, a[i], ua, b[i], ub);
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
# Section 4: R2 Down 64-CTA vs Legacy 68/36-CTA (256-Fiber + PROT_NONE Tail)
# =============================================================================

R2_DOWN_MAIN_CPP = r'''
struct DownCase {
    const char* cid;
    int R;
    int rows;
    int hc_lr;
    bool is_u4;
    bool fused_inj;
    int zero_seg_mask; // bit ks -> zero segment
    int sched_mode;    // 0=rot, 1=rev, 2=fwd
};

template <int R, bool IS_U4>
static int run_down_typed(const DownCase& tc, uint64_t seed) {
    SplitMix64 rng(seed);
    constexpr int n_in = 8192;
    const int n_out = tc.fused_inj ? (tc.hc_lr + 4) : tc.hc_lr;
    auto wb = make_contig64_weight(n_in, n_out, IS_U4, 1.0f, false, seed + 17);
    const int n_pad = wb.desc.n_out_padded;

    // Place weight tensor flush against a 64 KiB PROT_NONE guard boundary to catch any OOB read!
    const size_t w_data_bytes = IS_U4 ? (size_t(n_pad) * size_t(n_in) / 2u) : (size_t(n_pad) * size_t(n_in));
    GuardedMmapBuf w_guard;
    w_guard.alloc_tail_guarded(w_data_bytes, 16u, 16u);
    std::memcpy(w_guard.ptr, wb.mem.data(), w_data_bytes);
    w_guard.set_readonly(true);
    const auto* w_u4 = reinterpret_cast<const uint4*>(w_guard.ptr);

    std::vector<uint32_t> seg_u32(4u * 8u * 512u, 0x80808080u);
    std::vector<float> seg_sc(4u * 8u, 0.0f);
    std::vector<uint32_t> seg_su(4u * 8u, 2048u * 128u);
    for (int ks = 0; ks < 4; ++ks) {
        const bool zks = ((tc.zero_seg_mask >> ks) & 1) != 0;
        for (int ri = 0; ri < tc.rows; ++ri) {
            uint32_t su = 0u;
            for (int w = 0; w < 512; ++w) {
                uint32_t word = 0x80808080u;
                if (!zks) {
                    word = 0u;
                    for (int b = 0; b < 4; ++b) {
                        uint32_t u = uint32_t(1u + (rng.next() % 255u));
                        word |= (u << (b * 8));
                        su += u;
                    }
                } else {
                    su += 4u * 128u;
                }
                seg_u32[(size_t(ks) * 8u + size_t(ri)) * 512u + size_t(w)] = word;
            }
            seg_sc[size_t(ks) * 8u + size_t(ri)] = zks ? 0.0f : rng.uniform(0.002f, 0.05f);
            seg_su[size_t(ks) * 8u + size_t(ri)] = su;
        }
    }

    const size_t part_elems = size_t(tc.rows) * 4u * size_t(n_pad);
    constexpr size_t kTail = 64u;
    const float kSent = -54321.125f;
    std::vector<float> part_ref(part_elems + kTail, kSent);
    std::vector<float> part_got(part_elems + kTail, kSent);

    cta->sched_mode = tc.sched_mode;
    const unsigned old_bx = unsigned((tc.hc_lr >> 4) + (tc.fused_inj ? 1 : 0));
    const unsigned new_bx = unsigned(tc.hc_lr >> 4);
    const int inj_row_base = tc.fused_inj ? tc.hc_lr : 0;

    run_grid("legacy_down", dim3(old_bx, 4u, 1u), 256u, [&]() {
        imma_gr_down_prequant_rN_kernel<R, IS_U4>(
            w_u4, seg_u32.data(), seg_sc.data(), seg_su.data(), part_ref.data(), n_in, n_pad, tc.rows);
    });
    run_grid("new_down64", dim3(new_bx, 4u, 1u), 256u, [&]() {
        imma_gr_down_prequant_64cta_rN_kernel<R, IS_U4>(
            w_u4, seg_u32.data(), seg_sc.data(), seg_su.data(), part_got.data(), n_in, n_pad, tc.rows, inj_row_base);
    });

    // Verify 0-ULP on all valid columns (0..hc_lr-1 and, when fused_inj, hc_lr..hc_lr+3),
    // and verify untouched sentinels on unfused hc_lr..hc_lr+3 and tail guard!
    for (int ri = 0; ri < tc.rows; ++ri) {
        for (int ks = 0; ks < 4; ++ks) {
            const size_t base = (size_t(ri) * 4u + size_t(ks)) * size_t(n_pad);
            if (!bit_eq_f32(&part_ref[base], &part_got[base], size_t(tc.hc_lr), "partials_lo", tc.cid)) return 1;
            if (tc.fused_inj) {
                if (!bit_eq_f32(&part_ref[base + size_t(tc.hc_lr)], &part_got[base + size_t(tc.hc_lr)], 4u, "partials_inj", tc.cid)) return 1;
            }
            const int valid_end = tc.fused_inj ? (tc.hc_lr + 4) : tc.hc_lr;
            for (int c = valid_end; c < n_pad; ++c) {
                if (part_got[base + size_t(c)] != kSent) {
                    std::fprintf(stderr, "[%s] OOB padding-column overwrite partials[ri=%d,ks=%d,c=%d]\n", tc.cid, ri, ks, c);
                    return 1;
                }
            }
        }
    }
    for (size_t i = part_elems; i < part_got.size(); ++i) {
        if (part_got[i] != kSent) {
            std::fprintf(stderr, "[%s] OOB tail overwrite partials[%zu]\n", tc.cid, i);
            return 1;
        }
    }
    return 0;
}

static int run_down_case(const DownCase& tc, uint64_t seed) {
    if (tc.R == 2 && tc.is_u4)  return run_down_typed<2, true>(tc, seed);
    if (tc.R == 2 && !tc.is_u4) return run_down_typed<2, false>(tc, seed);
    if (tc.R == 4 && tc.is_u4)  return run_down_typed<4, true>(tc, seed);
    if (tc.R == 4 && !tc.is_u4) return run_down_typed<4, false>(tc, seed);
    if (tc.R == 8 && tc.is_u4)  return run_down_typed<8, true>(tc, seed);
    return run_down_typed<8, false>(tc, seed);
}

int main() {
    static const DownCase kCases[] = {
        {"d01_r2_256_u8_inj_rev",     2, 2, 256, false, true,  0x0, 1},
        {"d02_r2_256_u4_inj_rot",     2, 2, 256, true,  true,  0x0, 0},
        {"d03_r4_3row_256_u8_inj",    4, 3, 256, false, true,  0x0, 1},
        {"d04_r4_4row_256_u4_inj",    4, 4, 256, true,  true,  0x0, 0},
        {"d05_r8_5row_256_u4_inj",    8, 5, 256, true,  true,  0x0, 1}, // R=8 U4 k_p=2 boundary!
        {"d06_r8_7row_256_u8_inj",    8, 7, 256, false, true,  0x0, 0},
        {"d07_r8_8row_256_u4_inj",    8, 8, 256, true,  true,  0x0, 2}, // R=8 U4 full + PROT_NONE tail
        {"d08_r4_256_unfused_u4",     4, 4, 256, true,  false, 0x0, 1},
        {"d09_r8_256_unfused_u8",     8, 8, 256, false, false, 0x0, 0},
        {"d10_r2_128_u4_inj",         2, 2, 128, true,  true,  0x0, 1},
        {"d11_r4_128_u8_inj",         4, 4, 128, false, true,  0x0, 0},
        {"d12_r8_128_u4_inj",         8, 6, 128, true,  true,  0x0, 1},
        {"d13_r4_256_allzero_segs",   4, 4, 256, false, true,  0xF, 1},
        {"d14_r8_256_mixedzero_u4",   8, 8, 256, true,  true,  0x5, 1},
        {"d15_r8_256_unfused_u4",     8, 8, 256, true,  false, 0x0, 1}, // exact tail b64=3 + k_p=2 vs PROT_NONE!
    };
    uint64_t seed = 0x10A20001ULL;
    for (const auto& tc : kCases) {
        try {
            if (run_down_case(tc, seed) != 0) return 1;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[%s] EXCEPTION: %s\n", tc.cid, ex.what());
            return 1;
        }
        seed += 1009ULL;
    }
    std::printf("X10A_DOWN_64CTA_ALL_OK count=%zu\n", sizeof(kCases) / sizeof(kCases[0]));
    return 0;
}
'''


# =============================================================================
# Section 5: R3 Finish-Up 0-shfl 128-CTA (cancel4sum, b16>0 PROT_READ, DoubleBuf)
# =============================================================================

R3_FINISH_UP_MAIN_CPP = r'''
struct FinishUpCase {
    const char* cid;
    int R;
    int rows;
    int hc_lr;
    bool is_u4_up;
    bool fused_inj;
    bool null_gr_lo;
    float down_scale;
    float up_scale;
    int pattern;    // 0=random, 1=cancel4sum, 2=all_zero, 3=mixed_zero, 4=neg_large_sat
    int sched_mode; // 0=rot, 1=strict-rev, 2=fwd
};

template <int R, bool IS_U4_UP>
static int run_finish_up_typed(const FinishUpCase& tc, uint64_t seed) {
    SplitMix64 rng(seed);
    const int n_pad = ((tc.hc_lr + (tc.fused_inj ? 4 : 0) + 63) / 64) * 64;
    auto wu = make_contig64_weight(tc.hc_lr, 8192, IS_U4_UP, tc.up_scale, false, seed + 31);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wu.mem.data());
    const auto* wu_sc = reinterpret_cast<const float*>(wu.mem.data() + wu.desc.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(wu.mem.data() + wu.desc.wsums_off);

    std::vector<float> wd_sc(size_t(n_pad), 1.0f);
    for (int i = 0; i < n_pad; ++i) wd_sc[i] = (tc.pattern == 1) ? 1.0f : rng.uniform(0.01f, 0.25f);

    std::vector<float> partials(size_t(tc.rows) * 4u * size_t(n_pad), 0.0f);
    for (int r = 0; r < tc.rows; ++r) {
        const bool zrow = (tc.pattern == 2) || (tc.pattern == 3 && ((r & 1) == 0));
        for (int c = 0; c < tc.hc_lr + 4; ++c) {
            if (c >= n_pad) break;
            float p[4];
            if (zrow) {
                p[0] = p[1] = p[2] = p[3] = 0.0f;
            } else if (tc.pattern == 1) {
                // Adversarial 4-way catastrophic cancellation:
                // Left-assoc: (((16777216.0f + 1.0f) + (-16777216.0f)) + 0.5f) == 0.5f
                // Pair-tree:  (16777216.0f + (-16777216.0f)) + (1.0f + 0.5f)   == 1.5f (WRONG!)
                if ((c & 1) == 0) {
                    p[0] = 16777216.0f; p[1] = 1.0f; p[2] = -16777216.0f; p[3] = 0.5f;
                } else {
                    p[0] = 16777216.0f; p[1] = -16777216.0f; p[2] = 1.0f; p[3] = 0.5f;
                }
            } else if (tc.pattern == 4) {
                p[0] = -40.0f; p[1] = -30.0f; p[2] = -20.0f; p[3] = rng.uniform(-10.0f, 5.0f);
            } else {
                for (int ks = 0; ks < 4; ++ks) p[ks] = rng.uniform(-4.0f, 4.0f);
            }
            for (int ks = 0; ks < 4; ++ks) {
                partials[(size_t(r) * 4u + size_t(ks)) * size_t(n_pad) + size_t(c)] = p[ks];
            }
        }
    }

    std::vector<float> gr_xn(size_t(tc.rows) * 4u * 2048u);
    for (auto& v : gr_xn) v = rng.uniform(-1.5f, 1.5f);

    // Reference: legacy finish_lo_quant + up_gate_mean_128cta
    std::vector<float> lo_ref(size_t(tc.rows) * size_t(tc.hc_lr), -99.5f);
    std::vector<float> inj_ref(size_t(tc.rows) * 4u, -99.5f);
    std::vector<uint32_t> lo_u32_ref(size_t(tc.rows) * 64u, 0u);
    std::vector<float> lo_sc_ref(size_t(tc.rows), 0.0f);
    std::vector<uint32_t> lo_su_ref(size_t(tc.rows), 0u);
    std::vector<float> mix_ref(size_t(tc.rows) * 2048u, -99.5f);

    cta->sched_mode = 0;
    run_grid("legacy_finish_lo", dim3(unsigned(tc.rows), 1u, 1u), 256u, [&]() {
        imma_gr_finish_lo_quant_kernel(
            partials.data(), wd_sc.data(), tc.down_scale, n_pad,
            tc.null_gr_lo ? nullptr : lo_ref.data(),
            tc.fused_inj ? inj_ref.data() : nullptr, tc.fused_inj,
            lo_u32_ref.data(), lo_sc_ref.data(), lo_su_ref.data(),
            tc.up_scale, tc.hc_lr);
    });

    // Only execute selected representative b16 CTAs on both ref and new (keeps runtime fast while
    // exercising b16=0,1,2,3,63,64,127 across all sub16=0..3 and b64 boundaries!).
    static constexpr unsigned kTestB16[] = {0u, 1u, 2u, 3u, 63u, 64u, 127u};
    for (unsigned b16 : kTestB16) {
        execute_cta(dim3(b16, 0u, 0u), [&]() {
            imma_gr_up_gate_mean_128cta_rN_kernel<R, IS_U4_UP, false>(
                lo_u32_ref.data(), lo_sc_ref.data(), lo_su_ref.data(),
                wu_u4, wu_sc, wu_su, gr_xn.data(), mix_ref.data(),
                nullptr, nullptr, nullptr, tc.hc_lr, tc.rows);
        });
    }

    // Target: imma_gr_finish_up_0shfl_128cta_rN_kernel with PROT_READ hardware lock on gr_lo & out_inj for b16 > 0!
    GuardedMmapBuf lo_mmap, inj_mmap;
    lo_mmap.alloc_tail_guarded(size_t(tc.rows) * size_t(tc.hc_lr) * sizeof(float), 16u, 8u);
    inj_mmap.alloc_tail_guarded(size_t(tc.rows) * 4u * sizeof(float), 16u, 8u);
    auto* lo_got = reinterpret_cast<float*>(lo_mmap.ptr);
    auto* inj_got = reinterpret_cast<float*>(inj_mmap.ptr);
    for (size_t i = 0; i < size_t(tc.rows) * size_t(tc.hc_lr); ++i) lo_got[i] = -99.5f;
    for (size_t i = 0; i < size_t(tc.rows) * 4u; ++i) inj_got[i] = -99.5f;
    std::vector<float> mix_got(size_t(tc.rows) * 2048u, -99.5f);

    cta->sched_mode = tc.sched_mode;
    const int max_barriers = 2 * tc.rows + R + 5; // Phase 1 (2*rows+2) + Phase 2 (1 WAR + R + 1) + 1 slack
    for (unsigned b16 : kTestB16) {
        // Hardware-enforce b16==0 exclusivity: any b16 > 0 write to gr_lo or out_inj triggers SIGSEGV!
        lo_mmap.set_readonly(b16 > 0u);
        inj_mmap.set_readonly(b16 > 0u);
        int bars = execute_cta(dim3(b16, 0u, 0u), [&]() {
            imma_gr_finish_up_0shfl_128cta_rN_kernel<R, IS_U4_UP>(
                partials.data(), wd_sc.data(), tc.down_scale, n_pad,
                tc.null_gr_lo ? nullptr : lo_got,
                tc.fused_inj ? inj_got : nullptr, tc.fused_inj,
                wu_u4, wu_sc, wu_su, gr_xn.data(), mix_got.data(),
                tc.up_scale, tc.hc_lr, tc.rows);
        });
        if (bars > max_barriers) {
            std::fprintf(stderr, "[%s] barrier budget exceeded at b16=%u: got=%d > max=%d (double-buffer violated?)\n",
                         tc.cid, b16, bars, max_barriers);
            return 1;
        }
    }
    lo_mmap.set_readonly(false);
    inj_mmap.set_readonly(false);

    if (!tc.null_gr_lo && !bit_eq_f32(lo_ref.data(), lo_got, size_t(tc.rows) * size_t(tc.hc_lr), "gr_lo", tc.cid)) return 1;
    if (tc.fused_inj && !bit_eq_f32(inj_ref.data(), inj_got, size_t(tc.rows) * 4u, "out_inj", tc.cid)) return 1;
    if (!tc.fused_inj) {
        for (size_t i = 0; i < size_t(tc.rows) * 4u; ++i) {
            if (inj_got[i] != -99.5f) {
                std::fprintf(stderr, "[%s] unfused overwrote out_inj[%zu]\n", tc.cid, i);
                return 1;
            }
        }
    }
    for (unsigned b16 : kTestB16) {
        for (int r = 0; r < tc.rows; ++r) {
            const size_t off = size_t(r) * 2048u + size_t(b16) * 16u;
            if (!bit_eq_f32(&mix_ref[off], &mix_got[off], 16u, "out_mixed", tc.cid)) return 1;
        }
    }
    return 0;
}

static int run_finish_up_case(const FinishUpCase& tc, uint64_t seed) {
    if (tc.R == 2 && tc.is_u4_up)  return run_finish_up_typed<2, true>(tc, seed);
    if (tc.R == 2 && !tc.is_u4_up) return run_finish_up_typed<2, false>(tc, seed);
    if (tc.R == 4 && tc.is_u4_up)  return run_finish_up_typed<4, true>(tc, seed);
    if (tc.R == 4 && !tc.is_u4_up) return run_finish_up_typed<4, false>(tc, seed);
    if (tc.R == 8 && tc.is_u4_up)  return run_finish_up_typed<8, true>(tc, seed);
    return run_finish_up_typed<8, false>(tc, seed);
}

int main() {
    static const FinishUpCase kCases[] = {
        {"f01_r2_256_u8_rev",             2, 2, 256, false, true,  false, 0.73f, 1.17f, 0, 1},
        {"f02_r4_4row_256_u8_rev",        4, 4, 256, false, true,  false, 0.91f, 1.09f, 0, 1},
        {"f03_r4_3row_256_u4_rot",        4, 3, 256, true,  true,  false, 1.25f, 0.85f, 0, 0},
        {"f04_r8_8row_256_u8_rev",        8, 8, 256, false, true,  false, 0.88f, 0.92f, 0, 1},
        {"f05_r8_5row_256_u4_rot",        8, 5, 256, true,  true,  false, 1.13f, 0.81f, 0, 0},
        {"f06_r8_7row_256_u4_fwd",        8, 7, 256, true,  true,  true,  0.67f, 1.33f, 0, 2},
        {"f07_cancel4sum_r4_256_u8",      4, 4, 256, false, true,  false, 1.00f, 1.00f, 1, 1}, // Catastrophic cancel!
        {"f08_cancel4sum_r2_128_u4",      2, 2, 128, true,  true,  false, 0.75f, 1.25f, 1, 1}, // Catastrophic cancel!
        {"f09_all_zero_amax0_r4_256",     4, 4, 256, false, true,  false, 1.00f, 1.00f, 2, 1}, // row_amax == 0
        {"f10_mixed_zero_r8_256_u4",      8, 6, 256, true,  true,  false, 0.90f, 0.90f, 3, 1}, // interleaved 0 rows
        {"f11_neg_sat_r4_256_u8",         4, 4, 256, false, true,  false, 1.00f, 1.00f, 4, 1}, // negative saturation
        {"f12_hclr128_r4_unfused_null",   4, 4, 128, false, false, true,  0.83f, 1.19f, 0, 1},
        {"f13_hclr128_r8_u4_inj",         8, 8, 128, true,  true,  false, 0.61f, 1.41f, 0, 0},
        {"f14_zero_down_scale_r2",        2, 2, 256, false, true,  false, 0.00f, 1.00f, 0, 1}, // forces zero y4
    };
    uint64_t seed = 0x10A30001ULL;
    for (const auto& tc : kCases) {
        try {
            if (run_finish_up_case(tc, seed) != 0) return 1;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[%s] EXCEPTION: %s\n", tc.cid, ex.what());
            return 1;
        }
        seed += 1013ULL;
    }
    std::printf("X10A_FINISH_UP_0SHFL_ALL_OK count=%zu\n", sizeof(kCases) / sizeof(kCases[0]));
    return 0;
}
'''


# =============================================================================
# Section 6: R4 End-to-End 3-Launch vs 4-Launch + 22 Fail-Closed Guards
# =============================================================================

R4_END2END_MAIN_CPP = r'''
struct E2ECase {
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

static int run_e2e_case(const E2ECase& tc, uint64_t seed) {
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

    auto run_path = [&](bool use_64, std::vector<float>& r_io, std::vector<float>& gr_xn,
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
        float* gr_lo_arg = tc.null_gr_lo ? nullptr : gr_lo.data();
        float* out_inj_arg = tc.pass_null_out_inj ? nullptr : out_inj.data();

        g_launches.clear();
        bool ok = use_64
            ? imma_gr_64cta_fused_norm_down_and_up_gate_mean(
                wd.desc, wu.desc, r_io.data(), wp ? block_out.data() : nullptr, wp ? prev_inj.data() : nullptr,
                w_norm.data(), gr_xn.data(), gr_lo_arg, out_inj_arg, out_mixed.data(),
                tc.hc_lr, n_embd, hc, tc.rows, 1e-6f, wp, tc.fused_inj, mcp, work.data(), work.size(), reinterpret_cast<void*>(0x1000))
            : imma_gr_fused_norm_down_and_up_gate_mean(
                wd.desc, wu.desc, r_io.data(), wp ? block_out.data() : nullptr, wp ? prev_inj.data() : nullptr,
                w_norm.data(), gr_xn.data(), gr_lo_arg, out_inj_arg, out_mixed.data(),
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
        std::fprintf(stderr, "[%s] X10-A 3-launch returned false\n", tc.cid); return 1;
    }

    if (l_got.size() != 3u ||
        l_got[0].name != "imma_gr_prep_norm_quant_kernel" ||
        l_got[1].name != "imma_gr_down_prequant_64cta_rN_kernel" ||
        l_got[2].name != "imma_gr_finish_up_0shfl_128cta_rN_kernel" ||
        l_got[0].grid.x != 4u || l_got[0].grid.y != unsigned(tc.rows) ||
        l_got[1].grid.x != unsigned(tc.hc_lr >> 4) || l_got[1].grid.y != 4u ||
        l_got[2].grid.x != 128u || l_got[2].grid.y != 1u) {
        std::fprintf(stderr, "[%s] launch topology mismatch (n=%zu)\n", tc.cid, l_got.size());
        return 1;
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

    if (!bit_eq_f32(r_ref.data(), r_got.data(), r_ref.size(), "r_io", tc.cid)) return 1;
    if (!bit_eq_f32(xn_ref.data(), xn_got.data(), xn_ref.size(), "gr_xn", tc.cid)) return 1;
    if (!bit_eq_f32(mix_ref.data(), mix_got.data(), mix_ref.size(), "out_mixed", tc.cid)) return 1;
    if (expect_inj && !bit_eq_f32(inj_ref.data(), inj_got.data(), inj_ref.size(), "out_inj", tc.cid)) return 1;
    if (!tc.null_gr_lo && !bit_eq_f32(lo_ref.data(), lo_got.data(), lo_ref.size(), "gr_lo", tc.cid)) return 1;
    return 0;
}

int main() {
    setenv("HERD_MUSA_GR_FAST_MIN_ROWS", "2", 1);
    setenv("HERD_MUSA_GR_FAST", "1", 1);
    setenv("HERD_MUSA_GR_FUSE_FINISH", "0", 1);
    setenv("HERD_MUSA_GR_INPLACE_R", "1", 1);

    static const E2ECase kCases[] = {
        {"e01_r2_u8u8_moe4_dynks",       2, false, false, false, 1.00f, 0.90f, true,  false, 256, 2, 4, false, 0x0,  true},
        {"e02_r4_u8u8_prev_dynks",       4, false, false, false, 0.73f, 1.17f, true,  false, 256, 1, 1, false, 0x0,  true},
        {"e03_r8_u8u8_moe4_dynks",       8, false, false, false, 1.25f, 0.85f, true,  false, 256, 2, 4, false, 0x0,  true},
        {"e04_r3_u4u8_prev_smooth",      3, true,  false, true,  0.91f, 1.09f, true,  false, 256, 1, 1, false, 0x0,  false},
        {"e05_r5_u8u4_moe8",             5, false, true,  false, 1.00f, 0.77f, true,  false, 256, 2, 8, false, 0x0,  false},
        {"e06_r7_u4u4_readonly_null_lo", 7, true,  true,  true,  0.88f, 0.92f, true,  false, 256, 0, 1, true,  0x0,  true},
        {"e07_r4_unfused_inj",           4, false, false, false, 1.00f, 1.00f, false, false, 256, 1, 1, false, 0x0,  false},
        {"e08_r2_fused_null_inj_ptr",    2, true,  false, false, 0.75f, 1.25f, true,  true,  256, 0, 1, false, 0x0,  false},
        {"e09_r2_hclr128_u4u8_moe",      2, true,  false, true,  0.83f, 1.19f, true,  false, 128, 2, 4, false, 0x0,  true},
        {"e10_r8_hclr128_u4u4_null_lo",  8, true,  true,  true,  0.61f, 1.41f, true,  false, 128, 1, 1, true,  0x0,  false},
        {"e11_r4_all_zero_rows",         4, false, false, false, 1.00f, 1.00f, true,  false, 256, 0, 1, false, 0xF,  false},
        {"e12_r8_mixed_zero_rows",       8, true,  true,  false, 0.90f, 0.95f, true,  false, 256, 2, 2, false, 0x55, false},
    };
    uint64_t seed = 0x10A40001ULL;
    for (const auto& tc : kCases) {
        try {
            if (run_e2e_case(tc, seed) != 0) return 1;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[%s] EXCEPTION: %s\n", tc.cid, ex.what());
            return 1;
        }
        seed += 1019ULL;
    }
    std::printf("X10A_E2E_ALL_OK count=%zu\n", sizeof(kCases) / sizeof(kCases[0]));
    return 0;
}
'''

R4_FAIL_CLOSED_MAIN_CPP = r'''
int main() {
    auto wd_ok = make_contig64_weight(8192, 260, false, 1.0f, false, 11);
    auto wu_ok = make_contig64_weight(256, 8192, false, 1.0f, false, 22);
    const size_t n_r = 4u * 4u * 2048u;
    std::vector<float> r0(n_r, 1.25f), xn0(n_r, -2.5f), lo0(4u * 256u + 4u, 3.75f), inj0(16u, -4.5f), mix0(4u * 2048u, 5.25f);
    std::vector<float> wn(4u * 2048u, 1.0f), bout(4u * 2048u, 0.5f), pinj(16u, 0.25f);
    std::vector<float> fo(4u * 2048u, 0.1f), sg(4u, 0.2f), dexp(4u * 4u * 2048u, 0.3f), wmoe(16u, 0.25f);
    alignas(16) std::vector<uint8_t> ws(256u * 1024u, 0x5Au);
    void* st = reinterpret_cast<void*>(0x1000);

    const size_t part_b_r4 = imma_align16(4u * 4u * size_t(wd_ok.desc.n_out_padded) * sizeof(float));
    const size_t seg_u32_b = imma_align16(4u * 8u * 512u * sizeof(uint32_t));
    const size_t seg_meta_b = imma_align16(4u * 8u * (sizeof(float) + sizeof(uint32_t)));
    const size_t min_ws_r4 = part_b_r4 + seg_u32_b + seg_meta_b;

    auto check_reject = [&](const char* cid, const ImmaGrMatDesc& wd, const ImmaGrMatDesc& wu,
                            float* r_p, const float* bo_p, const float* pi_p, const float* wn_p,
                            float* xn_p, float* lo_p, float* inj_p, float* mix_p,
                            int hc_lr, int n_embd, int hc, int rows, bool wp, bool fi,
                            const ImmaGrFusedMoeCombine* mcp, void* wsp, size_t wsb, void* stm) {
        auto r_snap = r0, xn_snap = xn0, lo_snap = lo0, inj_snap = inj0, mix_snap = mix0;
        g_launches.clear();
        bool ok = imma_gr_64cta_fused_norm_down_and_up_gate_mean(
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
    ImmaGrMatDesc wd_bad_pad_lt = wd_ok.desc; wd_bad_pad_lt.n_out_padded = 192;
    ImmaGrMatDesc wd_bad_pad_al = wd_ok.desc; wd_bad_pad_al.n_out_padded = 260;
    ImmaGrMatDesc wu_bad_nin = wu_ok.desc;    wu_bad_nin.n_in = 128;

    check_reject("g01_rows_0", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 0, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g02_rows_1", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 1, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g03_rows_9", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 9, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g04_hclr_64", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 64, 2048, 4, 4, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g05_hclr_192", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 192, 2048, 4, 4, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g06_hc_2", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 2, 4, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g07_nembd_1024", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 1024, 4, 4, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g08_wd_short_for_inj", wd_short_inj, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g09_wd_pad_lt_nout", wd_bad_pad_lt, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g10_wd_pad_not64", wd_bad_pad_al, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g11_wu_nin_mismatch", wd_ok.desc, wu_bad_nin, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g12_misaligned_gr_lo_4B", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data() + 1, inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g13_misaligned_r_io_4B", wd_ok.desc, wu_ok.desc, r0.data() + 1, nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g14_ws_minus_16B", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, nullptr, ws.data(), min_ws_r4 - 16u, st);
    check_reject("g15_ws_minus_1B", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, nullptr, ws.data(), min_ws_r4 - 1u, st);
    check_reject("g16_write_prev_and_moe", wd_ok.desc, wu_ok.desc, r0.data(), bout.data(), pinj.data(), wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, true, true, &mc_ok, ws.data(), ws.size(), st);
    check_reject("g17_alias_prev_inj_out_inj", wd_ok.desc, wu_ok.desc, r0.data(), bout.data(), inj0.data(), wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, true, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g18_alias_moe_inj_out_inj", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, &mc_alias, ws.data(), ws.size(), st);
    check_reject("g19_alias_block_out_mixed", wd_ok.desc, wu_ok.desc, r0.data(), mix0.data(), pinj.data(), wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, true, true, nullptr, ws.data(), ws.size(), st);
    check_reject("g20_moe_nused_0", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, &mc_nused0, ws.data(), ws.size(), st);
    check_reject("g21_moe_nused_17", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, &mc_nused17, ws.data(), ws.size(), st);
    check_reject("g22_null_stream", wd_ok.desc, wu_ok.desc, r0.data(), nullptr, nullptr, wn.data(), xn0.data(), lo0.data(), inj0.data(), mix0.data(), 256, 2048, 4, 4, false, true, nullptr, ws.data(), ws.size(), nullptr);

    std::printf("X10A_FAIL_CLOSED_ALL_OK count=22\n");
    return 0;
}
'''


def build_x10a_sim_cpp(
    hip_raw: str,
    main_cpp: str,
    needed_kernels: Sequence[str],
    needed_hosts: Sequence[str] = (),
) -> str:
    hip_host = strip_comments(preprocess_view(hip_raw, MUSA_HOST_MACROS))
    parts: List[str] = [FIBER_RUNTIME_CPP]
    if "imma_gr_finish_lo_quant_kernel" in needed_kernels:
        # harness 遗漏补齐: live finish_lo_quant (imma_repack.hip 约 :6633/:6648)
        # 调用 0-shfl SMEM 版 helper, 而 FIBER_RUNTIME_CPP 只带 shfl 版垫片,
        # 生成的模拟 cpp 在 R3/R4 于 g++ 期报 "was not declared"。
        # 此处抽取 live 定义文本 (imma_repack.hip 约 :198 imma_block_max_256_smem,
        # 约 :208 imma_block_sum_u_256_smem, 及树依赖 imma_tree32_max_f/imma_tree32_sum_u),
        # 函数体逐字不变, 仅把裸指针形参模板化, 使 TrackedSmem1D/BPtr  arena 类型可绑定
        # (shfl 垫片上方已用同一模板手法; 规约顺序/浮点语义不变)。签名漂移即断言失败。
        for hname, sig_pat, sig_repl, tpl in (
            ("imma_tree32_max_f", r"const float\* p", "P p", "template <typename P>\n"),
            ("imma_tree32_sum_u", r"const uint32_t\* p", "P p", "template <typename P>\n"),
            ("imma_block_max_256_smem", r"float\* s256, float\* sw8", "P s256, Q sw8", "template <typename P, typename Q>\n"),
            ("imma_block_sum_u_256_smem", r"uint32_t\* s256, uint32_t\* sw8", "P s256, Q sw8", "template <typename P, typename Q>\n"),
        ):
            hdef = extract_function(hip_host, hname)
            assert hdef is not None, f"Missing live smem helper `{hname}`"
            hdef, nsub = re.subn(sig_pat, sig_repl, hdef, count=1)
            assert nsub == 1, f"live signature drift for smem helper `{hname}` (pattern {sig_pat!r})"
            hdef = re.sub(r"(?m)^\s*#pragma\s+unroll[^\n]*\n", "", hdef)
            parts.append(tpl + hdef)
    for kn in needed_kernels:
        kdef = extract_function(hip_host, kn, require_global=True)
        if kdef is None:
            raise AssertionError(f"Missing required kernel `{kn}`")
        parts.append(instrument_kernel_for_byte_arena(kdef))
    if needed_hosts:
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
template <int R, bool A, bool B, bool C, typename... Args> static void imma_gr_fused_prep_down_64cta_rN_kernel(Args...) { throw std::runtime_error("unexpected X10-C1 2-launch kernel under default mode=0"); }
static inline int imma_musa_gr_fuse_prep_down_mode() noexcept { return 0; }
''')
        for hfn in needed_hosts:
            hdef = extract_function(hip_host, hfn)
            if hdef is None:
                raise AssertionError(f"Missing required host launcher `{hfn}`")
            parts.append(rewrite_cuda_launches(hdef))
    parts.append(main_cpp)
    return "\n".join(parts)


# =============================================================================
# Section 7: R5 Surgical Single-Fault Mutant Specification (16 Mutants)
# =============================================================================

def mutate_inside_fn(
    src: str,
    fn_name: str,
    pattern: str,
    replacement: str,
    *,
    require_global: bool = False,
    count: int = 1,
    occ_index: int = 0,
    flags: int = 0,
) -> str:
    fn = extract_function(src, fn_name, require_global=require_global)
    if fn is None:
        raise AssertionError(f"Mutant target function `{fn_name}` not found")
    matches = list(re.finditer(pattern, fn, flags=flags))
    if len(matches) <= occ_index:
        raise AssertionError(f"Mutant pattern {pattern!r} (occ={occ_index}) not found in `{fn_name}`")
    if count == 1:
        m = matches[occ_index]
        new_fn = fn[: m.start()] + re.sub(pattern, replacement, m.group(0), count=1, flags=flags) + fn[m.end() :]
    else:
        new_fn, n = re.subn(pattern, replacement, fn, count=count, flags=flags)
        if n == 0:
            raise AssertionError(f"Mutant pattern {pattern!r} matched 0 times in `{fn_name}`")
    assert new_fn != fn, f"Mutant produced no diff in `{fn_name}`"
    return src.replace(fn, new_fn, 1)


def apply_mutant(mid: str, hpp_raw: str, hip_raw: str) -> Tuple[str, str]:
    if mid == "M01_DOWN_DROP_SUBG_LT4":
        return hpp_raw, mutate_inside_fn(
            hip_raw,
            "imma_gr_down_prequant_64cta_rN_kernel",
            r"sub_g\s*<\s*4",
            "sub_g < 16",
            require_global=True,
            count=0,
        )
    if mid == "M02_DOWN_WRONG_INJ_LANE":
        return hpp_raw, mutate_inside_fn(
            hip_raw,
            "imma_gr_down_prequant_64cta_rN_kernel",
            r"sub_g\s*\*\s*4\s*\+\s*k4",
            "0 * 4 + k4",
            require_global=True,
            count=0,
        )
    if mid == "M03_DOWN_SKIP_SR_INJ_ZERO":
        return hpp_raw, mutate_inside_fn(
            hip_raw,
            "imma_gr_down_prequant_64cta_rN_kernel",
            r"sr_inj\s*\[[^\]]+\]\s*\[[^\]]+\]\s*=\s*0u\s*;",
            "/* mutant: skip sr_inj zero init */",
            require_global=True,
            count=1,
        )
    if mid == "M04_DOWN_R8_OOB_WEIGHT":
        return hpp_raw, mutate_inside_fn(
            hip_raw,
            "imma_gr_down_prequant_64cta_rN_kernel",
            r"for\s*\(\s*int\s+kt\s*=\s*k_sub\s*;\s*kt\s*<\s*k_p\s*;\s*kt\s*\+=\s*4\s*\)",
            "for (int kt = k_sub; kt < 4; kt += 4)",
            require_global=True,
            count=1,
            occ_index=1,
        )
    if mid == "M05_FINISH_BREAK_LEFT_ASSOC":
        # Flip left-assoc ((p0 + p1) + p2) + p3 -> (p0 + p1) + (p2 + p3) on partials sum
        fn = extract_function(hip_raw, "imma_gr_finish_up_0shfl_128cta_rN_kernel", require_global=True)
        assert fn is not None
        m = re.search(
            r"\(\s*\(\s*([A-Za-z0-9_.\[\]()+* ]+?)\s*\+\s*([A-Za-z0-9_.\[\]()+* ]+?)\s*\)\s*\+\s*([A-Za-z0-9_.\[\]()+* ]+?)\s*\)\s*\+\s*([A-Za-z0-9_.\[\]()+* ]+)",
            fn,
        )
        if m:
            repl = f"({m.group(1)} + {m.group(2)}) + ({m.group(3)} + {m.group(4)})"
            new_fn = fn[: m.start()] + repl + fn[m.end() :]
            return hpp_raw, hip_raw.replace(fn, new_fn, 1)
        # Fallback for unparenthesized p0 + p1 + p2 + p3
        return hpp_raw, mutate_inside_fn(
            hip_raw,
            "imma_gr_finish_up_0shfl_128cta_rN_kernel",
            r"(\b\w+\.[xyzw])\s*\+\s*(\b\w+\.[xyzw])\s*\+\s*(\b\w+\.[xyzw])\s*\+\s*(\b\w+\.[xyzw])",
            r"(\1 + \2) + (\3 + \4)",
            require_global=True,
            count=0,
        )
    if mid == "M06_FINISH_DROP_SYNC_A":
        return hpp_raw, mutate_inside_fn(
            hip_raw,
            "imma_gr_finish_up_0shfl_128cta_rN_kernel",
            r"__syncthreads\s*\(\s*\)\s*;",
            "/* mutant: drop Sync A */",
            require_global=True,
            count=1,
            occ_index=0,
        )
    if mid == "M07_FINISH_DROP_SYNC_B":
        return hpp_raw, mutate_inside_fn(
            hip_raw,
            "imma_gr_finish_up_0shfl_128cta_rN_kernel",
            r"__syncthreads\s*\(\s*\)\s*;",
            "/* mutant: drop Sync B */",
            require_global=True,
            count=1,
            occ_index=1,
        )
    if mid == "M08_FINISH_DROP_POSTLOOP_SYNC":
        return hpp_raw, mutate_inside_fn(
            hip_raw,
            "imma_gr_finish_up_0shfl_128cta_rN_kernel",
            r"__syncthreads\s*\(\s*\)\s*;",
            "/* mutant: drop post-loop sync */",
            require_global=True,
            count=1,
            occ_index=2,
        )
    if mid == "M09_FINISH_DROP_B16_ZERO_GUARD":
        return hpp_raw, mutate_inside_fn(
            hip_raw,
            "imma_gr_finish_up_0shfl_128cta_rN_kernel",
            r"\bb16\s*==\s*0\b",
            "true",
            require_global=True,
            count=0,
        )
    if mid == "M10_FINISH_ZERO_AMAX_DROP_GUARD":
        return hpp_raw, mutate_inside_fn(
            hip_raw,
            "imma_gr_finish_up_0shfl_128cta_rN_kernel",
            r"if\s*\(\s*row_amax\s*>\s*0\.0f\s*\)",
            "if (true)",
            require_global=True,
            count=1,
        )
    if mid == "M11_FINISH_WRONG_WDS_ASSOC":
        return hpp_raw, mutate_inside_fn(
            hip_raw,
            "imma_gr_finish_up_0shfl_128cta_rN_kernel",
            r"0\.25f",
            "0.249999f",
            require_global=True,
            count=1,
        )
    if mid == "M12_INJECT_SHFL_IN_FINISH":
        return hpp_raw, mutate_inside_fn(
            hip_raw,
            "imma_gr_finish_up_0shfl_128cta_rN_kernel",
            r"const\s+int\s+tid\s*=\s*int\s*\(\s*threadIdx\.x\s*\)\s*;",
            "const int tid = int(threadIdx.x); (void)__shfl_xor_sync(0xffffffffu, tid, 1);",
            require_global=True,
            count=1,
        )
    if mid == "M13_HOST_ALLOW_ROWS1":
        return hpp_raw, mutate_inside_fn(
            hip_raw,
            "imma_gr_64cta_fused_norm_down_and_up_gate_mean",
            r"rows\s*<\s*2",
            "rows < 1",
            require_global=False,
            count=1,
        )
    if mid == "M14_HOST_DROP_GRLO_ALIGN":
        return hpp_raw, mutate_inside_fn(
            hip_raw,
            "imma_gr_64cta_fused_norm_down_and_up_gate_mean",
            r"gr_lo(?:\s*!=\s*nullptr)?\s*&&\s*\(\s*\(?\s*reinterpret_cast<uintptr_t>\s*\(\s*gr_lo\s*\)\s*&\s*15u?\s*\)?\s*!=\s*0u?\s*\)",
            "false",
            require_global=False,
            count=1,
        )
    if mid == "M15_HOST_POLLUTE_LEGACY_FUSED":
        return hpp_raw, mutate_inside_fn(
            hip_raw,
            "imma_gr_fused_norm_down_and_up_gate_mean",
            r"const\s+bool\s+do_moe\s*=",
            "if (false) imma_gr_down_prequant_64cta_rN_kernel<2, false>(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0); const bool do_moe =",
            require_global=False,
            count=1,
        )
    if mid == "M16_SMEM_BLOAT_OVER_CLIFF":
        return hpp_raw, mutate_inside_fn(
            hip_raw,
            "imma_gr_finish_up_0shfl_128cta_rN_kernel",
            r"__shared__\s+float\s+s_q8\s*\[\s*8\s*\]\s*;",
            "__shared__ float s_q8[8]; __shared__ uint32_t s_bloat[256];",
            require_global=True,
            count=1,
        )
    raise ValueError(f"Unknown mutant {mid}")


# =============================================================================
# Section 8: Unit Test Suite
# =============================================================================

class TestWaveX10aGr64ctaFinishUp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp_raw = REPACK_HPP.read_text(encoding="utf-8")
        cls.hip_raw = REPACK_HIP.read_text(encoding="utf-8")

    def test_r1_static_smem_0shfl_sfu_and_legacy_untouched(self) -> None:
        errs = audit_r1_x10a_static(self.hpp_raw, self.hip_raw)
        self.assertEqual(errs, [], f"R1 static/SMEM/0-shfl/SFU/legacy violations: {errs}")

    def test_r2_down_64cta_256t_0ulp_vs_legacy_68cta(self) -> None:
        cpp = build_x10a_sim_cpp(
            self.hip_raw,
            R2_DOWN_MAIN_CPP,
            needed_kernels=(
                "imma_gr_down_prequant_rN_kernel",
                "imma_gr_down_prequant_64cta_rN_kernel",
            ),
        )
        exe = compile_cached_cpp(cpp, "x10a_r2_down64")
        res = subprocess.run([str(exe)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"R2 down_64cta failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout}")
        self.assertIn("X10A_DOWN_64CTA_ALL_OK count=15", res.stdout)

    def test_r3_finish_up_0shfl_128cta_256t_0ulp_and_doublebuf_race(self) -> None:
        cpp = build_x10a_sim_cpp(
            self.hip_raw,
            R3_FINISH_UP_MAIN_CPP,
            needed_kernels=(
                "imma_gr_finish_lo_quant_kernel",
                "imma_gr_up_gate_mean_128cta_rN_kernel",
                "imma_gr_finish_up_0shfl_128cta_rN_kernel",
            ),
        )
        exe = compile_cached_cpp(cpp, "x10a_r3_finishup")
        res = subprocess.run([str(exe)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"R3 finish_up_0shfl failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout}")
        self.assertIn("X10A_FINISH_UP_0SHFL_ALL_OK count=14", res.stdout)

    def test_r4_end2end_3launch_vs_4launch_and_failclosed_cct(self) -> None:
        kernels = (
            "imma_gr_prep_norm_quant_kernel",
            "imma_gr_down_prequant_rN_kernel",
            "imma_gr_finish_lo_quant_kernel",
            "imma_gr_up_gate_mean_128cta_rN_kernel",
            "imma_gr_down_prequant_64cta_rN_kernel",
            "imma_gr_finish_up_0shfl_128cta_rN_kernel",
        )
        hosts = (
            "imma_gr_fused_norm_down_and_up_gate_mean",
            "imma_gr_64cta_fused_norm_down_and_up_gate_mean",
        )
        cpp_e2e = build_x10a_sim_cpp(self.hip_raw, R4_END2END_MAIN_CPP, kernels, hosts)
        cpp_fc = build_x10a_sim_cpp(self.hip_raw, R4_FAIL_CLOSED_MAIN_CPP, kernels, hosts)
        exe_e2e = compile_cached_cpp(cpp_e2e, "x10a_r4_e2e")
        exe_fc = compile_cached_cpp(cpp_fc, "x10a_r4_fc")

        r_e2e = subprocess.run([str(exe_e2e)], capture_output=True, text=True)
        self.assertEqual(r_e2e.returncode, 0, f"R4 E2E failed (rc={r_e2e.returncode}):\n{r_e2e.stderr}\n{r_e2e.stdout}")
        self.assertIn("X10A_E2E_ALL_OK count=12", r_e2e.stdout)

        r_fc = subprocess.run([str(exe_fc)], capture_output=True, text=True)
        self.assertEqual(r_fc.returncode, 0, f"R4 fail-closed failed (rc={r_fc.returncode}):\n{r_fc.stderr}\n{r_fc.stdout}")
        self.assertIn("X10A_FAIL_CLOSED_ALL_OK count=22", r_fc.stdout)

    def test_r5_adversarial_single_fault_mutants(self) -> None:
        # Clean baseline must pass R1 first (0 false positives before mutant injection).
        base_errs = audit_r1_x10a_static(self.hpp_raw, self.hip_raw)
        self.assertEqual(base_errs, [], f"Baseline R1 failed before mutants: {base_errs}")

        # (mutant_id, oracle_kind, expected_marker_or_None_for_any_nonzero)
        mutants: Tuple[Tuple[str, str, Optional[str]], ...] = (
            ("M01_DOWN_DROP_SUBG_LT4",        "r2", None),
            ("M02_DOWN_WRONG_INJ_LANE",       "r2", "0-ULP mismatch"),
            ("M03_DOWN_SKIP_SR_INJ_ZERO",     "r2", "SMEM_UNINIT_READ"),
            ("M04_DOWN_R8_OOB_WEIGHT",        "r2", None),
            ("M05_FINISH_BREAK_LEFT_ASSOC",   "r3", "0-ULP mismatch"),
            ("M06_FINISH_DROP_SYNC_A",        "r3", "SMEM_"),
            ("M07_FINISH_DROP_SYNC_B",        "r3", "SMEM_"),
            ("M08_FINISH_DROP_POSTLOOP_SYNC", "r3", "SMEM_"),
            ("M09_FINISH_DROP_B16_ZERO_GUARD","r3", None),  # SIGSEGV (-11) from PROT_READ!
            ("M10_FINISH_ZERO_AMAX_DROP_GUARD", "r3", "FP_NAN_OR_INF_IN_PACK4_U8"),
            ("M11_FINISH_WRONG_WDS_ASSOC",    "r3", "0-ULP mismatch"),
            ("M12_INJECT_SHFL_IN_FINISH",     "r1", "R1_SHFL_FORBIDDEN"),
            ("M13_HOST_ALLOW_ROWS1",          "r4_fc", "g02_rows_1"),
            ("M14_HOST_DROP_GRLO_ALIGN",      "r4_fc", "g12_misaligned_gr_lo_4B"),
            ("M15_HOST_POLLUTE_LEGACY_FUSED", "r1", "R1_LEGACY_FUSED_POLLUTED"),
            ("M16_SMEM_BLOAT_OVER_CLIFF",     "r1", "R1_SMEM_EXCEEDED"),
        )

        def eval_one(spec: Tuple[str, str, Optional[str]]) -> Tuple[str, bool, str]:
            mid, kind, marker = spec
            try:
                m_hpp, m_hip = apply_mutant(mid, self.hpp_raw, self.hip_raw)
            except Exception as exc:
                return mid, False, f"mutant injection failed: {exc}"

            if kind == "r1":
                errs = audit_r1_x10a_static(m_hpp, m_hip)
                codes = [c for c, _ in errs]
                ok = (marker in codes) if marker else bool(codes)
                return mid, ok, f"R1 codes={codes}"

            if kind == "r2":
                try:
                    cpp = build_x10a_sim_cpp(
                        m_hip,
                        R2_DOWN_MAIN_CPP,
                        needed_kernels=("imma_gr_down_prequant_rN_kernel", "imma_gr_down_prequant_64cta_rN_kernel"),
                    )
                    exe = compile_cached_cpp(cpp, f"mut_{mid}")
                except AssertionError as exc:
                    return mid, True, f"compile-killed: {exc}"
                r = subprocess.run([str(exe)], capture_output=True, text=True)
                killed = r.returncode != 0
                if killed and marker:
                    killed = (marker in r.stderr) or (marker in r.stdout) or (r.returncode < 0)
                return mid, killed, f"rc={r.returncode} err={r.stderr.strip()[:220]}"

            if kind == "r3":
                try:
                    cpp = build_x10a_sim_cpp(
                        m_hip,
                        R3_FINISH_UP_MAIN_CPP,
                        needed_kernels=(
                            "imma_gr_finish_lo_quant_kernel",
                            "imma_gr_up_gate_mean_128cta_rN_kernel",
                            "imma_gr_finish_up_0shfl_128cta_rN_kernel",
                        ),
                    )
                    exe = compile_cached_cpp(cpp, f"mut_{mid}")
                except AssertionError as exc:
                    return mid, True, f"compile-killed: {exc}"
                r = subprocess.run([str(exe)], capture_output=True, text=True)
                killed = r.returncode != 0
                if killed and marker:
                    killed = (marker in r.stderr) or (marker in r.stdout) or (r.returncode < 0)
                return mid, killed, f"rc={r.returncode} err={r.stderr.strip()[:220]}"

            if kind == "r4_fc":
                kernels = (
                    "imma_gr_prep_norm_quant_kernel",
                    "imma_gr_down_prequant_rN_kernel",
                    "imma_gr_finish_lo_quant_kernel",
                    "imma_gr_up_gate_mean_128cta_rN_kernel",
                    "imma_gr_down_prequant_64cta_rN_kernel",
                    "imma_gr_finish_up_0shfl_128cta_rN_kernel",
                )
                hosts = (
                    "imma_gr_fused_norm_down_and_up_gate_mean",
                    "imma_gr_64cta_fused_norm_down_and_up_gate_mean",
                )
                try:
                    cpp = build_x10a_sim_cpp(m_hip, R4_FAIL_CLOSED_MAIN_CPP, kernels, hosts)
                    exe = compile_cached_cpp(cpp, f"mut_{mid}")
                except AssertionError as exc:
                    return mid, True, f"compile-killed: {exc}"
                r = subprocess.run([str(exe)], capture_output=True, text=True)
                killed = r.returncode != 0 and (marker is None or marker in r.stderr or marker in r.stdout)
                return mid, killed, f"rc={r.returncode} err={r.stderr.strip()[:220]}"

            return mid, False, f"unknown kind {kind}"

        survivors: List[str] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            for mid, killed, info in pool.map(eval_one, mutants):
                if not killed:
                    survivors.append(f"{mid}: SURVIVED ({info})")
        self.assertEqual(survivors, [], "Mutants survived:\n" + "\n".join(survivors))


if __name__ == "__main__":
    unittest.main()
