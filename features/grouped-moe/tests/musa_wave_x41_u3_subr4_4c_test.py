#!/usr/bin/env python3
"""Wave X41-C2 Independent Adversarial TDD Verification Suite.

Targets `features/grouped-moe/src/imma_u4_experts.hip`:
  U3_g256 MoE R=16 kSubR=4 Routed-ONLY 4-Cluster dual kernels + 1x Shared IMMA
  (eliminating 8x Shared weight reread on B=16) + zero intrusion on legacy U3 locks.

Ordered requirements (N = 5, precedence preserved):
  R1  Legacy U3 lock preservation & fail-closed env `HERD_MUSA_U3_MOE_R16_SUBR4`
      (`imma_musa_u3_moe_r16_subr4_enabled`: unset/""/"1" -> true, "0" -> false,
       any other string -> stderr naming var + std::abort()).
  R2  Static structure & resource contract for new helpers & Routed-ONLY kernels:
      - `u3_dp12_u4_r4<int RowStride, bool HAS3>` (4 dp steps, mid-block fence,
        arch-guarded single-op `+R` pins on consumed w0/w1/w2, 0 multi-"+R", 0 shfl/loop)
      - `u3_stream128_u4_r4_lean<int RowStride, bool HAS3>` (DEFER_LOAD single live uint4,
        arch-guarded `__ldg` + host `*p`, 3 fences, 0 multi-"+R")
      - `imma_u3_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel` (`__launch_bounds__(256, 4)`,
        Routed-ONLY, raw SMEM <= 2240 B via static_assert + g++ probe, 0 shfl/ballot/atomic/local array,
        X32-A single-op `+R(tid)` & `+R(b32)`, m_sub<=2 2-pass sx[2*260] + m_sub in {3,4} seg=0/1
        528-u32 staging with half-group sxs accumulation)
      - `imma_u3_moe_decode_down_fw256_dedup_subr4_r16_preq_kernel` (`__launch_bounds__(256, 4)`,
        Routed-ONLY, raw SMEM <= 2240 B via static_assert + g++ probe, 0 shfl/ballot/atomic/local array,
        single-op `+R(tid)`, 1-pass sh[4*130]=2080 B zero reload, 0-shfl 2-lane reduction reusing retired sh)
  R3  Live-extracted C++20 UBSan 256-fiber ucontext 0-ULP oracle + 0x5A SMEM poison +
      4 adversarial schedules (Forward/Reverse/Prime/WarpReverse) + mprotect(PROT_NONE)
      guard pages (+ positive SIGSEGV witnesses):
      - R3a: `u3_dp12_u4_r4` / `u3_stream128_u4_r4_lean` scalar oracle & DEFER_LOAD load-order
             check + new U3 subr4 Routed GU & DOWN cross-checked bit-exact against legacy
             U3 `<16, false>` + `imma_u3_quant_h512_batch_kernel` across Algorithm G coordinates
             `cnt in {1,2,3,4,5,6,7,8,12,16} x n in {9,13,16} x clamp in {0.0, 7.0}` + extreme
             0xFF/0x00/seg0-only/seg1-only/null-expert/neg-eid/dup-in-tok/m_sub=3 OOB cases.
      - R3b: 1x Shared IMMA path (`imma_u4_shared_gate_up_swiglu_kernel<false, 2>` +
             `imma_u4_quant_h512_batch_kernel` + `imma_u4_c64_souter_decode_n8_kernel<2, T/F>`)
             cross-checked bit-exact against legacy 2-row Shared U4 kernels across
             `n in {9,13,15,16} x clamp in {0.0, 7.0}` + all-zero row + guard pages.
  R4  Host dispatch `imma_try_launch_u3_moe_dedup_subr4_r16` CCT & `imma_u4_moe_decode`
      wiring order: table-driven intersections over
      `SUBR4 x n x rr x run_sh_gu x append_sh x inline_route x U3_DOWN_PREQ x align x shapes x scratch`,
      enforcing data-dependency partial order, exact grids/blocks, 1x Shared IMMA launch set,
      non-overlapping 128 KiB scratch slices, and strict 0-launch fail-closed rejection.
  R5  Adversarial single-fault mutation kill matrix (>=15 mutants: static + live-compiled dynamic).

Pure local CPU (g++ -std=c++20 UBSan). Never modifies production source; never touches remote GPU.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
U4_SRC_PATH = HERE.parent / "src" / "imma_u4_experts.hip"
CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_wave_x41_u3_subr4_qa_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Reuse proven preprocessing / brace-matching / SMEM helpers from Wave X36-B / X12-B2 (DRY).
_SPEC = importlib.util.spec_from_file_location(
    "x36b_helper_for_x41_u3", HERE / "musa_wave_x36b_moe_r16_compact_plan_test.py"
)
assert _SPEC is not None and _SPEC.loader is not None
X36B = importlib.util.module_from_spec(_SPEC)
sys.modules["x36b_helper_for_x41_u3"] = X36B
_SPEC.loader.exec_module(X36B)

X12 = X36B.X12
strip_comments = X12.strip_comments
preprocess_view = X12.preprocess_view
MUSA_DEV_MACROS = X12.MUSA_DEV_MACROS
MUSA_HOST_MACROS = X12.MUSA_HOST_MACROS
extract_function_def = X12.extract_function_def
find_matching_delim = X12.find_matching_delim
find_local_stack_arrays = X12.find_local_stack_arrays
SHFL_RE = X12.SHFL_RE
BALLOT_RE = X12.BALLOT_RE
ATOMIC_RE = X12.ATOMIC_RE

# ---------------------------------------------------------------------------
# Contract-pinned symbols
# ---------------------------------------------------------------------------
ENV_VAR = "HERD_MUSA_U3_MOE_R16_SUBR4"
K_ENV_FN = "imma_musa_u3_moe_r16_subr4_enabled"
K_DP12_R4 = "u3_dp12_u4_r4"
K_STREAM_R4 = "u3_stream128_u4_r4_lean"
K_GU_SUBR4 = "imma_u3_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel"
K_DN_SUBR4 = "imma_u3_moe_decode_down_fw256_dedup_subr4_r16_preq_kernel"
K_TRY_SUBR4 = "imma_try_launch_u3_moe_dedup_subr4_r16"

# Legacy U3 symbols that MUST remain intact (zero intrusion on 10 legacy U3 suites)
LEG_DP12_R2 = "u3_dp12_u4_r2"
LEG_STREAM_R2 = "u3_stream128_u4_r2_lean"
LEG_U3_GU = "imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel"
LEG_U3_DN = "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel"
LEG_U3_LAUNCH = "imma_launch_u3_moe_dedup_rN"
K_MOE_DECODE = "imma_u4_moe_decode"

# Shared / batch helpers reused in R3 and R4
K_U3_QUANT = "imma_u3_quant_h512_batch_kernel"
K_U4_QUANT = "imma_u4_quant_h512_batch_kernel"
K_SH_GU_IMMA = "imma_u4_shared_gate_up_swiglu_kernel"
K_SH_DN_IMMA = "imma_u4_c64_souter_decode_n8_kernel"
K_SH_GU_R2 = "imma_u4_shared_gu_only_r2_kernel"
K_SH_DN_R2 = "imma_u4_shared_down_only_r2_kernel"
K_ROUTE_BATCH = "imma_u4_route_top8_batch_kernel"

MULTI_PLUSR_RE = re.compile(r'asm\s+volatile\s*\([^;]*?"\+R"[^;]*?"\+R"[^;]*?\)', re.S)


# ============================================================================
# Parsing & compilation helpers
# ============================================================================
def split_top_level(s: str, sep: str = ",") -> List[str]:
    parts: List[str] = []
    depth = 0
    cur: List[str] = []
    for ch in s:
        if ch in "<([{":
            depth += 1
        elif ch in ">)]}":
            depth -= 1
        if ch == sep and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        parts.append("".join(cur))
    return parts


def parse_template_params(fn_src: str) -> List[Tuple[str, Optional[str]]]:
    m = re.search(r"\btemplate\s*<", fn_src)
    if not m:
        return []
    op = fn_src.find("<", m.start())
    cl = find_matching_delim(fn_src, op, "<", ">")
    inner = fn_src[op + 1 : cl]
    out: List[Tuple[str, Optional[str]]] = []
    for p in split_top_level(inner, ","):
        p = p.strip()
        if not p:
            continue
        if "=" in p:
            lhs, rhs = p.split("=", 1)
            nm = re.search(r"([A-Za-z_]\w*)\s*$", lhs).group(1)
            out.append((nm, rhs.strip()))
        else:
            nm = re.search(r"([A-Za-z_]\w*)\s*$", p).group(1)
            out.append((nm, None))
    return out


def parse_fn_params(fn_src: str, kname: str) -> List[Tuple[str, str, bool]]:
    m = re.search(r"\b" + re.escape(kname) + r"\s*\(", fn_src)
    if not m:
        raise KeyError(f"function {kname} signature not found")
    op = fn_src.find("(", m.start())
    cl = find_matching_delim(fn_src, op, "(", ")")
    inner = fn_src[op + 1 : cl]
    out: List[Tuple[str, str, bool]] = []
    for p in split_top_level(inner, ","):
        p = p.strip()
        if not p:
            continue
        has_def = False
        depth = 0
        for i, ch in enumerate(p):
            if ch in "<([{":
                depth += 1
            elif ch in ">)]}":
                depth -= 1
            elif ch == "=" and depth == 0:
                has_def = True
                p = p[:i].strip()
                break
        p = re.sub(r"\[[^\]]*\]\s*$", "", p).strip()
        mm = re.search(r"([A-Za-z_]\w*)\s*$", p)
        if not mm:
            raise KeyError(f"cannot parse param `{p}` in {kname}")
        out.append((p[: mm.start()].strip(), mm.group(1), has_def))
    return out


def build_call_expr(
    fn_src: str,
    kname: str,
    tmap: Dict[str, Optional[str]],
    amap: Dict[str, str],
    aliases: Optional[Dict[str, Sequence[str]]] = None,
) -> str:
    tps = parse_template_params(fn_src)
    tvals: List[str] = []
    for nm, dflt in tps:
        if nm in tmap and tmap[nm] is not None:
            tvals.append(str(tmap[nm]))
        elif dflt is not None:
            tvals.append(dflt)
        else:
            raise KeyError(f"{kname}: missing template arg for `{nm}`")
    params = parse_fn_params(fn_src, kname)
    avals: List[Optional[str]] = []
    for ctype, nm, has_def in params:
        val = amap.get(nm)
        if val is None and aliases:
            for canon, cands in aliases.items():
                if nm in cands and canon in amap:
                    val = amap[canon]
                    break
        if val is not None:
            avals.append(val)
        elif has_def:
            avals.append(None)
        else:
            raise KeyError(f"{kname}: unmapped non-default param `{nm}` ({ctype})")
    while avals and avals[-1] is None:
        avals.pop()
    if any(a is None for a in avals):
        raise KeyError(f"{kname}: non-trailing omitted param")
    tpart = f"<{', '.join(tvals)}>" if tvals else ""
    return f"{kname}{tpart}({', '.join(a for a in avals if a is not None)})"


def compile_cpp_bin(cpp_code: str, tag: str, ubsan: bool = True, extra_flags: Sequence[str] = ()) -> Tuple[Optional[pathlib.Path], str]:
    digest = hashlib.sha256((cpp_code + str(ubsan) + " ".join(extra_flags)).encode("utf-8")).hexdigest()[:16]
    src = CACHE_DIR / f"{tag}_{digest}.cpp"
    exe = CACHE_DIR / f"{tag}_{digest}.exe"
    if exe.exists():
        return exe, ""
    src.write_text(cpp_code, encoding="utf-8")
    cmd = [
        "g++", "-std=c++20", "-O1",
        "-Wno-unknown-pragmas", "-Wno-unused-function",
        "-Wno-unused-variable", "-Wno-unused-parameter",
        "-Wno-volatile",
    ]
    if ubsan:
        cmd += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
    cmd += list(extra_flags) + [str(src), "-o", str(exe), "-lm"]
    r = subprocess.run(cmd, text=True, capture_output=True)
    if r.returncode != 0:
        return None, f"COMPILE_FAIL({tag}):\n{r.stderr}"
    return exe, ""


def measure_raw_smem_bytes(
    fn_src: str, tag: str, extra_sizeof: Sequence[str] = ()
) -> Tuple[Optional[int], Dict[str, int], str]:
    """Compile all __shared__ declarations inside `fn_src` with g++ and measure exact byte sizes."""
    body_l = fn_src.find("{")
    if body_l < 0:
        return None, {}, "missing function body"
    body = fn_src[body_l + 1 : fn_src.rfind("}")]
    decls: List[str] = []
    for m in re.finditer(r"\bconstexpr\s+[^;]+;", body):
        txt = m.group(0)
        if not re.search(r"\b(blockIdx|threadIdx|gridDim|blockDim)\b", txt):
            decls.append(txt)
    shared_vars: List[str] = []
    idx = 0
    while True:
        m = re.search(r"(?:\balignas\s*\([^)]*\)\s*)?\b__shared__\s+(?:\balignas\s*\([^)]*\)\s*)?", body[idx:])
        if not m:
            break
        start = idx + m.end()
        depth = 0
        j = start
        while j < len(body):
            ch = body[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            elif ch == ";" and depth == 0:
                break
            j += 1
        stmt = body[start : j + 1].strip()
        decls.append(stmt)
        tail = stmt.rsplit("}", 1)[-1] if "}" in stmt else stmt
        nm_m = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\])*\s*;\s*$", tail)
        if nm_m:
            shared_vars.append(nm_m.group(1))
        idx = j + 1
    if not shared_vars:
        return 0, {}, ""
    sum_expr = " + ".join(f"sizeof({v})" for v in shared_vars)
    extra_lines = [f'    std::printf("E:%s=%zu\\n", "{e}", size_t(sizeof({e})));' for e in extra_sizeof]
    cpp = (
        "#include <cstdint>\n#include <cstddef>\n#include <cstdio>\n"
        "struct alignas(16) uint4 { uint32_t x, y, z, w; };\n"
        "union U4Red128Smem { float f[128]; uint32_t u[128]; uint16_t u16[256]; };\n"
        "int main() {\n"
        + "\n".join("    " + d for d in decls) + "\n"
        f'    std::printf("TOT=%zu\\n", size_t({sum_expr}));\n'
        + "\n".join(extra_lines) + "\n"
        "    return 0;\n}\n"
    )
    exe, err = compile_cpp_bin(cpp, f"smem_{tag}", ubsan=False)
    if exe is None:
        return None, {}, err
    r = subprocess.run([str(exe)], text=True, capture_output=True, timeout=15)
    if r.returncode != 0:
        return None, {}, f"smem probe rc={r.returncode}: {r.stderr}"
    tot: Optional[int] = None
    extras: Dict[str, int] = {}
    for ln in r.stdout.strip().splitlines():
        if ln.startswith("TOT="):
            tot = int(ln.split("=", 1)[1])
        elif ln.startswith("E:") and "=" in ln:
            k, v = ln[2:].split("=", 1)
            extras[k] = int(v)
    return tot, extras, ""


def extract_fn_with_min_params(clean_src: str, name: str, min_params: int) -> Optional[str]:
    """Extract an overloaded function definition matching `name` with at least `min_params` parameters."""
    pat = re.compile(r"\b" + re.escape(name) + r"\s*\(")
    for m in pat.finditer(clean_src):
        lp = clean_src.find("(", m.end() - 1)
        rp = find_matching_delim(clean_src, lp, "(", ")")
        if rp < 0:
            continue
        j = rp + 1
        while j < len(clean_src) and clean_src[j].isspace():
            j += 1
        while j < len(clean_src):
            q = re.match(r"(?:const|noexcept)\b", clean_src[j:])
            if not q:
                break
            j += q.end()
            while j < len(clean_src) and clean_src[j].isspace():
                j += 1
        if j >= len(clean_src) or clean_src[j] != "{":
            continue
        params = split_top_level(clean_src[lp + 1 : rp], ",")
        if len(params) < min_params:
            continue
        rb = find_matching_delim(clean_src, j, "{", "}")
        # Walk backwards to start of declaration (after previous `;` or `}`)
        start = max(clean_src.rfind(";", 0, m.start()), clean_src.rfind("}", 0, m.start())) + 1
        return clean_src[start : rb + 1].strip()
    return None


# ============================================================================
# R1 + R2: Static Contract & Resource Audit
# ============================================================================
def audit_static_r1_r2(u4_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    # Raw (comment-stripped) preserves #if defined(__MUSA_ARCH__) for arch-guard checks
    raw_clean = strip_comments(u4_src)
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    host = strip_comments(preprocess_view(u4_src, MUSA_HOST_MACROS))

    # --- R1A: Legacy U3 locks untouched ---
    for leg_sym, rid in (
        (LEG_DP12_R2, "R1_LEG_DP12_MISSING"),
        (LEG_STREAM_R2, "R1_LEG_STREAM_MISSING"),
        (LEG_U3_GU, "R1_LEG_U3_GU_MISSING"),
        (LEG_U3_DN, "R1_LEG_U3_DN_MISSING"),
        (LEG_U3_LAUNCH, "R1_LEG_U3_LAUNCH_MISSING"),
    ):
        fn = extract_function_def(dev, leg_sym, required=False) or extract_function_def(host, leg_sym, required=False)
        if fn is None:
            errs.append((rid, f"legacy symbol `{leg_sym}` missing"))
        else:
            if leg_sym == LEG_U3_LAUNCH:
                for forbidden in (K_GU_SUBR4, K_DN_SUBR4, K_TRY_SUBR4):
                    if forbidden in fn:
                        errs.append(("R1_LEG_U3_LAUNCH_CONTAMINATED",
                                     f"legacy `{LEG_U3_LAUNCH}` must stay untouched (found `{forbidden}`)"))
            elif leg_sym in (LEG_U3_GU, LEG_U3_DN):
                if not re.search(r"\bconstexpr\s+int\s+kSubR\s*=\s*2\b", fn):
                    errs.append(("R1_LEG_U3_KSUBR_CHANGED", f"legacy `{leg_sym}` must keep kSubR = 2"))
                if leg_sym == LEG_U3_GU and not re.search(r"\bconstexpr\s+int\s+kHalfStride\s*=\s*4\s*\*\s*65\b", fn):
                    errs.append(("R1_LEG_U3_HALFSTRIDE_CHANGED", f"legacy `{leg_sym}` must keep kHalfStride = 4 * 65"))

    # --- R1B: Fail-closed env toggle HERD_MUSA_U3_MOE_R16_SUBR4 (default ON) ---
    env_fn = extract_function_def(host, K_ENV_FN, required=False) or extract_function_def(dev, K_ENV_FN, required=False)
    if env_fn is None:
        errs.append(("R1_ENV_FN_MISSING", f"{K_ENV_FN}() missing"))
    else:
        ws = re.sub(r"\s+", " ", env_fn)
        if not re.search(rf'\bgetenv\s*\(\s*"{re.escape(ENV_VAR)}"\s*\)', env_fn):
            errs.append(("R1_ENV_VAR_MISSING", f"{K_ENV_FN} missing getenv(\"{ENV_VAR}\")"))
        if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", env_fn):
            errs.append(("R1_ENV_ABORT_MISSING", f"{K_ENV_FN} missing fail-closed abort()"))
        if not (re.search(rf"(?:std::)?fprintf\s*\(\s*stderr[^;]*{re.escape(ENV_VAR)}", env_fn, re.S)
                or re.search(rf"(?:std::)?fputs\s*\([^;]*{re.escape(ENV_VAR)}[^;]*stderr", env_fn, re.S)):
            errs.append(("R1_ENV_STDERR_MISSING", f"{K_ENV_FN} stderr diagnostic must name {ENV_VAR}"))
        if not re.search(r"if\s*\(\s*!\s*v\b[^;{]*?\)\s*(?:\{\s*)?return\s+true\s*;", ws):
            errs.append(("R1_ENV_DEFAULT_ON_MISSING", f"{K_ENV_FN} must default true for unset/empty {ENV_VAR}"))
        if not re.search(r"==\s*'0'[^;]*return\s+false\s*;", ws):
            errs.append(("R1_ENV_ZERO_FALSE_MISSING", f"{K_ENV_FN} must return false for '0'"))

    # --- R2A: u3_dp12_u4_r4<int RowStride, bool HAS3> ---
    dp12_raw = extract_function_def(raw_clean, K_DP12_R4, required=False)
    dp12_dev = extract_function_def(dev, K_DP12_R4, required=False)
    if dp12_dev is None or dp12_raw is None:
        errs.append(("R2_DP12_R4_MISSING", f"{K_DP12_R4} missing"))
    else:
        tps = [nm for nm, _ in parse_template_params(dp12_dev)]
        if len(tps) < 2 or "RowStride" not in tps or "HAS3" not in tps:
            errs.append(("R2_DP12_R4_TPL", f"{K_DP12_R4} must declare template <int RowStride, bool HAS3>, got {tps}"))
        if MULTI_PLUSR_RE.search(dp12_dev) or MULTI_PLUSR_RE.search(dp12_raw):
            errs.append(("R2_DP12_R4_MULTI_PLUSR", f"{K_DP12_R4} contains forbidden multi-'+R' inline asm"))
        if SHFL_RE.search(dp12_dev) or re.search(r"\b(?:for|while)\s*\(", dp12_dev):
            errs.append(("R2_DP12_R4_SHFL_OR_LOOP", f"{K_DP12_R4} must be straight-line with 0 shfl/loops"))
        if find_local_stack_arrays(dp12_dev):
            errs.append(("R2_DP12_R4_LOCAL_ARRAY", f"{K_DP12_R4} declares local stack array"))
        # Verify single-operand "+R" pins on w0, w1, w2 inside __MUSA_ARCH__ guard and AFTER consumption
        if "__MUSA_ARCH__" not in dp12_raw:
            errs.append(("R2_DP12_R4_NO_ARCH_GUARD", f"{K_DP12_R4} '+R' pins must be guarded by #if defined(__MUSA_ARCH__)"))
        for wreg in ("w0", "w1", "w2"):
            if not re.search(rf'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\(\s*{wreg}\s*\)\s*\)', dp12_dev):
                errs.append(("R2_DP12_R4_MISSING_W_PIN", f"{K_DP12_R4} missing single-operand '+R'({wreg}) pin"))
        # Must NOT pin accumulators a0..a3 (Wave X36-C rule)
        for areg in ("a0", "a1", "a2", "a3"):
            if re.search(rf'"\+R"\s*\(\s*{areg}\s*\)', dp12_dev):
                errs.append(("R2_DP12_R4_ACC_PIN", f"{K_DP12_R4} must not pin accumulator {areg}"))
        # Verify w0 pinned after step 0, w1 after step 1, w2 after step 2
        p_w0_pin = dp12_dev.find('"+R"(w0)')
        p_w1_pin = dp12_dev.find('"+R"(w1)')
        p_w2_pin = dp12_dev.find('"+R"(w2)')
        p_off0 = dp12_dev.find("0x07070707")
        p_off6 = dp12_dev.rfind("0x07070707")
        if not (0 <= p_off0 < p_w0_pin < p_w1_pin < p_w2_pin < p_off6):
            errs.append(("R2_DP12_R4_PIN_ORDER", f"{K_DP12_R4} w0/w1/w2 pins must follow consumption order"))
        if 'asm volatile("" ::: "memory")' not in dp12_dev:
            errs.append(("R2_DP12_R4_NO_MEM_FENCE", f"{K_DP12_R4} missing mid-block memory fence"))

    # --- R2B: u3_stream128_u4_r4_lean<int RowStride, bool HAS3> ---
    st_raw = extract_function_def(raw_clean, K_STREAM_R4, required=False)
    st_dev = extract_function_def(dev, K_STREAM_R4, required=False)
    if st_dev is None or st_raw is None:
        errs.append(("R2_STREAM_R4_MISSING", f"{K_STREAM_R4} missing"))
    else:
        tps = [nm for nm, _ in parse_template_params(st_dev)]
        if len(tps) < 2 or "RowStride" not in tps or "HAS3" not in tps:
            errs.append(("R2_STREAM_R4_TPL", f"{K_STREAM_R4} missing RowStride/HAS3 template params: {tps}"))
        if MULTI_PLUSR_RE.search(st_dev) or MULTI_PLUSR_RE.search(st_raw):
            errs.append(("R2_STREAM_R4_MULTI_PLUSR", f"{K_STREAM_R4} contains forbidden multi-'+R' asm"))
        if "__ldg" not in st_raw or "__MUSA_ARCH__" not in st_raw:
            errs.append(("R2_STREAM_R4_NO_LDG_GUARD", f"{K_STREAM_R4} must use #if defined(__MUSA_ARCH__) __ldg"))
        # Straight-line 4 calls to u3_dp12_u4_r4 with DEFER_LOAD ordering:
        # load(wp) -> call#1 -> load(wp+stride) -> call#2 -> load(wp+2*stride) -> call#3 -> call#4
        dp_calls = [m.start() for m in re.finditer(r"\b" + re.escape(K_DP12_R4) + r"\s*<", st_dev)]
        if len(dp_calls) != 4:
            errs.append(("R2_STREAM_R4_CALL_COUNT", f"{K_STREAM_R4} expected 4 calls to {K_DP12_R4}, got {len(dp_calls)}"))
        else:
            # Must NOT eagerly load wp + stride BEFORE call#1 (DEFER_LOAD contract: 1 live uint4 at a time!)
            before_c0 = st_dev[: dp_calls[0]]
            between_01 = st_dev[dp_calls[0] : dp_calls[1]]
            between_12 = st_dev[dp_calls[1] : dp_calls[2]]
            if re.search(r"wp\s*\+\s*stride\b", before_c0):
                errs.append(("R2_STREAM_R4_EAGER_LOAD", f"{K_STREAM_R4} must DEFER_LOAD `wp + stride` until after call #1"))
            if not re.search(r"wp\s*\+\s*stride\b", between_01):
                errs.append(("R2_STREAM_R4_MISSING_DEFER_B", f"{K_STREAM_R4} must load `wp + stride` between call #1 and #2"))
            if not re.search(r"wp\s*\+\s*(?:stride\s*\*\s*2u?|2u?\s*\*\s*stride)", between_12):
                errs.append(("R2_STREAM_R4_MISSING_DEFER_A2", f"{K_STREAM_R4} must load `wp + stride * 2` between call #2 and #3"))
        if st_dev.count('asm volatile("" ::: "memory")') < 3:
            errs.append(("R2_STREAM_R4_FENCES", f"{K_STREAM_R4} expected >= 3 memory fences"))

    # --- R2C: Routed-ONLY U3 subr4 GU kernel ---
    gu_raw = extract_function_def(raw_clean, K_GU_SUBR4, required=False)
    gu_dev = extract_function_def(dev, K_GU_SUBR4, required=False)
    if gu_dev is None or gu_raw is None:
        errs.append(("R2_GU_SUBR4_MISSING", f"{K_GU_SUBR4} missing"))
    else:
        if "__launch_bounds__(256, 4)" not in gu_dev:
            errs.append(("R2_GU_SUBR4_LAUNCH_BOUNDS", f"{K_GU_SUBR4} must declare __launch_bounds__(256, 4)"))
        # Strictly Routed-ONLY (no HAS_SHARED, no sh_gate/sh_up/sh_h)
        tps = [nm for nm, _ in parse_template_params(gu_dev)]
        if "HAS_SHARED" in tps or "HAS_SHARED" in gu_dev:
            errs.append(("R2_GU_SUBR4_HAS_SHARED", f"{K_GU_SUBR4} must be Routed-ONLY (no HAS_SHARED)"))
        for bad_tok in ("sh_gate", "sh_up", "sh_h_buf", "is_sh", "sh_slots", "sp_u4"):
            if re.search(r"\b" + bad_tok + r"\b", gu_dev):
                errs.append(("R2_GU_SUBR4_SHARED_POLLUTED", f"{K_GU_SUBR4} must not contain Shared token `{bad_tok}`"))
        if SHFL_RE.search(gu_dev):
            errs.append(("R2_GU_SUBR4_SHFL", f"{K_GU_SUBR4} uses forbidden __shfl*"))
        if BALLOT_RE.search(gu_dev):
            errs.append(("R2_GU_SUBR4_BALLOT", f"{K_GU_SUBR4} uses forbidden __ballot/__all/__any"))
        if ATOMIC_RE.search(gu_dev):
            errs.append(("R2_GU_SUBR4_ATOMIC", f"{K_GU_SUBR4} uses forbidden atomic*"))
        if find_local_stack_arrays(gu_dev):
            errs.append(("R2_GU_SUBR4_LOCAL_ARRAY", f"{K_GU_SUBR4} declares local stack array(s)"))
        if MULTI_PLUSR_RE.search(gu_dev) or MULTI_PLUSR_RE.search(gu_raw):
            errs.append(("R2_GU_SUBR4_MULTI_PLUSR", f"{K_GU_SUBR4} contains forbidden multi-'+R' asm"))
        if not re.search(r"\bkSubR\s*=\s*4\b", gu_dev):
            errs.append(("R2_GU_SUBR4_KSUBR4", f"{K_GU_SUBR4} must define kSubR = 4"))
        if not re.search(r"static_assert\s*\([^;]*2240u?", gu_dev):
            errs.append(("R2_GU_SUBR4_SMEM_ASSERT", f"{K_GU_SUBR4} missing static_assert(... <= 2240u)"))
        if K_STREAM_R4 not in gu_dev or LEG_STREAM_R2 not in gu_dev:
            errs.append(("R2_GU_SUBR4_STREAM_HELPERS", f"{K_GU_SUBR4} must use both {LEG_STREAM_R2} (m_sub<=2) and {K_STREAM_R4} (m_sub in {{3,4}})"))
        # X32-A single-operand +R(tid) and +R(b32) pins
        if not re.search(r'"\+R"\s*\(\s*tid\s*\)', gu_dev) or not re.search(r'"\+R"\s*\(\s*b32\s*\)', gu_dev):
            errs.append(("R2_GU_SUBR4_LICM_PINS", f"{K_GU_SUBR4} missing single-operand '+R'(tid) and/or '+R'(b32) pins"))
        sm_b, sm_ex, sm_err = measure_raw_smem_bytes(gu_dev, "x41_u3_gu_subr4", ("sm.work.sx", "sm.work.sxs"))
        if sm_b is None:
            errs.append(("R2_GU_SUBR4_SMEM_PROBE_FAIL", sm_err))
        else:
            if sm_b > 2240:
                errs.append(("R2_GU_SUBR4_SMEM_OVER_2240", f"{K_GU_SUBR4} raw SMEM={sm_b} B > 2240 B"))
            if sm_ex.get("sm.work.sx", 0) < 528 * 4:
                errs.append(("R2_GU_SUBR4_SX528", f"{K_GU_SUBR4} sizeof(sm.work.sx)={sm_ex.get('sm.work.sx', 0)} < 2112 B (528 u32)"))
            if sm_ex.get("sm.work.sxs", 0) < 16 * 4:
                errs.append(("R2_GU_SUBR4_SXS16", f"{K_GU_SUBR4} sizeof(sm.work.sxs)={sm_ex.get('sm.work.sxs', 0)} < 64 B (16 u32)"))

    # --- R2D: Routed-ONLY U3 subr4 DOWN prequant kernel ---
    dn_raw = extract_function_def(raw_clean, K_DN_SUBR4, required=False)
    dn_dev = extract_function_def(dev, K_DN_SUBR4, required=False)
    if dn_dev is None or dn_raw is None:
        errs.append(("R2_DN_SUBR4_MISSING", f"{K_DN_SUBR4} missing"))
    else:
        if "__launch_bounds__(256, 4)" not in dn_dev:
            errs.append(("R2_DN_SUBR4_LAUNCH_BOUNDS", f"{K_DN_SUBR4} must declare __launch_bounds__(256, 4)"))
        tps = [nm for nm, _ in parse_template_params(dn_dev)]
        if "HAS_SHARED" in tps or "HAS_SHARED" in dn_dev:
            errs.append(("R2_DN_SUBR4_HAS_SHARED", f"{K_DN_SUBR4} must be Routed-ONLY (no HAS_SHARED)"))
        for bad_tok in ("sh_down", "sh_out", "sh_h_buf", "is_sh", "sh_slots", "u3_quant_h512_256t", "s_wmax", "s_wsum"):
            if re.search(r"\b" + bad_tok + r"\b", dn_dev):
                errs.append(("R2_DN_SUBR4_SHARED_OR_INLINEQ", f"{K_DN_SUBR4} must be Routed-ONLY & prequant-only (found `{bad_tok}`)"))
        if SHFL_RE.search(dn_dev):
            errs.append(("R2_DN_SUBR4_SHFL", f"{K_DN_SUBR4} uses forbidden __shfl*"))
        if BALLOT_RE.search(dn_dev):
            errs.append(("R2_DN_SUBR4_BALLOT", f"{K_DN_SUBR4} uses forbidden __ballot/__all/__any"))
        if ATOMIC_RE.search(dn_dev):
            errs.append(("R2_DN_SUBR4_ATOMIC", f"{K_DN_SUBR4} uses forbidden atomic*"))
        if find_local_stack_arrays(dn_dev):
            errs.append(("R2_DN_SUBR4_LOCAL_ARRAY", f"{K_DN_SUBR4} declares local stack array(s)"))
        if MULTI_PLUSR_RE.search(dn_dev) or MULTI_PLUSR_RE.search(dn_raw):
            errs.append(("R2_DN_SUBR4_MULTI_PLUSR", f"{K_DN_SUBR4} contains forbidden multi-'+R' asm"))
        if not re.search(r"\bkSubR\s*=\s*4\b", dn_dev):
            errs.append(("R2_DN_SUBR4_KSUBR4", f"{K_DN_SUBR4} must define kSubR = 4"))
        if not re.search(r"static_assert\s*\([^;]*2240u?", dn_dev):
            errs.append(("R2_DN_SUBR4_SMEM_ASSERT", f"{K_DN_SUBR4} missing static_assert(... <= 2240u)"))
        if not re.search(r'"\+R"\s*\(\s*tid\s*\)', dn_dev):
            errs.append(("R2_DN_SUBR4_TID_PIN", f"{K_DN_SUBR4} missing single-operand '+R'(tid) pin"))
        if K_STREAM_R4 not in dn_dev:
            errs.append(("R2_DN_SUBR4_STREAM_R4", f"{K_DN_SUBR4} must call {K_STREAM_R4}"))
        sm_b, sm_ex, sm_err = measure_raw_smem_bytes(dn_dev, "x41_u3_dn_subr4", ("sm.w.sh",))
        if sm_b is None:
            errs.append(("R2_DN_SUBR4_SMEM_PROBE_FAIL", sm_err))
        else:
            if sm_b > 2240:
                errs.append(("R2_DN_SUBR4_SMEM_OVER_2240", f"{K_DN_SUBR4} raw SMEM={sm_b} B > 2240 B"))
            if sm_ex.get("sm.w.sh", 0) < 520 * 4:
                errs.append(("R2_DN_SUBR4_SH520", f"{K_DN_SUBR4} sizeof(sm.w.sh)={sm_ex.get('sm.w.sh', 0)} < 2080 B (520 u32)"))

    # --- R4 static wiring check inside imma_u4_moe_decode ---
    try_fn = extract_function_def(host, K_TRY_SUBR4, required=False) or extract_function_def(dev, K_TRY_SUBR4, required=False)
    if try_fn is None:
        errs.append(("R4_TRY_FN_MISSING", f"{K_TRY_SUBR4} missing"))
    else:
        for tok, rid in (
            (K_ENV_FN, "R4_TRY_NO_ENV"),
            ("imma_musa_u3_down_prequant_enabled", "R4_TRY_NO_PREQ_ENV"),
            (K_GU_SUBR4, "R4_TRY_NO_GU_SUBR4"),
            (K_DN_SUBR4, "R4_TRY_NO_DN_SUBR4"),
            (K_U3_QUANT, "R4_TRY_NO_U3_QUANT"),
            (K_SH_GU_IMMA, "R4_TRY_NO_SH_GU_IMMA"),
            (K_U4_QUANT, "R4_TRY_NO_U4_QUANT"),
            (K_SH_DN_IMMA, "R4_TRY_NO_SH_DN_IMMA"),
            ("imma_moe_h_preq_scratch", "R4_TRY_NO_SCRATCH"),
        ):
            if tok not in try_fn:
                errs.append((rid, f"{K_TRY_SUBR4} missing `{tok}`"))
        if re.search(r"\bcudaMalloc\b", try_fn):
            errs.append(("R4_TRY_CUDAMALLOC", f"{K_TRY_SUBR4} must be capture-safe (0 cudaMalloc)"))

    moe_dec = extract_function_def(host, K_MOE_DECODE, required=False) or extract_function_def(dev, K_MOE_DECODE, required=False)
    if moe_dec is None:
        errs.append(("R4_MOE_DECODE_MISSING", f"{K_MOE_DECODE} missing"))
    else:
        u3_pos = moe_dec.find("if (use_u3_dedup)")
        if u3_pos < 0:
            errs.append(("R4_U3_DEDUP_BLOCK_MISSING", "if (use_u3_dedup) not found in imma_u4_moe_decode"))
        else:
            ob = moe_dec.find("{", u3_pos)
            cb = find_matching_delim(moe_dec, ob, "{", "}")
            blk = moe_dec[ob : cb + 1]
            p_try = blk.find(K_TRY_SUBR4)
            p_leg16 = blk.find(f"{LEG_U3_LAUNCH}<16>")
            if p_try < 0:
                errs.append(("R4_MOE_DECODE_NO_TRY_SUBR4", f"{K_MOE_DECODE} does not call {K_TRY_SUBR4} in use_u3_dedup"))
            if p_leg16 < 0:
                errs.append(("R4_MOE_DECODE_DROP_LEG16", f"{K_MOE_DECODE} dropped fallback {LEG_U3_LAUNCH}<16>"))
            if p_try >= 0 and p_leg16 >= 0 and not (p_try < p_leg16):
                errs.append(("R4_MOE_DECODE_WRONG_ORDER", f"{K_TRY_SUBR4} must be tried BEFORE {LEG_U3_LAUNCH}<16>"))
            for r_leg in ("<2>", "<4>", "<8>"):
                if f"{LEG_U3_LAUNCH}{r_leg}" not in blk:
                    errs.append(("R4_MOE_DECODE_DROP_LEG_RN", f"{K_MOE_DECODE} dropped {LEG_U3_LAUNCH}{r_leg}"))

    return errs


# ============================================================================
# R1B: Fail-Closed Subprocess Env CCT (HERD_MUSA_U3_MOE_R16_SUBR4)
# ============================================================================
ENV_CCT_TABLE: Tuple[Tuple[str, Optional[str], Optional[int]], ...] = (
    ("unset", None, 1),
    ("empty", "", 1),
    ("one", "1", 1),
    ("zero", "0", 0),
    ("bad_2", "2", None),
    ("bad_true", "true", None),
    ("bad_yes", "yes", None),
    ("bad_lead_sp", " 1", None),
    ("bad_trail_sp", "1 ", None),
    ("bad_01", "01", None),
    ("bad_neg1", "-1", None),
    ("bad_10", "10", None),
    ("bad_on", "on", None),
    ("bad_off", "off", None),
)


def run_env_cct(u4_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    host = strip_comments(preprocess_view(u4_src, MUSA_HOST_MACROS))
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    env_fn = extract_function_def(host, K_ENV_FN, required=False) or extract_function_def(dev, K_ENV_FN, required=False)
    if env_fn is None:
        return [("R1_ENV_FN_MISSING", f"{K_ENV_FN}() missing")]
    cpp = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n"
        + env_fn + "\n"
        f'int main() {{ std::printf("%d\\n", {K_ENV_FN}() ? 1 : 0); return 0; }}\n'
    )
    exe, cerr = compile_cpp_bin(cpp, "x41_u3_subr4_env_cct", ubsan=True)
    if exe is None:
        return [("R1_ENV_COMPILE_FAIL", cerr)]
    for label, val, exp in ENV_CCT_TABLE:
        env = dict(os.environ)
        env.pop(ENV_VAR, None)
        if val is not None:
            env[ENV_VAR] = val
        r = subprocess.run([str(exe)], env=env, text=True, capture_output=True, timeout=15)
        if exp is None:
            if r.returncode == 0:
                errs.append(("R1_ENV_NO_ABORT", f"[{label}] val={val!r} unexpectedly exited 0 (out={r.stdout!r})"))
            elif ENV_VAR not in r.stderr:
                errs.append(("R1_ENV_STDERR_NO_NAME", f"[{label}] stderr={r.stderr!r} missing {ENV_VAR}"))
        else:
            if r.returncode != 0 or r.stdout.strip() != str(exp):
                errs.append(("R1_ENV_WRONG_VAL", f"[{label}] val={val!r} exp={exp} rc={r.returncode} out={r.stdout!r} err={r.stderr!r}"))
    return errs


# ============================================================================
# Shared C++20 UBSan 256-Fiber + 0x5A SMEM Poison + 4 Adversarial Schedules +
# Collective 128-Lane IMMA + mprotect(PROT_NONE) Guard Pages Prelude
# ============================================================================
def rewrite_kernel_smem_to_arena(fn_src: str, arena_idx: int) -> Tuple[str, int]:
    """Rewrite __shared__ declarations inside a kernel into CtaRuntime's 0x5A-poisoned arena."""
    pre = re.sub(r"static_assert\s*\([^;]*\bsizeof\b[^;]*\)\s*;", "", fn_src)
    # Remove __launch_bounds__, __global__, __device__, __forceinline__, __restrict__
    pre = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", pre)
    pre = re.sub(r"asm\s+volatile\s*\([^;]*?\)\s*;", "", pre, flags=re.S)
    for kw in ("__global__", "__device__", "__forceinline__", "__restrict__"):
        pre = re.sub(r"\b" + kw + r"\b", "", pre)

    body_l = pre.find("{")
    if body_l < 0:
        return pre, arena_idx
    head = pre[: body_l + 1]
    body = pre[body_l + 1 :]
    out: List[str] = [head]
    idx = 0
    while True:
        m = re.search(r"(?:\balignas\s*\([^)]*\)\s*)?\b__shared__\s+(?:\balignas\s*\([^)]*\)\s*)?", body[idx:])
        if not m:
            out.append(body[idx:])
            break
        out.append(body[idx : idx + m.start()])
        start = idx + m.end()
        depth = 0
        j = start
        while j < len(body):
            ch = body[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            elif ch == ";" and depth == 0:
                break
            j += 1
        decl = body[start : j + 1].strip()
        slot_id = arena_idx
        arena_idx += 1
        # Case 1: anonymous union/struct `{ ... } name;`
        if "{" in decl:
            rb = decl.rfind("}")
            type_part = decl[: rb + 1]
            var_part = decl[rb + 1 : -1].strip()
            tname = f"_SmemTy_{slot_id}"
            out.append(f"using {tname} = {type_part}; auto& {var_part} = *g_cta.slot<{tname}>({slot_id});")
        else:
            # Case 2: `Type name[N];` or `Type name;`
            arr_m = re.match(r"^(.*?)\s+([A-Za-z_]\w*)\s*(\[[^\]]+\](?:\s*\[[^\]]+\])*)\s*;$", decl)
            if arr_m:
                base_t, vname, dims = arr_m.group(1).strip(), arr_m.group(2), arr_m.group(3)
                tname = f"_SmemArr_{slot_id}"
                out.append(f"struct {tname} {{ {base_t} a{dims}; }}; auto& {vname} = g_cta.slot<{tname}>({slot_id})->a;")
            else:
                sc_m = re.match(r"^(.*?)\s+([A-Za-z_]\w*)\s*;$", decl)
                if not sc_m:
                    raise ValueError(f"cannot rewrite __shared__ decl: {decl}")
                base_t, vname = sc_m.group(1).strip(), sc_m.group(2)
                out.append(f"auto& {vname} = *g_cta.slot<{base_t}>({slot_id});")
        idx = j + 1
    return "".join(out), arena_idx


ORACLE_PRELUDE = r'''
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <signal.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <type_traits>
#include <ucontext.h>
#include <unistd.h>
#include <vector>

using std::size_t;

struct alignas(8) uint2 { uint32_t x, y; };
struct alignas(8) float2 { float x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct alignas(16) float4 { float x, y, z, w; };
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return uint4{x, y, z, w}; }
static inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }

using __half = uint16_t;
static inline float __half2float(__half h) {
    const uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
    const uint32_t exp = (uint32_t(h) >> 10) & 0x1Fu;
    const uint32_t mant = uint32_t(h) & 0x3FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) bits = sign;
        else {
            int e = -14;
            uint32_t m = mant;
            while ((m & 0x400u) == 0u) { m <<= 1; --e; }
            m &= 0x3FFu;
            bits = sign | (uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}
static inline __half float_to_half(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = int((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return __half(sign);
    if (exp >= 31) return __half(sign | 0x7C00u);
    return __half(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

template <typename T> static inline T min(T a, T b) { return a < b ? a : b; }
template <typename T> static inline T max(T a, T b) { return a > b ? a : b; }
static inline int __float2int_rn(float x) { return int(::nearbyintf(x)); }
#define __expf(x) ::expf(x)
static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t acc) {
    uint32_t s = acc;
    s += ((a >>  0) & 0xFFu) * ((b >>  0) & 0xFFu);
    s += ((a >>  8) & 0xFFu) * ((b >>  8) & 0xFFu);
    s += ((a >> 16) & 0xFFu) * ((b >> 16) & 0xFFu);
    s += ((a >> 24) & 0xFFu) * ((b >> 24) & 0xFFu);
    return s;
}
template <typename T> static inline T __ldg(const T* p) { return *p; }

namespace herd { namespace musa_math {
static inline float sigmoidf_fast(float x) { return 1.0f / (1.0f + ::expf(-x)); }
} }

struct dim3 { unsigned x, y, z; dim3(unsigned x_=1, unsigned y_=1, unsigned z_=1): x(x_), y(y_), z(z_) {} };
static dim3 blockIdx{0, 0, 0};
static dim3 threadIdx{0, 0, 0};

// 0x5A-poisoned per-CTA SMEM arena (u8=90 != 128, u32=0x5A5A5A5A, f32=+1.5365e16f)
struct CtaArena {
    static constexpr int kMaxSlots = 64;
    static constexpr size_t kBytes = 32768u;
    alignas(64) uint8_t buf[kBytes];
    size_t off[kMaxSlots];
    size_t cursor = 0;
    void reset_poison() {
        std::memset(buf, 0x5A, kBytes);
        for (int i = 0; i < kMaxSlots; ++i) off[i] = size_t(-1);
        cursor = 0;
    }
    template <typename T>
    T* slot(int id) {
        if (id < 0 || id >= kMaxSlots) std::abort();
        if (off[id] == size_t(-1)) {
            const size_t al = alignof(T) < 16u ? 16u : alignof(T);
            cursor = (cursor + al - 1u) & ~(al - 1u);
            if (cursor + sizeof(T) > kBytes) std::abort();
            off[id] = cursor;
            cursor += sizeof(T);
        }
        return reinterpret_cast<T*>(buf + off[id]);
    }
};
static CtaArena g_cta;

// Cooperative 256-fiber ucontext scheduler with 4 adversarial schedules & collective 128-lane IMMA
static constexpr int kMaxFib = 256;
static constexpr size_t kStackSz = 128u * 1024u;
struct Fiber { ucontext_t ctx; char* stack = nullptr; int state = 0; }; // 0=ready, 1=barrier, 2=done, 3=imma
static Fiber g_fib[kMaxFib];
static ucontext_t g_sched;
static std::function<void()> g_kfn;
static int g_cur = 0;
static int g_nthr = 256;
static bool g_stacks = false;

static uint32_t g_imma_a[128], g_imma_b[128];
static int32_t* g_imma_out[128];
static int32_t g_imma_acc_in[128];

static void ensure_stacks() {
    if (g_stacks) return;
    for (int i = 0; i < kMaxFib; ++i) {
        void* p = mmap(nullptr, kStackSz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) std::abort();
        g_fib[i].stack = static_cast<char*>(p);
    }
    g_stacks = true;
}
static void fib_trampoline() {
    const int lane = g_cur;
    g_kfn();
    g_fib[lane].state = 2;
    swapcontext(&g_fib[lane].ctx, &g_sched);
    std::abort();
}
static inline void __syncthreads() {
    const int lane = g_cur;
    g_fib[lane].state = 1;
    swapcontext(&g_fib[lane].ctx, &g_sched);
}
static void exec_imma_m16n8k16() {
    for (int r16 = 0; r16 < 16; ++r16) {
        for (int c8 = 0; c8 < 8; ++c8) {
            uint32_t dot = 0u;
            for (int k4 = 0; k4 < 4; ++k4) {
                const uint32_t aw = g_imma_a[(r16 << 2) | k4];
                const uint32_t bw = g_imma_b[(c8  << 2) | k4];
                dot += ((aw >>  0) & 0xFFu) * ((bw >>  0) & 0xFFu);
                dot += ((aw >>  8) & 0xFFu) * ((bw >>  8) & 0xFFu);
                dot += ((aw >> 16) & 0xFFu) * ((bw >> 16) & 0xFFu);
                dot += ((aw >> 24) & 0xFFu) * ((bw >> 24) & 0xFFu);
            }
            const int out_lane = (r16 << 3) | c8;
            *g_imma_out[out_lane] = int32_t(uint32_t(g_imma_acc_in[out_lane]) + dot);
        }
    }
}
static inline void __musa_imma_m16n8k16_mma(int32_t* d, const int32_t* a, const int32_t* b, const int32_t* c,
                                            int, int, int, bool, int, int) {
    const int lane = g_cur;
    g_imma_a[lane] = uint32_t(*a);
    g_imma_b[lane] = uint32_t(*b);
    g_imma_acc_in[lane] = *c;
    g_imma_out[lane] = d;
    g_fib[lane].state = 3;
    swapcontext(&g_fib[lane].ctx, &g_sched);
}

enum SchedMode { SCHED_FWD = 0, SCHED_REV = 1, SCHED_PRIME = 2, SCHED_WARP_REV = 3 };

static void run_cta(int nthr, SchedMode sched, std::function<void()> fn) {
    ensure_stacks();
    g_cta.reset_poison();
    g_nthr = nthr;
    g_kfn = std::move(fn);
    std::vector<int> order(static_cast<size_t>(nthr));
    if (sched == SCHED_FWD) {
        for (int i = 0; i < nthr; ++i) order[size_t(i)] = i;
    } else if (sched == SCHED_REV) {
        for (int i = 0; i < nthr; ++i) order[size_t(i)] = nthr - 1 - i;
    } else if (sched == SCHED_PRIME) {
        for (int i = 0; i < nthr; ++i) order[size_t(i)] = (i * 137 + 19) & (nthr - 1);
    } else {
        const int nwarps = nthr / 32;
        int k = 0;
        for (int w = nwarps - 1; w >= 0; --w)
            for (int l = 31; l >= 0; --l) order[size_t(k++)] = w * 32 + l;
    }
    for (int i = 0; i < nthr; ++i) {
        getcontext(&g_fib[i].ctx);
        g_fib[i].ctx.uc_stack.ss_sp = g_fib[i].stack;
        g_fib[i].ctx.uc_stack.ss_size = kStackSz;
        g_fib[i].ctx.uc_link = nullptr;
        makecontext(&g_fib[i].ctx, fib_trampoline, 0);
        g_fib[i].state = 0;
    }
    while (true) {
        int n_done = 0, n_bar = 0, n_imma = 0;
        for (int idx = 0; idx < nthr; ++idx) {
            const int lane = order[size_t(idx)];
            if (g_fib[lane].state == 0) {
                g_cur = lane;
                threadIdx = dim3(unsigned(lane), 0, 0);
                swapcontext(&g_sched, &g_fib[lane].ctx);
            }
            if (g_fib[lane].state == 2) ++n_done;
            else if (g_fib[lane].state == 1) ++n_bar;
            else if (g_fib[lane].state == 3) ++n_imma;
        }
        if (n_done == nthr) break;
        if (n_bar == nthr) {
            for (int i = 0; i < nthr; ++i) g_fib[i].state = 0;
            continue;
        }
        if (n_imma == nthr && nthr == 128) {
            exec_imma_m16n8k16();
            for (int i = 0; i < nthr; ++i) g_fib[i].state = 0;
            continue;
        }
        std::ostringstream os;
        os << "BARRIER_DIVERGENCE_DEADLOCK(nthr=" << nthr << " done=" << n_done
           << " bar=" << n_bar << " imma=" << n_imma << " bx=" << blockIdx.x << " by=" << blockIdx.y << ")";
        throw std::runtime_error(os.str());
    }
}

// GuardedBuf with both leading and trailing PROT_NONE pages (aligned to exact tail for strict OOB catch)
struct GuardedBuf {
    void* base = nullptr;
    size_t map_len = 0;
    uint8_t* ptr = nullptr;
    size_t req_bytes = 0;
    GuardedBuf() = default;
    ~GuardedBuf() { release(); }
    GuardedBuf(const GuardedBuf&) = delete;
    GuardedBuf& operator=(const GuardedBuf&) = delete;
    void release() {
        if (base) { munmap(base, map_len); base = nullptr; ptr = nullptr; map_len = 0; req_bytes = 0; }
    }
    void alloc(size_t bytes, bool align_tail = true) {
        release();
        const size_t pg = size_t(sysconf(_SC_PAGESIZE));
        const size_t data_pages = (bytes + pg - 1u) / pg;
        const size_t body = (data_pages == 0 ? 1u : data_pages) * pg;
        map_len = body + 2u * pg;
        void* p = mmap(nullptr, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) std::abort();
        if (mprotect(p, pg, PROT_NONE) != 0) std::abort();
        if (mprotect(static_cast<uint8_t*>(p) + pg + body, pg, PROT_NONE) != 0) std::abort();
        base = p;
        req_bytes = bytes;
        if (align_tail) {
            size_t rounded = (bytes + 15u) & ~size_t(15u);
            if (rounded > body) rounded = body;
            ptr = static_cast<uint8_t*>(p) + pg + (body - rounded);
        } else {
            ptr = static_cast<uint8_t*>(p) + pg;
        }
    }
    template <typename T> T* as() { return reinterpret_cast<T*>(ptr); }
    template <typename T> const T* as() const { return reinterpret_cast<const T*>(ptr); }
};

static bool eq_f32_bits(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}
static uint32_t rng32(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
static float rng_f(uint32_t& s) { return float(int32_t(rng32(s) & 0xFFFFu) - 32768) / 16384.0f; }

static void verify_prot_none_witness() {
    GuardedBuf g;
    g.alloc(256, true);
    pid_t pid = fork();
    if (pid == 0) {
        volatile uint8_t v = g.ptr[256];
        (void)v;
        _exit(0);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    if (!(WIFSIGNALED(st) && WTERMSIG(st) == SIGSEGV))
        throw std::runtime_error("POSITIVE_PROT_NONE_READ_WITNESS_FAILED");
}

// Pack 256 3-bit codes u[0..255] in [0..7] into 6 uint4s (24 uint32s) matching u3_dp12_u4_r2 bit layout
static uint32_t pack_u3_group256_exact(const uint8_t u[256], uint16_t fp16_sc, uint4 out_g[6]) {
    uint32_t wsum = 0u;
    for (int i = 0; i < 256; ++i) wsum += uint32_t(u[i] & 7u);
    uint32_t words[24];
    std::memset(words, 0, sizeof(words));
    for (int seg = 0; seg < 2; ++seg) {
        for (int blk = 0; blk < 4; ++blk) {
            const int base_elem = (seg * 32 + blk * 8) * 4; // 32 elems across 8 u32s
            uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
            for (int lane = 0; lane < 4; ++lane) {
                uint32_t c[8];
                for (int t = 0; t < 8; ++t) c[t] = uint32_t(u[base_elem + t * 4 + lane] & 7u);
                const uint32_t b0 = (c[0] & 7u) | ((c[1] & 7u) << 3) | ((c[2] & 3u) << 6);
                const uint32_t b1 = ((c[2] >> 2) & 1u) | ((c[3] & 7u) << 1) | ((c[4] & 7u) << 4) | ((c[5] & 1u) << 7);
                const uint32_t b2 = ((c[5] >> 1) & 3u) | ((c[6] & 7u) << 2) | ((c[7] & 7u) << 5);
                w0 |= b0 << (lane * 8);
                w1 |= b1 << (lane * 8);
                w2 |= b2 << (lane * 8);
            }
            const int wi = seg * 12 + blk * 3;
            words[wi + 0] = w0;
            words[wi + 1] = w1;
            words[wi + 2] = w2;
        }
    }
    for (int s = 0; s < 6; ++s) {
        out_g[s] = make_uint4(words[s * 4 + 0], words[s * 4 + 1], words[s * 4 + 2], words[s * 4 + 3]);
    }
    return uint32_t(fp16_sc) | (wsum << 16);
}

static void pack_contig64_u4_exact(const std::vector<uint8_t>& q, int n_out, int n_in,
                                   std::vector<uint8_t>& dst, std::vector<uint32_t>& wsums) {
    const int nb64 = n_out / 64;
    const int k128 = n_in / 128;
    dst.assign(size_t(n_out) * size_t(n_in) / 2u, 0u);
    wsums.assign(size_t(n_out), 0u);
    auto* wu4 = reinterpret_cast<uint4*>(dst.data());
    for (int r = 0; r < n_out; ++r) {
        uint32_t s = 0u;
        for (int k = 0; k < n_in; ++k) s += uint32_t(q[size_t(r) * size_t(n_in) + size_t(k)] & 15u);
        wsums[size_t(r)] = s;
    }
    for (int b64 = 0; b64 < nb64; ++b64) {
        for (int kt = 0; kt < k128; ++kt) {
            for (int sub = 0; sub < 4; ++sub) {
                for (int lane = 0; lane < 64; ++lane) {
                    const int r = b64 * 64 + sub * 16 + (lane >> 2);
                    const int k4 = lane & 3;
                    uint32_t ww[4] = {0, 0, 0, 0};
                    for (int p = 0; p < 4; ++p) {
                        uint32_t w = 0u;
                        const int ke = kt * 128 + (p * 8 + k4) * 4;
                        const int ko = kt * 128 + (p * 8 + 4 + k4) * 4;
                        for (int b = 0; b < 4; ++b) {
                            const uint32_t lo = uint32_t(q[size_t(r) * size_t(n_in) + size_t(ke + b)] & 15u);
                            const uint32_t hi = uint32_t(q[size_t(r) * size_t(n_in) + size_t(ko + b)] & 15u);
                            w |= (lo | (hi << 4)) << (b * 8);
                        }
                        ww[p] = w;
                    }
                    wu4[(size_t(b64) * size_t(k128) + size_t(kt)) * 256u + size_t(sub) * 64u + size_t(lane)] =
                        make_uint4(ww[0], ww[1], ww[2], ww[3]);
                }
            }
        }
    }
}
'''


# ============================================================================
# R3a: Live-Extracted 256-Fiber 0-ULP Oracle for U3 subr4 GU + DOWN + helpers
# ============================================================================
def build_and_run_r3a_oracle(u4_src: str, tag: str = "x41_r3a") -> Tuple[bool, str]:
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    # Extract required helpers + legacy + new kernels
    needed = [
        "u4_block_max_128_smem",
        "u4_block_sum_128_smem",
        "u4_pack4_u8",
        "u3_gu_half_sum",
        LEG_DP12_R2,
        LEG_STREAM_R2,
        K_DP12_R4,
        K_STREAM_R4,
        K_U3_QUANT,
        LEG_U3_GU,
        LEG_U3_DN,
        K_GU_SUBR4,
        K_DN_SUBR4,
    ]
    defs: Dict[str, str] = {}
    for nm in needed:
        fn = extract_function_def(dev, nm, required=False)
        if fn is None:
            return False, f"MISSING_SYMBOL:{nm}"
        defs[nm] = fn
    # Optional helper u4_r16_pack_get32 (if new kernels use it)
    opt_helpers = ["u4_r16_pack_get32", "u4_r16_pack_put", "u4_r16_pack_get16", "u3_quant_h512_256t"]
    for nm in opt_helpers:
        fn = extract_function_def(dev, nm, required=False)
        if fn is not None:
            defs[nm] = fn

    # Include U4Red128Smem struct
    u4red_def = "union U4Red128Smem { float f[128]; uint32_t u[128]; uint16_t u16[256]; };"

    # Rewrite all extracted functions to host C++ with 0x5A arena
    aid = 0
    rewritten: List[str] = [u4red_def]
    emit_order = (
        ["u4_block_max_128_smem", "u4_block_sum_128_smem", "u4_pack4_u8"]
        + [h for h in opt_helpers if h in defs]
        + ["u3_gu_half_sum", LEG_DP12_R2, LEG_STREAM_R2, K_DP12_R4, K_STREAM_R4,
           K_U3_QUANT, LEG_U3_GU, LEG_U3_DN, K_GU_SUBR4, K_DN_SUBR4]
    )
    for nm in emit_order:
        rw, aid = rewrite_kernel_smem_to_arena(defs[nm], aid)
        rewritten.append(rw)

    # Also emit an instrumented copy of K_STREAM_R4 to prove dynamic DEFER_LOAD ordering!
    # We replace __ldg(p) / *p in K_STREAM_R4 and track load timestamps vs dp12 timestamps.
    gu_new_call = build_call_expr(
        defs[K_GU_SUBR4], K_GU_SUBR4, {},
        {
            "d_slots_layer": "slots.data()",
            "d_ids": "d_ids_g.as<int32_t>()",
            "x_u32": "x_u32_g.as<uint32_t>()",
            "x_scales": "x_sc_g.as<float>()",
            "x_sums": "x_su_g.as<uint32_t>()",
            "h_buf": "h_got_g.as<float>()",
            "gate_off": "gate_off",
            "up_off": "up_off",
            "gu_meta_off": "gu_meta_off",
            "n": "n",
            "rr": "rr",
            "clamp_limit": "tc.clamp_lim",
        },
        aliases={"gu_meta_off": ("gu_meta_off", "gu_scales_off")},
    )
    dn_new_call = build_call_expr(
        defs[K_DN_SUBR4], K_DN_SUBR4, {},
        {
            "d_slots_layer": "slots.data()",
            "d_ids": "d_ids_g.as<int32_t>()",
            "h_buf": "h_got_g.as<float>()",
            "d_buf": "d_got_g.as<float>()",
            "down_off": "uint32_t(down_off)",
            "d_meta_off": "uint32_t(d_meta_off)",
            "n_embd": "kNEmbd",
            "n": "n",
            "rr": "rr",
            "h_u32_preq": "h_u32_g.as<uint32_t>()",
            "h_sc_preq": "h_sc_g.as<float>()",
            "h_shs_preq": "h_shs_g.as<uint32_t>()",
        },
        aliases={
            "d_meta_off": ("d_meta_off", "d_scales_off"),
            "h_u32_preq": ("h_u32_preq", "h_u32"),
            "h_sc_preq": ("h_sc_preq", "h_sc"),
            "h_shs_preq": ("h_shs_preq", "h_shs"),
        },
    )

    # Check template params of K_STREAM_R4 (2 params or 3 with default)
    st_call_r4_t = build_call_expr(
        defs[K_STREAM_R4], K_STREAM_R4,
        {"RowStride": "132", "HAS3": "true"},
        {"wp": "wp", "stride": "128u", "sx": "sx.data()", "xoff": "0",
         "a0": "a0", "a1": "a1", "a2": "a2", "a3": "a3"},
    )
    st_call_r4_f = build_call_expr(
        defs[K_STREAM_R4], K_STREAM_R4,
        {"RowStride": "130", "HAS3": "false"},
        {"wp": "wp", "stride": "128u", "sx": "sx_guard_ptr", "xoff": "0",
         "a0": "a0", "a1": "a1", "a2": "a2", "a3": "a3"},
    )

    driver = f'''
static void test_u3_stream_r4_scalar_and_guard() {{
    // Independent 3-bit unpacking scalar oracle + GuardedBuf proving HAS3=false never reads row 3!
    uint32_t rng = 0x51A14123u;
    uint8_t u[256];
    for (int i = 0; i < 256; ++i) u[i] = uint8_t(rng32(rng) & 7u);
    uint4 g[6];
    pack_u3_group256_exact(u, float_to_half(0.25f), g);
    std::vector<uint4> wbuf(6u * 128u, make_uint4(0, 0, 0, 0));
    for (int s = 0; s < 6; ++s) wbuf[size_t(s) * 128u] = g[s];

    // Case 1: RowStride=132, HAS3=true (4 rows, seg=0 -> first 128 elems = 32 u32s)
    {{
        std::vector<uint32_t> sx(4u * 132u, 0x5A5A5A5Au);
        uint32_t exp[4] = {{0, 0, 0, 0}};
        for (int r = 0; r < 4; ++r) {{
            for (int w = 0; w < 32; ++w) {{
                uint32_t b0 = (r == 0) ? 255u : (r == 1 ? 0u : (rng32(rng) & 255u));
                uint32_t b1 = (r == 0) ? 255u : (r == 1 ? 0u : (rng32(rng) & 255u));
                uint32_t b2 = (r == 0) ? 255u : (r == 1 ? 0u : (rng32(rng) & 255u));
                uint32_t b3 = (r == 0) ? 255u : (r == 1 ? 0u : (rng32(rng) & 255u));
                sx[size_t(r) * 132u + size_t(w)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                exp[r] += u[w * 4 + 0] * b0 + u[w * 4 + 1] * b1 + u[w * 4 + 2] * b2 + u[w * 4 + 3] * b3;
            }}
        }}
        uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        const uint4* wp = wbuf.data();
        {st_call_r4_t};
        if (a0 != exp[0] || a1 != exp[1] || a2 != exp[2] || a3 != exp[3]) {{
            std::ostringstream os;
            os << "R3_STREAM_R4_HAS3_T_MISMATCH got=(" << a0 << "," << a1 << "," << a2 << "," << a3
               << ") exp=(" << exp[0] << "," << exp[1] << "," << exp[2] << "," << exp[3] << ")";
            throw std::runtime_error(os.str());
        }}
    }}

    // Case 2: RowStride=130, HAS3=false -> allocate EXACTLY 3*130 u32s ending right at PROT_NONE!
    // Reading row 3 triggers hardware SIGSEGV!
    {{
        GuardedBuf sxg;
        sxg.alloc(3u * 130u * sizeof(uint32_t), true);
        uint32_t* sx_guard_ptr = sxg.as<uint32_t>();
        uint32_t exp[3] = {{0, 0, 0}};
        for (int r = 0; r < 3; ++r) {{
            for (int w = 0; w < 32; ++w) {{
                uint32_t b0 = rng32(rng) & 255u, b1 = rng32(rng) & 255u;
                uint32_t b2 = rng32(rng) & 255u, b3 = rng32(rng) & 255u;
                sx_guard_ptr[size_t(r) * 130u + size_t(w)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                exp[r] += u[w * 4 + 0] * b0 + u[w * 4 + 1] * b1 + u[w * 4 + 2] * b2 + u[w * 4 + 3] * b3;
            }}
        }}
        uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0xDEADBEEFu;
        const uint4* wp = wbuf.data();
        {st_call_r4_f};
        if (a0 != exp[0] || a1 != exp[1] || a2 != exp[2] || a3 != 0xDEADBEEFu) {{
            throw std::runtime_error("R3_STREAM_R4_HAS3_F_MISMATCH_OR_CLOBBERED_A3");
        }}
    }}
}}

struct U3Case {{
    const char* name;
    int n;
    int pattern; // 0=cnt_spectrum(1..16), 1=seg0_only_x, 2=seg1_only_x, 3=extreme_0xFF_0x00, 4=neg_null_dup, 5=cnt_exact_3_7_15
    float clamp_lim;
    SchedMode sched;
    uint32_t seed;
}};

static void build_ids(std::vector<int32_t>& ids, int n, int pattern, int& null_eid, uint32_t& rng) {{
    const int rr = n * 8;
    ids.assign(size_t(rr), -1);
    null_eid = -1;
    if (pattern == 0) {{
        // Full cnt spectrum across m_sub=1,2,3,4 and off=0,4,8,12 (cnt=1,2,3,4,5,6,7,8,12,16)
        const int target_cnts[8] = {{1, 2, 3, 4, 5, 6, 7, 8}};
        int next_eid = 100;
        for (int t = 0; t < n; ++t) {{
            for (int s = 0; s < 8; ++s) {{
                if (s == 0 && t < n) {{
                    ids[size_t(t * 8 + s)] = 10; // cnt = n (9, 13, or 16 -> exercises off=0,4,8,12 & dst_hi!)
                }} else if (s == 1 && t < std::min(n, 12)) {{
                    ids[size_t(t * 8 + s)] = 11; // cnt = 12 (or 9 -> exact 3 chunks or 2+1)
                }} else if (s >= 2 && t < target_cnts[s]) {{
                    ids[size_t(t * 8 + s)] = 20 + s; // cnt = 3,4,5,6,7,8
                }} else {{
                    ids[size_t(t * 8 + s)] = (next_eid++) % 256; // cnt = 1
                }}
            }}
        }}
    }} else if (pattern == 5) {{
        // Adversarial m_sub=3 boundary: cnt=3, cnt=7 (4+3), cnt=11 (4+4+3), cnt=15 (4+4+4+3), cnt=1, cnt=2, cnt=4
        int next_eid = 120;
        const int c3s[5] = {{3, 7, 11, 15, 2}};
        for (int t = 0; t < n; ++t) {{
            for (int s = 0; s < 8; ++s) {{
                if (s < 5 && t < std::min(n, c3s[s])) ids[size_t(t * 8 + s)] = 40 + s;
                else if (s == 5 && t < 4) ids[size_t(t * 8 + s)] = 45;
                else ids[size_t(t * 8 + s)] = (next_eid++) % 256;
            }}
        }}
    }} else if (pattern == 4) {{
        // Null expert slot, negative eid, duplicate eid within same token, mixed cnt=3..6
        for (int i = 0; i < rr; ++i) ids[size_t(i)] = int32_t((i * 7 + 3) % 48);
        null_eid = 5;
        ids[0] = 5; ids[8] = 5; ids[16] = 5;
        ids[1] = 9; ids[2] = 9; ids[9] = 9; ids[17] = 9; // dup within token 0!
        ids[size_t(3 * 8 + 7)] = -1;
        ids[size_t(rr - 1)] = -1;
    }} else {{
        // Patterns 1,2,3: heavy multi-token overlap cnt=3,4,7,n to stress seg=0/1 sxs & 0xFF/0x00 extremes
        for (int t = 0; t < n; ++t) {{
            ids[size_t(t * 8 + 0)] = 0;                      // cnt = n
            ids[size_t(t * 8 + 1)] = (t < 3) ? 1 : 50 + t;   // cnt = 3 (m_sub = 3!)
            ids[size_t(t * 8 + 2)] = (t < 4) ? 2 : 80 + t;   // cnt = 4 (m_sub = 4!)
            ids[size_t(t * 8 + 3)] = (t < 7) ? 3 : 110 + t;  // cnt = 7 (4 + 3!)
            for (int s = 4; s < 8; ++s) ids[size_t(t * 8 + s)] = int32_t(rng32(rng) % 32u) + 140;
        }}
    }}
}}

static void run_u3_e2e_case(const U3Case& tc) {{
    constexpr int kNIn = 2048;
    constexpr int kNFF = 512;
    constexpr int kNEmbd = 128; // 1 CTA in X = 2 x b64 = 128 rows (exact kernel tile)
    const int n = tc.n;
    const int rr = n * 8;
    const int E = 256;
    uint32_t rng = tc.seed;

    std::vector<int32_t> ids;
    int null_eid = -1;
    build_ids(ids, n, tc.pattern, null_eid, rng);

    GuardedBuf d_ids_g;
    d_ids_g.alloc(size_t(rr) * sizeof(int32_t), true);
    std::memcpy(d_ids_g.as<int32_t>(), ids.data(), size_t(rr) * sizeof(int32_t));

    // Build 4 distinct U3 expert slabs (exact packed layout for gate, up, down)
    constexpr int kSlabs = 4;
    const size_t gu_code_b = (size_t(kNFF) * kNIn * 3u) >> 3;
    const size_t gu_meta_off = (gu_code_b + 15u) & ~size_t(15u);
    const size_t gu_meta_b = size_t(kNFF) * size_t(kNIn / 256) * sizeof(uint32_t);
    const size_t gu_mat_b = ((gu_meta_off + gu_meta_b) + 255u) & ~size_t(255u);
    const size_t d_code_b = (size_t(kNEmbd) * kNFF * 3u) >> 3;
    const size_t d_meta_off = (d_code_b + 15u) & ~size_t(15u);
    const size_t d_meta_b = size_t(kNEmbd) * size_t(kNFF / 256) * sizeof(uint32_t);
    const size_t d_mat_b = ((d_meta_off + d_meta_b) + 255u) & ~size_t(255u);
    const size_t gate_off = 0u;
    const size_t up_off = gu_mat_b;
    const size_t down_off = 2u * gu_mat_b;
    const size_t slab_b = down_off + d_mat_b;

    std::vector<std::vector<uint8_t>> slabs(kSlabs);
    auto fill_u3_gu = [&](uint8_t* dst, uint32_t& r) {{
        auto* wu4 = reinterpret_cast<uint4*>(dst);
        auto* meta = reinterpret_cast<uint32_t*>(dst + gu_meta_off);
        uint8_t u[256];
        for (int row = 0; row < kNFF; ++row) {{
            const int b32 = row >> 5, rr32 = row & 31;
            for (int half = 0; half < 2; ++half) {{
                for (int k4 = 0; k4 < 4; ++k4) {{
                    for (int i = 0; i < 256; ++i) u[i] = uint8_t(rng32(r) & 7u);
                    if (tc.pattern == 3 && (row & 3) == 0) std::memset(u, 7, 256);
                    if (tc.pattern == 3 && (row & 3) == 1) std::memset(u, 0, 256);
                    uint4 g[6];
                    const float sc = (tc.pattern == 3 && (row & 7) == 2) ? 0.0f : (0.01f + 0.03f * std::fabs(rng_f(r)));
                    const uint32_t m = pack_u3_group256_exact(u, float_to_half(sc), g);
                    const int l128 = (rr32 << 2) | k4;
                    const int tid = (half << 7) | l128;
                    const size_t base = size_t(b32) * 12u * 128u + size_t(half * 6) * 128u + size_t(l128);
                    for (int s = 0; s < 6; ++s) wu4[base + size_t(s) * 128u] = g[s];
                    meta[size_t(b32) * 256u + size_t(tid)] = m;
                }}
            }}
        }}
    }};
    auto fill_u3_dn = [&](uint8_t* dst, uint32_t& r) {{
        auto* wu4 = reinterpret_cast<uint4*>(dst);
        auto* meta = reinterpret_cast<uint32_t*>(dst + d_meta_off);
        uint8_t u[256];
        for (int row = 0; row < kNEmbd; ++row) {{
            const int b64 = row >> 6, rr64 = row & 63;
            for (int k2 = 0; k2 < 2; ++k2) {{
                for (int i = 0; i < 256; ++i) u[i] = uint8_t(rng32(r) & 7u);
                uint4 g[6];
                const float sc = 0.01f + 0.025f * std::fabs(rng_f(r));
                const uint32_t m = pack_u3_group256_exact(u, float_to_half(sc), g);
                const int l128 = (rr64 << 1) | k2;
                const size_t base = size_t(b64) * 6u * 128u + size_t(l128);
                for (int s = 0; s < 6; ++s) wu4[base + size_t(s) * 128u] = g[s];
                meta[size_t(b64) * 128u + size_t(l128)] = m;
            }}
        }}
    }};
    for (int s = 0; s < kSlabs; ++s) {{
        slabs[size_t(s)].assign(slab_b, 0u);
        fill_u3_gu(slabs[size_t(s)].data() + gate_off, rng);
        fill_u3_gu(slabs[size_t(s)].data() + up_off, rng);
        fill_u3_dn(slabs[size_t(s)].data() + down_off, rng);
    }}
    std::vector<const void*> slots(size_t(E), nullptr);
    for (int e = 0; e < E; ++e) slots[size_t(e)] = slabs[size_t(e % kSlabs)].data();
    if (null_eid >= 0) slots[size_t(null_eid)] = nullptr;

    // Input activations tightly bounded by PROT_NONE guard pages!
    GuardedBuf x_u32_g, x_sc_g, x_su_g;
    x_u32_g.alloc(size_t(n) * 512u * sizeof(uint32_t), true);
    x_sc_g.alloc(size_t(n) * sizeof(float), true);
    x_su_g.alloc(size_t(n) * sizeof(uint32_t), true);
    for (int t = 0; t < n; ++t) {{
        x_sc_g.as<float>()[t] = 0.015f + 0.02f * std::fabs(rng_f(rng));
        uint32_t tot_s = 0u;
        for (int grp = 0; grp < 8; ++grp) {{
            for (int w = 0; w < 64; ++w) {{
                uint32_t word = 0u;
                if (tc.pattern == 1) {{
                    // seg=0 (w<32) non-zero, seg=1 (w>=32) all 0x80 (neutral): kills seg=1 overwriting sxs!
                    word = (w < 32) ? (0x205090D0u ^ (uint32_t(t * 17 + grp * 7 + w) * 0x01010101u)) : 0x80808080u;
                }} else if (tc.pattern == 2) {{
                    // seg=0 all 0x80, seg=1 non-zero: kills seg=1 omission!
                    word = (w >= 32) ? (0x1040B0F0u ^ (uint32_t(t * 23 + grp * 5 + w) * 0x01010101u)) : 0x80808080u;
                }} else if (tc.pattern == 3) {{
                    // Extreme 0xFF and 0x00 rows (tests max possible sxs=256*255=65280 without overflow!)
                    if ((t & 3) == 0) word = 0xFFFFFFFFu;
                    else if ((t & 3) == 1) word = 0x00000000u;
                    else if ((t & 3) == 2) word = 0x80808080u;
                    else word = rng32(rng);
                }} else {{
                    word = rng32(rng);
                }}
                x_u32_g.as<uint32_t>()[size_t(t) * 512u + size_t(grp * 64 + w)] = word;
                tot_s += ((word >> 0) & 255u) + ((word >> 8) & 255u) + ((word >> 16) & 255u) + ((word >> 24) & 255u);
            }}
        }}
        x_su_g.as<uint32_t>()[t] = tot_s;
    }}

    GuardedBuf h_ref_g, h_got_g, d_ref_g, d_got_g, h_u32_g, h_sc_g, h_shs_g;
    h_ref_g.alloc(size_t(rr) * kNFF * sizeof(float), true);
    h_got_g.alloc(size_t(rr) * kNFF * sizeof(float), true);
    d_ref_g.alloc(size_t(rr) * kNEmbd * sizeof(float), true);
    d_got_g.alloc(size_t(rr) * kNEmbd * sizeof(float), true);
    h_u32_g.alloc(size_t(rr) * 128u * sizeof(uint32_t), true);
    h_sc_g.alloc(size_t(rr) * sizeof(float), true);
    h_shs_g.alloc(size_t(rr) * 2u * sizeof(uint32_t), true);
    std::fill_n(h_ref_g.as<float>(), size_t(rr) * kNFF, -77.25f);
    std::fill_n(h_got_g.as<float>(), size_t(rr) * kNFF, -77.25f);
    std::fill_n(d_ref_g.as<float>(), size_t(rr) * kNEmbd, -55.75f);
    std::fill_n(d_got_g.as<float>(), size_t(rr) * kNEmbd, -55.75f);

    // Run 2 representative b32 tiles (0 and 15 = boundary) for speed while covering full rr y-axis!
    const int gu_bxs[2] = {{0, 15}};
    for (int bi = 0; bi < 2; ++bi) {{
        const int bx = gu_bxs[bi];
        for (int by = 0; by < rr; ++by) {{
            blockIdx = dim3(unsigned(bx), unsigned(by), 0);
            run_cta(256, SCHED_FWD, [&]() {{
                {LEG_U3_GU}<16, false>(
                    slots.data(), d_ids_g.as<int32_t>(),
                    x_u32_g.as<uint32_t>(), x_sc_g.as<float>(), x_su_g.as<uint32_t>(),
                    h_ref_g.as<float>(), gate_off, up_off, gu_meta_off,
                    n, rr, tc.clamp_lim,
                    nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            }});
            blockIdx = dim3(unsigned(bx), unsigned(by), 0);
            run_cta(256, tc.sched, [&]() {{
                {gu_new_call};
            }});
        }}
    }}
    for (int a = 0; a < rr; ++a) {{
        for (int bi = 0; bi < 2; ++bi) {{
            const int col0 = gu_bxs[bi] * 32;
            for (int c = 0; c < 32; ++c) {{
                const size_t idx = size_t(a) * kNFF + size_t(col0 + c);
                const float r_v = h_ref_g.as<float>()[idx];
                const float g_v = h_got_g.as<float>()[idx];
                if (!eq_f32_bits(r_v, g_v)) {{
                    std::ostringstream os;
                    os << "R3A_GU_0ULP_MISMATCH[" << tc.name << "] a=" << a << " col=" << (col0 + c)
                       << " got=" << g_v << " ref=" << r_v;
                    throw std::runtime_error(os.str());
                }}
            }}
        }}
    }}

    // Populate remaining h_got columns deterministically (including an all-zero row at a=0 if pattern==3)
    for (int a = 0; a < rr; ++a) {{
        for (int c = 32; c < kNFF - 32; ++c) {{
            const float v = (tc.pattern == 3 && a == 0) ? 0.0f : rng_f(rng);
            h_ref_g.as<float>()[size_t(a) * kNFF + size_t(c)] = v;
            h_got_g.as<float>()[size_t(a) * kNFF + size_t(c)] = v;
        }}
        if (tc.pattern == 3 && a == 0) {{
            for (int c = 0; c < kNFF; ++c) {{
                h_ref_g.as<float>()[c] = 0.0f;
                h_got_g.as<float>()[c] = 0.0f;
            }}
        }}
    }}

    // Pre-quantize h_got via live imma_u3_quant_h512_batch_kernel
    for (int b = 0; b < rr; ++b) {{
        blockIdx = dim3(unsigned(b), 0, 0);
        run_cta(128, SCHED_FWD, [&]() {{
            {K_U3_QUANT}(h_got_g.as<float>(), nullptr, rr, 0,
                         h_u32_g.as<uint32_t>(), h_sc_g.as<float>(), h_shs_g.as<uint32_t>());
        }});
    }}

    // Cross-check DOWN: legacy <16, false, true> vs new subr4 preq kernel
    for (int by = 0; by < rr; ++by) {{
        blockIdx = dim3(0, unsigned(by), 0);
        run_cta(256, SCHED_FWD, [&]() {{
            {LEG_U3_DN}<16, false, true>(
                slots.data(), d_ids_g.as<int32_t>(), h_ref_g.as<float>(), d_ref_g.as<float>(),
                uint32_t(down_off), uint32_t(d_meta_off), kNEmbd, n, rr,
                nullptr, 0, 0, nullptr, nullptr, 1.0f,
                h_u32_g.as<uint32_t>(), h_sc_g.as<float>(), h_shs_g.as<uint32_t>());
        }});
        blockIdx = dim3(0, unsigned(by), 0);
        run_cta(256, tc.sched, [&]() {{
            {dn_new_call};
        }});
    }}
    for (int a = 0; a < rr; ++a) {{
        for (int c = 0; c < kNEmbd; ++c) {{
            const size_t idx = size_t(a) * kNEmbd + size_t(c);
            const float r_v = d_ref_g.as<float>()[idx];
            const float g_v = d_got_g.as<float>()[idx];
            if (!eq_f32_bits(r_v, g_v)) {{
                std::ostringstream os;
                os << "R3A_DN_0ULP_MISMATCH[" << tc.name << "] a=" << a << " col=" << c
                   << " got=" << g_v << " ref=" << r_v;
                throw std::runtime_error(os.str());
            }}
        }}
    }}
}}

int main() {{
    verify_prot_none_witness();
    test_u3_stream_r4_scalar_and_guard();
    const U3Case cases[] = {{
        {{"n9_spectrum_fwd",     9, 0, 0.0f, SCHED_FWD,      0x101u}},
        {{"n13_spectrum_rev",   13, 0, 7.0f, SCHED_REV,      0x202u}},
        {{"n16_spectrum_prime", 16, 0, 7.0f, SCHED_PRIME,    0x303u}},
        {{"n16_spectrum_wrev",  16, 0, 0.0f, SCHED_WARP_REV, 0x304u}},
        {{"n16_seg0_only_rev",  16, 1, 7.0f, SCHED_REV,      0x404u}},
        {{"n13_seg1_only_pri",  13, 2, 0.0f, SCHED_PRIME,    0x505u}},
        {{"n16_extreme_ff00",   16, 3, 7.0f, SCHED_REV,      0x606u}},
        {{"n9_null_neg_dup",     9, 4, 7.0f, SCHED_PRIME,    0x707u}},
        {{"n16_msub3_boundary", 16, 5, 0.0f, SCHED_WARP_REV, 0x808u}},
    }};
    for (const auto& tc : cases) run_u3_e2e_case(tc);
    std::printf("R3A_ORACLE_ALL_OK cases=%zu\\n", sizeof(cases) / sizeof(cases[0]));
    return 0;
}}
'''
    cpp = ORACLE_PRELUDE + "\n" + "\n".join(rewritten) + "\n" + driver
    exe, cerr = compile_cpp_bin(cpp, tag, ubsan=True)
    if exe is None:
        return False, cerr
    r = subprocess.run([str(exe)], text=True, capture_output=True, timeout=180)
    if r.returncode != 0 or "R3A_ORACLE_ALL_OK" not in r.stdout:
        return False, f"rc={r.returncode} out={r.stdout[-300:]!r} err={r.stderr[-600:]!r}"
    return True, r.stdout.strip()


# ============================================================================
# R3b: 1x Shared IMMA Path vs Legacy 2-Row Shared U4 Path 0-ULP Oracle
# ============================================================================
def build_and_run_r3b_shared_oracle(u4_src: str) -> Tuple[bool, str]:
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    needed = [
        "imma_u8_m16n8k16",
        "u4_block_max_128_smem",
        "u4_block_sum_128_smem",
        "u4_pack4_u8",
        K_U4_QUANT,
        K_U3_QUANT,
        K_SH_GU_IMMA,
        K_SH_DN_IMMA,
        K_SH_GU_R2,
        K_SH_DN_R2,
    ]
    defs: Dict[str, str] = {}
    for nm in needed:
        if nm == K_U4_QUANT:
            fn = extract_fn_with_min_params(dev, nm, 7)
        else:
            fn = extract_function_def(dev, nm, required=False)
        if fn is None:
            return False, f"MISSING_SHARED_SYMBOL:{nm}"
        defs[nm] = fn
    # Optional helper used inside K_SH_DN_R2 when PREQUANT_H=false
    q256 = extract_function_def(dev, "u3_quant_h512_256t", required=False)
    u4red = "union U4Red128Smem { float f[128]; uint32_t u[128]; uint16_t u16[256]; };"

    aid = 0
    rewritten: List[str] = [u4red]
    order = ["imma_u8_m16n8k16", "u4_block_max_128_smem", "u4_block_sum_128_smem", "u4_pack4_u8"]
    if q256:
        defs["u3_quant_h512_256t"] = q256
        order.append("u3_quant_h512_256t")
    order += [K_U4_QUANT, K_U3_QUANT, K_SH_GU_IMMA, K_SH_DN_IMMA, K_SH_GU_R2, K_SH_DN_R2]
    for nm in order:
        rw, aid = rewrite_kernel_smem_to_arena(defs[nm], aid)
        rewritten.append(rw)

    driver = f'''
struct SharedCase {{
    const char* name;
    int n;
    float clamp_lim;
    float gs, us, ds;
    bool zero_row0;
    uint32_t seed;
}};

static void run_shared_case(const SharedCase& sc) {{
    constexpr int kNIn = 2048;
    constexpr int kNFF = 512;
    constexpr int kNEmbd = 256; // 16 CTAs of 16 rows for souter_decode_n8; 2 CTAs of 128 rows for shared_down_r2
    const int n = sc.n;
    uint32_t rng = sc.seed;

    std::vector<uint8_t> gq(size_t(kNFF) * kNIn), uq(size_t(kNFF) * kNIn), dq(size_t(kNEmbd) * kNFF);
    for (auto& v : gq) v = uint8_t(rng32(rng) & 15u);
    for (auto& v : uq) v = uint8_t(rng32(rng) & 15u);
    for (auto& v : dq) v = uint8_t(rng32(rng) & 15u);
    std::vector<uint8_t> gw, uw, dw;
    std::vector<uint32_t> gsu, usu, dsu;
    pack_contig64_u4_exact(gq, kNFF, kNIn, gw, gsu);
    pack_contig64_u4_exact(uq, kNFF, kNIn, uw, usu);
    pack_contig64_u4_exact(dq, kNEmbd, kNFF, dw, dsu);
    std::vector<float> gsc(kNFF), usc(kNFF), dsc(kNEmbd);
    for (int i = 0; i < kNFF; ++i) {{
        gsc[size_t(i)] = 0.01f + 0.02f * std::fabs(rng_f(rng));
        usc[size_t(i)] = 0.01f + 0.02f * std::fabs(rng_f(rng));
    }}
    for (int i = 0; i < kNEmbd; ++i) dsc[size_t(i)] = 0.01f + 0.03f * std::fabs(rng_f(rng));

    auto pack_slab = [](const std::vector<uint8_t>& w, const std::vector<float>& sc_v,
                        const std::vector<uint32_t>& su_v, size_t& sc_off, size_t& su_off) {{
        sc_off = (w.size() + 15u) & ~size_t(15u);
        su_off = (sc_off + sc_v.size() * sizeof(float) + 15u) & ~size_t(15u);
        std::vector<uint8_t> out(su_off + su_v.size() * sizeof(uint32_t), 0u);
        std::memcpy(out.data(), w.data(), w.size());
        std::memcpy(out.data() + sc_off, sc_v.data(), sc_v.size() * sizeof(float));
        std::memcpy(out.data() + su_off, su_v.data(), su_v.size() * sizeof(uint32_t));
        return out;
    }};
    size_t g_sc_o = 0, g_su_o = 0, u_sc_o = 0, u_su_o = 0, d_sc_o = 0, d_su_o = 0;
    auto g_slab = pack_slab(gw, gsc, gsu, g_sc_o, g_su_o);
    auto u_slab = pack_slab(uw, usc, usu, u_sc_o, u_su_o);
    auto d_slab = pack_slab(dw, dsc, dsu, d_sc_o, d_su_o);

    GuardedBuf x_u32_g, x_sc_g, x_su_g;
    x_u32_g.alloc(size_t(n) * 512u * sizeof(uint32_t), true);
    x_sc_g.alloc(size_t(n) * sizeof(float), true);
    x_su_g.alloc(size_t(n) * sizeof(uint32_t), true);
    for (int t = 0; t < n; ++t) {{
        x_sc_g.as<float>()[t] = (sc.zero_row0 && t == 0) ? 0.0f : (0.02f + 0.02f * std::fabs(rng_f(rng)));
        uint32_t s = 0u;
        for (int w = 0; w < 512; ++w) {{
            uint32_t wd = (sc.zero_row0 && t == 0) ? 0x80808080u : rng32(rng);
            x_u32_g.as<uint32_t>()[size_t(t) * 512u + size_t(w)] = wd;
            s += ((wd >> 0) & 255u) + ((wd >> 8) & 255u) + ((wd >> 16) & 255u) + ((wd >> 24) & 255u);
        }}
        x_su_g.as<uint32_t>()[t] = s;
    }}

    GuardedBuf sh_h_ref, sh_h_got, sh_out_ref, sh_out_got;
    sh_h_ref.alloc(size_t(n) * kNFF * sizeof(float), true);
    sh_h_got.alloc(size_t(n) * kNFF * sizeof(float), true);
    sh_out_ref.alloc(size_t(n) * kNEmbd * sizeof(float), true);
    sh_out_got.alloc(size_t(n) * kNEmbd * sizeof(float), true);

    // 1. Legacy 2-row Shared GU (reads Shared weights ceil(n/2) times!)
    const int sh_slots = (n + 1) >> 1;
    for (int bx = 0; bx < 16; ++bx) {{
        for (int by = 0; by < sh_slots; ++by) {{
            blockIdx = dim3(unsigned(bx), unsigned(by), 0);
            run_cta(256, SCHED_FWD, [&]() {{
                {K_SH_GU_R2}(
                    x_u32_g.as<uint32_t>(), x_sc_g.as<float>(), x_su_g.as<uint32_t>(), n,
                    g_slab.data(), uint32_t(g_sc_o), uint32_t(g_su_o),
                    u_slab.data(), uint32_t(u_sc_o), uint32_t(u_su_o),
                    sh_h_ref.as<float>(), sc.clamp_lim, sc.gs, sc.us);
            }});
        }}
    }}
    // 2. New 1x Shared IMMA GU (32 CTAs x 128T -> reads Shared weights ONCE for all n rows!)
    for (int bx = 0; bx < 32; ++bx) {{
        blockIdx = dim3(unsigned(bx), 0, 0);
        run_cta(128, SCHED_REV, [&]() {{
            {K_SH_GU_IMMA}<false, 2>(
                reinterpret_cast<const uint4*>(g_slab.data()),
                reinterpret_cast<const float*>(g_slab.data() + g_sc_o),
                reinterpret_cast<const uint32_t*>(g_slab.data() + g_su_o),
                reinterpret_cast<const uint4*>(u_slab.data()),
                reinterpret_cast<const float*>(u_slab.data() + u_sc_o),
                reinterpret_cast<const uint32_t*>(u_slab.data() + u_su_o),
                x_u32_g.as<uint32_t>(), x_sc_g.as<float>(), x_su_g.as<uint32_t>(),
                sh_h_got.as<float>(), kNIn, kNFF, n, sc.clamp_lim, sc.gs, sc.us);
        }});
    }}
    for (size_t i = 0; i < size_t(n) * kNFF; ++i) {{
        if (!eq_f32_bits(sh_h_ref.as<float>()[i], sh_h_got.as<float>()[i])) {{
            std::ostringstream os;
            os << "R3B_SHARED_GU_0ULP_MISMATCH[" << sc.name << "] idx=" << i
               << " got=" << sh_h_got.as<float>()[i] << " ref=" << sh_h_ref.as<float>()[i];
            throw std::runtime_error(os.str());
        }}
    }}

    // 3. Pre-quantize sh_h: Legacy via U3 batch quant vs New 1x via U4 batch quant
    GuardedBuf u3_hu, u3_hs, u3_hshs, u4_hu, u4_hs, u4_hsu;
    u3_hu.alloc(size_t(n) * 128u * sizeof(uint32_t), true);
    u3_hs.alloc(size_t(n) * sizeof(float), true);
    u3_hshs.alloc(size_t(n) * 2u * sizeof(uint32_t), true);
    u4_hu.alloc(size_t(n) * 128u * sizeof(uint32_t), true);
    u4_hs.alloc(size_t(n) * sizeof(float), true);
    u4_hsu.alloc(size_t(n) * sizeof(uint32_t), true);
    for (int b = 0; b < n; ++b) {{
        blockIdx = dim3(unsigned(b), 0, 0);
        run_cta(128, SCHED_FWD, [&]() {{
            {K_U3_QUANT}(nullptr, sh_h_ref.as<float>(), 0, n,
                         u3_hu.as<uint32_t>(), u3_hs.as<float>(), u3_hshs.as<uint32_t>());
        }});
        blockIdx = dim3(unsigned(b), 0, 0);
        run_cta(128, SCHED_PRIME, [&]() {{
            {K_U4_QUANT}(nullptr, sh_h_got.as<float>(), 0, n,
                         u4_hu.as<uint32_t>(), u4_hs.as<float>(), u4_hsu.as<uint32_t>());
        }});
    }}

    // 4. Legacy 2-row Shared DOWN vs New 1x Shared IMMA souter_decode_n8<2, n==16>
    for (int bx = 0; bx < kNEmbd / 128; ++bx) {{
        for (int by = 0; by < sh_slots; ++by) {{
            blockIdx = dim3(unsigned(bx), unsigned(by), 0);
            run_cta(256, SCHED_FWD, [&]() {{
                {K_SH_DN_R2}<true>(
                    kNEmbd, n, d_slab.data(), uint32_t(d_sc_o), uint32_t(d_su_o),
                    sh_h_ref.as<float>(), sh_out_ref.as<float>(), sc.ds,
                    u3_hu.as<uint32_t>(), u3_hs.as<float>(), u3_hshs.as<uint32_t>(), 0);
            }});
        }}
    }}
    for (int bx = 0; bx < kNEmbd / 16; ++bx) {{
        blockIdx = dim3(unsigned(bx), 0, 0);
        run_cta(128, SCHED_PRIME, [&]() {{
            if (n == 16) {{
                {K_SH_DN_IMMA}<2, true>(
                    reinterpret_cast<const uint4*>(d_slab.data()),
                    reinterpret_cast<const float*>(d_slab.data() + d_sc_o),
                    reinterpret_cast<const uint32_t*>(d_slab.data() + d_su_o),
                    u4_hu.as<uint32_t>(), u4_hs.as<float>(), u4_hsu.as<uint32_t>(),
                    sh_out_got.as<float>(), kNFF, kNEmbd, n, sc.ds);
            }} else {{
                {K_SH_DN_IMMA}<2, false>(
                    reinterpret_cast<const uint4*>(d_slab.data()),
                    reinterpret_cast<const float*>(d_slab.data() + d_sc_o),
                    reinterpret_cast<const uint32_t*>(d_slab.data() + d_su_o),
                    u4_hu.as<uint32_t>(), u4_hs.as<float>(), u4_hsu.as<uint32_t>(),
                    sh_out_got.as<float>(), kNFF, kNEmbd, n, sc.ds);
            }}
        }});
    }}
    for (size_t i = 0; i < size_t(n) * kNEmbd; ++i) {{
        if (!eq_f32_bits(sh_out_ref.as<float>()[i], sh_out_got.as<float>()[i])) {{
            std::ostringstream os;
            os << "R3B_SHARED_DN_0ULP_MISMATCH[" << sc.name << "] idx=" << i
               << " got=" << sh_out_got.as<float>()[i] << " ref=" << sh_out_ref.as<float>()[i];
            throw std::runtime_error(os.str());
        }}
    }}
}}

int main() {{
    const SharedCase cases[] = {{
        {{"sh_n9_noclamp",   9, 0.0f, 1.0f, 1.0f, 1.0f, false, 0x901u}},
        {{"sh_n13_clamp",   13, 7.0f, 0.85f, 1.15f, 0.75f, true, 0x902u}},
        {{"sh_n15_clamp",   15, 7.0f, 1.2f, 0.9f, 1.0f, false, 0x903u}},
        {{"sh_n16_full",    16, 7.0f, 1.0f, 1.0f, 0.95f, true, 0x904u}},
    }};
    for (const auto& c : cases) run_shared_case(c);
    std::printf("R3B_SHARED_1X_ALL_OK cases=4\\n");
    return 0;
}}
'''
    cpp = ORACLE_PRELUDE + "\n" + "\n".join(rewritten) + "\n" + driver
    exe, cerr = compile_cpp_bin(cpp, "x41_r3b_shared_1x", ubsan=True)
    if exe is None:
        return False, cerr
    r = subprocess.run([str(exe)], text=True, capture_output=True, timeout=120)
    if r.returncode != 0 or "R3B_SHARED_1X_ALL_OK" not in r.stdout:
        return False, f"rc={r.returncode} out={r.stdout[-300:]!r} err={r.stderr[-600:]!r}"
    return True, r.stdout.strip()


# ============================================================================
# R4: Live-Extracted Host Dispatch CCT (`imma_try_launch_u3_moe_dedup_subr4_r16`)
# ============================================================================
def rewrite_cuda_launches(fn_src: str) -> str:
    """Rewrite `kname<targs><<<grid, block, smem, st>>>(args)` into `stub_kname<targs>(grid, block, smem, st, args)`."""
    out: List[str] = []
    idx = 0
    while True:
        pos = fn_src.find("<<<", idx)
        if pos < 0:
            out.append(fn_src[idx:])
            break
        # Walk backwards over optional `<template_args>` and identifier `kname`
        end_k = pos
        while end_k > idx and fn_src[end_k - 1].isspace():
            end_k -= 1
        targs = ""
        if end_k > idx and fn_src[end_k - 1] == ">":
            depth = 0
            p = end_k - 1
            while p >= idx:
                if fn_src[p] == ">":
                    depth += 1
                elif fn_src[p] == "<":
                    depth -= 1
                    if depth == 0:
                        break
                p -= 1
            targs = fn_src[p:end_k]
            end_k = p
            while end_k > idx and fn_src[end_k - 1].isspace():
                end_k -= 1
        nm_start = end_k
        while nm_start > idx and (fn_src[nm_start - 1].isalnum() or fn_src[nm_start - 1] == "_"):
            nm_start -= 1
        kname = fn_src[nm_start:end_k]
        close_cfg = fn_src.find(">>>", pos + 3)
        if close_cfg < 0:
            raise ValueError("unclosed <<<")
        cfg_str = fn_src[pos + 3 : close_cfg]
        lp = fn_src.find("(", close_cfg + 3)
        rp = find_matching_delim(fn_src, lp, "(", ")")
        args_str = fn_src[lp + 1 : rp]
        out.append(fn_src[idx:nm_start])
        out.append(f"stub_{kname}{targs}(LaunchCfg{{{cfg_str}}}, {args_str})")
        idx = rp + 1
    return "".join(out)


def build_and_run_r4_host_cct(u4_src: str, tag: str = "x41_r4_host_cct") -> Tuple[bool, str]:
    host = strip_comments(preprocess_view(u4_src, MUSA_HOST_MACROS))
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    try_fn = extract_function_def(host, K_TRY_SUBR4, required=False) or extract_function_def(dev, K_TRY_SUBR4, required=False)
    if try_fn is None:
        return False, f"MISSING_HOST_FN:{K_TRY_SUBR4}"

    try_rw = rewrite_cuda_launches(try_fn)
    # Build argument call expression using parsed parameter names of imma_try_launch_u3_moe_dedup_subr4_r16
    call_try = build_call_expr(
        try_fn, K_TRY_SUBR4, {},
        {
            "d_slots_layer": "d_slots",
            "info": "info",
            "cx": "cx",
            "ids_use": "d_ids",
            "inline_route": "has_ir ? &ir : nullptr",
            "do_inline_route": "c.do_ir",
            "shared_append": "has_sa ? &sa : nullptr",
            "append_sh": "c.append_sh",
            "run_sh_gu": "c.run_sh_gu",
            "h_buf": "h_buf",
            "d_buf": "d_buf",
            "n": "c.n",
            "rr": "c.rr",
            "clamp_limit": "7.0f",
            "sh_g": "sh_g",
            "sh_g_sc": "size_t(4096)",
            "sh_g_su": "size_t(6144)",
            "sh_u": "sh_u",
            "sh_u_sc": "size_t(4096)",
            "sh_u_su": "size_t(6144)",
            "sh_h": "sh_h",
            "sh_cl": "7.0f",
            "sh_gs": "1.0f",
            "sh_us": "1.0f",
            "st": "cudaStream_t(0x1234)",
        },
        aliases={
            "d_slots_layer": ("d_slots_layer", "d_slots"),
            "ids_use": ("ids_use", "d_ids"),
        },
    )

    cpp = f'''
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using cudaStream_t = void*;
constexpr int cudaSuccess = 0;
struct dim3 {{
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {{}}
}};
struct alignas(16) uint4 {{ uint32_t x, y, z, w; }};
struct LaunchCfg {{
    dim3 grid;
    dim3 block;
    size_t smem = 0;
    cudaStream_t st = nullptr;
    LaunchCfg(dim3 g, dim3 b, size_t s = 0, cudaStream_t st_ = nullptr) : grid(g), block(b), smem(s), st(st_) {{}}
    LaunchCfg(unsigned gx, unsigned bx, size_t s = 0, cudaStream_t st_ = nullptr) : grid(gx, 1, 1), block(bx, 1, 1), smem(s), st(st_) {{}}
    LaunchCfg(dim3 g, unsigned bx, size_t s = 0, cudaStream_t st_ = nullptr) : grid(g), block(bx, 1, 1), smem(s), st(st_) {{}}
    LaunchCfg(unsigned gx, dim3 b, size_t s = 0, cudaStream_t st_ = nullptr) : grid(gx, 1, 1), block(b), smem(s), st(st_) {{}}
}};

struct ImmaCompactX {{
    const uint32_t* x_u32 = nullptr;
    const float* x_scales = nullptr;
    const uint32_t* x_sums = nullptr;
    int n_in = 0;
    int rows = 0;
}};
struct ImmaU4DenseMeta {{
    const void* base = nullptr;
    int n_in = 0;
    int n_out = 0;
    size_t scales_off = 0;
    size_t wsums_off = 0;
    size_t total_bytes = 0;
    uint32_t orig_type = 0;
    int n_out_padded = 0;
    bool is_u3 = false;
}};
struct ImmaU4ExpertLayer {{
    const void* engine_key = nullptr;
    int n_embd = 2048;
    int n_ff = 512;
    int n_expert = 256;
    size_t gate_off = 0, up_off = 0, down_off = 0;
    size_t gu_scales_off = 0, gu_wsums_off = 0, d_scales_off = 0, d_wsums_off = 0;
    size_t slot_bytes = 0;
    uint64_t layer_mask = 0;
    bool is_u3 = true;
}};
struct ImmaU4SharedAppend {{
    const ImmaU4DenseMeta* w_gate = nullptr;
    const ImmaU4DenseMeta* w_up = nullptr;
    const ImmaU4DenseMeta* w_down = nullptr;
    float* sh_h_buf = nullptr;
    float* sh_out = nullptr;
    float clamp_limit = 0.0f;
    float gate_scale = 1.0f, up_scale = 1.0f, down_scale = 1.0f;
    bool gu_already_done = false;
    uint32_t* moe_slot_bar = nullptr;
}};
struct ImmaU4InlineRoute {{
    const float* rl = nullptr;
    int n_expert = 256;
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
}};

static inline size_t imma_align16(size_t n) noexcept {{ return (n + 15u) & ~size_t(15u); }}
static inline size_t imma_u4_align16(size_t n) noexcept {{ return (n + 15u) & ~size_t(15u); }}

static bool g_subr4_on = true;
static bool g_u3_preq_on = true;
static bool g_scratch_ok = true;
alignas(256) static uint8_t g_scratch_buf[131072];

static inline bool imma_musa_u3_moe_r16_subr4_enabled() noexcept {{ return g_subr4_on; }}
static inline bool imma_musa_u3_down_prequant_enabled() noexcept {{ return g_u3_preq_on; }}
static inline int cudaGetDevice(int* dev) {{ *dev = 0; return cudaSuccess; }}
static inline uint8_t* imma_moe_h_preq_scratch(int, cudaStream_t) noexcept {{
    return g_scratch_ok ? g_scratch_buf : nullptr;
}}

struct LaunchRec {{
    std::string name;
    unsigned gx, gy, bx;
    uintptr_t p0 = 0, p1 = 0, p2 = 0;
    int i0 = 0, i1 = 0;
    size_t span_lo = 0, span_hi = 0;
}};
static std::vector<LaunchRec> g_log;

static void check_in_scratch(const char* who, uintptr_t p, size_t bytes, size_t& lo, size_t& hi) {{
    const uintptr_t base = reinterpret_cast<uintptr_t>(g_scratch_buf);
    if (p < base || p + bytes > base + sizeof(g_scratch_buf)) {{
        std::ostringstream os;
        os << "R4_SCRATCH_OOB(" << who << "): off=" << (p - base) << " bytes=" << bytes;
        throw std::runtime_error(os.str());
    }}
    if ((p & 15u) != 0u) {{
        throw std::runtime_error(std::string("R4_SCRATCH_UNALIGNED16(") + who + ")");
    }}
    lo = std::min(lo, size_t(p - base));
    hi = std::max(hi, size_t(p - base + bytes));
}}

static void stub_imma_u4_route_top8_batch_kernel(LaunchCfg c, const float*, int, int32_t*, float*) {{
    g_log.push_back({{"route_top8", c.grid.x, c.grid.y, c.block.x}});
}}
template <bool USE_SMEM, int N8>
static void stub_imma_u4_shared_gate_up_swiglu_kernel(LaunchCfg c,
    const uint4*, const float*, const uint32_t*,
    const uint4*, const float*, const uint32_t*,
    const uint32_t*, const float*, const uint32_t*,
    float*, int n_in, int n_ff, int rows, float, float, float) {{
    g_log.push_back({{std::string("sh_gu_imma<") + (USE_SMEM ? "T" : "F") + "," + std::to_string(N8) + ">",
                      c.grid.x, c.grid.y, c.block.x, 0, 0, 0, n_ff, rows}});
}}
static void stub_imma_u4_quant_h512_batch_kernel(LaunchCfg c,
    const float* h_buf, const float* sh_h, int rr, int n_sh,
    uint32_t* h_u32, float* h_sc, uint32_t* h_su) {{
    const int tot = int(c.grid.x);
    if (tot <= 0 || tot != rr + n_sh)
        throw std::runtime_error("R4_U4_QUANT_GRID_MISMATCH");
    if (rr > 0 && h_buf == nullptr)
        throw std::runtime_error("R4_U4_QUANT_NULL_HBUF");
    if (n_sh > 0 && sh_h == nullptr)
        throw std::runtime_error("R4_U4_QUANT_NULL_SHBUF");
    size_t lo = sizeof(g_scratch_buf), hi = 0;
    check_in_scratch("u4_q_u32", reinterpret_cast<uintptr_t>(h_u32), size_t(tot) * 512u, lo, hi);
    check_in_scratch("u4_q_sc",  reinterpret_cast<uintptr_t>(h_sc),  size_t(tot) * 4u, lo, hi);
    check_in_scratch("u4_q_su",  reinterpret_cast<uintptr_t>(h_su),  size_t(tot) * 4u, lo, hi);
    g_log.push_back({{"u4_quant_h512", c.grid.x, c.grid.y, c.block.x,
                      reinterpret_cast<uintptr_t>(h_u32), reinterpret_cast<uintptr_t>(h_sc),
                      reinterpret_cast<uintptr_t>(h_su), rr, n_sh, lo, hi}});
}}
static void stub_imma_u3_quant_h512_batch_kernel(LaunchCfg c,
    const float* h_buf, const float* sh_h, int rr, int n_sh,
    uint32_t* h_u32, float* h_sc, uint32_t* h_shs) {{
    const int tot = int(c.grid.x);
    size_t lo = sizeof(g_scratch_buf), hi = 0;
    check_in_scratch("u3_q_u32", reinterpret_cast<uintptr_t>(h_u32), size_t(tot) * 512u, lo, hi);
    check_in_scratch("u3_q_sc",  reinterpret_cast<uintptr_t>(h_sc),  size_t(tot) * 4u, lo, hi);
    check_in_scratch("u3_q_shs", reinterpret_cast<uintptr_t>(h_shs), size_t(tot) * 8u, lo, hi);
    g_log.push_back({{"u3_quant_h512", c.grid.x, c.grid.y, c.block.x,
                      reinterpret_cast<uintptr_t>(h_u32), reinterpret_cast<uintptr_t>(h_sc),
                      reinterpret_cast<uintptr_t>(h_shs), rr, n_sh, lo, hi}});
}}
template <int N8, bool FIXED_FULL>
static void stub_imma_u4_c64_souter_decode_n8_kernel(LaunchCfg c,
    const uint4*, const float*, const uint32_t*,
    const uint32_t* x_u32, const float* x_sc, const uint32_t* x_su,
    float*, int n_in, int n_out, int rows, float) {{
    g_log.push_back({{std::string("sh_dn_imma<") + std::to_string(N8) + "," + (FIXED_FULL ? "T" : "F") + ">",
                      c.grid.x, c.grid.y, c.block.x,
                      reinterpret_cast<uintptr_t>(x_u32), reinterpret_cast<uintptr_t>(x_sc),
                      reinterpret_cast<uintptr_t>(x_su), n_out, rows}});
}}
template <typename... Args>
static void stub_imma_u3_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel(LaunchCfg c, Args...) {{
    g_log.push_back({{"u3_gu_subr4", c.grid.x, c.grid.y, c.block.x}});
}}
static void stub_imma_u3_moe_decode_down_fw256_dedup_subr4_r16_preq_kernel(LaunchCfg c,
    const void* const*, const int32_t*, float*, uint32_t, uint32_t, int n_embd, int n, int rr,
    const uint32_t* hu, const float* hsc, const uint32_t* hshs) {{
    g_log.push_back({{"u3_dn_subr4", c.grid.x, c.grid.y, c.block.x,
                      reinterpret_cast<uintptr_t>(hu), reinterpret_cast<uintptr_t>(hsc),
                      reinterpret_cast<uintptr_t>(hshs), n_embd, rr}});
}}
// Fallback overload if kernel signature passes h_buf before d_buf
static void stub_imma_u3_moe_decode_down_fw256_dedup_subr4_r16_preq_kernel(LaunchCfg c,
    const void* const*, const int32_t*, const float*, float*, uint32_t, uint32_t, int n_embd, int n, int rr,
    const uint32_t* hu, const float* hsc, const uint32_t* hshs) {{
    g_log.push_back({{"u3_dn_subr4", c.grid.x, c.grid.y, c.block.x,
                      reinterpret_cast<uintptr_t>(hu), reinterpret_cast<uintptr_t>(hsc),
                      reinterpret_cast<uintptr_t>(hshs), n_embd, rr}});
}}
template <typename... Args>
static void stub_imma_u4_shared_gu_only_r2_kernel(LaunchCfg c, Args...) {{
    g_log.push_back({{"BAD_sh_gu_r2", c.grid.x, c.grid.y, c.block.x}});
}}
template <bool P = false, typename... Args>
static void stub_imma_u4_shared_down_only_r2_kernel(LaunchCfg c, Args...) {{
    g_log.push_back({{"BAD_sh_dn_r2", c.grid.x, c.grid.y, c.block.x}});
}}

{try_rw}

struct HostCase {{
    const char* name;
    bool subr4_on;
    bool u3_preq_on;
    bool scratch_ok;
    int n, rr, n_embd, n_ff;
    bool run_sh_gu, append_sh, do_ir;
    size_t x_align_off; // 0 or 4
    bool bad_sh_ptr;
    int expect_mode; // 0=must_reject_0launch, 1=must_accept_full_sh1x, 2=must_accept_routed_only, 3=accept_valid_or_reject0
}};

static int find_launch(const std::string& pfx) {{
    for (int i = 0; i < int(g_log.size()); ++i)
        if (g_log[size_t(i)].name.rfind(pfx, 0) == 0) return i;
    return -1;
}}

static void run_host_case(const HostCase& c) {{
    g_subr4_on = c.subr4_on;
    g_u3_preq_on = c.u3_preq_on;
    g_scratch_ok = c.scratch_ok;
    g_log.clear();

    alignas(64) uint8_t dummy_w[16384] = {{0}};
    alignas(64) uint8_t dummy_x[16384] = {{0}};
    alignas(64) float dummy_f[2048] = {{0}};
    alignas(64) uint32_t dummy_u[2048] = {{0}};
    alignas(64) int32_t dummy_i[256] = {{0}};
    const void* slots[1] = {{dummy_w}};
    const void* const* d_slots = slots;

    ImmaU4ExpertLayer info{{}};
    info.n_embd = c.n_embd; info.n_ff = c.n_ff; info.n_expert = 256; info.is_u3 = true;
    ImmaCompactX cx{{}};
    cx.x_u32 = reinterpret_cast<const uint32_t*>(dummy_x + c.x_align_off);
    cx.x_scales = dummy_f; cx.x_sums = dummy_u; cx.n_in = c.n_embd; cx.rows = c.n;

    ImmaU4DenseMeta wg{{dummy_w, c.n_embd, c.n_ff, 4096, 6144, 8192, 0, c.n_ff, false}};
    ImmaU4DenseMeta wu{{dummy_w, c.n_embd, c.n_ff, 4096, 6144, 8192, 0, c.n_ff, false}};
    ImmaU4DenseMeta wd{{dummy_w, c.n_ff, c.n_embd, 4096, 6144, 8192, 0, c.n_embd, false}};
    ImmaU4SharedAppend sa{{}};
    sa.w_gate = &wg; sa.w_up = &wu; sa.w_down = c.bad_sh_ptr ? nullptr : &wd;
    sa.sh_h_buf = dummy_f; sa.sh_out = c.bad_sh_ptr ? nullptr : dummy_f + 256;
    sa.down_scale = 1.0f;
    ImmaU4InlineRoute ir{{dummy_f, 256, dummy_i, dummy_f + 512}};

    const bool has_ir = c.do_ir;
    const bool has_sa = c.append_sh || c.run_sh_gu;
    const int32_t* d_ids = dummy_i;
    float* h_buf = dummy_f + 768;
    float* d_buf = dummy_f + 1024;
    const uint8_t* sh_g = dummy_w;
    const uint8_t* sh_u = dummy_w + 4096;
    float* sh_h = dummy_f + 1280;

    const bool ok = {call_try};

    if (c.expect_mode == 0) {{
        if (ok) throw std::runtime_error(std::string("R4_SHOULD_REJECT:") + c.name);
        if (!g_log.empty()) throw std::runtime_error(std::string("R4_PARTIAL_LAUNCH_ON_REJECT:") + c.name);
        return;
    }}
    if (c.expect_mode == 3 && !ok) {{
        if (!g_log.empty()) throw std::runtime_error(std::string("R4_PARTIAL_LAUNCH_ON_OPTIONAL_REJECT:") + c.name);
        return;
    }}
    if (!ok) throw std::runtime_error(std::string("R4_UNEXPECTED_REJECT:") + c.name);

    // Check Routed core launches + strict data dependency partial order
    const int i_rt = find_launch("route_top8");
    const int i_rgu = find_launch("u3_gu_subr4");
    const int i_rq  = find_launch("u3_quant_h512");
    const int i_rdn = find_launch("u3_dn_subr4");
    if (c.do_ir) {{
        if (i_rt < 0 || g_log[size_t(i_rt)].gx != unsigned(c.n) || g_log[size_t(i_rt)].bx != 256u)
            throw std::runtime_error(std::string("R4_BAD_ROUTE_LAUNCH:") + c.name);
        if (!(i_rt < i_rgu)) throw std::runtime_error(std::string("R4_ORDER_ROUTE_GU:") + c.name);
    }} else if (i_rt >= 0) {{
        throw std::runtime_error(std::string("R4_SPURIOUS_ROUTE:") + c.name);
    }}
    if (i_rgu < 0 || i_rq < 0 || i_rdn < 0)
        throw std::runtime_error(std::string("R4_MISSING_ROUTED_LAUNCH:") + c.name);
    if (!(i_rgu < i_rq && i_rq < i_rdn))
        throw std::runtime_error(std::string("R4_ORDER_ROUTED:") + c.name);
    if (g_log[size_t(i_rgu)].gx != 16u || g_log[size_t(i_rgu)].gy != unsigned(c.rr) || g_log[size_t(i_rgu)].bx != 256u)
        throw std::runtime_error(std::string("R4_BAD_RGU_GRID:") + c.name);
    if (g_log[size_t(i_rq)].gx != unsigned(c.rr) || g_log[size_t(i_rq)].bx != 128u)
        throw std::runtime_error(std::string("R4_BAD_RQUANT_GRID:") + c.name);
    if (g_log[size_t(i_rdn)].gx != unsigned(c.n_embd / 128) || g_log[size_t(i_rdn)].gy != unsigned(c.rr) || g_log[size_t(i_rdn)].bx != 256u)
        throw std::runtime_error(std::string("R4_BAD_RDN_GRID:") + c.name);
    // Pointer handoff: u3_quant_h512 -> u3_dn_subr4
    if (g_log[size_t(i_rq)].p0 != g_log[size_t(i_rdn)].p0 ||
        g_log[size_t(i_rq)].p1 != g_log[size_t(i_rdn)].p1 ||
        g_log[size_t(i_rq)].p2 != g_log[size_t(i_rdn)].p2)
        throw std::runtime_error(std::string("R4_ROUTED_PREQ_PTR_MISMATCH:") + c.name);

    const int i_sgu = find_launch("sh_gu_imma");
    const int i_sq  = find_launch("u4_quant_h512");
    const int i_sdn = find_launch("sh_dn_imma");
    if (c.expect_mode == 2) {{
        if (i_sgu >= 0 || i_sq >= 0 || i_sdn >= 0 || find_launch("BAD_sh_") >= 0)
            throw std::runtime_error(std::string("R4_SPURIOUS_SHARED:") + c.name);
        return;
    }}
    if (c.expect_mode == 1) {{
        // Must use 1x Shared IMMA path (NEVER legacy 2-row 8x-reread kernels!)
        if (find_launch("BAD_sh_") >= 0)
            throw std::runtime_error(std::string("R4_USED_LEGACY_8X_SHARED:") + c.name);
        if (i_sgu < 0 || i_sq < 0 || i_sdn < 0)
            throw std::runtime_error(std::string("R4_MISSING_1X_SHARED_IMMA:") + c.name);
        if (!(i_sgu < i_sq && i_sq < i_sdn))
            throw std::runtime_error(std::string("R4_ORDER_SHARED:") + c.name);
        if (g_log[size_t(i_sgu)].name != "sh_gu_imma<F,2>" || g_log[size_t(i_sgu)].gx != 32u || g_log[size_t(i_sgu)].bx != 128u)
            throw std::runtime_error(std::string("R4_BAD_SH_GU_IMMA:") + c.name);
        if (g_log[size_t(i_sq)].gx != unsigned(c.n) || g_log[size_t(i_sq)].bx != 128u)
            throw std::runtime_error(std::string("R4_BAD_SH_QUANT:") + c.name);
        const std::string exp_sdn = (c.n == 16) ? "sh_dn_imma<2,T>" : "sh_dn_imma<2,F>";
        if (g_log[size_t(i_sdn)].name != exp_sdn || g_log[size_t(i_sdn)].gx != unsigned(c.n_embd / 16) || g_log[size_t(i_sdn)].bx != 128u)
            throw std::runtime_error(std::string("R4_BAD_SH_DN_IMMA:") + c.name + " got=" + g_log[size_t(i_sdn)].name);
        if (g_log[size_t(i_sq)].p0 != g_log[size_t(i_sdn)].p0 ||
            g_log[size_t(i_sq)].p1 != g_log[size_t(i_sdn)].p1 ||
            g_log[size_t(i_sq)].p2 != g_log[size_t(i_sdn)].p2)
            throw std::runtime_error(std::string("R4_SHARED_PREQ_PTR_MISMATCH:") + c.name);
        // Scratch hazard check: if lifetimes [i_rq..i_rdn] and [i_sq..i_sdn] overlap, spans MUST be disjoint!
        const bool live_overlap = !(i_rdn < i_sq || i_sdn < i_rq);
        if (live_overlap) {{
            const auto& rq = g_log[size_t(i_rq)];
            const auto& sq = g_log[size_t(i_sq)];
            const bool mem_overlap = !(rq.span_hi <= sq.span_lo || sq.span_hi <= rq.span_lo);
            if (mem_overlap)
                throw std::runtime_error(std::string("R4_SCRATCH_LIVE_OVERLAP:") + c.name);
        }}
    }} else if (c.expect_mode == 3) {{
        // Partial shared accepted: verify the requested half actually launched cleanly
        if (c.run_sh_gu && i_sgu < 0 && find_launch("BAD_sh_gu") < 0)
            throw std::runtime_error(std::string("R4_PARTIAL_DROPPED_SH_GU:") + c.name);
        if (c.append_sh && i_sdn < 0 && find_launch("BAD_sh_dn") < 0)
            throw std::runtime_error(std::string("R4_PARTIAL_DROPPED_SH_DN:") + c.name);
    }}
}}

int main() {{
    const HostCase cases[] = {{
        // Happy full 1x Shared IMMA across n in {{9,15,16}} x inline_route {{F,T}}
        {{"ok_n16_sh1x_ir1",      true,  true,  true, 16, 128, 2048, 512, true,  true,  true,  0, false, 1}},
        {{"ok_n16_sh1x_ir0",      true,  true,  true, 16, 128, 2048, 512, true,  true,  false, 0, false, 1}},
        {{"ok_n15_sh1x_ir1",      true,  true,  true, 15, 120, 2048, 512, true,  true,  true,  0, false, 1}},
        {{"ok_n9_sh1x_ir0",       true,  true,  true,  9,  72, 2048, 512, true,  true,  false, 0, false, 1}},
        // Pure Routed-only (no shared)
        {{"ok_n16_routed_only",   true,  true,  true, 16, 128, 2048, 512, false, false, true,  0, false, 2}},
        {{"ok_n9_routed_only",    true,  true,  true,  9,  72, 2048, 512, false, false, false, 0, false, 2}},
        // Partial shared edges: must either handle cleanly or fail-closed 0-launch
        {{"edge_append_only_n16", true,  true,  true, 16, 128, 2048, 512, false, true,  true,  0, false, 3}},
        {{"edge_rungu_only_n16",  true,  true,  true, 16, 128, 2048, 512, true,  false, false, 0, false, 3}},
        // Fail-closed rejections (MUST return false with 0 launches!)
        {{"rej_subr4_off",        false, true,  true, 16, 128, 2048, 512, true,  true,  true,  0, false, 0}},
        {{"rej_u3_preq_off",      true,  false, true, 16, 128, 2048, 512, true,  true,  true,  0, false, 0}},
        {{"rej_no_scratch",       true,  true,  false,16, 128, 2048, 512, true,  true,  true,  0, false, 0}},
        {{"rej_n8_too_small",     true,  true,  true,  8,  64, 2048, 512, true,  true,  true,  0, false, 0}},
        {{"rej_n17_too_large",    true,  true,  true, 17, 136, 2048, 512, true,  true,  true,  0, false, 0}},
        {{"rej_bad_rr",           true,  true,  true, 16, 120, 2048, 512, true,  true,  true,  0, false, 0}},
        {{"rej_bad_nff",          true,  true,  true, 16, 128, 2048, 256, true,  true,  true,  0, false, 0}},
        {{"rej_bad_nembd_136",    true,  true,  true, 16, 128,  136, 512, true,  true,  true,  0, false, 0}},
        {{"rej_bad_nembd_0",      true,  true,  true, 16, 128,    0, 512, true,  true,  true,  0, false, 0}},
        {{"rej_x_unaligned4_sh",  true,  true,  true, 16, 128, 2048, 512, true,  true,  true,  4, false, 0}},
        {{"rej_bad_sh_ptrs",      true,  true,  true, 16, 128, 2048, 512, true,  true,  true,  0, true,  0}},
    }};
    for (const auto& c : cases) run_host_case(c);
    std::printf("R4_HOST_CCT_ALL_OK cases=%zu\\n", sizeof(cases) / sizeof(cases[0]));
    return 0;
}}
'''
    exe, cerr = compile_cpp_bin(cpp, tag, ubsan=True)
    if exe is None:
        return False, cerr
    r = subprocess.run([str(exe)], text=True, capture_output=True, timeout=60)
    if r.returncode != 0 or "R4_HOST_CCT_ALL_OK" not in r.stdout:
        return False, f"rc={r.returncode} out={r.stdout[-300:]!r} err={r.stderr[-600:]!r}"
    return True, r.stdout.strip()


# ============================================================================
# R5: Mutation helper (mutate single function inside live source)
# ============================================================================
def mutate_fn(src: str, fn_name: str, transform: Callable[[str], str]) -> str:
    clean = strip_comments(src)
    # Locate exact function span in original src using regex anchored on signature
    m = re.search(
        r"(?:template\s*<[^>]*>\s*)?(?:(?:__global__|__device__|__forceinline__|static|inline)\s+)*"
        r"[A-Za-z0-9_:*&<>\s]*?\b" + re.escape(fn_name) + r"\s*\(",
        src,
    )
    if not m:
        raise KeyError(f"cannot locate {fn_name} in source for mutation")
    lp = src.find("(", m.end() - 1)
    rp = find_matching_delim(src, lp, "(", ")")
    lb = src.find("{", rp)
    rb = find_matching_delim(src, lb, "{", "}")
    orig = src[m.start() : rb + 1]
    rep = transform(orig)
    if rep == orig:
        raise AssertionError(f"mutation on {fn_name} was a no-op!")
    return src[: m.start()] + rep + src[rb + 1 :]


# ============================================================================
# Unittest Suite (compact table-driven requirements coverage)
# ============================================================================
class TestWaveX41U3Subr4(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.u4_src = U4_SRC_PATH.read_text(encoding="utf-8")

    def test_r1_r2_static_contract_legacy_fence_and_smem(self) -> None:
        """Covers {R1, R2, R4-static}: legacy U3 zero-intrusion, helpers, Routed-ONLY subr4 kernels, SMEM <= 2240 B."""
        errs = audit_static_r1_r2(self.u4_src)
        self.assertEqual(errs, [], f"Static contract violations:\n" + "\n".join(f"  {k}: {v}" for k, v in errs))

    def test_r1_fail_closed_env_cct(self) -> None:
        """Covers {R1}: subprocess UBSan CCT over HERD_MUSA_U3_MOE_R16_SUBR4 (4 valid + 10 invalid abort cases)."""
        errs = run_env_cct(self.u4_src)
        self.assertEqual(errs, [], f"Env CCT failures:\n" + "\n".join(f"  {k}: {v}" for k, v in errs))

    def test_r3a_u3_subr4_256fiber_0ulp_and_mprotect_oracle(self) -> None:
        """Covers {R1, R2, R3}: 256-fiber 0-ULP cross-oracle (subr4 vs legacy <16,false>) + 4 schedules + PROT_NONE."""
        ok, msg = build_and_run_r3a_oracle(self.u4_src, "x41_r3a_live")
        self.assertTrue(ok, f"R3a U3 subr4 256-fiber 0-ULP oracle failed:\n{msg}")

    def test_r3b_shared_1x_imma_0ulp_oracle(self) -> None:
        """Covers {R3}: 128-fiber collective IMMA 1x Shared path vs legacy 2-row Shared U4 0-ULP cross-oracle."""
        ok, msg = build_and_run_r3b_shared_oracle(self.u4_src)
        self.assertTrue(ok, f"R3b 1x Shared IMMA 0-ULP oracle failed:\n{msg}")

    def test_r4_host_dispatch_cct(self) -> None:
        """Covers {R1, R2, R4}: live-extracted imma_try_launch_u3_moe_dedup_subr4_r16 host CCT (19 cases)."""
        ok, msg = build_and_run_r4_host_cct(self.u4_src, "x41_r4_live")
        self.assertTrue(ok, f"R4 host dispatch CCT failed:\n{msg}")

    def test_r5a_static_mutation_kill_matrix(self) -> None:
        """Covers {R1, R2, R4, R5}: >=10 single-fault static mutants on live source, each killed by exact rule id."""
        base_errs = audit_static_r1_r2(self.u4_src)
        self.assertEqual(base_errs, [], f"Live source must pass static audit before mutation kill matrix:\n{base_errs}")

        mutants: List[Tuple[str, Callable[[str], str], str]] = [
            (
                "SM01_ENV_DEFAULT_FALSE",
                lambda s: mutate_fn(s, K_ENV_FN, lambda f: f.replace("return true;", "return false;", 1)),
                "R1_ENV_DEFAULT_ON_MISSING",
            ),
            (
                "SM02_ENV_NO_ABORT",
                lambda s: mutate_fn(s, K_ENV_FN, lambda f: re.sub(r"\b(?:std::)?abort\s*\(\s*\)\s*;", "return false;", f)),
                "R1_ENV_ABORT_MISSING",
            ),
            (
                "SM03_DP12_MULTI_PLUSR",
                lambda s: mutate_fn(s, K_DP12_R4, lambda f: f.replace('"+R"(w0)', '"+R"(w0), "+R"(w1)', 1)),
                "R2_DP12_R4_MULTI_PLUSR",
            ),
            (
                "SM04_DP12_ACC_PIN",
                lambda s: mutate_fn(s, K_DP12_R4, lambda f: f.replace('"+R"(w0)', '"+R"(w0)); asm volatile("" : "+R"(a0)', 1)),
                "R2_DP12_R4_ACC_PIN",
            ),
            (
                "SM05_STREAM_EAGER_LOAD",
                lambda s: mutate_fn(
                    s, K_STREAM_R4,
                    lambda f: re.sub(r"(uint4\s+a\s*=\s*[^;]+;)", r"\1 uint4 b_eager = ld_u4(wp + stride); (void)b_eager;", f, count=1),
                ),
                "R2_STREAM_R4_EAGER_LOAD",
            ),
            (
                "SM06_GU_HAS_SHARED_POLLUTED",
                lambda s: mutate_fn(s, K_GU_SUBR4, lambda f: f.replace("const int rr", "const int rr /* sh_gate */; int sh_slots = 0; (void)sh_slots; //", 1) if "const int rr" in f else f.replace("{", "{ int sh_slots = 0; (void)sh_slots;", 1)),
                "R2_GU_SUBR4_SHARED_POLLUTED",
            ),
            (
                "SM07_GU_SHFL_INJECTED",
                lambda s: mutate_fn(s, K_GU_SUBR4, lambda f: f.replace("{", "{ (void)__shfl_xor_sync(0xffffffffu, 0, 1);", 1)),
                "R2_GU_SUBR4_SHFL",
            ),
            (
                "SM08_DN_SMEM_OVER_2240",
                lambda s: mutate_fn(s, K_DN_SUBR4, lambda f: re.sub(r"\bsh\s*\[[^\]]+\]", "sh[640]", f, count=1)),
                "R2_DN_SUBR4_SMEM_OVER_2240",
            ),
            (
                "SM09_DN_INLINE_QUANT_POLLUTED",
                lambda s: mutate_fn(s, K_DN_SUBR4, lambda f: f.replace("{", "{ float s_wmax = 0.0f; (void)s_wmax;", 1)),
                "R2_DN_SUBR4_SHARED_OR_INLINEQ",
            ),
            (
                "SM10_LEGACY_LAUNCH_CONTAMINATED",
                lambda s: mutate_fn(s, LEG_U3_LAUNCH, lambda f: f.replace("{", f"{{ /* {K_TRY_SUBR4} */ (void)0; if (false) (void)&{K_GU_SUBR4};", 1)),
                "R1_LEG_U3_LAUNCH_CONTAMINATED",
            ),
        ]
        for mname, mfn, want_rule in mutants:
            with self.subTest(mutant=mname):
                mutated = mfn(self.u4_src)
                m_errs = audit_static_r1_r2(mutated)
                rule_ids = {k for k, _ in m_errs}
                self.assertIn(want_rule, rule_ids, f"Mutant {mname} survived! Got rules={rule_ids}")

    def test_r5b_dynamic_compiled_mutation_kill_matrix(self) -> None:
        """Covers {R3, R4, R5}: >=6 live-compiled dynamic single-fault mutants killed by fiber oracle / host CCT."""
        base_errs = audit_static_r1_r2(self.u4_src)
        self.assertEqual(base_errs, [], f"Live source must pass static audit before dynamic mutation kill matrix:\n{base_errs}")

        # 1. Dynamic kernel mutants (compiled into UBSan 256-fiber oracle)
        kernel_mutants: List[Tuple[str, Callable[[str], str]]] = [
            (
                "DM01_GU_SEG1_OVERWRITE_SXS",
                lambda s: mutate_fn(
                    s, K_GU_SUBR4,
                    lambda f: re.sub(
                        r"sm\.work\.sxs\[tid\]\s*=\s*\(\s*seg\s*==\s*0\s*\)\s*\?\s*sum\s*:\s*\(\s*sm\.work\.sxs\[tid\]\s*\+\s*sum\s*\)\s*;",
                        "sm.work.sxs[tid] = sum;",
                        f, count=1,
                    ) if "seg == 0" in f else re.sub(r"(\bsxs\s*\[[^\]]+\])\s*\+=\s*", r"\1 = ", f, count=1),
                ),
            ),
            (
                "DM02_GU_DROP_SEG0_BARRIER",
                lambda s: mutate_fn(
                    s, K_GU_SUBR4,
                    lambda f: re.sub(
                        r"(if\s*\(\s*seg\s*==\s*0\s*\)\s*)__syncthreads\s*\(\s*\)\s*;",
                        r"\1/* dropped seg0 war */;",
                        f, count=1,
                    ),
                ),
            ),
            (
                "DM02B_GU_DROP_DEDUP_BARRIER",
                lambda s: mutate_fn(
                    s, K_GU_SUBR4,
                    lambda f: re.sub(r"__syncthreads\s*\(\s*\)\s*;", "/* dropped */", f, count=1),
                ),
            ),
            (
                "DM02C_GU_DROP_POST_SEG_SXS_BARRIER",
                lambda s: mutate_fn(
                    s, K_GU_SUBR4,
                    lambda f: re.sub(
                        r"(if\s*\(\s*seg\s*==\s*0\s*\)\s*__syncthreads\s*\(\s*\)\s*;\s*\}\s*(?://[^\n]*\n\s*)?)__syncthreads\s*\(\s*\)\s*;",
                        r"\1/* dropped post-seg raw+war */;",
                        f, count=1,
                    ),
                ),
            ),
            (
                "DM03_DN_DROP_INTERCHUNK_WAR_BARRIER",
                lambda s: mutate_fn(
                    s, K_DN_SUBR4,
                    lambda f: re.sub(
                        r"(if\s*\(\s*off\s*\+\s*kSubR\s*<\s*tot_cnt\s*\)\s*)__syncthreads\s*\(\s*\)\s*;",
                        r"\1/* dropped war */;",
                        f, count=1,
                    ),
                ),
            ),
            (
                "DM04_DN_DROP_REDUCE_BARRIER",
                lambda s: mutate_fn(
                    s, K_DN_SUBR4,
                    lambda f: f[: f.rfind("__syncthreads()", 0, f.rfind("off + kSubR"))]
                    + "/* dropped red */"
                    + f[f.rfind("__syncthreads()", 0, f.rfind("off + kSubR")) + len("__syncthreads()"):],
                ),
            ),
            (
                "DM05_STREAM_R4_FORCE_READ_ROW3",
                lambda s: mutate_fn(
                    s, K_DP12_R4,
                    lambda f: re.sub(r"if\s+constexpr\s*\(\s*HAS3\s*\)", "if constexpr (true)", f, count=1),
                ),
            ),
        ]
        for idx, (mname, mfn) in enumerate(kernel_mutants):
            with self.subTest(mutant=mname):
                mutated = mfn(self.u4_src)
                ok, msg = build_and_run_r3a_oracle(mutated, f"x41_dm_k_{idx}")
                self.assertFalse(ok, f"Dynamic kernel mutant {mname} SURVIVED R3a 256-fiber oracle! out={msg}")

        # 2. Dynamic host dispatch mutants (compiled into host CCT)
        host_mutants: List[Tuple[str, Callable[[str], str]]] = [
            (
                "DM06_HOST_ALLOW_N8",
                lambda s: mutate_fn(
                    s, K_TRY_SUBR4,
                    lambda f: re.sub(r"\bn\s*<\s*9\b", "n < 8", f, count=1),
                ),
            ),
            (
                "DM07_HOST_SKIP_ENV_CHECK",
                lambda s: mutate_fn(
                    s, K_TRY_SUBR4,
                    lambda f: re.sub(r"if\s*\(\s*!\s*imma_musa_u3_moe_r16_subr4_enabled\s*\(\s*\)\s*\)\s*return\s+false\s*;", "/* skipped */", f, count=1),
                ),
            ),
            (
                "DM08_HOST_SCRATCH_LIVE_OVERLAP",
                lambda s: mutate_fn(
                    s, K_TRY_SUBR4,
                    lambda f: re.sub(r"\bh_preq_sb\s*\+\s*rt_tot\b", "h_preq_sb", f, count=1),
                ),
            ),
            (
                "DM09_HOST_SWAP_U4_QUANT_NULL",
                lambda s: mutate_fn(
                    s, K_TRY_SUBR4,
                    lambda f: re.sub(
                        r"imma_u4_quant_h512_batch_kernel\s*<<<[^>]+>>>\s*\(\s*shared_append->sh_h_buf\s*,\s*nullptr\s*,\s*n\s*,\s*0\b",
                        "imma_u4_quant_h512_batch_kernel<<<unsigned(n), 128, 0, st>>>(nullptr, nullptr, n, 0",
                        f, count=1,
                    ),
                ),
            ),
        ]
        for idx, (mname, mfn) in enumerate(host_mutants):
            with self.subTest(mutant=mname):
                mutated = mfn(self.u4_src)
                ok, msg = build_and_run_r4_host_cct(mutated, f"x41_dm_h_{idx}")
                self.assertFalse(ok, f"Dynamic host mutant {mname} SURVIVED R4 host CCT! out={msg}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
