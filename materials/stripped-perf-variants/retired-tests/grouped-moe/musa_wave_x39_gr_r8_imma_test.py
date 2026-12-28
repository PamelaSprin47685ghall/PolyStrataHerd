#!/usr/bin/env python3
"""Wave X39-1b independent adversarial QA: Native IMMA GR for rows in [2..8] (U8 Contig64).

Ordered requirement list (N=6) & Constrained Combinatorial Testing (CCT) with Algorithm G axes:
  R1_ENV_FAIL_CLOSED
      Fail-closed env switches in imma_repack.hip:
        - musa_gr_r8_imma_enabled()             -> HERD_MUSA_GR_R8_IMMA             (unset/""/"1"->true, "0"->false, invalid->stderr+abort)
        - musa_gr_r8_imma_fuse_finish_mode()    -> HERD_MUSA_GR_R8_IMMA_FUSE_FINISH (unset/""->0, "0"|"1"|"2"|"3"->0..3, invalid->stderr+abort)
        - musa_gr_r8_imma_down_enabled()        -> HERD_MUSA_GR_R8_IMMA_DOWN        (unset/""/"0"->false, "1"->true, invalid->stderr+abort)
      Tested via live-extracted C++20 UBSan subprocess matrix including cross-variable isolation.

  R2_STATIC_ISOLATION
      Static resource, safety, header, seams wiring, zero-intrusion & bank-conflict audit:
        - imma_gr_down_imma_r8_kernel, imma_gr_up_gate_mean_imma_r8_kernel<bool UPDATE_R>,
          imma_gr_finish_up_imma_r8_kernel<bool UPDATE_R>:
          __launch_bounds__(128, 4), SMEM static_assert caps (<=2048 B / <=2176 B / <=2700 B),
          0 __shfl*, 0 atomic*, 0 s_mix, __musa_imma_m16n8k16_mma, exact fmaf epilogue,
          XOR swizzle formulas, safe clamps, bias, Phase 1 s_lo neutral init & b16==0 guard.
        - imma_repack.hpp declaration inside #if defined(__MUSA_BUILD__) matching .hip signature.
        - seams.cpp parallel hook in q4_gr_try_seg_fused strictly after sp_ok/f64_ok and before
          imma_gr_fused_norm_down_and_up_gate_mean, guarded by rn in [5..8] && !is_u4.
        - Zero-intrusion invariant: imma_gr_fused_norm_down_and_up_gate_mean NEVER references
          any _imma_r8_ kernel or musa_gr_r8_imma_* helper; legacy kernels remain intact.
        - Exact 32-bank 1-way 0-bank-conflict mathematical bijection proof for all 3 kernels
          plus 3 negative conflict/aliasing counterexamples.

  R3_FIBER_0ULP_ORACLE
      Live-extracted C++20 UBSan 128/256-fiber ucontext cross-oracle with 0x5A SMEM poisoning
      (tri-lethal across uint8=90!=128, uint32=0x5A5A5A5A!=0, float=+1.5365e+16f>0) and
      barrier-epoch SMEM RAW/WAR/WAW hazard tracking
      before every CTA across 4 adversarial fiber schedules (Forward/Reverse/Prime/Interleaved)
      and dual-mode IMMA (Mode 1 true collective m16n8k16 U8xU8 + Mode 0 barrierless hash):
        - imma_gr_down_imma_r8_kernel vs imma_gr_down_prequant_rN_kernel<R, false> & scalar truth;
        - imma_gr_up_gate_mean_imma_r8_kernel<UPDATE_R> vs imma_gr_up_gate_mean_128cta_rN_kernel<R, false, UPDATE_R>;
        - imma_gr_finish_up_imma_r8_kernel<UPDATE_R> vs imma_gr_finish_lo_quant_kernel +
          imma_gr_up_gate_mean_128cta_rN_kernel & imma_gr_up_gate_mean_imma_r8_kernel;
      Covering rows {2,3,4,5,8} x hc_lr {128,256} x UPDATE_R {F,T} x fused_inj {F,T} x degenerate
      inputs (all-zero row row_amax==0, negative scales, saturation, all-0xFF/0x00, gr_lo=nullptr,
      out_inj=nullptr), inactive B-slot 0x80808080u zero-poison assertion, and hardware
      mprotect(PROT_READ) proof that b16 > 0 NEVER writes gr_lo or out_inj.

  R4_OOB_MPROTECT_GUARD
      Hardware mprotect(PROT_NONE) tail/dual guard pages on all input/output buffers across
      degenerate rows/hc_lr/fused_inj/UPDATE_R/ks/b16 coordinates for all 3 new kernels, plus a
      positive SIGSEGV witness proving guard pages actually trap OOB accesses.

  R5_HOST_DISPATCH_CCT
      Live-extracted C++20 UBSan host dispatch harness for imma_gr_r8_imma_norm_down_and_up_gate_mean
      driving compact table-driven CCT over FUSE_FINISH {unset,"",0,1,2,3} x DOWN {unset,"",0,1} x
      GR_R8_IMMA {unset,"",0,1} x rows {0,1,2,3,4,5,6,7,8,9} x is_u4 x {plain,write_prev,do_moe} x
      HERD_MUSA_GR_INPLACE_R {unset,1,0,invalid} x hc_lr {128,256} x fused_inj {F,T} x alignment
      (gr_lo/wd_sc misaligned -> 4-launch fallback; required ptr misaligned -> false) x exact
      work_bytes boundary x aliasing guards x external env fallbacks (SHARE_WEIGHTS/GR_FAST).

  R6_MUTATION_KILL_MATRIX
      28 single-fault mutants (10 static + 16 live-compiled dynamic kernel mutants + 2 live-compiled
      dynamic host dispatch mutants), verified 100% killed by exact rule IDs / runtime checks.
"""
import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest
from collections import Counter
from typing import Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
HIP_SRC = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
HPP_SRC = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hpp"
SEAMS_SRC = ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

ENV_ENABLE = "HERD_MUSA_GR_R8_IMMA"
ENV_FUSE = "HERD_MUSA_GR_R8_IMMA_FUSE_FINISH"
ENV_DOWN = "HERD_MUSA_GR_R8_IMMA_DOWN"
ENV_INPLACE = "HERD_MUSA_GR_INPLACE_R"
ENV_SHARE = "HERD_MUSA_GR_SHARE_WEIGHTS"
ENV_FAST = "HERD_MUSA_GR_FAST"

FN_ENV_ENABLE = "musa_gr_r8_imma_enabled"
FN_ENV_FUSE = "musa_gr_r8_imma_fuse_finish_mode"
FN_ENV_DOWN = "musa_gr_r8_imma_down_enabled"

K_DOWN_NEW = "imma_gr_down_imma_r8_kernel"
K_UP_NEW = "imma_gr_up_gate_mean_imma_r8_kernel"
K_FIN_NEW = "imma_gr_finish_up_imma_r8_kernel"
HOST_NEW = "imma_gr_r8_imma_norm_down_and_up_gate_mean"
HOST_LEGACY = "imma_gr_fused_norm_down_and_up_gate_mean"

K_DOWN_REF = "imma_gr_down_prequant_rN_kernel"
K_FIN_REF = "imma_gr_finish_lo_quant_kernel"
K_UP_REF = "imma_gr_up_gate_mean_128cta_rN_kernel"

LEGACY_PRESERVED = [
    "imma_gr_prep_norm_quant_kernel",
    K_DOWN_REF,
    K_FIN_REF,
    K_UP_REF,
    "imma_gr_finish_up_128cta_rN_kernel",
    HOST_LEGACY,
    "imma_gr_singlepass_norm_down_and_up_gate_mean",
    "imma_gr_64cta_fused_norm_down_and_up_gate_mean",
]


# ============================================================================
# Comment-aware C++/HIP source slicing helpers
# ============================================================================
def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n:
                out.append(src[i])
                if src[i] == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                if src[i] == q:
                    i += 1
                    break
                i += 1
            continue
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
            i = min(n, i + 2)
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _find_matching(src: str, start: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = start
    n = len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == q:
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


def extract_fn_def(clean: str, name: str) -> Optional[str]:
    """Extract full C++/HIP function definition (including template/attributes prefix) by exact name."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean):
        # Skip calls preceded by '.', '->', '::' (unless definition like ns::fn, handled below),
        # or inside an expression (check previous non-space token).
        prev_nl = clean.rfind("\n", 0, m.start())
        line_prefix = clean[prev_nl + 1 : m.start()].strip()
        if any(tok in line_prefix for tok in ("=", "return ", "(", "&&", "||", "!", ",", "?", ":")):
            continue
        paren_end = _find_matching(clean, m.end() - 1, "(", ")")
        if paren_end == -1:
            continue
        # Scan qualifiers (const/noexcept) until '{' or ';'
        k = paren_end + 1
        n = len(clean)
        while k < n and clean[k] not in "{;":
            k += 1
        if k >= n or clean[k] != "{":
            continue
        brace_end = _find_matching(clean, k, "{", "}")
        if brace_end == -1:
            continue
        # Walk back lines to capture template<...> / __global__ / static inline / return type.
        start = prev_nl + 1
        lines_before = clean[:start].splitlines(keepends=True)
        walk = len(lines_before) - 1
        while walk >= 0:
            s = lines_before[walk].strip()
            if not s:
                break
            if any(
                s.startswith(p)
                for p in (
                    "template",
                    "__global__",
                    "__device__",
                    "__forceinline__",
                    "static ",
                    "inline ",
                    "bool ",
                    "void ",
                    "int ",
                    "float ",
                    "uint32_t ",
                )
            ):
                start -= len(lines_before[walk])
                walk -= 1
            else:
                break
        return clean[start : brace_end + 1]
    return None


def find_launches(fn_src: str, kernel_name: str) -> List[Dict[str, str]]:
    res: List[Dict[str, str]] = []
    pat = re.compile(rf"\b{re.escape(kernel_name)}\b")
    for m in pat.finditer(fn_src):
        idx = m.end()
        n = len(fn_src)
        while idx < n and fn_src[idx].isspace():
            idx += 1
        tmpl = ""
        if idx < n and fn_src[idx] == "<" and fn_src[idx : idx + 3] != "<<<":
            end_t = _find_matching(fn_src, idx, "<", ">")
            if end_t == -1:
                continue
            tmpl = fn_src[idx + 1 : end_t].strip()
            idx = end_t + 1
            while idx < n and fn_src[idx].isspace():
                idx += 1
        if fn_src[idx : idx + 3] != "<<<":
            continue
        end_c = fn_src.find(">>>", idx + 3)
        if end_c == -1:
            continue
        cfg = fn_src[idx + 3 : end_c]
        # Split top-level commas inside <<<...>>>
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
        res.append(
            {
                "pos": str(m.start()),
                "tmpl": tmpl,
                "grid": parts[0] if len(parts) > 0 else "",
                "block": parts[1] if len(parts) > 1 else "",
            }
        )
    return res


def rewrite_chevron_launches(fn_src: str) -> str:
    """Rewrite `kname<targs><<<grid, blk, smem, stream>>>(` to host recorder calls."""
    out: List[str] = []
    i = 0
    n = len(fn_src)
    while i < n:
        pos = fn_src.find("<<<", i)
        if pos == -1:
            out.append(fn_src[i:])
            break
        # Walk backwards from pos to capture optional <targs> and kernel identifier.
        j = pos - 1
        while j >= i and fn_src[j].isspace():
            j -= 1
        targs = ""
        if j >= i and fn_src[j] == ">":
            depth = 0
            k = j
            while k >= i:
                if fn_src[k] == ">":
                    depth += 1
                elif fn_src[k] == "<":
                    depth -= 1
                    if depth == 0:
                        break
                k -= 1
            targs = fn_src[k + 1 : j].strip()
            j = k - 1
            while j >= i and fn_src[j].isspace():
                j -= 1
        name_end = j + 1
        while j >= i and (fn_src[j].isalnum() or fn_src[j] == "_"):
            j -= 1
        name_start = j + 1
        kname = fn_src[name_start:name_end]
        out.append(fn_src[i:name_start])

        end_c = fn_src.find(">>>", pos + 3)
        assert end_c != -1, f"unterminated <<< for {kname}"
        cfg = fn_src[pos + 3 : end_c]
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
        grid_expr = parts[0]
        blk_expr = parts[1]
        stream_expr = parts[3] if len(parts) >= 4 else "nullptr"
        # Advance past whitespace to '('
        k = end_c + 3
        while k < n and fn_src[k].isspace():
            k += 1
        assert k < n and fn_src[k] == "(", f"expected '(' after >>> for {kname}"
        full_fn = f"stub_{kname}<{targs}>" if targs else f"stub_{kname}"
        targs_esc = targs.replace('"', '\\"')
        out.append(
            f'(set_launch("{kname}", "{targs_esc}", dim3({grid_expr}), unsigned({blk_expr}), {stream_expr}), '
            f"&{full_fn})("
        )
        i = k + 1
    return "".join(out)


def compile_cpp(source: str, out_path: pathlib.Path, extra_flags: Tuple[str, ...] = ()) -> pathlib.Path:
    cmd = [
        "c++",
        "-std=c++20",
        "-O1",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-fsanitize=undefined",
        "-fno-sanitize-recover=all",
        *extra_flags,
        "-x",
        "c++",
        "-",
        "-o",
        str(out_path),
    ]
    res = subprocess.run(cmd, input=source, text=True, capture_output=True, timeout=120)
    if res.returncode != 0:
        raise AssertionError(f"c++ compile failed ({out_path.name}):\n{res.stderr}")
    return out_path


def replace_once(src: str, old: str, new: str) -> str:
    if old not in src:
        raise AssertionError(f"mutation anchor missing: {old!r}")
    return src.replace(old, new, 1)


# ============================================================================
# R2 Static safety, resource, header, seams wiring & zero-intrusion audit
# ============================================================================
def audit_static(hip_clean: str, hpp_clean: str, seams_clean: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []

    def add(rid: str, msg: str) -> None:
        errs.append((rid, msg))

    # 1. Legacy kernels preserved & legacy host zero-intrusion
    for k in LEGACY_PRESERVED:
        if extract_fn_def(hip_clean, k) is None:
            add("R2_LEGACY_MISSING", f"legacy function missing: {k}")

    legacy_host = extract_fn_def(hip_clean, HOST_LEGACY)
    if legacy_host is not None:
        for forbidden in ("_imma_r8_", "musa_gr_r8_imma_", K_DOWN_NEW, K_UP_NEW, K_FIN_NEW):
            if forbidden in legacy_host:
                add("R2_LEGACY_CONTAMINATED", f"{HOST_LEGACY} must not reference {forbidden}")

    # 2. Three fail-closed env switches
    env_specs = [
        (FN_ENV_ENABLE, ENV_ENABLE, r"return\s+true\s*;", r"return\s+false\s*;"),
        (FN_ENV_FUSE, ENV_FUSE, r"return\s+0\s*;", r"v\[0\]\s*>=\s*'0'\s*&&\s*v\[0\]\s*<=\s*'3'"),
        (FN_ENV_DOWN, ENV_DOWN, r"return\s+false\s*;", r"return\s+true\s*;"),
    ]
    for fn_name, env_var, pat_a, pat_b in env_specs:
        fn = extract_fn_def(hip_clean, fn_name)
        if fn is None:
            add("R2_ENV_MISSING", f"missing env switch {fn_name}")
            continue
        if f'"{env_var}"' not in fn:
            add("R2_ENV_VAR", f"{fn_name} must read {env_var}")
        if not (re.search(pat_a, fn) and re.search(pat_b, fn)):
            add("R2_ENV_SEMANTICS", f"{fn_name} missing expected default/value logic")
        if "abort" not in fn:
            add("R2_ENV_ABORT", f"{fn_name} must call std::abort() on invalid value")
        if "stderr" not in fn or env_var not in fn.split("stderr", 1)[-1]:
            add("R2_ENV_STDERR", f"{fn_name} stderr message must include {env_var}")

    # 3. Down IMMA R8 kernel
    dk = extract_fn_def(hip_clean, K_DOWN_NEW)
    if dk is None:
        add("R2_DOWN_MISSING", f"missing kernel {K_DOWN_NEW}")
    else:
        if not re.search(r"__launch_bounds__\s*\(\s*128\s*,\s*4\s*\)", dk):
            add("R2_DOWN_LAUNCH_BOUNDS", f"{K_DOWN_NEW} must use __launch_bounds__(128, 4)")
        if not re.search(r"\bunion\b[\s\S]*?uint4\s+s_x\s*\[\s*128\s*\][\s\S]*?uint32_t\s+s_w\s*\[\s*64\s*\]", dk):
            add("R2_DOWN_SMEM", f"{K_DOWN_NEW} missing union {{ uint4 s_x[128]; uint32_t s_w[64]; }}")
        if not re.search(r"static_assert\s*\([^;]*2048", dk):
            add("R2_DOWN_SMEM", f"{K_DOWN_NEW} missing static_assert <= 2048 B")
        if "__shfl" in dk:
            add("R2_DOWN_SHFL", f"{K_DOWN_NEW} must not use __shfl*")
        if re.search(r"\batomic\w*\s*\(", dk):
            add("R2_DOWN_ATOMIC", f"{K_DOWN_NEW} must not use atomics")
        if "__musa_imma_m16n8k16_mma" not in dk:
            add("R2_DOWN_IMMA", f"{K_DOWN_NEW} must use __musa_imma_m16n8k16_mma")
        if not re.search(r"wr_idx\s*=\s*\(\s*bx_r\s*<<\s*4\s*\)\s*\|\s*\(\s*bx_q\s*\^\s*\(\s*bx_r\s*&\s*7\s*\)\s*\)", dk):
            add("R2_DOWN_SWIZZLE", f"{K_DOWN_NEW} missing XOR swizzle (bx_r<<4)|(bx_q^(bx_r&7))")
        if not re.search(r"__dp4a\s*\(\s*[\w.]+\s*,\s*0x01010101[uU]?\s*,\s*wsum\s*\)", dk):
            add("R2_DOWN_WSUM", f"{K_DOWN_NEW} missing __dp4a(..., 0x01010101u, wsum)")
        if not re.search(r"2048[uU]?\s*\*\s*16384[uU]?", dk):
            add("R2_DOWN_BIAS", f"{K_DOWN_NEW} missing 2048u * 16384u bias")
        if dk.count("__syncthreads") < 4:
            add("R2_DOWN_SYNCS", f"{K_DOWN_NEW} missing required WAR/RAW barriers (expected >=4)")

    # 4. Up-Gate-Mean IMMA R8 kernel
    uk = extract_fn_def(hip_clean, K_UP_NEW)
    if uk is None:
        add("R2_UP_MISSING", f"missing kernel {K_UP_NEW}")
    else:
        if not re.search(r"template\s*<\s*bool\s+UPDATE_R\s*>", uk):
            add("R2_UP_TEMPLATE", f"{K_UP_NEW} must be template <bool UPDATE_R>")
        if not re.search(r"__launch_bounds__\s*\(\s*128\s*,\s*4\s*\)", uk):
            add("R2_UP_LAUNCH_BOUNDS", f"{K_UP_NEW} must use __launch_bounds__(128, 4)")
        if not (
            re.search(r"__shared__\s+uint4\s+s_lo\s*\[\s*128\s*\]", uk)
            and re.search(r"__shared__\s+float\s+s_lo_sc\s*\[\s*8\s*\]", uk)
            and re.search(r"__shared__\s+uint32_t\s+s_lo_su\s*\[\s*8\s*\]", uk)
        ):
            add("R2_UP_SMEM", f"{K_UP_NEW} missing s_lo[128]+s_lo_sc[8]+s_lo_su[8]")
        if not re.search(r"static_assert\s*\([^;]*2176", uk):
            add("R2_UP_SMEM", f"{K_UP_NEW} missing static_assert <= 2176 B")
        if "s_mix" in uk:
            add("R2_UP_SMIX", f"{K_UP_NEW} must not allocate or reference s_mix")
        if "__shfl" in uk:
            add("R2_UP_SHFL", f"{K_UP_NEW} must not use __shfl*")
        if re.search(r"\batomic\w*\s*\(", uk):
            add("R2_UP_ATOMIC", f"{K_UP_NEW} must not use atomics")
        if "__musa_imma_m16n8k16_mma" not in uk:
            add("R2_UP_IMMA", f"{K_UP_NEW} must use __musa_imma_m16n8k16_mma")
        if uk.count("__syncthreads") != 1:
            add("R2_UP_SINGLE_BARRIER", f"{K_UP_NEW} expected 1 total __syncthreads(), got {uk.count('__syncthreads')}")
        if not re.search(r"wr_idx\s*=\s*\(\s*bx_r\s*<<\s*4\s*\)\s*\|\s*\(\s*bx_q\s*\^\s*\(\s*bx_r\s*&\s*7\s*\)\s*\)", uk):
            add("R2_UP_SWIZZLE", f"{K_UP_NEW} missing XOR swizzle (bx_r<<4)|(bx_q^(bx_r&7))")
        if not (
            len(re.findall(r"\bfmaf\s*\(", uk)) >= 4
            and re.search(r"\(\s*mh01\s*\+\s*mh23\s*\)\s*\*\s*0\.25f", uk)
        ):
            add("R2_UP_FMA", f"{K_UP_NEW} missing exact fmaf epilogue chain")
        if not re.search(r"if\s+constexpr\s*\(\s*UPDATE_R\s*\)", uk):
            add("R2_UP_UPDATE_R", f"{K_UP_NEW} missing if constexpr (UPDATE_R)")

    # 5. Fused Finish + Lo-Quant + Up IMMA R8 kernel
    fk = extract_fn_def(hip_clean, K_FIN_NEW)
    if fk is None:
        add("R2_FIN_MISSING", f"missing kernel {K_FIN_NEW}")
    else:
        if not re.search(r"template\s*<\s*bool\s+UPDATE_R\s*>", fk):
            add("R2_FIN_TEMPLATE", f"{K_FIN_NEW} must be template <bool UPDATE_R>")
        if not re.search(r"__launch_bounds__\s*\(\s*128\s*,\s*4\s*\)", fk):
            add("R2_FIN_LAUNCH_BOUNDS", f"{K_FIN_NEW} must use __launch_bounds__(128, 4)")
        for decl in (
            r"__shared__\s+uint4\s+s_lo\s*\[\s*128\s*\]",
            r"__shared__\s+float\s+s_qf\s*\[\s*64\s*\]",
            r"__shared__\s+uint32_t\s+s_qu\s*\[\s*64\s*\]",
            r"__shared__\s+float\s+s_q8\s*\[\s*8\s*\]",
            r"__shared__\s+float\s+s_lo_sc\s*\[\s*8\s*\]",
            r"__shared__\s+uint32_t\s+s_lo_su\s*\[\s*8\s*\]",
        ):
            if not re.search(decl, fk):
                add("R2_FIN_SMEM", f"{K_FIN_NEW} missing SMEM decl matching {decl}")
        if not re.search(r"static_assert\s*\([^;]*2700", fk):
            add("R2_FIN_SMEM", f"{K_FIN_NEW} missing static_assert <= 2700 B")
        if "s_mix" in fk:
            add("R2_FIN_SMIX", f"{K_FIN_NEW} must not allocate s_mix")
        if "__shfl" in fk:
            add("R2_FIN_SHFL", f"{K_FIN_NEW} must not use __shfl*")
        if re.search(r"\batomic\w*\s*\(", fk):
            add("R2_FIN_ATOMIC", f"{K_FIN_NEW} must not use atomics")
        if "__musa_imma_m16n8k16_mma" not in fk:
            add("R2_FIN_IMMA", f"{K_FIN_NEW} must use __musa_imma_m16n8k16_mma")
        if "pack4_u8_from_f4" not in fk:
            add("R2_FIN_PACK4", f"{K_FIN_NEW} must use pack4_u8_from_f4")
        if not re.search(r"s_lo\s*\[\s*lane\s*\]\s*=\s*make_uint4\s*\(\s*0x80808080u", fk):
            add("R2_FIN_SLO_INIT", f"{K_FIN_NEW} missing neutral 0x80808080u s_lo initialization")
        if not re.search(r"b16\s*==\s*0\s*&&\s*gr_lo", fk):
            add("R2_FIN_B16_GRLO", f"{K_FIN_NEW} missing b16 == 0 guard on gr_lo write")
        if not re.search(r"b16\s*==\s*0\s*&&\s*fused_inj\s*&&\s*out_inj", fk):
            add("R2_FIN_B16_INJ", f"{K_FIN_NEW} missing b16 == 0 guard on out_inj write")
        if not re.search(
            r"sw_idx\s*=\s*\(\s*\(\s*\(\s*\(\s*r\s*<<\s*4\s*\)\s*\|\s*\(\s*\(\s*lane\s*>>\s*2\s*\)\s*\^\s*\(\s*r\s*&\s*7\s*\)\s*\)\s*\)\s*<<\s*2\s*\)\s*\|\s*\(\s*lane\s*&\s*3\s*\)\s*\)",
            fk,
        ):
            add("R2_FIN_SWIZZLE", f"{K_FIN_NEW} missing exact direct-XOR sw_idx formula")
        if fk.count("__syncthreads") < 4:
            add("R2_FIN_SYNCS", f"{K_FIN_NEW} missing required Sync A/B + tail barriers")

    # 6. Standalone host entry in .hip + declaration in .hpp
    host = extract_fn_def(hip_clean, HOST_NEW)
    if host is None:
        add("R2_HOST_MISSING", f"missing host entry {HOST_NEW}")
    else:
        for req_call in (FN_ENV_ENABLE, FN_ENV_FUSE, FN_ENV_DOWN):
            if not re.search(rf"\b{req_call}\s*\(\s*\)", host):
                add("R2_HOST_ENV", f"{HOST_NEW} missing call {req_call}()")
        for kname, exp_blk in ((K_DOWN_NEW, "128"), (K_FIN_NEW, "128"), (K_UP_NEW, "128")):
            ls = find_launches(host, kname)
            if not ls:
                add("R2_HOST_LAUNCH", f"{HOST_NEW} missing launch of {kname}")
            else:
                for l in ls:
                    if not re.fullmatch(exp_blk, l["block"]):
                        add("R2_HOST_CFG", f"{kname} expected block {exp_blk}, got {l['block']}")
                    if kname in (K_FIN_NEW, K_UP_NEW) and not re.fullmatch(r"128[uU]?", l["grid"]):
                        add("R2_HOST_CFG", f"{kname} expected grid 128u, got {l['grid']}")

    # Header check inside #if defined(__MUSA_BUILD__)
    m_musa = re.search(r"#if\s+defined\s*\(\s*__MUSA_BUILD__\s*\)", hpp_clean)
    m_decl = re.search(rf"\bbool\s+{re.escape(HOST_NEW)}\s*\([^;]*\)\s*;", hpp_clean)
    if not m_decl or not m_musa or m_decl.start() < m_musa.start():
        add("R2_HPP_DECL", f"{HOST_NEW} must be declared inside #if defined(__MUSA_BUILD__) in imma_repack.hpp")

    # 7. seams.cpp parallel wiring & precedence
    q4_fn = extract_fn_def(seams_clean, "q4_gr_try_seg_fused")
    if q4_fn is None:
        add("R2_SEAMS_MISSING", "missing q4_gr_try_seg_fused in seams.cpp")
    else:
        # Chunk-dispatch segment only (seams.cpp:4713 `for (int r0 = 0; r0 < n; r0 += 8)`):
        # sp_ok :4734 < f64_ok :4739 < r8_imma_ok :4745-4746 < legacy in chunk_ok :4751.
        # The same function earlier dispatches HOST_LEGACY on the n>=9 two-block path
        # (~:4627/:4632), so a whole-function first-occurrence search falsely reports
        # legacy < r8_imma. Anchor on the LAST such loop header in q4_fn (an earlier
        # identical header at :4517 belongs to a different path) and require the strict
        # four-way relative order inside that segment.
        chunk_anchor = q4_fn.rfind("for (int r0 = 0; r0 < n; r0 += 8)")
        chunk_seg = q4_fn[chunk_anchor:] if chunk_anchor != -1 else ""
        p_sp = chunk_seg.find("imma_gr_singlepass_norm_down_and_up_gate_mean")
        p_64 = chunk_seg.find("imma_gr_64cta_fused_norm_down_and_up_gate_mean")
        p_r8 = chunk_seg.find(HOST_NEW)
        p_fb = chunk_seg.find(HOST_LEGACY)
        if chunk_anchor == -1 or not (0 <= p_sp < p_64 < p_r8 < p_fb):
            add(
                "R2_SEAMS_ORDER",
                f"seams.cpp chunk-segment precedence must be singlepass < 64cta < r8_imma < legacy fused "
                f"(chunk-anchor={chunk_anchor}, segment offsets got {p_sp}, {p_64}, {p_r8}, {p_fb})",
            )
        if not re.search(
            r"r8_imma_ok\s*=\s*!\s*sp_ok\s*&&\s*!\s*f64_ok\s*&&\s*rn\s*>=\s*5\s*&&\s*rn\s*<=\s*8\s*&&\s*!\s*wd\.is_u4\s*&&\s*!\s*wu\.is_u4",
            q4_fn,
        ):
            add("R2_SEAMS_GUARD", "seams.cpp r8_imma_ok missing exact !sp_ok && !f64_ok && rn in [5..8] && !is_u4 guard")
        if not re.search(r"chunk_ok\s*=\s*sp_ok\s*\|\|\s*f64_ok\s*\|\|\s*r8_imma_ok\s*\|\|", q4_fn):
            add("R2_SEAMS_CHAIN", "seams.cpp chunk_ok must chain sp_ok || f64_ok || r8_imma_ok || legacy")

    return errs


# ============================================================================
# R1 Env probe template
# ============================================================================
ENV_PROBE_TEMPLATE = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef __linux__
#include <sys/prctl.h>
#endif

@FN_ENABLE@

@FN_FUSE@

@FN_DOWN@

int main(int argc, char** argv) {
#ifdef __linux__
    prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
#endif
    if (argc < 2) return 2;
    if (std::strcmp(argv[1], "enable") == 0) {
        std::printf("%d\n", musa_gr_r8_imma_enabled() ? 1 : 0);
        return 0;
    }
    if (std::strcmp(argv[1], "fuse") == 0) {
        std::printf("%d\n", musa_gr_r8_imma_fuse_finish_mode());
        return 0;
    }
    if (std::strcmp(argv[1], "down") == 0) {
        std::printf("%d\n", musa_gr_r8_imma_down_enabled() ? 1 : 0);
        return 0;
    }
    return 2;
}
"""


# ============================================================================
# R3 + R4 + R6 SMEM binder & C++20 UBSan 128/256-fiber Dual-Mode Oracle
# ============================================================================
def bind_down_smem(kernel_src: str) -> str:
    pat = re.compile(r"__shared__\s+union\s*\{[^}]*\}\s*sm\s*;")
    out, n = pat.subn("DownR8Smem& sm = g_down_smem;", kernel_src, count=1)
    if n != 1:
        raise AssertionError("failed to bind SMEM in imma_gr_down_imma_r8_kernel")
    return out


def bind_up_smem(kernel_src: str) -> str:
    s = kernel_src
    for pat, repl in (
        (r"__shared__\s+uint4\s+s_lo\s*\[\s*128\s*\]\s*;", "uint4 (&s_lo)[128] = g_up_smem.s_lo;"),
        (r"__shared__\s+float\s+s_lo_sc\s*\[\s*8\s*\]\s*;", "float (&s_lo_sc)[8] = g_up_smem.s_lo_sc;"),
        (r"__shared__\s+uint32_t\s+s_lo_su\s*\[\s*8\s*\]\s*;", "uint32_t (&s_lo_su)[8] = g_up_smem.s_lo_su;"),
    ):
        s, n = re.subn(pat, repl, s, count=1)
        if n != 1:
            raise AssertionError(f"failed to bind SMEM ({pat}) in imma_gr_up_gate_mean_imma_r8_kernel")
    return s


def bind_fin_smem(kernel_src: str) -> str:
    s = kernel_src
    for pat, repl in (
        (r"__shared__\s+uint4\s+s_lo\s*\[\s*128\s*\]\s*;", "uint4 (&s_lo)[128] = g_fin_smem.s_lo;"),
        (r"__shared__\s+float\s+s_qf\s*\[\s*64\s*\]\s*;", "float (&s_qf)[64] = g_fin_smem.s_qf;"),
        (r"__shared__\s+uint32_t\s+s_qu\s*\[\s*64\s*\]\s*;", "uint32_t (&s_qu)[64] = g_fin_smem.s_qu;"),
        (r"__shared__\s+float\s+s_q8\s*\[\s*8\s*\]\s*;", "float (&s_q8)[8] = g_fin_smem.s_q8;"),
        (r"__shared__\s+float\s+s_lo_sc\s*\[\s*8\s*\]\s*;", "float (&s_lo_sc)[8] = g_fin_smem.s_lo_sc;"),
        (r"__shared__\s+uint32_t\s+s_lo_su\s*\[\s*8\s*\]\s*;", "TrackedFinSu& s_lo_su = g_fin_smem.s_lo_su;"),
    ):
        s, n = re.subn(pat, repl, s, count=1)
        if n != 1:
            raise AssertionError(f"failed to bind SMEM ({pat}) in imma_gr_finish_up_imma_r8_kernel")
    return s


FIBER_ORACLE_PRELUDE = r"""
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__ __restrict
#define __shared__ static
#define __expf(x) ::expf(x)

using std::size_t;

struct alignas(16) uint4 {
    uint32_t x, y, z, w;
};
struct alignas(16) float4 {
    float x, y, z, w;
};
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    return uint4{x, y, z, w};
}
static inline float4 make_float4(float x, float y, float z, float w) {
    return float4{x, y, z, w};
}

template <typename T>
static inline T min(T a, T b) { return a < b ? a : b; }
template <typename T>
static inline T max(T a, T b) { return a > b ? a : b; }
static inline int __float2int_rn(float x) { return int(::nearbyintf(x)); }

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t acc) {
    uint32_t s = acc;
    s += ((a >>  0) & 0xFFu) * ((b >>  0) & 0xFFu);
    s += ((a >>  8) & 0xFFu) * ((b >>  8) & 0xFFu);
    s += ((a >> 16) & 0xFFu) * ((b >> 16) & 0xFFu);
    s += ((a >> 24) & 0xFFu) * ((b >> 24) & 0xFFu);
    return s;
}

namespace herd {
namespace musa_math {
static inline float sigmoidf_fast(float x) { return 1.0f / (1.0f + ::expf(-x)); }
}  // namespace musa_math
}  // namespace herd

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
static dim3 blockIdx{0, 0, 0};
static dim3 threadIdx{0, 0, 0};

// Barrier-epoch SMEM hazard tracker (explicit __syncthreads() advances epoch; IMMA does NOT).
static uint32_t g_barrier_epoch = 1u;
static bool g_smem_sync_hazard = false;
static uint32_t g_su_wr_epoch[8] = {};
static int g_su_wr_lane[8] = {};
static uint32_t g_su_rd_epoch[8] = {};
static int g_su_rd_lane[8] = {};

static void reset_smem_hazard_tracker() {
    g_barrier_epoch = 1u;
    g_smem_sync_hazard = false;
    for (int i = 0; i < 8; ++i) {
        g_su_wr_epoch[i] = 0u;
        g_su_wr_lane[i] = -1;
        g_su_rd_epoch[i] = 0u;
        g_su_rd_lane[i] = -1;
    }
}

struct TrackedFinSu {
    uint32_t data[8];
    struct Proxy {
        uint32_t* ptr;
        int idx;
        Proxy& operator=(uint32_t v) {
            const int lane = int(threadIdx.x);
            if ((g_su_wr_epoch[idx] == g_barrier_epoch && g_su_wr_lane[idx] != lane) ||
                (g_su_rd_epoch[idx] == g_barrier_epoch && g_su_rd_lane[idx] != lane)) {
                g_smem_sync_hazard = true;
            }
            g_su_wr_epoch[idx] = g_barrier_epoch;
            g_su_wr_lane[idx] = lane;
            *ptr = v;
            return *this;
        }
        operator uint32_t() const {
            const int lane = int(threadIdx.x);
            if (g_su_wr_epoch[idx] == g_barrier_epoch && g_su_wr_lane[idx] != lane) {
                g_smem_sync_hazard = true;
            }
            g_su_rd_epoch[idx] = g_barrier_epoch;
            g_su_rd_lane[idx] = lane;
            return *ptr;
        }
    };
    Proxy operator[](int idx) { return Proxy{&data[idx], idx}; }
    uint32_t raw(int idx) const { return data[idx]; }
};
static_assert(sizeof(TrackedFinSu) == 32u, "TrackedFinSu must preserve exact 32-byte SMEM footprint");

// External SMEM pools for the 3 tested kernels (poisoned to 0x5A before every CTA:
//   uint8=90 != 128, uint32=0x5A5A5A5A != 0, float=+1.5365e+16f > 0 so fmaxf(0, x) NEVER masks it!).
union alignas(16) DownR8Smem {
    uint4 s_x[128];
    uint32_t s_w[64];
};
struct UpR8Smem {
    alignas(16) uint4 s_lo[128];
    float s_lo_sc[8];
    uint32_t s_lo_su[8];
};
struct FinUpR8Smem {
    alignas(16) uint4 s_lo[128];
    float s_qf[64];
    uint32_t s_qu[64];
    float s_q8[8];
    float s_lo_sc[8];
    TrackedFinSu s_lo_su;
};
static DownR8Smem g_down_smem;
static UpR8Smem g_up_smem;
static FinUpR8Smem g_fin_smem;

static constexpr int kMaxFib = 256;
static constexpr size_t kStackSz = 128u * 1024u;
struct Fiber {
    ucontext_t ctx;
    char* stack = nullptr;
    int state = 0;  // 0=ready, 1=barrier, 2=done, 3=imma_rendezvous
};
static Fiber g_fib[kMaxFib];
static ucontext_t g_sched_ctx;
static std::function<void()> g_kernel_fn;
static int g_cur_lane = 0;
static int g_nthr = 128;
static bool g_stacks_ready = false;

// Dual-mode IMMA engine:
//   g_imma_mode == 1: True 128-lane collective hardware m16n8k16 U8xU8 MMA (0-ULP vs scalar/dp4a).
//   g_imma_mode == 0: Non-commutative lane-sensitive hash with NO implicit barrier (exposes WAR/RAW races).
static int g_imma_mode = 1;
static int g_check_rows = 8;
static bool g_check_inactive_b = false;
static bool g_inactive_b_poison_err = false;
static uint32_t g_imma_a[128];
static uint32_t g_imma_b[128];
static int32_t* g_imma_out[128];
static int32_t g_imma_acc_in[128];

static void alloc_stacks() {
    if (g_stacks_ready) return;
    for (int i = 0; i < kMaxFib; ++i) {
        void* p = mmap(nullptr, kStackSz, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) { std::perror("mmap stack"); std::abort(); }
        g_fib[i].stack = static_cast<char*>(p);
    }
    g_stacks_ready = true;
}

static void fiber_entry() {
    const int lane = g_cur_lane;
    g_kernel_fn();
    g_fib[lane].state = 2;
    swapcontext(&g_fib[lane].ctx, &g_sched_ctx);
    std::abort();
}

static inline void __syncthreads() {
    const int lane = g_cur_lane;
    g_fib[lane].state = 1;
    swapcontext(&g_fib[lane].ctx, &g_sched_ctx);
}

static void execute_collective_m16n8k16() {
    if (g_check_inactive_b) {
        for (int c8 = g_check_rows; c8 < 8; ++c8) {
            for (int k4 = 0; k4 < 4; ++k4) {
                if (g_imma_b[(c8 << 2) | k4] != 0x80808080u) {
                    g_inactive_b_poison_err = true;
                }
            }
        }
    }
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
            const int lane = (r16 << 3) | c8;
            *g_imma_out[lane] = static_cast<int32_t>(uint32_t(g_imma_acc_in[lane]) + dot);
        }
    }
}

static void __musa_imma_m16n8k16_mma(int32_t* out, const int32_t* a, const int32_t* b,
                                     int32_t* acc, int, int, int, bool, int, int) {
    const int lane = int(threadIdx.x);
    const uint32_t av = static_cast<uint32_t>(*a);
    const uint32_t bv = static_cast<uint32_t>(*b);
    if (g_imma_mode == 0) {
        if (g_check_inactive_b && lane < 32 && (lane >> 2) >= g_check_rows && bv != 0x80808080u) {
            g_inactive_b_poison_err = true;
        }
        const uint32_t cv = static_cast<uint32_t>(*acc);
        uint32_t h = cv * 0x9e3779b1u + av * 0x85ebca6bu + bv * 0xc2b2ae35u
                   + static_cast<uint32_t>(lane + 1) * 0x27d4eb2fu;
        h ^= h >> 15;
        h *= 0x2c1b3c6du;
        h ^= h >> 12;
        *out = static_cast<int32_t>(h);
        return;
    }
    g_imma_a[lane] = av;
    g_imma_b[lane] = bv;
    g_imma_out[lane] = out;
    g_imma_acc_in[lane] = *acc;
    g_fib[lane].state = 3;
    swapcontext(&g_fib[lane].ctx, &g_sched_ctx);
}

static void run_cta(dim3 bidx, std::function<void()> fn, int nthr, int sched_mode, bool poison_smem = true) {
    alloc_stacks();
    reset_smem_hazard_tracker();
    if (poison_smem) {
        std::memset(&g_down_smem, 0x5A, sizeof(g_down_smem));
        std::memset(&g_up_smem,   0x5A, sizeof(g_up_smem));
        std::memset(&g_fin_smem,  0x5A, sizeof(g_fin_smem));
    }
    g_kernel_fn = std::move(fn);
    g_nthr = nthr;
    blockIdx = bidx;
    for (int i = 0; i < nthr; ++i) {
        g_fib[i].state = 0;
        if (getcontext(&g_fib[i].ctx) != 0) { std::perror("getcontext"); std::abort(); }
        g_fib[i].ctx.uc_stack.ss_sp = g_fib[i].stack;
        g_fib[i].ctx.uc_stack.ss_size = kStackSz;
        g_fib[i].ctx.uc_link = &g_sched_ctx;
        makecontext(&g_fib[i].ctx, fiber_entry, 0);
    }
    int phase = 0;
    long long swaps = 0;
    while (true) {
        int ready = 0, barr = 0, done = 0, imma_wait = 0;
        for (int i = 0; i < nthr; ++i) {
            if (g_fib[i].state == 0) ++ready;
            else if (g_fib[i].state == 1) ++barr;
            else if (g_fib[i].state == 2) ++done;
            else if (g_fib[i].state == 3) ++imma_wait;
        }
        if (done == nthr) break;
        if (swaps > 80000000LL) throw std::runtime_error("fiber_swap_limit_exceeded");
        if (ready == 0) {
            if (barr == nthr) {
                for (int i = 0; i < nthr; ++i) g_fib[i].state = 0;
                ++g_barrier_epoch;
                ++phase;
                continue;
            }
            if (imma_wait == nthr && nthr == 128) {
                execute_collective_m16n8k16();
                for (int i = 0; i < nthr; ++i) g_fib[i].state = 0;
                ++phase;
                continue;
            }
            throw std::runtime_error("divergent_barrier_or_imma_deadlock");
        }
        int pick = -1;
        if (sched_mode == 0) {
            for (int i = 0; i < nthr; ++i) if (g_fib[i].state == 0) { pick = i; break; }
        } else if (sched_mode == 1) {
            for (int i = nthr - 1; i >= 0; --i) if (g_fib[i].state == 0) { pick = i; break; }
        } else if (sched_mode == 2) {
            const int start = (phase * 37 + 11) & (nthr - 1);
            for (int k = 0; k < nthr; ++k) {
                const int idx = (start + k * 53) & (nthr - 1);
                if (g_fib[idx].state == 0) { pick = idx; break; }
            }
        } else {
            // Interleaved high/low alternation
            for (int k = 0; k < nthr; ++k) {
                const int idx = (k & 1) ? (nthr - 1 - (k >> 1)) : (k >> 1);
                if (g_fib[idx].state == 0) { pick = idx; break; }
            }
        }
        if (pick < 0) throw std::runtime_error("no_ready_fiber");
        g_cur_lane = pick;
        threadIdx = dim3(unsigned(pick), 0u, 0u);
        swapcontext(&g_sched_ctx, &g_fib[pick].ctx);
        ++swaps;
    }
}

// 16-byte aligned buffer (prevents UBSan misalignment on float4*/uint4* casts).
template <typename T>
struct AlignedBuf {
    T* p = nullptr;
    size_t n = 0;
    AlignedBuf() = default;
    explicit AlignedBuf(size_t count, T init = T{}) { resize(count, init); }
    ~AlignedBuf() { std::free(p); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    void resize(size_t count, T init = T{}) {
        std::free(p);
        n = count;
        size_t bytes = ((count * sizeof(T) + 63u) / 64u) * 64u;
        if (bytes == 0u) bytes = 64u;
        void* raw = nullptr;
        if (posix_memalign(&raw, 64, bytes) != 0) std::abort();
        p = static_cast<T*>(raw);
        for (size_t i = 0; i < count; ++i) p[i] = init;
    }
    T* data() { return p; }
    const T* data() const { return p; }
    T& operator[](size_t i) { return p[i]; }
    const T& operator[](size_t i) const { return p[i]; }
    size_t size() const { return n; }
};

// Hardware mprotect guard-page buffer (tail PROT_NONE, dual PROT_NONE, or PROT_READ).
struct GuardedBuf {
    char* base = nullptr;
    size_t total = 0;
    void* ptr = nullptr;
    size_t data_pages = 0;
    size_t page = 4096;

    void release() {
        if (base && base != MAP_FAILED) {
            munmap(base, total);
            base = nullptr;
            ptr = nullptr;
            total = 0;
        }
    }
    ~GuardedBuf() { release(); }

    void alloc_tail_none(size_t bytes, size_t align_bytes = 16) {
        release();
        page = size_t(sysconf(_SC_PAGESIZE));
        if (bytes == 0) bytes = align_bytes;
        data_pages = (bytes + page - 1) / page;
        total = (data_pages + 1) * page;
        base = static_cast<char*>(mmap(nullptr, total, PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (base == MAP_FAILED) { std::perror("mmap"); std::abort(); }
        char* guard = base + data_pages * page;
        if (mprotect(guard, page, PROT_NONE) != 0) { std::perror("mprotect tail"); std::abort(); }
        char* p = guard - bytes;
        if ((reinterpret_cast<uintptr_t>(p) & (align_bytes - 1)) != 0) {
            std::fprintf(stderr, "GuardedBuf tail align error bytes=%zu align=%zu\n", bytes, align_bytes);
            std::abort();
        }
        ptr = p;
    }

    void alloc_both_none(size_t bytes, size_t align_bytes = 16) {
        release();
        page = size_t(sysconf(_SC_PAGESIZE));
        if (bytes == 0) bytes = align_bytes;
        data_pages = (bytes + page - 1) / page;
        total = (data_pages + 2) * page;
        base = static_cast<char*>(mmap(nullptr, total, PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (base == MAP_FAILED) { std::perror("mmap"); std::abort(); }
        if (mprotect(base, page, PROT_NONE) != 0) { std::perror("mprotect pre"); std::abort(); }
        char* post = base + (data_pages + 1) * page;
        if (mprotect(post, page, PROT_NONE) != 0) { std::perror("mprotect post"); std::abort(); }
        char* p = post - bytes;
        if ((reinterpret_cast<uintptr_t>(p) & (align_bytes - 1)) != 0) {
            std::fprintf(stderr, "GuardedBuf both align error bytes=%zu align=%zu\n", bytes, align_bytes);
            std::abort();
        }
        ptr = p;
    }

    void alloc_readonly(size_t bytes, uint32_t fill_word) {
        release();
        page = size_t(sysconf(_SC_PAGESIZE));
        if (bytes == 0) bytes = 64;
        data_pages = (bytes + page - 1) / page;
        total = data_pages * page;
        base = static_cast<char*>(mmap(nullptr, total, PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (base == MAP_FAILED) { std::perror("mmap ro"); std::abort(); }
        auto* u = reinterpret_cast<uint32_t*>(base);
        for (size_t i = 0; i < total / 4; ++i) u[i] = fill_word;
        if (mprotect(base, total, PROT_READ) != 0) { std::perror("mprotect ro"); std::abort(); }
        ptr = base;
    }
};
"""

FIBER_ORACLE_MAIN = r"""
static uint32_t g_seed = 0x13579bdfu;
static inline uint32_t rng_u32() {
    g_seed = g_seed * 1664525u + 1013904223u;
    return g_seed;
}
static inline float rng_f32(float lo, float hi) {
    const float u = float(rng_u32() & 0xFFFFFFu) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

static bool bits_eq(const void* a, const void* b, size_t bytes, size_t* first_word = nullptr) {
    if (std::memcmp(a, b, bytes) == 0) return true;
    const auto* ua = static_cast<const uint32_t*>(a);
    const auto* ub = static_cast<const uint32_t*>(b);
    for (size_t i = 0; i < bytes / 4; ++i) {
        if (ua[i] != ub[i]) {
            if (first_word) *first_word = i;
            return false;
        }
    }
    return false;
}

// ---- Down R8 0-ULP Oracle ----
template <typename DownFn>
static std::string verify_down_case(const char* tag, int rows, int hc_lr, bool fused_inj,
                                    int pattern, int sched_mode, uint32_t seed, DownFn down_fn,
                                    bool full_grid = false) {
    g_seed = seed;
    const int n_in = 8192;
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    const int n_pad = ((n_act + 63) / 64) * 64;
    const int grid_x = (n_act + 15) / 16;
    const int max_b64 = (grid_x - 1) >> 2;
    const size_t w_count = size_t(max_b64 + 1) * size_t(n_in >> 6) * 256u;

    AlignedBuf<uint4> w(w_count);
    for (size_t i = 0; i < w_count; ++i) {
        if (pattern == 1) w[i] = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
        else if (pattern == 2) w[i] = make_uint4(0u, 0u, 0u, 0u);
        else if (pattern == 3) w[i] = make_uint4(0x00FF00FFu, 0xFF00FF00u, 0x00FF00FFu, 0xFF00FF00u);
        else w[i] = make_uint4(rng_u32(), rng_u32(), rng_u32(), rng_u32());
    }
    AlignedBuf<uint32_t> seg_u32(4u * 8u * 512u);
    for (size_t i = 0; i < seg_u32.size(); ++i) {
        if (pattern == 1) seg_u32[i] = 0xFFFFFFFFu;
        else if (pattern == 2) seg_u32[i] = 0u;
        else if (pattern == 3) seg_u32[i] = (i & 1u) ? 0x00FF00FFu : 0xFF00FF00u;
        else seg_u32[i] = rng_u32();
    }
    AlignedBuf<float> seg_sc(4u * 8u);
    AlignedBuf<uint32_t> seg_su(4u * 8u);
    for (int ks = 0; ks < 4; ++ks) {
        for (int r = 0; r < 8; ++r) {
            seg_sc[ks * 8 + r] = rng_f32(-1.25f, 1.25f);
            uint32_t su = 0u;
            const uint32_t* rowp = seg_u32.data() + (size_t(ks) * 8u + size_t(r)) * 512u;
            for (int q = 0; q < 512; ++q) su = __dp4a(rowp[q], 0x01010101u, su);
            seg_su[ks * 8 + r] = su;
        }
    }

    const size_t part_n = size_t(rows) * 4u * size_t(n_pad);
    const size_t guard_n = 256u;
    AlignedBuf<uint32_t> ref_b(part_n + guard_n, 0xDEADBEEFu);
    AlignedBuf<uint32_t> got_b(part_n + guard_n, 0xDEADBEEFu);
    float* ref_p = reinterpret_cast<float*>(ref_b.data());
    float* got_p = reinterpret_cast<float*>(got_b.data());

    std::vector<int> bxs;
    if (full_grid) {
        for (int bx = 0; bx < grid_x; ++bx) bxs.push_back(bx);
    } else {
        for (int cand : {0, 1, 3, 4, grid_x - 2, grid_x - 1}) {
            if (cand >= 0 && cand < grid_x && std::find(bxs.begin(), bxs.end(), cand) == bxs.end()) {
                bxs.push_back(cand);
            }
        }
    }

    for (int ks = 0; ks < 4; ++ks) {
        for (int bx : bxs) {
            run_cta(dim3(unsigned(bx), unsigned(ks), 1u), [&]() {
                if (rows <= 2) {
                    imma_gr_down_prequant_rN_kernel<2, false>(
                        w.data(), seg_u32.data(), seg_sc.data(), seg_su.data(), ref_p, n_in, n_pad, rows);
                } else if (rows <= 4) {
                    imma_gr_down_prequant_rN_kernel<4, false>(
                        w.data(), seg_u32.data(), seg_sc.data(), seg_su.data(), ref_p, n_in, n_pad, rows);
                } else {
                    imma_gr_down_prequant_rN_kernel<8, false>(
                        w.data(), seg_u32.data(), seg_sc.data(), seg_su.data(), ref_p, n_in, n_pad, rows);
                }
            }, 256, 0, false);
        }
    }

    g_imma_mode = 1;
    g_check_rows = rows;
    g_check_inactive_b = true;
    g_inactive_b_poison_err = false;
    for (int ks = 0; ks < 4; ++ks) {
        for (int bx : bxs) {
            run_cta(dim3(unsigned(bx), unsigned(ks), 1u), [&]() {
                down_fn(w.data(), seg_u32.data(), seg_sc.data(), seg_su.data(), got_p, n_in, n_pad, rows);
            }, 128, sched_mode, true);
        }
    }
    if (g_inactive_b_poison_err) return std::string(tag) + ": inactive B-slot received non-0x80808080u";
    size_t bad = 0;
    if (!bits_eq(ref_b.data(), got_b.data(), (part_n + guard_n) * 4u, &bad)) {
        char buf[192];
        std::snprintf(buf, sizeof(buf), "%s: down 0-ULP mismatch word=%zu ref=%08x got=%08x",
                      tag, bad, ref_b[bad], got_b[bad]);
        return buf;
    }
    return "";
}

// ---- Up R8 0-ULP Oracle ----
template <bool UPDATE_R, typename UpFn>
static std::string verify_up_case(const char* tag, int rows, int hc_lr, int pattern,
                                  int sched_mode, uint32_t seed, UpFn up_fn, bool full_grid = false) {
    g_seed = seed;
    const int k64 = hc_lr >> 6;
    AlignedBuf<uint32_t> lo_u32(8u * 64u);
    for (size_t i = 0; i < lo_u32.size(); ++i) {
        if (pattern == 1) lo_u32[i] = 0xFFFFFFFFu;
        else if (pattern == 2) lo_u32[i] = 0x80808080u;
        else lo_u32[i] = rng_u32();
    }
    AlignedBuf<float> lo_sc(8u);
    AlignedBuf<uint32_t> lo_su(8u);
    for (int r = 0; r < 8; ++r) {
        lo_sc[r] = (pattern == 2 && r == 0) ? 0.0f : rng_f32(-0.25f, 0.25f);
        uint32_t su = 0u;
        for (int q = 0; q < (hc_lr >> 2); ++q) su = __dp4a(lo_u32[r * 64 + q], 0x01010101u, su);
        lo_su[r] = su;
    }
    AlignedBuf<uint4> w_up(128u * size_t(k64) * 256u);
    for (size_t i = 0; i < w_up.size(); ++i) {
        if (pattern == 1) w_up[i] = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
        else if (pattern == 2) w_up[i] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        else w_up[i] = make_uint4(rng_u32(), rng_u32(), rng_u32(), rng_u32());
    }
    AlignedBuf<float> wu_sc(8192u);
    AlignedBuf<uint32_t> wu_su(8192u);
    for (size_t i = 0; i < 8192u; ++i) {
        wu_sc[i] = rng_f32(-0.05f, 0.05f);
        wu_su[i] = rng_u32() % (uint32_t(hc_lr) * 255u + 1u);
    }
    AlignedBuf<float> gr_xn(8u * 4u * 2048u);
    AlignedBuf<float> prev_ao(8u * 2048u);
    AlignedBuf<float> prev_inj(8u * 4u);
    for (size_t i = 0; i < gr_xn.size(); ++i) gr_xn[i] = rng_f32(-2.0f, 2.0f);
    for (size_t i = 0; i < prev_ao.size(); ++i) prev_ao[i] = rng_f32(-2.0f, 2.0f);
    for (size_t i = 0; i < prev_inj.size(); ++i) prev_inj[i] = rng_f32(-8.0f, 8.0f);

    const size_t om_n = size_t(rows) * 2048u;
    const size_t ri_n = size_t(rows) * 4u * 2048u;
    const size_t g_n = 256u;
    AlignedBuf<uint32_t> ref_om(om_n + g_n, 0xCAFEBABEu);
    AlignedBuf<uint32_t> got_om(om_n + g_n, 0xCAFEBABEu);
    AlignedBuf<uint32_t> ref_ri(ri_n + g_n, 0xDEADC0DEu);
    AlignedBuf<uint32_t> got_ri(ri_n + g_n, 0xDEADC0DEu);
    for (size_t i = 0; i < ri_n; ++i) {
        float v = rng_f32(-1.5f, 1.5f);
        std::memcpy(&ref_ri[i], &v, 4);
        std::memcpy(&got_ri[i], &v, 4);
    }

    std::vector<int> bxs;
    if (full_grid) {
        for (int b = 0; b < 128; ++b) bxs.push_back(b);
    } else {
        bxs = {0, 1, 2, 3, 4, 63, 64, 126, 127};
    }

    for (int bx : bxs) {
        run_cta(dim3(unsigned(bx), 1u, 1u), [&]() {
            if (rows <= 2) {
                imma_gr_up_gate_mean_128cta_rN_kernel<2, false, UPDATE_R>(
                    lo_u32.data(), lo_sc.data(), lo_su.data(), w_up.data(),
                    wu_sc.data(), wu_su.data(), gr_xn.data(),
                    reinterpret_cast<float*>(ref_om.data()),
                    reinterpret_cast<float*>(ref_ri.data()),
                    prev_ao.data(), prev_inj.data(), hc_lr, rows);
            } else if (rows <= 4) {
                imma_gr_up_gate_mean_128cta_rN_kernel<4, false, UPDATE_R>(
                    lo_u32.data(), lo_sc.data(), lo_su.data(), w_up.data(),
                    wu_sc.data(), wu_su.data(), gr_xn.data(),
                    reinterpret_cast<float*>(ref_om.data()),
                    reinterpret_cast<float*>(ref_ri.data()),
                    prev_ao.data(), prev_inj.data(), hc_lr, rows);
            } else {
                imma_gr_up_gate_mean_128cta_rN_kernel<8, false, UPDATE_R>(
                    lo_u32.data(), lo_sc.data(), lo_su.data(), w_up.data(),
                    wu_sc.data(), wu_su.data(), gr_xn.data(),
                    reinterpret_cast<float*>(ref_om.data()),
                    reinterpret_cast<float*>(ref_ri.data()),
                    prev_ao.data(), prev_inj.data(), hc_lr, rows);
            }
        }, 256, 0, false);
    }

    g_imma_mode = 1;
    g_check_rows = rows;
    g_check_inactive_b = true;
    g_inactive_b_poison_err = false;
    for (int bx : bxs) {
        run_cta(dim3(unsigned(bx), 1u, 1u), [&]() {
            up_fn(lo_u32.data(), lo_sc.data(), lo_su.data(), w_up.data(),
                  wu_sc.data(), wu_su.data(), gr_xn.data(),
                  reinterpret_cast<float*>(got_om.data()),
                  reinterpret_cast<float*>(got_ri.data()),
                  prev_ao.data(), prev_inj.data(), hc_lr, rows);
        }, 128, sched_mode, true);
    }
    if (g_inactive_b_poison_err) return std::string(tag) + ": up inactive B-slot poison leak";
    size_t bad = 0;
    if (!bits_eq(ref_om.data(), got_om.data(), (om_n + g_n) * 4u, &bad)) {
        char buf[192];
        std::snprintf(buf, sizeof(buf), "%s: up out_mixed 0-ULP mismatch word=%zu ref=%08x got=%08x",
                      tag, bad, ref_om[bad], got_om[bad]);
        return buf;
    }
    if (!bits_eq(ref_ri.data(), got_ri.data(), (ri_n + g_n) * 4u, &bad)) {
        char buf[192];
        std::snprintf(buf, sizeof(buf), "%s: up r_io 0-ULP mismatch word=%zu ref=%08x got=%08x",
                      tag, bad, ref_ri[bad], got_ri[bad]);
        return buf;
    }
    return "";
}

// ---- Fused Finish + Lo-Quant + Up R8 0-ULP Oracle ----
template <bool UPDATE_R, typename FinFn>
static std::string verify_fin_case(const char* tag, int rows, int hc_lr, bool fused_inj,
                                   bool with_gr_lo, bool with_out_inj, bool degenerate_rows,
                                   float down_scale, float up_scale,
                                   int sched_mode, uint32_t seed, FinFn fin_fn, bool full_grid = false) {
    g_seed = seed;
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    const int n_pad = ((n_act + 63) / 64) * 64;
    const int k64 = hc_lr >> 6;

    AlignedBuf<float> partials(size_t(rows) * 4u * size_t(n_pad));
    for (int r = 0; r < rows; ++r) {
        for (int ks = 0; ks < 4; ++ks) {
            for (int mr = 0; mr < n_pad; ++mr) {
                float v = rng_f32(-3.0f, 3.0f);
                if (degenerate_rows) {
                    if (r == 0) v = 0.0f;                                // exact all-zero row -> row_amax == 0!
                    else if (r == 1) v = (mr == 0) ? 1e-6f : -1e-6f;     // tiny magnitude near underflow
                    else if (r == 2) v = (mr & 1) ? 50.0f : -50.0f;      // saturation extreme
                }
                partials[(size_t(r) * 4u + size_t(ks)) * size_t(n_pad) + size_t(mr)] = v;
            }
        }
    }
    AlignedBuf<float> wd_sc{size_t(n_pad)};
    for (int i = 0; i < n_pad; ++i) wd_sc[i] = rng_f32(-0.5f, 0.5f);

    AlignedBuf<uint4> w_up(128u * size_t(k64) * 256u);
    for (size_t i = 0; i < w_up.size(); ++i) {
        w_up[i] = make_uint4(rng_u32(), rng_u32(), rng_u32(), rng_u32());
    }
    AlignedBuf<float> wu_sc(8192u);
    AlignedBuf<uint32_t> wu_su(8192u);
    for (size_t i = 0; i < 8192u; ++i) {
        wu_sc[i] = rng_f32(-0.04f, 0.04f);
        wu_su[i] = rng_u32() % (uint32_t(hc_lr) * 255u + 1u);
    }
    AlignedBuf<float> gr_xn(8u * 4u * 2048u);
    AlignedBuf<float> prev_ao(8u * 2048u);
    AlignedBuf<float> prev_inj(8u * 4u);
    for (size_t i = 0; i < gr_xn.size(); ++i) gr_xn[i] = rng_f32(-2.0f, 2.0f);
    for (size_t i = 0; i < prev_ao.size(); ++i) prev_ao[i] = rng_f32(-2.0f, 2.0f);
    for (size_t i = 0; i < prev_inj.size(); ++i) prev_inj[i] = rng_f32(-6.0f, 6.0f);

    const size_t lo_n = size_t(rows) * size_t(hc_lr);
    const size_t inj_n = size_t(rows) * 4u;
    const size_t om_n = size_t(rows) * 2048u;
    const size_t ri_n = size_t(rows) * 4u * 2048u;
    const size_t g_n = 256u;

    AlignedBuf<uint32_t> ref_lo(lo_n + g_n, 0xA1B2C3D4u);
    AlignedBuf<uint32_t> got_lo(lo_n + g_n, 0xA1B2C3D4u);
    AlignedBuf<uint32_t> ref_inj(inj_n + g_n, 0xE5F60718u);
    AlignedBuf<uint32_t> got_inj(inj_n + g_n, 0xE5F60718u);
    AlignedBuf<uint32_t> ref_om(om_n + g_n, 0xCAFEBABEu);
    AlignedBuf<uint32_t> got_om(om_n + g_n, 0xCAFEBABEu);
    AlignedBuf<uint32_t> ref_ri(ri_n + g_n, 0xDEADC0DEu);
    AlignedBuf<uint32_t> got_ri(ri_n + g_n, 0xDEADC0DEu);
    for (size_t i = 0; i < ri_n; ++i) {
        float v = rng_f32(-1.5f, 1.5f);
        std::memcpy(&ref_ri[i], &v, 4);
        std::memcpy(&got_ri[i], &v, 4);
    }

    // Reference: launch imma_gr_finish_lo_quant_kernel (rows CTAs, 256T) -> imma_gr_up_gate_mean_128cta_rN_kernel
    AlignedBuf<uint32_t> lo_u32(8u * 64u, 0x80808080u);
    AlignedBuf<float> lo_sc(8u, 0.0f);
    AlignedBuf<uint32_t> lo_su(8u, 0u);
    float* ref_lo_p = with_gr_lo ? reinterpret_cast<float*>(ref_lo.data()) : nullptr;
    float* ref_inj_p = with_out_inj ? reinterpret_cast<float*>(ref_inj.data()) : nullptr;
    for (int r = 0; r < rows; ++r) {
        run_cta(dim3(unsigned(r), 1u, 1u), [&]() {
            imma_gr_finish_lo_quant_kernel(
                partials.data(), wd_sc.data(), down_scale, n_pad,
                ref_lo_p, ref_inj_p, fused_inj,
                lo_u32.data(), lo_sc.data(), lo_su.data(), up_scale, hc_lr);
        }, 256, 0, false);
    }

    std::vector<int> bxs;
    if (full_grid) {
        for (int b = 0; b < 128; ++b) bxs.push_back(b);
    } else {
        bxs = {0, 1, 2, 3, 4, 63, 64, 126, 127};
    }

    for (int bx : bxs) {
        run_cta(dim3(unsigned(bx), 1u, 1u), [&]() {
            if (rows <= 2) {
                imma_gr_up_gate_mean_128cta_rN_kernel<2, false, UPDATE_R>(
                    lo_u32.data(), lo_sc.data(), lo_su.data(), w_up.data(),
                    wu_sc.data(), wu_su.data(), gr_xn.data(),
                    reinterpret_cast<float*>(ref_om.data()),
                    reinterpret_cast<float*>(ref_ri.data()),
                    prev_ao.data(), prev_inj.data(), hc_lr, rows);
            } else if (rows <= 4) {
                imma_gr_up_gate_mean_128cta_rN_kernel<4, false, UPDATE_R>(
                    lo_u32.data(), lo_sc.data(), lo_su.data(), w_up.data(),
                    wu_sc.data(), wu_su.data(), gr_xn.data(),
                    reinterpret_cast<float*>(ref_om.data()),
                    reinterpret_cast<float*>(ref_ri.data()),
                    prev_ao.data(), prev_inj.data(), hc_lr, rows);
            } else {
                imma_gr_up_gate_mean_128cta_rN_kernel<8, false, UPDATE_R>(
                    lo_u32.data(), lo_sc.data(), lo_su.data(), w_up.data(),
                    wu_sc.data(), wu_su.data(), gr_xn.data(),
                    reinterpret_cast<float*>(ref_om.data()),
                    reinterpret_cast<float*>(ref_ri.data()),
                    prev_ao.data(), prev_inj.data(), hc_lr, rows);
            }
        }, 256, 0, false);
    }

    // Also cross-check against split imma_gr_up_gate_mean_imma_r8_kernel
    AlignedBuf<uint32_t> split_om(om_n + g_n, 0xCAFEBABEu);
    AlignedBuf<uint32_t> split_ri(ri_n + g_n, 0xDEADC0DEu);
    std::memcpy(split_ri.data(), got_ri.data(), (ri_n + g_n) * 4u);
    g_imma_mode = 1;
    g_check_rows = rows;
    g_check_inactive_b = true;
    g_inactive_b_poison_err = false;
    for (int bx : bxs) {
        run_cta(dim3(unsigned(bx), 1u, 1u), [&]() {
            imma_gr_up_gate_mean_imma_r8_kernel<UPDATE_R>(
                lo_u32.data(), lo_sc.data(), lo_su.data(), w_up.data(),
                wu_sc.data(), wu_su.data(), gr_xn.data(),
                reinterpret_cast<float*>(split_om.data()),
                reinterpret_cast<float*>(split_ri.data()),
                prev_ao.data(), prev_inj.data(), hc_lr, rows);
        }, 128, sched_mode, true);
    }
    if (g_inactive_b_poison_err) return std::string(tag) + ": split up inactive B-slot poison leak";

    // Now test fused finish_up_imma_r8
    float* got_lo_p = with_gr_lo ? reinterpret_cast<float*>(got_lo.data()) : nullptr;
    float* got_inj_p = with_out_inj ? reinterpret_cast<float*>(got_inj.data()) : nullptr;
    g_imma_mode = 1;
    g_check_rows = rows;
    g_check_inactive_b = true;
    g_inactive_b_poison_err = false;
    for (int bx : bxs) {
        run_cta(dim3(unsigned(bx), 1u, 1u), [&]() {
            fin_fn(partials.data(), wd_sc.data(), down_scale, n_pad,
                   got_lo_p, got_inj_p, fused_inj,
                   w_up.data(), wu_sc.data(), wu_su.data(), gr_xn.data(),
                   reinterpret_cast<float*>(got_om.data()),
                   up_scale, hc_lr, rows,
                   UPDATE_R ? reinterpret_cast<float*>(got_ri.data()) : nullptr,
                   UPDATE_R ? prev_ao.data() : nullptr,
                   UPDATE_R ? prev_inj.data() : nullptr);
        }, 128, sched_mode, true);
        if (g_smem_sync_hazard) {
            return std::string(tag) + ": finish_up SMEM barrier-epoch RAW/WAR/WAW hazard on s_lo_su";
        }
        // Verify Phase-1 SMEM quantization invariants (including degenerate row_amax==0 -> lo_su==hc_lr*128).
        for (int r = 0; r < rows; ++r) {
            if (g_fin_smem.s_lo_su.raw(r) != lo_su[r]) {
                char buf[192];
                std::snprintf(buf, sizeof(buf), "%s: s_lo_su[%d] mismatch ref=%u got=%u",
                              tag, r, lo_su[r], g_fin_smem.s_lo_su.raw(r));
                return buf;
            }
            if (!bits_eq(&g_fin_smem.s_lo_sc[r], &lo_sc[r], 4u)) {
                char buf[192];
                std::snprintf(buf, sizeof(buf), "%s: s_lo_sc[%d] 0-ULP mismatch ref=%g got=%g",
                              tag, r, lo_sc[r], g_fin_smem.s_lo_sc[r]);
                return buf;
            }
        }
        for (int r = rows; r < 8; ++r) {
            if (g_fin_smem.s_lo_su.raw(r) != 0u || g_fin_smem.s_lo_sc[r] != 0.0f) {
                char buf[192];
                std::snprintf(buf, sizeof(buf), "%s: inactive row %d meta dirty su=%u sc=%g",
                              tag, r, g_fin_smem.s_lo_su.raw(r), g_fin_smem.s_lo_sc[r]);
                return buf;
            }
        }
        const int q_lim = hc_lr >> 4;
        for (int r = 0; r < 8; ++r) {
            for (int q = 0; q < 16; ++q) {
                if (r >= rows || q >= q_lim) {
                    const int sw = (r << 4) | (q ^ (r & 7));
                    const uint4 v = g_fin_smem.s_lo[sw];
                    if (v.x != 0x80808080u || v.y != 0x80808080u ||
                        v.z != 0x80808080u || v.w != 0x80808080u) {
                        char buf[192];
                        std::snprintf(buf, sizeof(buf), "%s: inactive s_lo slot (r=%d,q=%d) dirty=%08x",
                                      tag, r, q, v.x);
                        return buf;
                    }
                }
            }
        }
    }
    if (g_inactive_b_poison_err) return std::string(tag) + ": finish_up inactive B-slot poison leak";

    size_t bad = 0;
    if (!bits_eq(ref_lo.data(), got_lo.data(), (lo_n + g_n) * 4u, &bad)) {
        char buf[192];
        std::snprintf(buf, sizeof(buf), "%s: gr_lo 0-ULP mismatch word=%zu ref=%08x got=%08x",
                      tag, bad, ref_lo[bad], got_lo[bad]);
        return buf;
    }
    if (!bits_eq(ref_inj.data(), got_inj.data(), (inj_n + g_n) * 4u, &bad)) {
        char buf[192];
        std::snprintf(buf, sizeof(buf), "%s: out_inj 0-ULP mismatch word=%zu ref=%08x got=%08x",
                      tag, bad, ref_inj[bad], got_inj[bad]);
        return buf;
    }
    if (!bits_eq(ref_om.data(), got_om.data(), (om_n + g_n) * 4u, &bad)) {
        char buf[192];
        std::snprintf(buf, sizeof(buf), "%s: finish_up out_mixed 0-ULP mismatch word=%zu ref=%08x got=%08x",
                      tag, bad, ref_om[bad], got_om[bad]);
        return buf;
    }
    if (!bits_eq(ref_om.data(), split_om.data(), (om_n + g_n) * 4u, &bad)) {
        char buf[192];
        std::snprintf(buf, sizeof(buf), "%s: split_up out_mixed 0-ULP mismatch word=%zu ref=%08x got=%08x",
                      tag, bad, ref_om[bad], split_om[bad]);
        return buf;
    }
    if (!bits_eq(ref_ri.data(), got_ri.data(), (ri_n + g_n) * 4u, &bad)) {
        char buf[192];
        std::snprintf(buf, sizeof(buf), "%s: finish_up r_io 0-ULP mismatch word=%zu ref=%08x got=%08x",
                      tag, bad, ref_ri[bad], got_ri[bad]);
        return buf;
    }
    return "";
}

// ---- Hardware mprotect(PROT_READ) non-zero CTA write-prohibition witness ----
template <typename FinFn>
static void run_b16_readonly_guard(int b16, int rows, int hc_lr, bool fused_inj, FinFn fin_fn) {
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    const int n_pad = ((n_act + 63) / 64) * 64;
    const int k64 = hc_lr >> 6;
    AlignedBuf<float> partials(size_t(rows) * 4u * size_t(n_pad), 0.25f);
    AlignedBuf<float> wd_sc(size_t(n_pad), 0.1f);
    AlignedBuf<uint4> w_up(128u * size_t(k64) * 256u, make_uint4(0x81828384u, 0x85868788u, 0x898A8B8Cu, 0x8D8E8F90u));
    AlignedBuf<float> wu_sc(8192u, 0.02f);
    AlignedBuf<uint32_t> wu_su(8192u, uint32_t(hc_lr) * 128u);
    AlignedBuf<float> gr_xn(8u * 4u * 2048u, 0.5f);
    AlignedBuf<float> om(size_t(rows) * 2048u, 0.0f);

    GuardedBuf ro_lo, ro_inj;
    ro_lo.alloc_readonly(size_t(rows) * size_t(hc_lr) * sizeof(float), 0x7FC0BEEFu);
    ro_inj.alloc_readonly(size_t(rows) * 4u * sizeof(float), 0x7FC0DEADu);

    g_imma_mode = 1;
    g_check_rows = rows;
    g_check_inactive_b = true;
    g_inactive_b_poison_err = false;
    run_cta(dim3(unsigned(b16), 1u, 1u), [&]() {
        fin_fn(partials.data(), wd_sc.data(), 1.0f, n_pad,
               static_cast<float*>(ro_lo.ptr), static_cast<float*>(ro_inj.ptr), fused_inj,
               w_up.data(), wu_sc.data(), wu_su.data(), gr_xn.data(),
               om.data(), 1.0f, hc_lr, rows, nullptr, nullptr, nullptr);
    }, 128, 1, true);
}

// ---- Hardware mprotect(PROT_NONE) OOB suite ----
template <typename DownFn>
static void run_oob_down(int rows, int hc_lr, bool fused_inj, int ks, DownFn down_fn) {
    const int n_in = 8192;
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    const int n_pad = ((n_act + 63) / 64) * 64;
    const int grid_x = (n_act + 15) / 16;
    const int max_b64 = (grid_x - 1) >> 2;
    const size_t w_n = size_t(max_b64 + 1) * size_t(n_in >> 6) * 256u;

    GuardedBuf gw, gseg, gsc, gsu, gpart;
    gw.alloc_tail_none(w_n * sizeof(uint4), 16);
    // Exact tight tail for segment ks: (ks * 8 + rows) slots (last active row is ks*8 + rows - 1).
    const size_t seg_slots = size_t(ks) * 8u + size_t(rows);
    gseg.alloc_tail_none(seg_slots * 512u * sizeof(uint32_t), 16);
    gsc.alloc_tail_none(seg_slots * sizeof(float), 4);
    gsu.alloc_tail_none(seg_slots * sizeof(uint32_t), 4);
    gpart.alloc_both_none(size_t(rows) * 4u * size_t(n_pad) * sizeof(float), 16);

    std::memset(gw.ptr, 0x81, w_n * sizeof(uint4));
    std::memset(gseg.ptr, 0x7F, seg_slots * 512u * sizeof(uint32_t));
    for (size_t i = 0; i < seg_slots; ++i) {
        static_cast<float*>(gsc.ptr)[i] = 0.01f;
        static_cast<uint32_t*>(gsu.ptr)[i] = 2048u * 127u;
    }

    g_imma_mode = 1;
    g_check_rows = rows;
    g_check_inactive_b = true;
    g_inactive_b_poison_err = false;
    for (int bx : {0, grid_x - 1}) {
        run_cta(dim3(unsigned(bx), unsigned(ks), 1u), [&]() {
            down_fn(static_cast<const uint4*>(gw.ptr),
                    static_cast<const uint32_t*>(gseg.ptr),
                    static_cast<const float*>(gsc.ptr),
                    static_cast<const uint32_t*>(gsu.ptr),
                    static_cast<float*>(gpart.ptr),
                    n_in, n_pad, rows);
        }, 128, 1, true);
    }
}

template <bool UPDATE_R, typename UpFn>
static void run_oob_up(int rows, int hc_lr, UpFn up_fn) {
    const int k64 = hc_lr >> 6;
    GuardedBuf glo, gsc, gsu, gw, gwsc, gwsu, gxn, gom, gri, gao, ginj;
    glo.alloc_tail_none(size_t(rows) * 64u * sizeof(uint32_t), 16);
    gsc.alloc_tail_none(size_t(rows) * sizeof(float), 4);
    gsu.alloc_tail_none(size_t(rows) * sizeof(uint32_t), 4);
    gw.alloc_tail_none(128u * size_t(k64) * 256u * sizeof(uint4), 16);
    gwsc.alloc_tail_none(8192u * sizeof(float), 4);
    gwsu.alloc_tail_none(8192u * sizeof(uint32_t), 4);
    gxn.alloc_tail_none(size_t(rows) * 4u * 2048u * sizeof(float), 16);
    gom.alloc_both_none(size_t(rows) * 2048u * sizeof(float), 16);
    gri.alloc_both_none(size_t(rows) * 4u * 2048u * sizeof(float), 16);
    gao.alloc_tail_none(size_t(rows) * 2048u * sizeof(float), 16);
    ginj.alloc_tail_none(size_t(rows) * 4u * sizeof(float), 4);

    std::memset(glo.ptr, 0x80, size_t(rows) * 64u * sizeof(uint32_t));
    std::memset(gw.ptr, 0x80, 128u * size_t(k64) * 256u * sizeof(uint4));
    for (int r = 0; r < rows; ++r) {
        static_cast<float*>(gsc.ptr)[r] = 0.01f;
        static_cast<uint32_t*>(gsu.ptr)[r] = uint32_t(hc_lr) * 128u;
    }
    for (int i = 0; i < 8192; ++i) {
        static_cast<float*>(gwsc.ptr)[i] = 0.01f;
        static_cast<uint32_t*>(gwsu.ptr)[i] = uint32_t(hc_lr) * 128u;
    }

    g_imma_mode = 1;
    g_check_rows = rows;
    g_check_inactive_b = true;
    g_inactive_b_poison_err = false;
    for (int bx : {0, 63, 127}) {
        run_cta(dim3(unsigned(bx), 1u, 1u), [&]() {
            up_fn(static_cast<const uint32_t*>(glo.ptr),
                  static_cast<const float*>(gsc.ptr),
                  static_cast<const uint32_t*>(gsu.ptr),
                  static_cast<const uint4*>(gw.ptr),
                  static_cast<const float*>(gwsc.ptr),
                  static_cast<const uint32_t*>(gwsu.ptr),
                  static_cast<const float*>(gxn.ptr),
                  static_cast<float*>(gom.ptr),
                  static_cast<float*>(gri.ptr),
                  UPDATE_R ? static_cast<const float*>(gao.ptr) : nullptr,
                  UPDATE_R ? static_cast<const float*>(ginj.ptr) : nullptr,
                  hc_lr, rows);
        }, 128, 1, true);
    }
}

template <bool UPDATE_R, typename FinFn>
static void run_oob_fin(int rows, int hc_lr, bool fused_inj, FinFn fin_fn) {
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    const int n_pad = ((n_act + 63) / 64) * 64;
    const int k64 = hc_lr >> 6;
    GuardedBuf gpart, gwds, glo, ginj_out, gw, gwsc, gwsu, gxn, gom, gri, gao, ginj;
    gpart.alloc_tail_none(size_t(rows) * 4u * size_t(n_pad) * sizeof(float), 16);
    gwds.alloc_tail_none(size_t(n_act) * sizeof(float), 16);
    glo.alloc_both_none(size_t(rows) * size_t(hc_lr) * sizeof(float), 16);
    ginj_out.alloc_both_none(size_t(rows) * 4u * sizeof(float), 16);
    gw.alloc_tail_none(128u * size_t(k64) * 256u * sizeof(uint4), 16);
    gwsc.alloc_tail_none(8192u * sizeof(float), 4);
    gwsu.alloc_tail_none(8192u * sizeof(uint32_t), 4);
    gxn.alloc_tail_none(size_t(rows) * 4u * 2048u * sizeof(float), 16);
    gom.alloc_both_none(size_t(rows) * 2048u * sizeof(float), 16);
    gri.alloc_both_none(size_t(rows) * 4u * 2048u * sizeof(float), 16);
    gao.alloc_tail_none(size_t(rows) * 2048u * sizeof(float), 16);
    ginj.alloc_tail_none(size_t(rows) * 4u * sizeof(float), 4);

    for (size_t i = 0; i < size_t(rows) * 4u * size_t(n_pad); ++i) static_cast<float*>(gpart.ptr)[i] = 0.2f;
    for (int i = 0; i < n_act; ++i) static_cast<float*>(gwds.ptr)[i] = 0.1f;
    std::memset(gw.ptr, 0x80, 128u * size_t(k64) * 256u * sizeof(uint4));
    for (int i = 0; i < 8192; ++i) {
        static_cast<float*>(gwsc.ptr)[i] = 0.01f;
        static_cast<uint32_t*>(gwsu.ptr)[i] = uint32_t(hc_lr) * 128u;
    }

    g_imma_mode = 1;
    g_check_rows = rows;
    g_check_inactive_b = true;
    g_inactive_b_poison_err = false;
    for (int bx : {0, 1, 127}) {
        run_cta(dim3(unsigned(bx), 1u, 1u), [&]() {
            fin_fn(static_cast<const float*>(gpart.ptr),
                   static_cast<const float*>(gwds.ptr),
                   1.0f, n_pad,
                   static_cast<float*>(glo.ptr),
                   fused_inj ? static_cast<float*>(ginj_out.ptr) : nullptr,
                   fused_inj,
                   static_cast<const uint4*>(gw.ptr),
                   static_cast<const float*>(gwsc.ptr),
                   static_cast<const uint32_t*>(gwsu.ptr),
                   static_cast<const float*>(gxn.ptr),
                   static_cast<float*>(gom.ptr),
                   1.0f, hc_lr, rows,
                   UPDATE_R ? static_cast<float*>(gri.ptr) : nullptr,
                   UPDATE_R ? static_cast<const float*>(gao.ptr) : nullptr,
                   UPDATE_R ? static_cast<const float*>(ginj.ptr) : nullptr);
        }, 128, 1, true);
    }
}

// ---- Mode 0 (Barrierless Non-Commutative Hash IMMA) WAR/RAW Race Witness ----
template <typename DownFn>
static std::string verify_down_barrierless_race(const char* tag, DownFn down_fn) {
    g_seed = 0x55AA1234u;
    const int rows = 5;
    const int n_in = 8192;
    const int n_pad = 320;
    AlignedBuf<uint4> w(5u * 128u * 256u);
    for (size_t i = 0; i < w.size(); ++i) w[i] = make_uint4(rng_u32(), rng_u32(), rng_u32(), rng_u32());
    AlignedBuf<uint32_t> seg_u32(4u * 8u * 512u);
    for (size_t i = 0; i < seg_u32.size(); ++i) seg_u32[i] = rng_u32();
    AlignedBuf<float> seg_sc(4u * 8u);
    AlignedBuf<uint32_t> seg_su(4u * 8u);
    for (int i = 0; i < 32; ++i) { seg_sc[i] = rng_f32(0.1f, 0.9f); seg_su[i] = 2048u * 128u; }

    AlignedBuf<uint32_t> fwd_out(size_t(rows) * 4u * size_t(n_pad), 0u);
    AlignedBuf<uint32_t> rev_out(size_t(rows) * 4u * size_t(n_pad), 0u);
    AlignedBuf<uint32_t> ref_out(size_t(rows) * 4u * size_t(n_pad), 0u);

    g_imma_mode = 0;
    g_check_rows = rows;
    g_check_inactive_b = true;
    g_inactive_b_poison_err = false;
    run_cta(dim3(0u, 0u, 1u), [&]() {
        imma_gr_down_imma_r8_kernel(
            w.data(), seg_u32.data(), seg_sc.data(), seg_su.data(),
            reinterpret_cast<float*>(ref_out.data()), n_in, n_pad, rows);
    }, 128, 0, true);
    run_cta(dim3(0u, 0u, 1u), [&]() {
        down_fn(w.data(), seg_u32.data(), seg_sc.data(), seg_su.data(),
                reinterpret_cast<float*>(fwd_out.data()), n_in, n_pad, rows);
    }, 128, 0, true);
    run_cta(dim3(0u, 0u, 1u), [&]() {
        down_fn(w.data(), seg_u32.data(), seg_sc.data(), seg_su.data(),
                reinterpret_cast<float*>(rev_out.data()), n_in, n_pad, rows);
    }, 128, 1, true);
    if (g_inactive_b_poison_err) return std::string(tag) + ": barrierless inactive B poison";
    if (!bits_eq(ref_out.data(), fwd_out.data(), ref_out.size() * 4u) ||
        !bits_eq(ref_out.data(), rev_out.data(), ref_out.size() * 4u)) {
        return std::string(tag) + ": barrierless schedule-sensitive WAR/RAW race mismatch";
    }
    return "";
}

int main(int argc, char** argv) {
#ifdef __linux__
    prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
#endif
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <mode> [args...]\n", argv[0]);
        return 2;
    }
    const std::string mode = argv[1];

    if (mode == "oracle") {
        // CCT matrix over rows x hc_lr x UPDATE_R x fused_inj x degenerate x schedules
        struct DownRow { const char* name; int rows; int hc_lr; bool inj; int pat; int sched; bool full; };
        const DownRow down_rows[] = {
            {"d_r2_128_noinj_fwd",   2, 128, false, 0, 0, false},
            {"d_r3_128_inj_rev",     3, 128, true,  0, 1, false},
            {"d_r4_256_inj_prime",   4, 256, true,  0, 2, false},
            {"d_r5_256_noinj_inter", 5, 256, false, 0, 3, true},
            {"d_r8_256_inj_rev",     8, 256, true,  0, 1, false},
            {"d_r8_256_allFF_fwd",   8, 256, true,  1, 0, false},
            {"d_r3_256_all00_rev",   3, 256, false, 2, 1, false},
            {"d_r5_128_altFF_prime", 5, 128, true,  3, 2, false},
        };
        for (size_t i = 0; i < sizeof(down_rows) / sizeof(down_rows[0]); ++i) {
            const auto& c = down_rows[i];
            std::string err = verify_down_case(
                c.name, c.rows, c.hc_lr, c.inj, c.pat, c.sched,
                0x1001u + uint32_t(i) * 97u, imma_gr_down_imma_r8_kernel, c.full);
            if (!err.empty()) { std::fprintf(stderr, "FAIL %s\n", err.c_str()); return 1; }
        }
        // Barrierless Hash IMMA self-consistency for clean down_imma_r8
        {
            std::string err = verify_down_barrierless_race("clean_down_hash", imma_gr_down_imma_r8_kernel);
            if (!err.empty()) { std::fprintf(stderr, "FAIL %s\n", err.c_str()); return 1; }
        }

        struct UpRow { const char* name; int rows; int hc_lr; bool upd; int pat; int sched; bool full; };
        const UpRow up_rows[] = {
            {"u_r2_128_noU_fwd",   2, 128, false, 0, 0, false},
            {"u_r2_256_U_rev",     2, 256, true,  0, 1, false},
            {"u_r3_128_U_prime",   3, 128, true,  0, 2, false},
            {"u_r4_256_noU_inter", 4, 256, false, 0, 3, false},
            {"u_r5_256_U_rev",     5, 256, true,  0, 1, true},
            {"u_r8_256_noU_fwd",   8, 256, false, 0, 0, false},
            {"u_r8_128_allFF_rev", 8, 128, true,  1, 1, false},
            {"u_r4_256_zero_fwd",  4, 256, false, 2, 0, false},
        };
        for (size_t i = 0; i < sizeof(up_rows) / sizeof(up_rows[0]); ++i) {
            const auto& c = up_rows[i];
            std::string err = c.upd
                ? verify_up_case<true>(c.name, c.rows, c.hc_lr, c.pat, c.sched,
                                       0x2001u + uint32_t(i) * 131u,
                                       imma_gr_up_gate_mean_imma_r8_kernel<true>, c.full)
                : verify_up_case<false>(c.name, c.rows, c.hc_lr, c.pat, c.sched,
                                        0x2001u + uint32_t(i) * 131u,
                                        imma_gr_up_gate_mean_imma_r8_kernel<false>, c.full);
            if (!err.empty()) { std::fprintf(stderr, "FAIL %s\n", err.c_str()); return 1; }
        }

        struct FinRow {
            const char* name; int rows; int hc_lr; bool upd; bool inj;
            bool w_lo; bool w_inj; bool degen; float ds; float us; int sched; bool full;
        };
        const FinRow fin_rows[] = {
            {"f_r2_128_noU_noinj_fwd",   2, 128, false, false, true,  false, false,  1.0f,  1.0f, 0, false},
            {"f_r2_256_U_inj_rev",       2, 256, true,  true,  true,  true,  true,   0.75f, 1.25f, 1, false},
            {"f_r3_128_U_inj_prime",     3, 128, true,  true,  true,  true,  true,  -0.5f,  0.8f, 2, false},
            {"f_r4_256_noU_inj_inter",   4, 256, false, true,  true,  true,  true,   1.2f, -0.6f, 3, false},
            {"f_r4_256_null_lo_inj_fwd", 4, 256, false, true,  false, false, false,  1.0f,  1.0f, 0, false},
            {"f_r5_256_U_inj_rev_full",  5, 256, true,  true,  true,  true,  true,   0.9f,  1.1f, 1, true},
            {"f_r8_128_noU_noinj_prime", 8, 128, false, false, true,  true,  true,   0.6f,  0.7f, 2, false},
            {"f_r8_256_U_inj_rev",       8, 256, true,  true,  true,  true,  false, -1.1f, -0.9f, 1, false},
        };
        for (size_t i = 0; i < sizeof(fin_rows) / sizeof(fin_rows[0]); ++i) {
            const auto& c = fin_rows[i];
            std::string err = c.upd
                ? verify_fin_case<true>(c.name, c.rows, c.hc_lr, c.inj, c.w_lo, c.w_inj, c.degen,
                                        c.ds, c.us, c.sched, 0x3001u + uint32_t(i) * 157u,
                                        imma_gr_finish_up_imma_r8_kernel<true>, c.full)
                : verify_fin_case<false>(c.name, c.rows, c.hc_lr, c.inj, c.w_lo, c.w_inj, c.degen,
                                         c.ds, c.us, c.sched, 0x3001u + uint32_t(i) * 157u,
                                         imma_gr_finish_up_imma_r8_kernel<false>, c.full);
            if (!err.empty()) { std::fprintf(stderr, "FAIL %s\n", err.c_str()); return 1; }
        }
        // Hardware PROT_READ verification: b16 > 0 MUST NOT write gr_lo or out_inj.
        for (int b16 : {1, 2, 63, 127}) {
            run_b16_readonly_guard(b16, 4, 256, true, imma_gr_finish_up_imma_r8_kernel<false>);
            run_b16_readonly_guard(b16, 3, 128, true, imma_gr_finish_up_imma_r8_kernel<false>);
        }
        std::printf("X39_GR_R8_ORACLE_OK\n");
        return 0;
    }

    if (mode == "oob") {
        // Test hardware PROT_NONE guards across degenerate boundaries for all 3 kernels.
        for (int rows : {2, 3, 5, 8}) {
            for (int hc_lr : {128, 256}) {
                for (bool inj : {false, true}) {
                    for (int ks : {0, 3}) {
                        run_oob_down(rows, hc_lr, inj, ks, imma_gr_down_imma_r8_kernel);
                    }
                    run_oob_fin<false>(rows, hc_lr, inj, imma_gr_finish_up_imma_r8_kernel<false>);
                    run_oob_fin<true>(rows, hc_lr, inj, imma_gr_finish_up_imma_r8_kernel<true>);
                }
                run_oob_up<false>(rows, hc_lr, imma_gr_up_gate_mean_imma_r8_kernel<false>);
                run_oob_up<true>(rows, hc_lr, imma_gr_up_gate_mean_imma_r8_kernel<true>);
            }
        }
        std::printf("X39_GR_R8_OOB_OK\n");
        return 0;
    }

    if (mode == "oob_positive_witness") {
        // Must trap with SIGSEGV to prove GuardedBuf PROT_NONE actually enforces hardware OOB.
        GuardedBuf g;
        g.alloc_tail_none(64, 16);
        volatile char* p = static_cast<volatile char*>(g.ptr);
        volatile char sink = p[64];
        (void)sink;
        return 0;
    }

    if (mode == "mutant") {
        if (argc < 3) return 2;
        const std::string m = argv[2];
        try {
            if (m == "DM1_DROP_SLO_INIT") {
                std::string err = verify_fin_case<false>(
                    m.c_str(), 3, 256, true, true, true, false, 1.0f, 1.0f, 1, 0x9001u,
                    dm1_drop_slo_init::imma_gr_finish_up_imma_r8_kernel<false>);
                return err.empty() ? 0 : 10;
            }
            if (m == "DM2_BAD_FIN_SWIZZLE") {
                std::string err = verify_fin_case<false>(
                    m.c_str(), 4, 256, true, true, true, false, 1.0f, 1.0f, 0, 0x9002u,
                    dm2_bad_fin_swizzle::imma_gr_finish_up_imma_r8_kernel<false>);
                return err.empty() ? 0 : 10;
            }
            if (m == "DM3_DROP_B16_ZERO_GRLO") {
                run_b16_readonly_guard(1, 4, 256, true, dm3_drop_b16_grlo::imma_gr_finish_up_imma_r8_kernel<false>);
                return 0;
            }
            if (m == "DM4_DROP_B16_ZERO_INJ") {
                run_b16_readonly_guard(1, 4, 256, true, dm4_drop_b16_inj::imma_gr_finish_up_imma_r8_kernel<false>);
                return 0;
            }
            if (m == "DM5_DROP_SYNC_A") {
                std::string err = verify_fin_case<false>(
                    m.c_str(), 4, 256, true, true, true, false, 1.0f, 1.0f, 0, 0x9005u,
                    dm5_drop_sync_a::imma_gr_finish_up_imma_r8_kernel<false>);
                return err.empty() ? 0 : 10;
            }
            if (m == "DM6_DROP_SYNC_B") {
                std::string err = verify_fin_case<false>(
                    m.c_str(), 4, 256, true, true, true, false, 1.0f, 1.0f, 0, 0x9006u,
                    dm6_drop_sync_b::imma_gr_finish_up_imma_r8_kernel<false>);
                return err.empty() ? 0 : 10;
            }
            if (m == "DM7_DROP_FINAL_SU_SYNC") {
                std::string err = verify_fin_case<false>(
                    m.c_str(), 4, 256, true, true, true, false, 1.0f, 1.0f, 1, 0x9007u,
                    dm7_drop_final_su_sync::imma_gr_finish_up_imma_r8_kernel<false>);
                return err.empty() ? 0 : 10;
            }
            if (m == "DM7B_DROP_PRE_SU_SYNC") {
                std::string err = verify_fin_case<false>(
                    m.c_str(), 4, 256, true, true, true, false, 1.0f, 1.0f, 0, 0x907Bu,
                    dm7b_drop_pre_su_sync::imma_gr_finish_up_imma_r8_kernel<false>);
                return err.empty() ? 0 : 10;
            }
            if (m == "DM8_ZERO_ROW_WRONG_SU") {
                std::string err = verify_fin_case<false>(
                    m.c_str(), 3, 256, true, true, true, true, 1.0f, 1.0f, 0, 0x9008u,
                    dm8_zero_row_wrong_su::imma_gr_finish_up_imma_r8_kernel<false>);
                return err.empty() ? 0 : 10;
            }
            if (m == "DM9_BAD_FMA_ASSOC") {
                std::string err = verify_up_case<false>(
                    m.c_str(), 4, 256, 0, 0, 0x9009u,
                    dm9_bad_fma_assoc::imma_gr_up_gate_mean_imma_r8_kernel<false>);
                return err.empty() ? 0 : 10;
            }
            if (m == "DM10_DOWN_DROP_WAR_KT0") {
                std::string err = verify_down_barrierless_race(
                    m.c_str(), dm10_down_drop_war_kt0::imma_gr_down_imma_r8_kernel);
                return err.empty() ? 0 : 10;
            }
            if (m == "DM11_DOWN_DROP_SW_WAR") {
                std::string err = verify_down_barrierless_race(
                    m.c_str(), dm11_down_drop_sw_war::imma_gr_down_imma_r8_kernel);
                return err.empty() ? 0 : 10;
            }
            if (m == "DM12_DOWN_BAD_SWIZZLE") {
                std::string err = verify_down_case(
                    m.c_str(), 5, 256, true, 0, 0, 0x9012u,
                    dm12_down_bad_swizzle::imma_gr_down_imma_r8_kernel);
                return err.empty() ? 0 : 10;
            }
            if (m == "DM13_DOWN_DROP_ROWS_GUARD") {
                run_oob_down(3, 256, false, 3, dm13_down_drop_rows_guard::imma_gr_down_imma_r8_kernel);
                return 0;
            }
            if (m == "DM14_UP_DROP_ROWS_SAFE") {
                run_oob_up<false>(3, 256, dm14_up_drop_rows_safe::imma_gr_up_gate_mean_imma_r8_kernel<false>);
                return 0;
            }
            if (m == "DM17_FIN_DROP_IDX_N4") {
                std::string err = verify_fin_case<false>(
                    m.c_str(), 4, 128, false, true, false, false, 1.0f, 1.0f, 0, 0x9017u,
                    dm17_fin_drop_idx_n4::imma_gr_finish_up_imma_r8_kernel<false>);
                return err.empty() ? 0 : 10;
            }
        } catch (const std::exception& e) {
            std::printf("MUTANT_EXCEPTION %s: %s\n", m.c_str(), e.what());
            return 11;
        }
        return 2;
    }

    return 2;
}
"""


# ============================================================================
# R5 Live Host Dispatch Harness Template
# ============================================================================
HOST_DISPATCH_TEMPLATE = r"""
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#ifdef __linux__
#include <sys/prctl.h>
#endif

struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
using cudaStream_t = void*;

inline size_t imma_align16(size_t n) noexcept { return (n + 15u) & ~size_t(15u); }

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

struct ImmaGrFusedMoeCombine {
    const float* fo = nullptr;
    const float* sg = nullptr;
    const float* d = nullptr;
    const float* w = nullptr;
    const float* inject = nullptr;
    int n_used = 0;
};

struct LaunchRec {
    std::string kname;
    std::string targs;
    dim3 grid;
    unsigned block = 0;
    void* stream = nullptr;
    const void* p0 = nullptr;
    const void* p1 = nullptr;
    const void* p2 = nullptr;
    int i0 = 0;
    int i1 = 0;
};

static LaunchRec g_cur;
static std::vector<LaunchRec> g_log;

static void set_launch(const char* kname, const char* targs, dim3 grid, unsigned blk, void* st) {
    g_cur = LaunchRec{kname, targs, grid, blk, st, nullptr, nullptr, nullptr, 0, 0};
}

template <bool DO_MOE, bool WRITE_PREV, bool WRITE_R_INPLACE = false>
static void stub_imma_gr_prep_norm_quant_kernel(
    float*, const float*, const float*, const float*, const float*, const float*,
    const float*, const float*, const uint16_t*, float*, float* comb_out,
    uint32_t* seg_u32, float*, uint32_t*, int, float) {
    g_cur.p0 = comb_out;
    g_cur.p1 = seg_u32;
    g_log.push_back(g_cur);
}

static void stub_imma_gr_down_imma_r8_kernel(
    const uint4*, const uint32_t* seg_u32, const float*, const uint32_t*,
    float*, int n_in, int n_pad, int rows) {
    g_cur.p0 = seg_u32;
    g_cur.i0 = n_in;
    g_cur.i1 = rows;
    (void)n_pad;
    g_log.push_back(g_cur);
}

template <int R, bool IS_U4>
static void stub_imma_gr_down_prequant_rN_kernel(
    const uint4*, const uint32_t* seg_u32, const float*, const uint32_t*,
    float*, int n_in, int n_pad, int rows) {
    g_cur.p0 = seg_u32;
    g_cur.i0 = n_in;
    g_cur.i1 = rows;
    (void)n_pad;
    g_log.push_back(g_cur);
}

template <bool UPDATE_R>
static void stub_imma_gr_finish_up_imma_r8_kernel(
    const float*, const float*, float, int, float* gr_lo, float* out_inj, bool,
    const uint4*, const float*, const uint32_t*, const float*, float*,
    float, int hc_lr, int rows, float*, const float* prev_ao, const float* prev_inj) {
    g_cur.p0 = prev_ao;
    g_cur.p1 = prev_inj;
    g_cur.p2 = gr_lo;
    (void)out_inj;
    g_cur.i0 = hc_lr;
    g_cur.i1 = rows;
    g_log.push_back(g_cur);
}

static void stub_imma_gr_finish_lo_quant_kernel(
    const float*, const float*, float, int, float*, float*, bool,
    uint32_t* lo_u32, float* lo_sc, uint32_t* lo_su, float, int hc_lr) {
    g_cur.p0 = lo_u32;
    g_cur.p1 = lo_sc;
    g_cur.p2 = lo_su;
    g_cur.i0 = hc_lr;
    g_log.push_back(g_cur);
}

template <bool UPDATE_R>
static void stub_imma_gr_up_gate_mean_imma_r8_kernel(
    const uint32_t* lo_u32, const float* lo_sc, const uint32_t* lo_su,
    const uint4*, const float*, const uint32_t*, const float*, float*,
    float*, const float* prev_ao, const float* prev_inj, int hc_lr, int rows) {
    g_cur.p0 = prev_ao;
    g_cur.p1 = prev_inj;
    g_cur.p2 = lo_u32;
    (void)lo_sc;
    (void)lo_su;
    g_cur.i0 = hc_lr;
    g_cur.i1 = rows;
    g_log.push_back(g_cur);
}

@FN_ENV_ENABLE@
@FN_ENV_FUSE@
@FN_ENV_DOWN@

@FN_HOST@

namespace mut_bad_fuse2 {
@FN_HOST_MUT_FUSE2@
}

namespace mut_allow_r1 {
@FN_HOST_MUT_ALLOW_R1@
}

static void print_log(bool ok) {
    std::printf("OK=%d COUNT=%zu\n", ok ? 1 : 0, g_log.size());
    for (size_t i = 0; i < g_log.size(); ++i) {
        const auto& r = g_log[i];
        std::printf("L%zu %s<%s> grid=(%u,%u,%u) blk=%u p0_nz=%d p1_nz=%d p2_nz=%d i0=%d i1=%d\n",
                    i, r.kname.c_str(), r.targs.c_str(),
                    r.grid.x, r.grid.y, r.grid.z, r.block,
                    r.p0 != nullptr ? 1 : 0,
                    r.p1 != nullptr ? 1 : 0,
                    r.p2 != nullptr ? 1 : 0,
                    r.i0, r.i1);
    }
    if (g_log.size() >= 3) {
        // Check comb_buf / lo_u32 pointer handoff equality
        const bool prep_to_fin_ao = (g_log[0].p0 != nullptr && g_log[0].p0 == g_log[2].p0);
        const bool fin_to_up_lo = (g_log.size() == 4 && g_log[2].p0 != nullptr && g_log[2].p0 == g_log[3].p2);
        const bool prep_to_up_ao = (g_log.size() == 4 && g_log[0].p0 != nullptr && g_log[0].p0 == g_log[3].p0);
        const bool lo_aligned = (g_log.size() == 4 && (reinterpret_cast<uintptr_t>(g_log[2].p0) & 15u) == 0u);
        std::printf("HANDOFF prep_fin_ao=%d prep_up_ao=%d fin_up_lo=%d lo_a16=%d\n",
                    prep_to_fin_ao ? 1 : 0, prep_to_up_ao ? 1 : 0,
                    fin_to_up_lo ? 1 : 0, lo_aligned ? 1 : 0);
    }
}

int main(int argc, char** argv) {
#ifdef __linux__
    prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
#endif
    if (argc < 2) return 2;
    const std::string tag = argv[1];

    alignas(64) static uint8_t b_wd[4096];
    alignas(64) static uint8_t b_wu[4096];
    alignas(64) static uint8_t b_rio[4096];
    alignas(64) static uint8_t b_bo[4096];
    alignas(64) static uint8_t b_pinj[256];
    alignas(64) static uint8_t b_wn[4096];
    alignas(64) static uint8_t b_xn[4096];
    alignas(64) static uint8_t b_lo[4096];
    alignas(64) static uint8_t b_oinj[256];
    alignas(64) static uint8_t b_om[4096];
    alignas(64) static uint8_t b_fo[4096];
    alignas(64) static uint8_t b_sg[256];
    alignas(64) static uint8_t b_d[4096];
    alignas(64) static uint8_t b_w[256];
    alignas(64) static uint8_t b_minj[256];
    alignas(64) static uint8_t b_work[512 * 1024];

    int rows = (argc >= 3) ? std::atoi(argv[2]) : 4;
    int hc_lr = (argc >= 4) ? std::atoi(argv[3]) : 256;
    bool fused_inj = (argc >= 5) ? (std::atoi(argv[4]) != 0) : true;
    int path_mode = (argc >= 6) ? std::atoi(argv[5]) : 0; // 0=plain, 1=write_prev, 2=do_moe

    ImmaGrMatDesc wd{};
    wd.base = b_wd;
    wd.scales_off = 256;
    wd.wsums_off = 512;
    wd.n_in = 8192;
    wd.n_out = fused_inj ? (hc_lr + 4) : hc_lr;
    wd.n_out_padded = ((wd.n_out + 63) / 64) * 64;
    wd.is_u4 = false;

    ImmaGrMatDesc wu{};
    wu.base = b_wu;
    wu.scales_off = 256;
    wu.wsums_off = 512;
    wu.n_in = hc_lr;
    wu.n_out = 8192;
    wu.n_out_padded = 8192;
    wu.is_u4 = false;

    float* r_io = reinterpret_cast<float*>(b_rio);
    const float* block_out = (path_mode == 1) ? reinterpret_cast<const float*>(b_bo) : nullptr;
    const float* prev_inj = (path_mode == 1) ? reinterpret_cast<const float*>(b_pinj) : nullptr;
    const float* w_norm = reinterpret_cast<const float*>(b_wn);
    float* gr_xn = reinterpret_cast<float*>(b_xn);
    float* gr_lo = reinterpret_cast<float*>(b_lo);
    float* out_inj = fused_inj ? reinterpret_cast<float*>(b_oinj) : nullptr;
    float* out_mixed = reinterpret_cast<float*>(b_om);
    int hc = 4;
    int n_embd = 2048;
    bool write_prev = (path_mode == 1);
    ImmaGrFusedMoeCombine mc{
        reinterpret_cast<const float*>(b_fo),
        reinterpret_cast<const float*>(b_sg),
        reinterpret_cast<const float*>(b_d),
        reinterpret_cast<const float*>(b_w),
        reinterpret_cast<const float*>(b_minj),
        8,
    };
    const ImmaGrFusedMoeCombine* mc_p = (path_mode == 2) ? &mc : nullptr;
    void* work = b_work;
    size_t work_bytes = sizeof(b_work);
    void* stream = reinterpret_cast<void*>(uintptr_t(0x1000));

    // Apply targeted edge/fault mutations per tag
    if (tag == "wd_u4") wd.is_u4 = true;
    else if (tag == "wu_u4") wu.is_u4 = true;
    else if (tag == "both_u4") { wd.is_u4 = true; wu.is_u4 = true; }
    else if (tag == "gr_lo_null") gr_lo = nullptr;
    else if (tag == "gr_lo_misalign") gr_lo = reinterpret_cast<float*>(b_lo + 4);
    else if (tag == "wd_sc_misalign") wd.scales_off = 260;
    else if (tag == "rio_misalign") r_io = reinterpret_cast<float*>(b_rio + 4);
    else if (tag == "work_misalign") work = b_work + 4;
    else if (tag == "bo_misalign") { path_mode = 1; write_prev = true; block_out = reinterpret_cast<const float*>(b_bo + 4); prev_inj = reinterpret_cast<const float*>(b_pinj); }
    else if (tag == "fo_misalign") { path_mode = 2; mc.fo = reinterpret_cast<const float*>(b_fo + 4); mc_p = &mc; }
    else if (tag == "alias_bo_om") { path_mode = 1; write_prev = true; block_out = out_mixed; prev_inj = reinterpret_cast<const float*>(b_pinj); }
    else if (tag == "alias_pinj_oinj") { path_mode = 1; write_prev = true; block_out = reinterpret_cast<const float*>(b_bo); prev_inj = out_inj; }
    else if (tag == "alias_minj_oinj") { path_mode = 2; mc.inject = out_inj; mc_p = &mc; }
    else if (tag == "moe_and_wp") { write_prev = true; mc_p = &mc; }
    else if (tag == "moe_nused_0") { mc.n_used = 0; mc_p = &mc; }
    else if (tag == "moe_nused_17") { mc.n_used = 17; mc_p = &mc; }
    else if (tag == "bad_hc") hc = 2;
    else if (tag == "bad_nembd") n_embd = 1024;
    else if (tag == "bad_wd_nin") wd.n_in = 4096;
    else if (tag == "bad_hclr_192") { hc_lr = 192; wu.n_in = 192; }
    else if (tag == "bad_npad") wd.n_out_padded = wd.n_out + 16;
    else if (tag == "bad_nout_short") { wd.n_out = hc_lr; wd.n_out_padded = ((hc_lr + 63) / 64) * 64; }
    else if (tag == "null_stream") stream = nullptr;
    else if (tag == "work_exact" || tag == "work_short1") {
        const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(wd.n_out_padded) * sizeof(float));
        const size_t comb_b = (mc_p != nullptr) ? imma_align16(size_t(rows) * 2048u * sizeof(float)) : 0u;
        const size_t seg_u32_b = imma_align16(4u * 8u * 512u * sizeof(uint32_t));
        const size_t seg_meta_b = imma_align16(4u * 8u * (sizeof(float) + sizeof(uint32_t)));
        work_bytes = part_b + comb_b + seg_u32_b + seg_meta_b - (tag == "work_short1" ? 1u : 0u);
    }

    g_log.clear();
    bool ok = false;
    if (tag == "mut_bad_fuse2") {
        ok = mut_bad_fuse2::imma_gr_r8_imma_norm_down_and_up_gate_mean(
            wd, wu, r_io, block_out, prev_inj, w_norm, gr_xn, gr_lo, out_inj, out_mixed,
            hc_lr, n_embd, hc, rows, 1e-6f, write_prev, fused_inj, mc_p, work, work_bytes, stream);
    } else if (tag == "mut_allow_r1") {
        ok = mut_allow_r1::imma_gr_r8_imma_norm_down_and_up_gate_mean(
            wd, wu, r_io, block_out, prev_inj, w_norm, gr_xn, gr_lo, out_inj, out_mixed,
            hc_lr, n_embd, hc, rows, 1e-6f, write_prev, fused_inj, mc_p, work, work_bytes, stream);
    } else {
        ok = imma_gr_r8_imma_norm_down_and_up_gate_mean(
            wd, wu, r_io, block_out, prev_inj, w_norm, gr_xn, gr_lo, out_inj, out_mixed,
            hc_lr, n_embd, hc, rows, 1e-6f, write_prev, fused_inj, mc_p, work, work_bytes, stream);
    }
    print_log(ok);
    return 0;
}
"""


def parse_host_output(stdout: str) -> Dict[str, object]:
    lines = [l.strip() for l in stdout.splitlines() if l.strip()]
    m = re.match(r"OK=(\d+)\s+COUNT=(\d+)", lines[0])
    assert m, f"unexpected host probe header: {stdout!r}"
    ok = m.group(1) == "1"
    count = int(m.group(2))
    launches: List[Dict[str, object]] = []
    handoff: Dict[str, int] = {}
    for line in lines[1:]:
        lm = re.match(
            r"L\d+\s+(\w+)<([^>]*)>\s+grid=\((\d+),(\d+),(\d+)\)\s+blk=(\d+)\s+"
            r"p0_nz=(\d+)\s+p1_nz=(\d+)\s+p2_nz=(\d+)\s+i0=(-?\d+)\s+i1=(-?\d+)",
            line,
        )
        if lm:
            launches.append(
                {
                    "kname": lm.group(1),
                    "targs": lm.group(2).replace(" ", ""),
                    "grid": (int(lm.group(3)), int(lm.group(4)), int(lm.group(5))),
                    "blk": int(lm.group(6)),
                    "p0_nz": int(lm.group(7)),
                    "p1_nz": int(lm.group(8)),
                    "p2_nz": int(lm.group(9)),
                    "i0": int(lm.group(10)),
                    "i1": int(lm.group(11)),
                }
            )
            continue
        hm = re.match(r"HANDOFF\s+(.*)", line)
        if hm:
            for tok in hm.group(1).split():
                k, v = tok.split("=")
                handoff[k] = int(v)
    assert len(launches) == count, f"launch count mismatch: {count} vs {len(launches)}"
    return {"ok": ok, "count": count, "launches": launches, "handoff": handoff}


class TestWaveX39GrR8Imma(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hip_raw = HIP_SRC.read_text(encoding="utf-8")
        cls.hpp_raw = HPP_SRC.read_text(encoding="utf-8")
        cls.seams_raw = SEAMS_SRC.read_text(encoding="utf-8")
        cls.hip_clean = strip_comments(cls.hip_raw)
        cls.hpp_clean = strip_comments(cls.hpp_raw)
        cls.seams_clean = strip_comments(cls.seams_raw)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.td = pathlib.Path(cls.tmp.name)
        cls._oracle_bin: Optional[pathlib.Path] = None
        cls._host_bin: Optional[pathlib.Path] = None

    @classmethod
    def _build_oracle_bin(cls) -> pathlib.Path:
        if cls._oracle_bin is not None:
            return cls._oracle_bin

        helpers = [
            "imma_tree32_max_f",
            "imma_tree32_sum_u",
            "imma_block_max_256_smem",
            "imma_block_sum_u_256_smem",
            "imma_reduce4_u32_smem",
            "imma_reduce4_u32_pair_smem",
            "pack4_u8_from_f4",
        ]
        parts = [FIBER_ORACLE_PRELUDE]
        for h in helpers:
            fn = extract_fn_def(cls.hip_clean, h)
            assert fn is not None, f"missing helper {h}"
            parts.append(fn)

        for ref_k in (K_DOWN_REF, K_FIN_REF, K_UP_REF):
            fn = extract_fn_def(cls.hip_clean, ref_k)
            assert fn is not None, f"missing reference kernel {ref_k}"
            parts.append(fn)

        dk_raw = extract_fn_def(cls.hip_clean, K_DOWN_NEW)
        uk_raw = extract_fn_def(cls.hip_clean, K_UP_NEW)
        fk_raw = extract_fn_def(cls.hip_clean, K_FIN_NEW)
        assert dk_raw is not None, f"missing {K_DOWN_NEW}"
        assert uk_raw is not None, f"missing {K_UP_NEW}"
        assert fk_raw is not None, f"missing {K_FIN_NEW}"

        dk = bind_down_smem(dk_raw)
        uk = bind_up_smem(uk_raw)
        fk = bind_fin_smem(fk_raw)
        parts.extend([dk, uk, fk])

        # 16 live-compiled single-fault dynamic kernel mutants in isolated namespaces
        # Build DM5 (drop Sync A), DM6 (drop Sync B), DM7B (drop pre-su sync), DM7 (drop final s_lo_su sync)
        fk_syncs = list(re.finditer(r"__syncthreads\s*\(\s*\)\s*;", fk))
        assert len(fk_syncs) >= 4, "expected >=4 __syncthreads() in finish_up kernel"
        fk_drop_a = fk[: fk_syncs[0].start()] + fk[fk_syncs[0].end() :]
        fk_drop_b = fk[: fk_syncs[1].start()] + fk[fk_syncs[1].end() :]
        fk_drop_pre_su = fk[: fk_syncs[2].start()] + fk[fk_syncs[2].end() :]
        fk_drop_final = fk[: fk_syncs[3].start()] + fk[fk_syncs[3].end() :]

        # Build DM11 (drop WAR barrier immediately preceding sm.s_w[lane] = wsum)
        m_sw = re.search(r"sm\.s_w\s*\[\s*lane\s*\]\s*=", dk)
        assert m_sw is not None, "missing sm.s_w[lane] = in down kernel"
        dk_syncs_before_sw = list(re.finditer(r"__syncthreads\s*\(\s*\)\s*;", dk[: m_sw.start()]))
        assert dk_syncs_before_sw, "missing WAR barrier before sm.s_w"
        last_sw_sync = dk_syncs_before_sw[-1]
        dk_drop_sw_war = dk[: last_sw_sync.start()] + dk[last_sw_sync.end() :]

        dynamic_mutants = [
            (
                "dm1_drop_slo_init",
                replace_once(
                    fk,
                    "s_lo[lane] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);",
                    "/* MUTANT: dropped s_lo neutral init */",
                ),
            ),
            (
                "dm2_bad_fin_swizzle",
                replace_once(fk, "((lane >> 2) ^ (r & 7))", "(lane >> 2)"),
            ),
            (
                "dm3_drop_b16_grlo",
                replace_once(fk, "if (b16 == 0 && gr_lo)", "if (gr_lo)"),
            ),
            (
                "dm4_drop_b16_inj",
                replace_once(
                    fk,
                    "if (b16 == 0 && fused_inj && out_inj && lane < 4)",
                    "if (fused_inj && out_inj && lane < 4)",
                ),
            ),
            ("dm5_drop_sync_a", fk_drop_a),
            ("dm6_drop_sync_b", fk_drop_b),
            ("dm7_drop_final_su_sync", fk_drop_final),
            ("dm7b_drop_pre_su_sync", fk_drop_pre_su),
            (
                "dm8_zero_row_wrong_su",
                replace_once(fk, "lsum = 4u * 128u;", "lsum = 0u;"),
            ),
            (
                "dm9_bad_fma_assoc",
                replace_once(
                    uk,
                    "out_mixed[size_t(c8) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;",
                    "out_mixed[size_t(c8) * 2048u + size_t(d)] = (m0 + (mh01 - m0) + m2 + (mh23 - m2)) * 0.25f;",
                ),
            ),
            (
                "dm10_down_drop_war_kt0",
                replace_once(dk, "if (kt0 > 0) __syncthreads();", "/* MUTANT: dropped kt0 WAR */"),
            ),
            ("dm11_down_drop_sw_war", dk_drop_sw_war),
            (
                "dm12_down_bad_swizzle",
                replace_once(dk, "(bx_q ^ (bx_r & 7))", "(bx_q ^ (bx_r & 3))"),
            ),
            (
                "dm13_down_drop_rows_guard",
                replace_once(dk, "if (c8 < rows && mr < n_out_padded)", "if (mr < n_out_padded)"),
            ),
            (
                "dm14_up_drop_rows_safe",
                replace_once(
                    replace_once(uk, "const bool act_x = (bx_r < rows) && (bx_q < q_lim);", "const bool act_x = (bx_q < q_lim);"),
                    "const int bx_r_safe = act_x ? bx_r : 0;",
                    "const int bx_r_safe = bx_r;",
                ),
            ),
            (
                "dm17_fin_drop_idx_n4",
                replace_once(
                    fk,
                    "if (idx < n4) m = fmaxf(m, s_qf[idx]);",
                    "m = fmaxf(m, s_qf[idx]); /* MUTANT: dropped idx < n4 guard */",
                ),
            ),
        ]
        for ns, code in dynamic_mutants:
            parts.append(f"namespace {ns} {{\n{code}\n}}")

        parts.append(FIBER_ORACLE_MAIN)
        cls._oracle_bin = compile_cpp("\n".join(parts), cls.td / "gr_r8_oracle")
        return cls._oracle_bin

    @classmethod
    def _build_host_bin(cls) -> pathlib.Path:
        if cls._host_bin is not None:
            return cls._host_bin
        fn_en = extract_fn_def(cls.hip_clean, FN_ENV_ENABLE)
        fn_fu = extract_fn_def(cls.hip_clean, FN_ENV_FUSE)
        fn_dn = extract_fn_def(cls.hip_clean, FN_ENV_DOWN)
        fn_host = extract_fn_def(cls.hip_clean, HOST_NEW)
        assert fn_en and fn_fu and fn_dn and fn_host, "missing env or host entry for R5"
        rewritten = rewrite_chevron_launches(fn_host)
        mut_fuse2 = replace_once(rewritten, "(fuse_mode == 2 && rows <= 4)", "(fuse_mode == 2 && rows <= 8)")
        mut_allow_r1 = replace_once(rewritten, "rows < 2 || rows > 8", "rows < 1 || rows > 8")
        src = (
            HOST_DISPATCH_TEMPLATE.replace("@FN_ENV_ENABLE@", fn_en)
            .replace("@FN_ENV_FUSE@", fn_fu)
            .replace("@FN_ENV_DOWN@", fn_dn)
            .replace("@FN_HOST@", rewritten)
            .replace("@FN_HOST_MUT_FUSE2@", mut_fuse2)
            .replace("@FN_HOST_MUT_ALLOW_R1@", mut_allow_r1)
        )
        cls._host_bin = compile_cpp(src, cls.td / "gr_r8_host_probe")
        return cls._host_bin

    # ------------------------------------------------------------------
    # R1: Fail-closed env switches subprocess CCT
    # ------------------------------------------------------------------
    def test_r1_fail_closed_env_cct(self) -> None:
        fn_en = extract_fn_def(self.hip_clean, FN_ENV_ENABLE)
        fn_fu = extract_fn_def(self.hip_clean, FN_ENV_FUSE)
        fn_dn = extract_fn_def(self.hip_clean, FN_ENV_DOWN)
        self.assertIsNotNone(fn_en, f"missing {FN_ENV_ENABLE}")
        self.assertIsNotNone(fn_fu, f"missing {FN_ENV_FUSE}")
        self.assertIsNotNone(fn_dn, f"missing {FN_ENV_DOWN}")
        src = (
            ENV_PROBE_TEMPLATE.replace("@FN_ENABLE@", fn_en or "")
            .replace("@FN_FUSE@", fn_fu or "")
            .replace("@FN_DOWN@", fn_dn or "")
        )
        exe = compile_cpp(src, self.td / "env_probe")

        # Compact CCT table: (cmd, env_var, value, expect_abort, expect_stdout, sibling_overrides)
        table = [
            # HERD_MUSA_GR_R8_IMMA (default ON)
            ("enable", ENV_ENABLE, None,   False, "1", {ENV_FUSE: "0", ENV_DOWN: "1"}),
            ("enable", ENV_ENABLE, "",     False, "1", {}),
            ("enable", ENV_ENABLE, "1",    False, "1", {}),
            ("enable", ENV_ENABLE, "0",    False, "0", {ENV_FUSE: "3", ENV_DOWN: "1"}),
            ("enable", ENV_ENABLE, "2",    True,  None, {}),
            ("enable", ENV_ENABLE, "-1",   True,  None, {}),
            ("enable", ENV_ENABLE, "true", True,  None, {}),
            ("enable", ENV_ENABLE, "01",   True,  None, {}),
            ("enable", ENV_ENABLE, "1 ",   True,  None, {}),
            ("enable", ENV_ENABLE, " 0",   True,  None, {}),
            # HERD_MUSA_GR_R8_IMMA_FUSE_FINISH (default 0, accepts 0|1|2|3)
            ("fuse",   ENV_FUSE,   None,   False, "0", {ENV_ENABLE: "0", ENV_DOWN: "1"}),
            ("fuse",   ENV_FUSE,   "",     False, "0", {}),
            ("fuse",   ENV_FUSE,   "0",    False, "0", {}),
            ("fuse",   ENV_FUSE,   "1",    False, "1", {}),
            ("fuse",   ENV_FUSE,   "2",    False, "2", {}),
            ("fuse",   ENV_FUSE,   "3",    False, "3", {}),
            ("fuse",   ENV_FUSE,   "4",    True,  None, {}),
            ("fuse",   ENV_FUSE,   "-1",   True,  None, {}),
            ("fuse",   ENV_FUSE,   "true", True,  None, {}),
            ("fuse",   ENV_FUSE,   "02",   True,  None, {}),
            ("fuse",   ENV_FUSE,   "2 ",   True,  None, {}),
            ("fuse",   ENV_FUSE,   " 3",   True,  None, {}),
            # HERD_MUSA_GR_R8_IMMA_DOWN (default OFF)
            ("down",   ENV_DOWN,   None,   False, "0", {ENV_ENABLE: "1", ENV_FUSE: "3"}),
            ("down",   ENV_DOWN,   "",     False, "0", {}),
            ("down",   ENV_DOWN,   "0",    False, "0", {}),
            ("down",   ENV_DOWN,   "1",    False, "1", {ENV_ENABLE: "0", ENV_FUSE: "0"}),
            ("down",   ENV_DOWN,   "2",    True,  None, {}),
            ("down",   ENV_DOWN,   "-1",   True,  None, {}),
            ("down",   ENV_DOWN,   "true", True,  None, {}),
            ("down",   ENV_DOWN,   "01",   True,  None, {}),
            ("down",   ENV_DOWN,   "1 ",   True,  None, {}),
            ("down",   ENV_DOWN,   "yes",  True,  None, {}),
        ]
        all_envs = (ENV_ENABLE, ENV_FUSE, ENV_DOWN)
        for cmd, var, val, exp_abort, exp_out, siblings in table:
            with self.subTest(var=var, val=val, siblings=siblings):
                env = {k: v for k, v in os.environ.items() if k not in all_envs}
                env.update(siblings)
                if val is not None:
                    env[var] = val
                r = subprocess.run([str(exe), cmd], env=env, text=True, capture_output=True, timeout=15)
                if exp_abort:
                    self.assertEqual(
                        r.returncode,
                        -signal.SIGABRT,
                        f"{var}={val!r}: expected SIGABRT, got rc={r.returncode} out={r.stdout!r} err={r.stderr!r}",
                    )
                    self.assertIn(var, r.stderr, f"{var}={val!r}: stderr must name {var}: {r.stderr!r}")
                else:
                    self.assertEqual(r.returncode, 0, f"{var}={val!r}: rc={r.returncode} err={r.stderr!r}")
                    self.assertEqual(r.stdout.strip(), exp_out, f"{var}={val!r}: expected {exp_out!r}")

    # ------------------------------------------------------------------
    # R2: Static safety/resource/header/seams/zero-intrusion + 32-bank proof
    # ------------------------------------------------------------------
    def test_r2_static_safety_and_zero_intrusion(self) -> None:
        errs = audit_static(self.hip_clean, self.hpp_clean, self.seams_clean)
        if errs:
            self.fail("R2 static violations:\n" + "\n".join(f"  [{c}] {m}" for c, m in errs))

    def test_r2b_32bank_xor_swizzle_bijection_and_counterexamples(self) -> None:
        # 1. Exact write/read bijection and 1-way 0-bank-conflict proof for down_imma_r8 & up_imma_r8:
        #    Write: wr_idx = (r << 4) | (q ^ (r & 7)) for r in 0..7, q in 0..15 (uint4 = 4 u32 words)
        #    Read (warp 0, lanes 0..31): b_c8 = lane >> 2, b_k4 = lane & 3,
        #          u32_idx = (((b_c8 << 4) | (q ^ b_c8)) << 2) | b_k4
        written = {}
        for lane in range(128):
            r = lane >> 4
            q = lane & 15
            wr_idx = (r << 4) | (q ^ (r & 7))
            self.assertNotIn(wr_idx, written, f"write aliasing at wr_idx={wr_idx}")
            written[wr_idx] = (r, q)
        self.assertEqual(len(written), 128)

        # Write 8-thread 128B group bank coverage (each uint4 spans 4 consecutive banks)
        for r in range(8):
            for half_q in (0, 8):
                banks = []
                for q in range(half_q, half_q + 8):
                    wr_idx = (r << 4) | (q ^ (r & 7))
                    b0 = (wr_idx * 4) % 32
                    banks.extend([(b0 + k) % 32 for k in range(4)])
                self.assertEqual(len(set(banks)), 32, f"write bank conflict at r={r}, half_q={half_q}")

        # Read 32-lane warp 0 bank coverage & exact inverse mapping
        for q in range(16):
            banks = []
            for lane in range(32):
                b_c8 = lane >> 2
                b_k4 = lane & 3
                u32_idx = (((b_c8 << 4) | (q ^ b_c8)) << 2) | b_k4
                self.assertEqual(written[u32_idx >> 2], (b_c8, q), f"swizzle read/write mismatch lane={lane} q={q}")
                banks.append(u32_idx % 32)
            self.assertEqual(len(set(banks)), 32, f"read bank conflict at q={q}: {Counter(banks)}")

        # 2. Exact Phase 1 direct-XOR 64T write for finish_up_imma_r8:
        #    sw_idx = ((((r << 4) | ((lane >> 2) ^ (r & 7))) << 2) | (lane & 3))
        for r in range(8):
            for warp_base in (0, 32):
                banks = []
                for lane in range(warp_base, warp_base + 32):
                    sw_idx = ((((r << 4) | ((lane >> 2) ^ (r & 7))) << 2) | (lane & 3))
                    self.assertEqual(written[sw_idx >> 2], (r, lane >> 2))
                    banks.append(sw_idx % 32)
                self.assertEqual(len(set(banks)), 32, f"finish_up write conflict r={r} warp={warp_base}")

        # 3. Three negative counterexample witnesses proving the bank check discriminates broken swizzles:
        #    (a) No swizzle -> 8-way read bank conflict
        noswiz_banks = [((((lane >> 2) << 4) | 0) << 2 | (lane & 3)) % 32 for lane in range(32)]
        self.assertEqual(max(Counter(noswiz_banks).values()), 8)
        #    (b) Wrong mask (& 3 instead of & 7) -> 2-way read bank conflict
        mask3_banks = [((((lane >> 2) << 4) | (0 ^ ((lane >> 2) & 3))) << 2 | (lane & 3)) % 32 for lane in range(32)]
        self.assertEqual(max(Counter(mask3_banks).values()), 2)
        #    (c) Mismatched write/read mask (& 3 vs & 7) -> logical data corruption
        self.assertNotEqual((4 << 4) | (0 ^ (4 & 3)), (4 << 4) | (0 ^ (4 & 7)))

    # ------------------------------------------------------------------
    # R3: Live-extracted 128/256-fiber 0-ULP cross-oracle + SMEM poison + PROT_READ b16>0
    # ------------------------------------------------------------------
    def test_r3_fiber_0ulp_cross_oracle_and_prot_read(self) -> None:
        exe = self._build_oracle_bin()
        r = subprocess.run([str(exe), "oracle"], text=True, capture_output=True, timeout=180)
        self.assertEqual(
            r.returncode,
            0,
            f"R3 fiber 0-ULP oracle failed (rc={r.returncode}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}",
        )
        self.assertIn("X39_GR_R8_ORACLE_OK", r.stdout)

    # ------------------------------------------------------------------
    # R4: Hardware mprotect(PROT_NONE) OOB guard pages + positive SIGSEGV witness
    # ------------------------------------------------------------------
    def test_r4_mprotect_oob_guards_and_positive_sigsegv_witness(self) -> None:
        exe = self._build_oracle_bin()
        r = subprocess.run([str(exe), "oob"], text=True, capture_output=True, timeout=180)
        self.assertEqual(
            r.returncode,
            0,
            f"R4 mprotect OOB suite failed (rc={r.returncode}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}",
        )
        self.assertIn("X39_GR_R8_OOB_OK", r.stdout)

        # Positive witness: guard page must genuinely trigger SIGSEGV on 1-byte tail overrun.
        rw = subprocess.run([str(exe), "oob_positive_witness"], text=True, capture_output=True, timeout=30)
        self.assertEqual(
            rw.returncode,
            -signal.SIGSEGV,
            f"positive OOB witness must die with SIGSEGV, got rc={rw.returncode}",
        )

    # ------------------------------------------------------------------
    # R5: Live-extracted host dispatch CCT (compact table-driven outcome signatures)
    # ------------------------------------------------------------------
    def _run_host(
        self,
        tag: str,
        rows: int = 4,
        hc_lr: int = 256,
        fused_inj: bool = True,
        path_mode: int = 0,
        env_overrides: Optional[Dict[str, Optional[str]]] = None,
    ) -> subprocess.CompletedProcess:
        exe = self._build_host_bin()
        managed = (ENV_ENABLE, ENV_FUSE, ENV_DOWN, ENV_INPLACE, ENV_SHARE, ENV_FAST)
        env = {k: v for k, v in os.environ.items() if k not in managed}
        if env_overrides:
            for k, v in env_overrides.items():
                if v is None:
                    env.pop(k, None)
                else:
                    env[k] = v
        return subprocess.run(
            [str(exe), tag, str(rows), str(hc_lr), "1" if fused_inj else "0", str(path_mode)],
            env=env,
            text=True,
            capture_output=True,
            timeout=20,
        )

    def test_r5_host_dispatch_cct(self) -> None:
        # Part A: FUSE_FINISH x rows x DOWN phase-transition CCT table
        # Tuple: (env_dict, rows, hc_lr, fused_inj, exp_launches_count, exp_down_kname, exp_down_targs, exp_down_blk, exp_fused)
        phase_table = [
            # Default env (GR_R8_IMMA=unset->1, FUSE=unset->0 (never fused), DOWN=unset->0)
            ({}, 2, 256, True,  4, K_DOWN_REF, "2,false", 256, False),
            ({}, 3, 256, True,  4, K_DOWN_REF, "3,false", 256, False),
            ({}, 4, 256, True,  4, K_DOWN_REF, "4,false", 256, False),
            ({}, 5, 256, True,  4, K_DOWN_REF, "8,false", 256, False),
            ({}, 8, 256, True,  4, K_DOWN_REF, "8,false", 256, False),
            # FUSE_FINISH=0 -> always 4 launches
            ({ENV_FUSE: "0"}, 2, 256, True,  4, K_DOWN_REF, "2,false", 256, False),
            ({ENV_FUSE: "0"}, 4, 256, False, 4, K_DOWN_REF, "4,false", 256, False),
            ({ENV_FUSE: "0"}, 8, 128, True,  4, K_DOWN_REF, "8,false", 256, False),
            # FUSE_FINISH=1 -> rows<=2 fused (3), rows>=3 split (4)
            ({ENV_FUSE: "1"}, 2, 128, False, 3, K_DOWN_REF, "2,false", 256, True),
            ({ENV_FUSE: "1"}, 3, 128, False, 4, K_DOWN_REF, "3,false", 256, False),
            ({ENV_FUSE: "1"}, 4, 256, True,  4, K_DOWN_REF, "4,false", 256, False),
            ({ENV_FUSE: "1"}, 8, 256, True,  4, K_DOWN_REF, "8,false", 256, False),
            # FUSE_FINISH=2 -> rows<=4 fused (3), rows>=5 split (4)
            ({ENV_FUSE: "2"}, 2, 256, False, 3, K_DOWN_REF, "2,false", 256, True),
            ({ENV_FUSE: "2"}, 4, 128, True,  3, K_DOWN_REF, "4,false", 256, True),
            ({ENV_FUSE: "2"}, 5, 128, True,  4, K_DOWN_REF, "8,false", 256, False),
            ({ENV_FUSE: "2"}, 8, 256, False, 4, K_DOWN_REF, "8,false", 256, False),
            # FUSE_FINISH=3 -> rows<=8 all fused (3)
            ({ENV_FUSE: "3"}, 2, 256, True,  3, K_DOWN_REF, "2,false", 256, True),
            ({ENV_FUSE: "3"}, 5, 256, True,  3, K_DOWN_REF, "8,false", 256, True),
            ({ENV_FUSE: "3"}, 8, 256, True,  3, K_DOWN_REF, "8,false", 256, True),
            # DOWN=1 switches Launch 2 to 128T imma_gr_down_imma_r8_kernel
            ({ENV_DOWN: "1", ENV_FUSE: "0"}, 2, 128, False, 4, K_DOWN_NEW, "", 128, False),
            ({ENV_DOWN: "1", ENV_FUSE: "1"}, 2, 128, True,  3, K_DOWN_NEW, "", 128, True),
            ({ENV_DOWN: "1", ENV_FUSE: "2"}, 4, 256, False, 3, K_DOWN_NEW, "", 128, True),
            ({ENV_DOWN: "1", ENV_FUSE: "2"}, 5, 256, True,  4, K_DOWN_NEW, "", 128, False),
            ({ENV_DOWN: "1", ENV_FUSE: "3"}, 8, 256, True,  3, K_DOWN_NEW, "", 128, True),
        ]
        for env_d, rows, hc_lr, inj, exp_n, exp_dk, exp_dt, exp_dblk, exp_fused in phase_table:
            with self.subTest(env=env_d, rows=rows, hc_lr=hc_lr, inj=inj):
                res = self._run_host("ok", rows=rows, hc_lr=hc_lr, fused_inj=inj, env_overrides=env_d)
                self.assertEqual(res.returncode, 0, res.stderr)
                parsed = parse_host_output(res.stdout)
                self.assertTrue(parsed["ok"])
                self.assertEqual(parsed["count"], exp_n)
                ls = parsed["launches"]
                n_act = (hc_lr + 4) if inj else hc_lr
                exp_dx = (n_act + 15) // 16
                # Launch 0: prep
                self.assertEqual(ls[0]["kname"], "imma_gr_prep_norm_quant_kernel")
                self.assertEqual(ls[0]["grid"], (4, rows, 1))
                self.assertEqual(ls[0]["blk"], 256)
                # Launch 1: down
                self.assertEqual(ls[1]["kname"], exp_dk)
                self.assertEqual(ls[1]["targs"], exp_dt)
                self.assertEqual(ls[1]["grid"], (exp_dx, 4, 1))
                self.assertEqual(ls[1]["blk"], exp_dblk)
                # Launch 2 (+ optional 3)
                if exp_fused:
                    self.assertEqual(ls[2]["kname"], K_FIN_NEW)
                    self.assertEqual(ls[2]["targs"], "false")
                    self.assertEqual(ls[2]["grid"], (128, 1, 1))
                    self.assertEqual(ls[2]["blk"], 128)
                else:
                    self.assertEqual(ls[2]["kname"], K_FIN_REF)
                    self.assertEqual(ls[2]["grid"], (rows, 1, 1))
                    self.assertEqual(ls[2]["blk"], 256)
                    self.assertEqual(ls[3]["kname"], K_UP_NEW)
                    self.assertEqual(ls[3]["targs"], "false")
                    self.assertEqual(ls[3]["grid"], (128, 1, 1))
                    self.assertEqual(ls[3]["blk"], 128)
                    self.assertEqual(parsed["handoff"].get("fin_up_lo"), 1)
                    self.assertEqual(parsed["handoff"].get("lo_a16"), 1)

        # Part B: path_mode (plain/write_prev/do_moe) x INPLACE_R (1/0) x fused/split pointer handoff
        path_table = [
            # (path_mode, inplace_val, fuse_val, rows, exp_prep_targs, exp_up_targs, exp_comb_handoff)
            (0, None, "2", 4, "false,false,false", "false", None),
            (1, "1",  "2", 4, "false,true,true",   "false", None),
            (1, "0",  "2", 4, "false,true,false",  "true",  "ao_nz"),
            (1, "0",  "0", 4, "false,true,false",  "true",  "ao_nz"),
            (2, "1",  "2", 4, "true,false,true",   "false", None),
            (2, "0",  "2", 4, "true,false,false",  "true",  "prep_fin_ao"),
            (2, "0",  "0", 6, "true,false,false",  "true",  "prep_up_ao"),
        ]
        for pm, ir, fv, rows, exp_pt, exp_ut, handoff_chk in path_table:
            with self.subTest(path_mode=pm, inplace=ir, fuse=fv, rows=rows):
                env_d = {ENV_FUSE: fv}
                if ir is not None:
                    env_d[ENV_INPLACE] = ir
                res = self._run_host("ok", rows=rows, path_mode=pm, env_overrides=env_d)
                self.assertEqual(res.returncode, 0, res.stderr)
                parsed = parse_host_output(res.stdout)
                self.assertTrue(parsed["ok"])
                ls = parsed["launches"]
                self.assertEqual(ls[0]["targs"], exp_pt)
                last = ls[-1]
                self.assertEqual(last["targs"], exp_ut)
                if handoff_chk == "ao_nz":
                    self.assertEqual(last["p0_nz"], 1)
                    self.assertEqual(last["p1_nz"], 1)
                elif handoff_chk in ("prep_fin_ao", "prep_up_ao"):
                    self.assertEqual(ls[0]["p0_nz"], 1)
                    self.assertEqual(parsed["handoff"].get(handoff_chk), 1)
                    self.assertEqual(last["p1_nz"], 1)

        # Part C: Alignment & gr_lo==nullptr degradation semantics
        # gr_lo == nullptr still uses fused 3-launch when fuse_mode allows it
        r_null = self._run_host("gr_lo_null", rows=4, env_overrides={ENV_FUSE: "2"})
        p_null = parse_host_output(r_null.stdout)
        self.assertTrue(p_null["ok"])
        self.assertEqual(p_null["count"], 3)
        self.assertEqual(p_null["launches"][2]["kname"], K_FIN_NEW)
        self.assertEqual(p_null["launches"][2]["p2_nz"], 0)

        # gr_lo misaligned (+4B) or wd_sc misaligned (+4B) MUST cleanly degrade to 4-launch split!
        for tag in ("gr_lo_misalign", "wd_sc_misalign"):
            with self.subTest(degrade=tag):
                res = self._run_host(tag, rows=4, env_overrides={ENV_FUSE: "3"})
                self.assertEqual(res.returncode, 0, res.stderr)
                p = parse_host_output(res.stdout)
                self.assertTrue(p["ok"])
                self.assertEqual(p["count"], 4, f"{tag} must safely degrade to 4-launch split")
                self.assertEqual(p["launches"][2]["kname"], K_FIN_REF)
                self.assertEqual(p["launches"][3]["kname"], K_UP_NEW)

        # Part D: Exact work_bytes boundary (exact -> ok, exact-1 -> false)
        for pm in (0, 2):
            p_ex = parse_host_output(self._run_host("work_exact", rows=8, path_mode=pm).stdout)
            p_sh = parse_host_output(self._run_host("work_short1", rows=8, path_mode=pm).stdout)
            self.assertTrue(p_ex["ok"], f"exact work_bytes must succeed (path_mode={pm})")
            self.assertFalse(p_sh["ok"], f"work_bytes-1 must reject (path_mode={pm})")
            self.assertEqual(p_sh["count"], 0)

        # Part E: Complete fail-closed rejection table (must return false and emit 0 launches)
        reject_cases = [
            ("ok", 4, 256, True, 0, {ENV_ENABLE: "0"}),
            ("ok", 0, 256, True, 0, {}),
            ("ok", 1, 256, True, 0, {}),
            ("ok", 9, 256, True, 0, {}),
            ("wd_u4", 4, 256, True, 0, {}),
            ("wu_u4", 4, 256, True, 0, {}),
            ("both_u4", 4, 256, True, 0, {}),
            ("rio_misalign", 4, 256, True, 0, {}),
            ("work_misalign", 4, 256, True, 0, {}),
            ("bo_misalign", 4, 256, True, 1, {}),
            ("fo_misalign", 4, 256, True, 2, {}),
            ("alias_bo_om", 4, 256, True, 1, {}),
            ("alias_pinj_oinj", 4, 256, True, 1, {}),
            ("alias_minj_oinj", 4, 256, True, 2, {}),
            ("moe_and_wp", 4, 256, True, 2, {}),
            ("moe_nused_0", 4, 256, True, 2, {}),
            ("moe_nused_17", 4, 256, True, 2, {}),
            ("bad_hc", 4, 256, True, 0, {}),
            ("bad_nembd", 4, 256, True, 0, {}),
            ("bad_wd_nin", 4, 256, True, 0, {}),
            ("bad_hclr_192", 4, 256, True, 0, {}),
            ("bad_npad", 4, 256, True, 0, {}),
            ("bad_nout_short", 4, 256, True, 0, {}),
            ("null_stream", 4, 256, True, 0, {}),
            ("ok", 4, 256, True, 0, {ENV_SHARE: "0"}),
            ("ok", 4, 256, True, 0, {ENV_FAST: "0"}),
            ("ok", 4, 256, True, 0, {ENV_FAST: "2"}),
            ("ok", 4, 256, True, 0, {ENV_FAST: "3"}),
        ]
        for tag, rows, hc_lr, inj, pm, env_d in reject_cases:
            with self.subTest(reject=tag, rows=rows, env=env_d):
                res = self._run_host(tag, rows=rows, hc_lr=hc_lr, fused_inj=inj, path_mode=pm, env_overrides=env_d)
                self.assertEqual(res.returncode, 0, res.stderr)
                p = parse_host_output(res.stdout)
                self.assertFalse(p["ok"], f"expected rejection for {tag} rows={rows} env={env_d}")
                self.assertEqual(p["count"], 0, f"rejected call must emit 0 launches: {tag}")

        # Invalid HERD_MUSA_GR_INPLACE_R must abort
        for bad_ir in ("2", ""):
            with self.subTest(bad_inplace_r=bad_ir):
                res = self._run_host("ok", rows=4, env_overrides={ENV_INPLACE: bad_ir})
                self.assertEqual(res.returncode, -signal.SIGABRT)
                self.assertIn(ENV_INPLACE, res.stderr)

    # ------------------------------------------------------------------
    # R6: 28 single-fault mutants (10 static + 16 dynamic kernel + 2 dynamic host) -> 100% killed
    # ------------------------------------------------------------------
    def test_r6a_static_mutation_kill_matrix(self) -> None:
        legacy_fn = extract_fn_def(self.hip_clean, HOST_LEGACY) or ""
        uk_fn = extract_fn_def(self.hip_clean, K_UP_NEW) or ""
        fk_fn = extract_fn_def(self.hip_clean, K_FIN_NEW) or ""
        dk_fn = extract_fn_def(self.hip_clean, K_DOWN_NEW) or ""
        env_fu = extract_fn_def(self.hip_clean, FN_ENV_FUSE) or ""
        q4_fn = extract_fn_def(self.seams_clean, "q4_gr_try_seg_fused") or ""

        # (mutant_id, target_file, anchor, replacement, expected_rule_id)
        mutants = [
            (
                "SM1_POLLUTE_LEGACY_FUSED",
                "hip",
                legacy_fn,
                replace_once(legacy_fn, "return true;", f"// {K_UP_NEW}\nreturn true;").replace("// ", "/*"),
                "R2_LEGACY_CONTAMINATED",
            ),
            (
                "SM2_UP_ADD_SHFL",
                "hip",
                uk_fn,
                replace_once(uk_fn, "__syncthreads();", "__shfl_xor_sync(0xffffffffu, lane, 1); __syncthreads();"),
                "R2_UP_SHFL",
            ),
            (
                "SM3_FIN_ADD_ATOMIC",
                "hip",
                fk_fn,
                replace_once(fk_fn, "s_lo_su[rows - 1] = last_su;", "atomicAdd(&s_lo_su[rows - 1], last_su);"),
                "R2_FIN_ATOMIC",
            ),
            (
                "SM4_UP_ADD_SMIX",
                "hip",
                uk_fn,
                replace_once(uk_fn, "__shared__ uint32_t s_lo_su[8];", "__shared__ uint32_t s_lo_su[8]; __shared__ float s_mix[16];"),
                "R2_UP_SMIX",
            ),
            (
                "SM5_DOWN_WRONG_LB",
                "hip",
                dk_fn,
                replace_once(dk_fn, "__launch_bounds__(128, 4)", "__launch_bounds__(256, 4)"),
                "R2_DOWN_LAUNCH_BOUNDS",
            ),
            (
                "SM6_DOWN_DROP_SMEM_ASSERT",
                "hip",
                dk_fn,
                re.sub(r"static_assert\s*\([^;]*2048[^;]*\)\s*;", "", dk_fn, count=1),
                "R2_DOWN_SMEM",
            ),
            (
                "SM7_UP_EXTRA_BARRIER",
                "hip",
                uk_fn,
                replace_once(uk_fn, "__syncthreads();", "__syncthreads(); __syncthreads();"),
                "R2_UP_SINGLE_BARRIER",
            ),
            (
                "SM8_ENV_DROP_ABORT",
                "hip",
                env_fu,
                replace_once(env_fu, "std::abort();", "return 2;"),
                "R2_ENV_ABORT",
            ),
            (
                "SM9_HPP_DROP_DECL",
                "hpp",
                HOST_NEW,
                "imma_gr_r8_imma_renamed_missing",
                "R2_HPP_DECL",
            ),
            (
                "SM10_SEAMS_SWAP_ORDER",
                "seams",
                q4_fn,
                replace_once(
                    replace_once(q4_fn, "const bool f64_ok", "const bool __TMP_F64__"),
                    "const bool r8_imma_ok",
                    "const bool f64_ok_moved_after; const bool r8_imma_ok",
                ).replace(
                    "imma_gr_64cta_fused_norm_down_and_up_gate_mean",
                    "__SWAP_PLACEHOLDER__",
                ).replace(
                    HOST_NEW,
                    "imma_gr_64cta_fused_norm_down_and_up_gate_mean",
                ).replace(
                    "__SWAP_PLACEHOLDER__",
                    HOST_NEW,
                ),
                "R2_SEAMS_ORDER",
            ),
        ]
        # Fix SM1 so no comment syntax is broken
        mutants[0] = (
            "SM1_POLLUTE_LEGACY_FUSED",
            "hip",
            legacy_fn,
            replace_once(legacy_fn, "return true;", f"(void)sizeof(&{K_UP_NEW}<false>); return true;"),
            "R2_LEGACY_CONTAMINATED",
        )

        for mid, target, old_s, new_s, exp_rid in mutants:
            with self.subTest(mutant=mid):
                hip_m = self.hip_clean
                hpp_m = self.hpp_clean
                seams_m = self.seams_clean
                if target == "hip":
                    hip_m = replace_once(hip_m, old_s, new_s)
                elif target == "hpp":
                    hpp_m = replace_once(hpp_m, old_s, new_s)
                else:
                    seams_m = replace_once(seams_m, old_s, new_s)
                errs = audit_static(hip_m, hpp_m, seams_m)
                rids = [c for c, _ in errs]
                self.assertIn(exp_rid, rids, f"static mutant {mid} survived! got={errs}")

    def test_r6b_dynamic_kernel_and_host_mutation_kill_matrix(self) -> None:
        exe = self._build_oracle_bin()
        # (mutant_id, expected_outcome: "nonzero" | "sigsegv")
        dyn_kernel_mutants = [
            ("DM1_DROP_SLO_INIT",         "nonzero"),
            ("DM2_BAD_FIN_SWIZZLE",       "nonzero"),
            ("DM3_DROP_B16_ZERO_GRLO",    "sigsegv"),
            ("DM4_DROP_B16_ZERO_INJ",     "sigsegv"),
            ("DM5_DROP_SYNC_A",           "nonzero"),
            ("DM6_DROP_SYNC_B",           "nonzero"),
            ("DM7_DROP_FINAL_SU_SYNC",    "nonzero"),
            ("DM7B_DROP_PRE_SU_SYNC",     "nonzero"),
            ("DM8_ZERO_ROW_WRONG_SU",     "nonzero"),
            ("DM9_BAD_FMA_ASSOC",         "nonzero"),
            ("DM10_DOWN_DROP_WAR_KT0",    "nonzero"),
            ("DM11_DOWN_DROP_SW_WAR",     "nonzero"),
            ("DM12_DOWN_BAD_SWIZZLE",     "nonzero"),
            ("DM13_DOWN_DROP_ROWS_GUARD", "sigsegv"),
            ("DM14_UP_DROP_ROWS_SAFE",    "sigsegv"),
            ("DM17_FIN_DROP_IDX_N4",      "nonzero"),
        ]
        for mid, expect in dyn_kernel_mutants:
            with self.subTest(mutant=mid):
                r = subprocess.run([str(exe), "mutant", mid], text=True, capture_output=True, timeout=60)
                if expect == "sigsegv":
                    self.assertEqual(
                        r.returncode,
                        -signal.SIGSEGV,
                        f"dynamic mutant {mid} survived (expected SIGSEGV, got rc={r.returncode} out={r.stdout!r} err={r.stderr!r})",
                    )
                else:
                    self.assertNotEqual(
                        r.returncode,
                        0,
                        f"dynamic mutant {mid} survived with rc=0! out={r.stdout!r} err={r.stderr!r}",
                    )

        # 2 dynamic host dispatch mutants
        # DM15: fuse_mode == 2 wrongly fuses rows == 5 -> caught by launch count (got 3 instead of 4)
        p15 = parse_host_output(self._run_host("mut_bad_fuse2", rows=5, env_overrides={ENV_FUSE: "2"}).stdout)
        self.assertEqual(p15["count"], 3, "DM15 mutant should exhibit wrong 3-launch count on rows=5")
        self.assertNotEqual(p15["count"], 4)

        # DM16: host wrongly accepts rows == 1 -> caught by ok == True instead of False
        p16 = parse_host_output(self._run_host("mut_allow_r1", rows=1).stdout)
        self.assertTrue(p16["ok"], "DM16 mutant should wrongly accept rows=1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
