#!/usr/bin/env python3
"""Wave X33-E independent adversarial TDD QA suite (pure CPU, no source edits, no remote GPU).

Ordered contract requirements (N = 4):
  R1  Static + raw-SMEM audit on features/grouped-moe/src/imma_repack.hip:
      - fail-closed `musa_gr_r16_piggyback_inj_enabled()` (HERD_MUSA_GR_R16_PIGGYBACK_INJ):
        unset/""/"1" -> true; "0" -> false; invalid -> stderr diagnostic + abort;
      - `imma_gr_down_prequant_r8_2half_grid_kernel`:
          template <bool IS_U4, bool PIGGYBACK_INJ = false>;
          trailing defaults `w_inj = nullptr, seg_u32_inj = nullptr, n_in_inj = 0` (8-arg call compat);
          `if constexpr (PIGGYBACK_INJ)` gated by CTA-uniform `sub_g < 4` (or s_ep[1] < 4),
          derives `inj_row_base = (gridDim.x >> 1) * 16`, uses `n_in_inj` (forbid hardcoded 8192),
          `#pragma unroll 1` on the 64-slot sum loop, convergent `__syncthreads()` between
          main `tid < 16` partials write (sm.sr_a read) and piggyback sm.sx overwrite (WAR guard);
          __launch_bounds__(256,4), raw SMEM <= 2560 B, 0 __shfl*, 0 atomic;
      - `imma_gr_finish_lo_quant_kernel`:
          strict 0 `__shfl*` (and 0 old shfl helper calls), uses `imma_block_max_256_smem` +
          `imma_block_sum_u_256_smem`, independent `__shared__ uint8_t s_b[256]` (no reinterpret_cast),
          convergent `__syncthreads()` after s_b[tid] write and before packing reads / rw.s_u reuse,
          preserves `herd::musa_math::sigmoidf_fast` in MUSA arch branch (no slow expf there),
          raw SMEM <= 1600 B;
      - host `imma_gr_r16_single_launch_norm_down_and_up_gate_mean`:
          calls `musa_gr_r16_piggyback_inj_enabled()`, keeps split_inj4 precedence before piggyback,
          piggyback guarded by `fused_inj`, tail-free grid `2u * unsigned(hc_lr / 16)` x 4u x 1u,
          explicit 11 args (`wd_u4, fast_seg_u32, w_down.n_in`), fallback `(n_act + 15)/16` retained,
          legacy two-half down/up kernels and finish_lo launch retained.
  R2  10-point fail-closed CCT subprocess on live `musa_gr_r16_piggyback_inj_enabled()`.
  R3  C++20 UBSan 256-fiber ucontext oracle for `imma_gr_down_prequant_r8_2half_grid_kernel`:
      runs legacy 2-half reference, live `<IS_U4, false>` 8-arg fallback on full grid, and live
      `<IS_U4, true>` 11-arg piggyback on tail-free grid under mixed fiber orders (Forward, Reverse,
      Rotate137, EvenOdd per epoch) to catch missing WAR barriers; all used columns
      [0, hc_lr + 4) must match bit-for-bit (memcmp) across rows {9,12,16} x hc_lr {128,256}
      x IS_U4 {false,true}; candidate guard sentinels and [n_act, n_pad) padding stay untouched.
  R4  C++20 UBSan 256-fiber ucontext oracle for `imma_gr_finish_lo_quant_kernel` (host and
      -D__MUSA_ARCH__=210 builds): bit-exact match against independent CPU reference over
      hc_lr {128,256} x fused_inj {false,true} x gr_lo {null,valid} x out_inj {null,valid}
      with rows covering all-zero (row_amax==0), normal, huge/clamping, tiny/tie-to-even values;
      verifies out_inj / gr_lo / lo_u32 / lo_sc_out / lo_su_out and guard/padding sentinels.
  R5  >=14 single-fault mutants over the live source; each must be killed by its exact rule id.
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

CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x33e_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

ENV_FN_NAME = "musa_gr_r16_piggyback_inj_enabled"
ENV_VAR = "HERD_MUSA_GR_R16_PIGGYBACK_INJ"
DG_KERNEL = "imma_gr_down_prequant_r8_2half_grid_kernel"
DG_LEGACY = "imma_gr_down_prequant_r8_2half_kernel"
FL_KERNEL = "imma_gr_finish_lo_quant_kernel"
HOST_FN = "imma_gr_r16_single_launch_norm_down_and_up_gate_mean"

# ---------------------------------------------------------------------------
# Source parsing helpers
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


def split_top_level(text: str, sep: str = ",") -> List[str]:
    out: List[str] = []
    depth_p = depth_b = depth_k = 0
    cur: List[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in ('"', "'"):
            q = c
            cur.append(c)
            i += 1
            while i < n:
                ch = text[i]
                cur.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    cur.append(text[i])
                    i += 1
                elif ch == q:
                    break
            continue
        if c == "(":
            depth_p += 1
        elif c == ")":
            depth_p -= 1
        elif c == "[":
            depth_b += 1
        elif c == "]":
            depth_b -= 1
        elif c == "{":
            depth_k += 1
        elif c == "}":
            depth_k -= 1
        if c == sep and depth_p == 0 and depth_b == 0 and depth_k == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
        i += 1
    tail = "".join(cur).strip()
    if tail or out:
        out.append(tail)
    return out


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
        while start > 0:
            prev_end = start - 1
            prev_nl = src.rfind("\n", 0, prev_end)
            prev_ln = src[prev_nl + 1 : prev_end + 1].strip()
            if any(k in prev_ln for k in ("__global__", "__device__", "__launch_bounds__", "template")):
                start = prev_nl + 1
                continue
            break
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
        lp = clean.find("(", m.end() - len(name))
        # locate the '(' after the matched name directly from regex end
        rp_name = re.search(rf"\b{re.escape(name)}\s*\(", clean[m.start():])
        if not rp_name:
            continue
        lp = m.start() + rp_name.end() - 1
        rp = match_delim(clean, lp, "(", ")")
        if rp < 0:
            continue
        tail = clean[rp + 1 :]
        mb = re.match(r"\s*\{", tail)
        if not mb:
            continue
        lb = rp + 1 + mb.end() - 1
        rb = match_delim(clean, lb, "{", "}")
        if rb < 0:
            continue
        return clean[tstart : rb + 1]
    return None


def get_params(fn: str, name: str) -> Optional[str]:
    m = re.search(rf"\b{re.escape(name)}\s*\(", fn)
    if not m:
        return None
    lp = m.end() - 1
    rp = match_delim(fn, lp, "(", ")")
    if rp < 0:
        return None
    return fn[lp + 1 : rp]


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


def extract_static_asserts(fn: str) -> List[str]:
    out: List[str] = []
    pos = 0
    while True:
        m = re.search(r"\bstatic_assert\s*\(", fn[pos:])
        if not m:
            break
        lp = pos + m.end() - 1
        rp = match_delim(fn, lp, "(", ")")
        if rp < 0:
            break
        out.append(fn[lp + 1 : rp])
        pos = rp + 1
    return out


def compile_cached_cpp(code: str, tag: str, extra_flags: List[str],
                       libs: Optional[List[str]] = None) -> Tuple[Optional[pathlib.Path], str]:
    libs = libs or []
    h = hashlib.sha256((tag + "\n" + " ".join(extra_flags) + "\n" + " ".join(libs) + "\n" + code).encode()).hexdigest()[:20]
    cpp = CACHE_DIR / f"{tag}_{h}.cpp"
    exe = CACHE_DIR / f"{tag}_{h}"
    if not exe.exists():
        cpp.write_text(code)
        cmd = ["g++", "-std=c++20", *extra_flags, str(cpp), "-o", str(exe), *libs]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        if r.returncode != 0:
            return None, f"compile failed rc={r.returncode}: {r.stderr[:3000]}"
    return exe, ""


def measure_kernel_smem(func_src: str, label: str) -> Tuple[Optional[int], str]:
    decls = extract_shared_decls(func_src)
    if not decls:
        return None, "no __shared__ declarations found"
    body_lines: List[str] = []
    names: List[str] = []
    for idx, d in enumerate(decls):
        d2 = re.sub(r"^__shared__\s*", "", d).strip()
        d2 = re.sub(r"\b(?:volatile|__restrict__)\b", "", d2)
        d2 = d2.rstrip(";")
        m_arr = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)+$", d2, re.S)
        m_name = m_arr if m_arr else re.search(r"([A-Za-z_]\w*)\s*$", d2, re.S)
        vname = m_name.group(1) if m_name else f"v{idx}"
        names.append(vname)
        body_lines.append(f"    {d2};")
    sum_expr = " + ".join(f"sizeof({v})" for v in names)
    code = (
        "#include <cstdint>\n#include <cstddef>\n#include <cstdio>\n"
        "int main() {\n"
        + "\n".join(body_lines)
        + f"\n    std::printf(\"SMEM=%zu\\n\", static_cast<size_t>({sum_expr}));\n"
        + "    return 0;\n}\n"
    )
    exe, err = compile_cached_cpp(code, f"x33e_smem_{label}", ["-O0"])
    if exe is None:
        return None, err
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
    m = re.search(r"SMEM=(\d+)", r.stdout)
    if r.returncode != 0 or not m:
        return None, f"run rc={r.returncode} out={r.stdout!r} err={r.stderr[:400]!r}"
    return int(m.group(1)), ""


# ---------------------------------------------------------------------------
# Host launch parsing helpers
# ---------------------------------------------------------------------------

def find_kernel_launches(text: str, kernel_name: str) -> List[Dict[str, object]]:
    res: List[Dict[str, object]] = []
    pat = re.compile(rf"\b{re.escape(kernel_name)}\s*(?:<([^<>]*)>)?\s*<<<")
    for m in pat.finditer(text):
        gt = text.find(">>>", m.end())
        if gt < 0:
            continue
        dims_txt = text[m.end() : gt]
        pos = gt + 3
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text) or text[pos] != "(":
            continue
        rp = match_delim(text, pos, "(", ")")
        if rp < 0:
            continue
        tmpl = split_top_level(m.group(1)) if m.group(1) is not None else []
        dims = split_top_level(dims_txt)
        args = split_top_level(text[pos + 1 : rp]) if rp > pos + 1 else []
        res.append({
            "pos": m.start(), "tmpl": tmpl, "dims": dims, "args": args,
            "lparen": pos, "rparen": rp, "end": rp + 1,
        })
    return res


def resolve_dim3(host: str, expr: str) -> Optional[List[str]]:
    s = expr.strip()
    if re.fullmatch(r"[A-Za-z_]\w*", s):
        pat = re.compile(rf"\b(?:const\s+)?dim3\s+{re.escape(s)}\s*\(")
        m = pat.search(host)
        if not m:
            return None
        lp = m.end() - 1
        rp = match_delim(host, lp, "(", ")")
        if rp < 0:
            return None
        return split_top_level(host[lp + 1 : rp])
    m = re.match(r"dim3\s*\(", s)
    if m:
        lp = s.find("(")
        rp = match_delim(s, lp, "(", ")")
        if rp > lp:
            return split_top_level(s[lp + 1 : rp])
    return None


def norm_math(s: str) -> str:
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"\bunsigned\s*\(", "(", s)
    s = re.sub(r"(\d)[uU]\b", r"\1", s)
    return s


def _is_tailfree_x(x_expr: str) -> bool:
    n = norm_math(x_expr)
    return ("hc_lr/16" in n) and (("2*" in n) or ("*2" in n))


def _is_fallback_x(x_expr: str) -> bool:
    n = norm_math(x_expr)
    return ("n_act+15" in n) and ("16" in n) and (("2*" in n) or ("*2" in n))


def _check_y4_z1(dimargs: Optional[List[str]]) -> bool:
    if not dimargs or len(dimargs) < 2:
        return False
    if norm_math(dimargs[1]) != "4":
        return False
    if len(dimargs) >= 3 and norm_math(dimargs[2]) != "1":
        return False
    return True


# ---------------------------------------------------------------------------
# R1 Static Audit
# ---------------------------------------------------------------------------

def extract_if_constexpr_block(fn: str, cond_name: str) -> Optional[Tuple[str, int, int, int]]:
    clean = strip_comments(fn)
    for m in re.finditer(rf"\bif\s+constexpr\s*\(\s*(?:!\s*)?{re.escape(cond_name)}\s*\)", clean):
        i = m.end()
        while i < len(clean) and clean[i].isspace():
            i += 1
        if i < len(clean) and clean[i] == "{":
            j = match_delim(clean, i, "{", "}")
            if j > i:
                return clean[i + 1 : j], m.start(), i, j
        else:
            semi = clean.find(";", i)
            if semi > i:
                return clean[i : semi + 1], m.start(), i, semi + 1
    return None


def audit_env_fn(clean: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    fn = extract_function(clean, ENV_FN_NAME)
    if fn is None:
        return [("R1_ENV_FN_MISSING", f"missing {ENV_FN_NAME}")]
    ws = re.sub(r"\s+", " ", fn)
    if ENV_VAR not in fn:
        errs.append(("R1_ENV_VAR_MISSING", f"{ENV_FN_NAME} missing std::getenv(\"{ENV_VAR}\")"))
    if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", fn):
        errs.append(("R1_ENV_ABORT_MISSING", f"{ENV_FN_NAME} missing fail-closed abort()"))
    has_stderr = (
        re.search(rf"(?:std::)?fprintf\s*\(\s*stderr[^;]*{re.escape(ENV_VAR)}", fn, re.S) is not None
        or re.search(rf"(?:std::)?fputs\s*\([^;]*{re.escape(ENV_VAR)}[^;]*stderr\s*\)", fn, re.S) is not None
    )
    if not has_stderr:
        errs.append(("R1_ENV_STDERR_MISSING", f"{ENV_FN_NAME} missing stderr diagnostic with {ENV_VAR}"))
    if not re.search(r"if\s*\(\s*!\s*v\s*(?:\|\|\s*[^)]+)?\)\s*(?:\{\s*)?return\s+false\s*;", ws):
        errs.append(("R1_ENV_DEFAULT_FALSE_MISSING",
                     f"{ENV_FN_NAME} must default false (opt-in) for unset/empty {ENV_VAR}"))
    if not re.search(r"==\s*'1'[^;]*return\s+true\s*;", ws):
        errs.append(("R1_ENV_ONE_TRUE_MISSING", f"{ENV_FN_NAME} must return true for '1'"))
    if not re.search(r"==\s*'0'[^;]*return\s+false\s*;", ws):
        errs.append(("R1_ENV_ZERO_FALSE_MISSING", f"{ENV_FN_NAME} must return false for '0'"))
    return errs


def audit_down_grid(clean: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    fn = extract_template_fn(clean, DG_KERNEL)
    if fn is None:
        return [("R1_DG_MISSING", f"missing template {DG_KERNEL}")]
    tm = re.match(r"\s*template\s*<([^>]*)>", fn, re.S)
    sig_ok = False
    if tm:
        tparams = split_top_level(tm.group(1))
        if (len(tparams) == 2 and "IS_U4" in tparams[0] and "PIGGYBACK_INJ" in tparams[1]
                and re.search(r"=\s*false\b", tparams[1])):
            sig_ok = True
    if not sig_ok:
        errs.append(("R1_DG_TEMPLATE_BAD",
                     "template must be <bool IS_U4, bool PIGGYBACK_INJ = false>"))
    raw_params = get_params(fn, DG_KERNEL)
    if raw_params is None:
        errs.append(("R1_DG_PARAMS_BAD", "cannot parse kernel parameters"))
    else:
        ps = split_top_level(raw_params)
        p_ok = (len(ps) >= 11
                and "w_inj" in ps[-3] and "nullptr" in ps[-3]
                and "seg_u32_inj" in ps[-2] and "nullptr" in ps[-2]
                and "n_in_inj" in ps[-1] and re.search(r"=\s*0\b", ps[-1]) is not None)
        if not p_ok:
            errs.append(("R1_DG_TRAILING_PARAMS_BAD",
                         f"{DG_KERNEL} must add trailing defaults w_inj=nullptr, seg_u32_inj=nullptr, n_in_inj=0"))
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", fn):
        errs.append(("R1_DG_LAUNCH_BOUNDS_BAD", f"{DG_KERNEL} must be __launch_bounds__(256, 4)"))
    if re.search(r"\b__shfl\w*\s*\(", fn):
        errs.append(("R1_DG_SHFL_FORBIDDEN", f"{DG_KERNEL} must not use __shfl*"))
    if re.search(r"\batomic\w*\s*\(", fn):
        errs.append(("R1_DG_ATOMIC_FORBIDDEN", f"{DG_KERNEL} must not use atomics"))
    if not re.search(r"__shared__\s+volatile\s+int\s+s_ep\s*\[\s*4\s*\]\s*;", fn):
        errs.append(("R1_DG_SEP_MISSING", f"{DG_KERNEL} must declare __shared__ volatile int s_ep[4]"))
    asserts = extract_static_asserts(fn)
    if not any(("s_ep" in a and "2560" in a) for a in asserts):
        errs.append(("R1_DG_STATIC_ASSERT_BAD", f"{DG_KERNEL} static_assert must keep s_ep <= 2560 B"))
    smem, serr = measure_kernel_smem(fn, "dg_grid")
    if smem is None:
        errs.append(("R1_DG_SMEM_MEASURE_FAILED", serr))
    elif smem > 2560:
        errs.append(("R1_DG_SMEM_EXCEEDED", f"{DG_KERNEL} raw SMEM {smem} B > 2560 B"))

    zb = extract_if_constexpr_block(fn, "PIGGYBACK_INJ")
    if zb is None:
        errs.append(("R1_DG_PIGGYBACK_MISSING", f"{DG_KERNEL} missing if constexpr (PIGGYBACK_INJ) block"))
    else:
        pb, pb_start, pb_open, pb_close = zb
        guard_ok = (
            re.search(r"(?:\w*sub_g\w*|\bs_ep\s*\[\s*1\s*\])\s*(?:<\s*4|>=\s*4)", pb) is not None
            or re.search(r"if\s*\([^)]*(?:sub_g|s_ep\s*\[\s*1\s*\])[^)]*<\s*4", pb) is not None
        )
        if not guard_ok:
            errs.append(("R1_DG_PIGGYBACK_SUBG_GUARD_MISSING",
                         "piggyback block must gate on CTA-uniform sub_g < 4 (or s_ep[1] < 4)"))
        base_ok = False
        bm = re.search(r"\b(?:inj_row_base(?:_l)?)\s*=\s*([^;]+);", pb)
        if bm:
            rhs = re.sub(r"\s+", " ", bm.group(1))
            base_ok = ("gridDim.x" in rhs and "16" in rhs
                       and (">> 1" in rhs or "/ 2" in rhs))
        if not base_ok:
            errs.append(("R1_DG_PIGGYBACK_ROW_BASE_BAD",
                         "piggyback must derive inj_row_base = (gridDim.x >> 1) * 16"))
        if "n_in_inj" not in pb:
            errs.append(("R1_DG_PIGGYBACK_NIN_MISSING", "piggyback block must use n_in_inj"))
        if re.search(r"\b8192\b", pb):
            errs.append(("R1_DG_PIGGYBACK_HARDCODED_8192",
                         "piggyback block must not hardcode 8192 instead of n_in_inj"))
        if not re.search(r"for\s*\([^)]*<\s*64\b", pb):
            errs.append(("R1_DG_PIGGYBACK_SUM64_MISSING",
                         "piggyback block missing 64-slot summation loop"))
        elif not re.search(r"#\s*pragma\s+unroll\s+1\s*for\s*\([^)]*<\s*64\b", pb):
            errs.append(("R1_DG_PIGGYBACK_UNROLL_MISSING",
                         "piggyback 64-slot sum loop must carry #pragma unroll 1 immediately before it"))
        # WAR barrier between main tid<16 partials write and piggyback sm.sx overwrite
        before_pb = fn[:pb_start]
        tid16_end = -1
        for m16 in re.finditer(r"\bif\s*\(\s*tid\s*<\s*16\s*\)", before_pb):
            i = m16.end()
            while i < len(before_pb) and before_pb[i].isspace():
                i += 1
            if i < len(before_pb) and before_pb[i] == "{":
                e = match_delim(before_pb, i, "{", "}")
                if e > i:
                    tid16_end = e + 1
            else:
                semi = before_pb.find(";", i)
                if semi > i:
                    tid16_end = semi + 1
        if tid16_end < 0:
            errs.append(("R1_DG_PIGGYBACK_WAR_BARRIER_MISSING",
                         "cannot locate main if (tid < 16) partials write before piggyback"))
        else:
            cut = pb.find("imma_reduce4_u32_pair_smem")
            if cut < 0:
                cut = pb.find("sm.sx")
            pb_prefix = pb if cut < 0 else pb[:cut]
            between = fn[tid16_end:pb_start] + "\n" + pb_prefix
            if "__syncthreads" not in between:
                errs.append(("R1_DG_PIGGYBACK_WAR_BARRIER_MISSING",
                             "missing __syncthreads() between main tid<16 partials read of sm.sr_a "
                             "and piggyback overwrite of sm.sx"))
    return errs


def audit_finish_lo(clean: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    fin = extract_function(clean, FL_KERNEL)
    if fin is None:
        return [("R1_FINISH_LO_MISSING", f"missing {FL_KERNEL}")]
    if re.search(r"\b__shfl\w*\b", fin) or "imma_block_max_256_shfl" in fin or "imma_block_sum_u_256_shfl" in fin:
        errs.append(("R1_FINISH_LO_SHFL_FORBIDDEN",
                     f"{FL_KERNEL} must be strict 0-shfl (no __shfl*/old shfl helpers)"))
    if "imma_block_max_256_smem" not in fin or "imma_block_sum_u_256_smem" not in fin:
        errs.append(("R1_FINISH_LO_SMEM_HELPER_MISSING",
                     f"{FL_KERNEL} must use imma_block_max_256_smem + imma_block_sum_u_256_smem"))
    if "herd::musa_math::sigmoidf_fast" not in fin:
        errs.append(("R1_FINISH_LO_SFU_MISSING",
                     f"{FL_KERNEL} must preserve herd::musa_math::sigmoidf_fast"))
    m_arch = re.search(r"#if\s+defined\s*\(\s*__MUSA_ARCH__\s*\)(.*?)(?:#else|#endif)", fin, re.S)
    if m_arch and re.search(r"\b(?:__expf|expf)\s*\(", m_arch.group(1)):
        errs.append(("R1_FINISH_LO_SLOW_EXP_IN_MUSA_ARCH",
                     f"{FL_KERNEL} MUSA arch branch must not use slow expf/__expf"))
    if "reinterpret_cast" in fin:
        errs.append(("R1_FINISH_LO_REINTERPRET_CAST_FORBIDDEN",
                     f"{FL_KERNEL} must not use reinterpret_cast (breaks x3 TrackedSmem)"))
    decls = extract_shared_decls(fin)
    sb_decl = None
    for d in decls:
        if re.search(r"\buint8_t\s+([A-Za-z_]\w*)\s*\[", d):
            sb_decl = d
            break
    if sb_decl is None or not re.search(r"\buint8_t\s+s_b\s*\[\s*256\s*\]\s*;", sb_decl):
        errs.append(("R1_FINISH_LO_SB_MISSING",
                     f"{FL_KERNEL} must declare independent __shared__ uint8_t s_b[256]"))
    smem, serr = measure_kernel_smem(fin, "finish_lo")
    if smem is None:
        errs.append(("R1_FINISH_LO_SMEM_MEASURE_FAILED", serr))
    elif smem > 1600:
        errs.append(("R1_FINISH_LO_SMEM_EXCEEDED", f"{FL_KERNEL} raw SMEM {smem} B > 1600 B"))

    # Barrier after s_b[tid] write and before packing reads / sum helper reuse.
    m_sb_decl = re.search(r"__shared__[^;]*\bs_b\s*\[[^\]]*\]\s*;", fin)
    if m_sb_decl:
        decl_end = m_sb_decl.end()
        w_m = re.search(r"\bs_b\s*\[", fin[decl_end:])
        if not w_m:
            errs.append(("R1_FINISH_LO_SB_WRITE_MISSING", f"{FL_KERNEL} missing s_b[tid] write"))
        else:
            w_pos = decl_end + w_m.start()
            semi = fin.find(";", w_pos)
            stmt_end = semi + 1 if semi > w_pos else w_pos + 1
            next_m = re.search(r"\bs_b\s*\[", fin[stmt_end:])
            next_use = stmt_end + next_m.start() if next_m else len(fin)
            sync_m = re.search(r"__syncthreads\s*\(\s*\)", fin[w_pos:])
            sync_pos = w_pos + sync_m.start() if sync_m else -1
            sum_pos = fin.find("imma_block_sum_u_256_smem")
            if not next_m:
                errs.append(("R1_FINISH_LO_SB_PACK_MISSING",
                             f"{FL_KERNEL} missing s_b read in lo_u32 packing"))
            if sync_pos < 0 or sync_pos >= next_use or (sum_pos >= 0 and sync_pos >= sum_pos):
                errs.append(("R1_FINISH_LO_SB_BARRIER_MISSING",
                             f"{FL_KERNEL} missing convergent __syncthreads() between s_b[tid] write "
                             "and packing/sum reuse"))
    return errs


def audit_host_fn(clean: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    host = extract_function(clean, HOST_FN)
    if host is None:
        return [("R1_HOST_FN_MISSING", f"missing {HOST_FN}")]

    if "musa_gr_r16_piggyback_inj_enabled()" not in host:
        errs.append(("R1_HOST_PIGGYBACK_ENV_CALL_MISSING",
                     f"{HOST_FN} must call musa_gr_r16_piggyback_inj_enabled()"))
    if "musa_gr_r16_split_inj4_enabled()" not in host:
        errs.append(("R1_HOST_SPLIT_INJ4_CALL_MISSING",
                     f"{HOST_FN} must retain musa_gr_r16_split_inj4_enabled()"))
    p_split = host.find("musa_gr_r16_split_inj4_enabled()")
    p_piggy = host.find("musa_gr_r16_piggyback_inj_enabled()")
    if p_split >= 0 and p_piggy >= 0 and p_piggy < p_split:
        errs.append(("R1_HOST_PRECEDENCE_BAD",
                     "split_inj4 env check must precede piggyback env check"))
    ws_host = re.sub(r"\s+", " ", host)
    if not re.search(r"musa_gr_r16_piggyback_inj_enabled\s*\(\s*\)\s*&&\s*fused_inj"
                     r"|fused_inj\s*&&\s*musa_gr_r16_piggyback_inj_enabled\s*\(\s*\)", ws_host):
        errs.append(("R1_HOST_PIGGYBACK_FUSED_GUARD_MISSING",
                     "piggyback branch must be guarded by fused_inj"))

    launches = find_kernel_launches(host, DG_KERNEL)
    piggy_launches = [l for l in launches if len(l["tmpl"]) >= 2 and str(l["tmpl"][1]).strip() == "true"]
    fallback_launches = [l for l in launches if len(l["tmpl"]) <= 1
                         or (len(l["tmpl"]) >= 2 and str(l["tmpl"][1]).strip() == "false")]
    if not piggy_launches:
        errs.append(("R1_HOST_PIGGYBACK_LAUNCH_MISSING",
                     "host missing imma_gr_down_prequant_r8_2half_grid_kernel<IS_U4, true> launch"))
    for l in piggy_launches:
        args = l["args"]
        if len(args) != 11:
            errs.append(("R1_HOST_PIGGYBACK_ARGS_BAD",
                         f"piggyback launch must pass 11 explicit args (got {len(args)})"))
        else:
            last3 = args[-3:]
            if "wd_u4" not in last3[0] and "w_down" not in last3[0]:
                errs.append(("R1_HOST_PIGGYBACK_ARGS_BAD",
                             "piggyback arg[8] must pass weight pointer (wd_u4)"))
            if "fast_seg_u32" not in last3[1]:
                errs.append(("R1_HOST_PIGGYBACK_ARGS_BAD",
                             "piggyback arg[9] must pass fast_seg_u32"))
            if "n_in" not in last3[2]:
                errs.append(("R1_HOST_PIGGYBACK_ARGS_BAD",
                             "piggyback arg[10] must pass w_down.n_in"))
        dims = l["dims"]
        dimargs = resolve_dim3(host, dims[0]) if dims else None
        if not dimargs or not _check_y4_z1(dimargs) or not _is_tailfree_x(dimargs[0]):
            errs.append(("R1_HOST_PIGGYBACK_GRID_BAD",
                         "piggyback launch must use tail-free grid dim3(2u * unsigned(hc_lr / 16), 4u, 1u)"))
    if not fallback_launches:
        errs.append(("R1_HOST_FALLBACK_LAUNCH_MISSING",
                     "host must retain <IS_U4, false> fallback grid launch"))
    else:
        fb_ok = False
        for l in fallback_launches:
            dims = l["dims"]
            dimargs = resolve_dim3(host, dims[0]) if dims else None
            if dimargs and _check_y4_z1(dimargs) and _is_fallback_x(dimargs[0]) and len(l["args"]) >= 8:
                fb_ok = True
                break
        if not fb_ok:
            errs.append(("R1_HOST_FALLBACK_GRID_BAD",
                         "fallback launch must use dim3(2u * unsigned((n_act + 15) / 16), 4u, 1u)"))

    if not find_kernel_launches(host, DG_LEGACY) or "imma_gr_up_gate_mean_128cta_r8_2half_kernel" not in host:
        errs.append(("R1_HOST_LEGACY_FALLBACK_REMOVED",
                     "host must retain legacy two-half down/up fallback kernels"))
    if not find_kernel_launches(host, FL_KERNEL):
        errs.append(("R1_HOST_FINISH_LO_LAUNCH_MISSING",
                     f"host must retain {FL_KERNEL} launch"))
    return errs


def audit_source(src: str) -> List[Tuple[str, str]]:
    clean = strip_comments(src)
    errs: List[Tuple[str, str]] = []
    errs.extend(audit_env_fn(clean))
    errs.extend(audit_down_grid(clean))
    errs.extend(audit_finish_lo(clean))
    errs.extend(audit_host_fn(clean))
    return errs


# ---------------------------------------------------------------------------
# R2 fail-closed env CCT subprocess
# ---------------------------------------------------------------------------

def run_env_cct() -> Tuple[bool, str]:
    clean = strip_comments(HIP.read_text())
    fn = extract_function(clean, ENV_FN_NAME)
    if fn is None:
        return False, f"live source missing {ENV_FN_NAME}"
    code = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <string>\n"
        + fn + "\n"
        + "int main() { std::printf(\"%d\\n\", " + ENV_FN_NAME + "() ? 1 : 0); return 0; }\n"
    )
    exe, err = compile_cached_cpp(code, "x33e_env", ["-O0"])
    if exe is None:
        return False, err
    cases = [
        (None, 0, "0\n", False),
        ("", 0, "0\n", False),
        ("1", 0, "1\n", False),
        ("0", 0, "0\n", False),
        ("2", -1, "", True),
        ("true", -1, "", True),
        (" 1", -1, "", True),
        ("10", -1, "", True),
        ("-1", -1, "", True),
        ("yes", -1, "", True),
    ]
    msgs: List[str] = []
    ok = True
    for val, exp_rc, exp_out, exp_abort in cases:
        env = {k: v for k, v in os.environ.items() if k not in (ENV_VAR,)}
        if val is not None:
            env[ENV_VAR] = val
        r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=20)
        if exp_abort:
            if r.returncode == 0 or ENV_VAR not in r.stderr:
                ok = False
                msgs.append(f"env={val!r}: expected abort+stderr({ENV_VAR}), rc={r.returncode} stderr={r.stderr!r}")
        else:
            if r.returncode != exp_rc or r.stdout != exp_out:
                ok = False
                msgs.append(f"env={val!r}: expected rc={exp_rc} out={exp_out!r}, got rc={r.returncode} out={r.stdout!r} err={r.stderr!r}")
    return ok, "\n".join(msgs) if msgs else "env CCT 10/10 ok"


# ---------------------------------------------------------------------------
# R3/R4 C++20 UBSan 256-fiber ucontext oracles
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

struct uint4 { uint32_t x = 0, y = 0, z = 0, w = 0; };
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    return uint4{x, y, z, w};
}
static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t acc) {
    uint32_t s = acc;
    for (int i = 0; i < 4; ++i) {
        s += ((a >> (8 * i)) & 0xFFu) * ((b >> (8 * i)) & 0xFFu);
    }
    return s;
}
template <typename T> static inline T min(T a, T b) { return a < b ? a : b; }
template <typename T> static inline T max(T a, T b) { return a > b ? a : b; }
static inline int __float2int_rn(float x) { return int(::nearbyintf(x)); }

namespace herd {
namespace musa_math {
static inline float sigmoidf_fast(float x) { return 1.0f / (1.0f + ::expf(-x)); }
}
}

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
static thread_local dim3 gridDim{1, 1, 1};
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
    int total_barriers = 0;
    int fixed_mode = -1; // -1 = cycle Forward/Reverse/Rotate137/EvenOdd; 0..3 = force order
    std::function<void()> body;
    std::exception_ptr err;
    static CtaRuntime* g_cta;

    CtaRuntime() : stacks(size_t(kThreads) * kStackBytes) {}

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
    int run(dim3 bidx, std::function<void()> fn, dim3 gdim = dim3(1, 1, 1)) {
        gridDim = gdim;
        blockIdx = bidx;
        body = std::move(fn);
        g_cta = this;
        err = nullptr;
        finished_count = 0;
        arrived_in_epoch = 0;
        total_barriers = 0;
        for (int t = 0; t < kThreads; ++t) finished[t] = false;
        for (int t = 0; t < kThreads; ++t) {
            if (getcontext(&fib_ctx[t]) != 0) throw FiberFailure("getcontext_failed");
            fib_ctx[t].uc_stack.ss_sp = stacks.data() + size_t(t) * kStackBytes;
            fib_ctx[t].uc_stack.ss_size = kStackBytes;
            fib_ctx[t].uc_link = nullptr;
            makecontext(&fib_ctx[t], fiber_trampoline, 0);
        }
        int epoch = 0;
        while (finished_count < kThreads) {
            const int active_start = kThreads - finished_count;
            arrived_in_epoch = 0;
            std::vector<int> order;
            order.reserve(active_start);
            const int mode = (fixed_mode >= 0) ? fixed_mode : (epoch & 3);
            if (mode == 0) {
                for (int t = 0; t < kThreads; ++t) if (!finished[t]) order.push_back(t);
            } else if (mode == 1) {
                for (int t = kThreads - 1; t >= 0; --t) if (!finished[t]) order.push_back(t);
            } else if (mode == 2) {
                for (int i = 0; i < kThreads; ++i) {
                    const int t = (i * 137 + epoch * 53) & 255;
                    if (!finished[t]) order.push_back(t);
                }
            } else {
                for (int t = 0; t < kThreads; t += 2) if (!finished[t]) order.push_back(t);
                for (int t = 1; t < kThreads; t += 2) if (!finished[t]) order.push_back(t);
            }
            for (int t : order) {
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
            ++total_barriers;
            ++epoch;
        }
        g_cta = nullptr;
        return total_barriers;
    }
};
CtaRuntime* CtaRuntime::g_cta = nullptr;
static inline void __syncthreads() { CtaRuntime::g_cta->barrier(); }
'''

DOWN_ORACLE_MAIN = r'''
static std::vector<uint32_t> make_u32(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint32_t> v(n);
    for (auto& x : v) x = rng();
    return v;
}
static std::vector<float> make_f32(size_t n, uint32_t seed, float lo, float hi) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}
static std::vector<uint4> make_u4vec(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint4> v(n);
    for (auto& x : v) { x.x = rng(); x.y = rng(); x.z = rng(); x.w = rng(); }
    return v;
}
static bool compare_used_cols(const std::vector<uint32_t>& ref,
                              const std::vector<uint32_t>& got,
                              int rows, int n_pad, int n_used_cols,
                              const char* tag, bool verbose = true) {
    for (int r = 0; r < rows; ++r) {
        for (int ks = 0; ks < 4; ++ks) {
            for (int col = 0; col < n_used_cols; ++col) {
                const size_t idx = (size_t(r) * 4u + size_t(ks)) * size_t(n_pad) + size_t(col);
                if (ref[idx] != got[idx]) {
                    if (verbose) {
                        std::printf("FAIL %s used mismatch row=%d ks=%d col=%d ref=%08x got=%08x\n",
                                    tag, r, ks, col, ref[idx], got[idx]);
                    }
                    return false;
                }
            }
        }
    }
    return true;
}
static bool guard_intact(const std::vector<uint32_t>& buf, size_t begin) {
    for (size_t i = begin; i < buf.size(); ++i) {
        if (buf[i] != 0xDEADBEEFu) return false;
    }
    return true;
}
template <bool IS_U4>
static int run_case(const char* name, int rows, int hc_lr, uint32_t seed, CtaRuntime& rt) {
    const int n_act = hc_lr + 4;
    const int n_pad = ((n_act + 63) / 64) * 64;
    const int groups_ref = (n_act + 15) / 16;
    const int groups_tf = hc_lr / 16;
    const size_t partial_words = size_t(rows) * 4u * size_t(n_pad);
    const size_t guard_words = 512;
    std::vector<uint32_t> ref_leg_buf(partial_words + guard_words, 0xDEADBEEFu);
    std::vector<uint32_t> ref_fb_buf(partial_words + guard_words, 0xDEADBEEFu);
    std::vector<uint32_t> got_buf(partial_words + guard_words, 0xDEADBEEFu);

    const int max_b64 = (groups_ref - 1) >> 2;
    const size_t per_b64 = size_t(8192 >> (IS_U4 ? 7 : 6)) * 4u * 64u;
    const size_t w_count = size_t(max_b64 + 1) * per_b64 + 8192u;
    auto w = make_u4vec(w_count, seed + 1u);
    auto seg_u32 = make_u32(2u * 4u * 8u * 512u, seed + 2u);
    auto seg_sc = make_f32(2u * 4u * 8u, seed + 3u, -1.5f, 1.5f);
    auto seg_su = make_u32(2u * 4u * 8u, seed + 4u);
    float* ref_leg_p = reinterpret_cast<float*>(ref_leg_buf.data());
    float* ref_fb_p = reinterpret_cast<float*>(ref_fb_buf.data());
    float* got_p = reinterpret_cast<float*>(got_buf.data());

    // Legacy 2-half reference (full n_act columns).
    const dim3 g_leg(unsigned(groups_ref), 4u, 1u);
    for (int by = 0; by < 4; ++by) {
        for (int bx = 0; bx < groups_ref; ++bx) {
            rt.run(dim3(unsigned(bx), unsigned(by), 1u), [&]() {
                imma_gr_down_prequant_r8_2half_kernel<IS_U4>(
                    w.data(), seg_u32.data(), seg_sc.data(), seg_su.data(),
                    ref_leg_p, 8192, n_pad, rows);
            }, g_leg);
        }
    }
    // Live <IS_U4, false> with 8 args (default trailing params compat) on fallback grid.
    const dim3 g_fb(unsigned(2 * groups_ref), 4u, 1u);
    for (int by = 0; by < 4; ++by) {
        for (int bx = 0; bx < 2 * groups_ref; ++bx) {
            rt.run(dim3(unsigned(bx), unsigned(by), 1u), [&]() {
                imma_gr_down_prequant_r8_2half_grid_kernel<IS_U4>(
                    w.data(), seg_u32.data(), seg_sc.data(), seg_su.data(),
                    ref_fb_p, 8192, n_pad, rows);
            }, g_fb);
        }
    }
    // Live <IS_U4, true> with 11 args on tail-free grid (main [0,hc_lr) + piggyback [hc_lr,hc_lr+4)).
    // Force Reverse fiber order in every epoch: hostile warp schedule catches any missing WAR sync.
    const dim3 g_tf(unsigned(2 * groups_tf), 4u, 1u);
    rt.fixed_mode = 1;
    for (int by = 0; by < 4; ++by) {
        for (int bx = 0; bx < 2 * groups_tf; ++bx) {
            rt.run(dim3(unsigned(bx), unsigned(by), 1u), [&]() {
                imma_gr_down_prequant_r8_2half_grid_kernel<IS_U4, true>(
                    w.data(), seg_u32.data(), seg_sc.data(), seg_su.data(),
                    got_p, 8192, n_pad, rows, w.data(), seg_u32.data(), 8192);
            }, g_tf);
        }
    }
    rt.fixed_mode = -1;
    if (!compare_used_cols(ref_leg_buf, ref_fb_buf, rows, n_pad, n_act, name)) return 1;
    if (!compare_used_cols(ref_leg_buf, got_buf, rows, n_pad, n_act, name)) return 1;
    if (!guard_intact(got_buf, partial_words)) {
        std::printf("FAIL %s candidate guard sentinel corrupted\n", name);
        return 1;
    }
    // Candidate on tail-free grid must write only cols [0, hc_lr+4): padding [n_act, n_pad) untouched.
    for (int r = 0; r < rows; ++r) {
        for (int ks = 0; ks < 4; ++ks) {
            for (int col = n_act; col < n_pad; ++col) {
                const size_t idx = (size_t(r) * 4u + size_t(ks)) * size_t(n_pad) + size_t(col);
                if (got_buf[idx] != 0xDEADBEEFu) {
                    std::printf("FAIL %s candidate wrote padding row=%d ks=%d col=%d\n", name, r, ks, col);
                    return 1;
                }
            }
        }
    }
    std::printf("CASE_OK %s rows=%d hc_lr=%d u4=%d\n", name, rows, hc_lr, int(IS_U4));
    return 0;
}
static bool negative_witnesses() {
    const int rows = 2, n_pad = 192, n_used = 132;
    std::vector<uint32_t> ref(size_t(rows) * 4u * size_t(n_pad), 0x12345678u);
    std::vector<uint32_t> got = ref;
    // Missing inj4 column
    got[size_t(128)] ^= 1u;
    if (compare_used_cols(ref, got, rows, n_pad, n_used, "neg_missing_inj4", false)) return false;
    // Main column mismatch
    got = ref;
    got[(size_t(1) * 4u + 2u) * size_t(n_pad) + 5u] += 7u;
    if (compare_used_cols(ref, got, rows, n_pad, n_used, "neg_main_col", false)) return false;
    // Last inj column (hc_lr+3)
    got = ref;
    got[(size_t(1) * 4u + 0u) * size_t(n_pad) + 131u] ^= 0x80000000u;
    if (compare_used_cols(ref, got, rows, n_pad, n_used, "neg_last_inj", false)) return false;
    return true;
}
int main() {
    if (!negative_witnesses()) { std::printf("NEGATIVE_WITNESS_FAIL\n"); return 9; }
    CtaRuntime rt;
    int fails = 0;
    const int row_vals[3] = {9, 12, 16};
    const int hcs[2] = {128, 256};
    int count = 0;
    try {
        for (int ri = 0; ri < 3; ++ri) {
            for (int hi = 0; hi < 2; ++hi) {
                for (int u4i = 0; u4i < 2; ++u4i) {
                    char nm[128];
                    std::snprintf(nm, sizeof(nm), "r%d_h%d_u%d", row_vals[ri], hcs[hi], u4i);
                    const uint32_t seed = 0x33E0u + uint32_t(count) * 29u;
                    if (u4i) fails += run_case<true>(nm, row_vals[ri], hcs[hi], seed, rt);
                    else fails += run_case<false>(nm, row_vals[ri], hcs[hi], seed, rt);
                    ++count;
                }
            }
        }
    } catch (const std::exception& e) {
        std::printf("ORACLE_EXCEPTION: %s\n", e.what());
        return 2;
    }
    if (fails == 0) std::printf("X33E_DOWN_ORACLE_OK cases=%d\n", count);
    return fails == 0 ? 0 : 1;
}
'''

FINISH_ORACLE_MAIN = r'''
static inline bool fbits_eq(float a, float b) {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}
static float ref_finish_dot(const std::vector<float>& partials, int row, int n_pad,
                            const std::vector<float>& wd_scales, float down_out_scale, int mr) {
    const float* pbase = partials.data() + size_t(row) * 4u * size_t(n_pad);
    const float sum4 = pbase[0 * size_t(n_pad) + size_t(mr)]
                     + pbase[1 * size_t(n_pad) + size_t(mr)]
                     + pbase[2 * size_t(n_pad) + size_t(mr)]
                     + pbase[3 * size_t(n_pad) + size_t(mr)];
    return sum4 * (wd_scales[mr] * down_out_scale);
}
static float gen_partial(int pattern, uint32_t seed, int row, int ks, int col) {
    uint32_t h = seed ^ (uint32_t(row) * 0x9E3779B9u) ^ (uint32_t(ks) * 0x85EBCA6Bu)
                 ^ (uint32_t(col) * 0xC2B2AE35u);
    h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu; h ^= h >> 16;
    const int s = int(h & 0xFFFFu);
    const float r = float(s) / 32767.5f - 1.0f; // [-1, 1]
    switch (pattern) {
        case 0: return 0.0f;
        case 1: return r * 3.0f;
        case 2: return r * 1.0e5f;
        case 3: return r * 1.0e-3f;
        case 4: return -std::fabs(r) * 50.0f - 1.0f;
        default: return r;
    }
}
static int run_finish_case(int rows, int hc_lr, bool fused_inj, bool use_gr_lo,
                           bool out_inj_null, int pattern, uint32_t seed, CtaRuntime& rt) {
    const int n_pad = ((hc_lr + 4 + 63) / 64) * 64;
    const float down_out_scale = 0.75f;
    const float up_out_scale = 1.25f;
    std::vector<float> partials(static_cast<size_t>(rows) * 4u * static_cast<size_t>(n_pad), 0.0f);
    for (int r = 0; r < rows; ++r)
        for (int ks = 0; ks < 4; ++ks)
            for (int c = 0; c < n_pad; ++c)
                partials[(size_t(r) * 4u + size_t(ks)) * size_t(n_pad) + size_t(c)] =
                    gen_partial(pattern, seed, r, ks, c);
    std::vector<float> wd_scales(static_cast<size_t>(n_pad), 0.0f);
    for (int c = 0; c < n_pad; ++c) {
        wd_scales[c] = 0.5f + 0.125f * float((c * 7 + int(seed)) % 13);
    }
    const size_t gr_lo_n = size_t(rows) * size_t(hc_lr);
    std::vector<float> gr_lo(use_gr_lo ? gr_lo_n : 1, -999.0f);
    const size_t out_inj_n = size_t(rows) * 4u;
    std::vector<float> out_inj(out_inj_n + 64u, -777.0f);
    std::vector<uint32_t> lo_u32(static_cast<size_t>(rows) * 64u + 128u, 0xA5A5A5A5u);
    std::vector<float> lo_sc_out(static_cast<size_t>(rows), -123.0f);
    std::vector<uint32_t> lo_su_out(static_cast<size_t>(rows), 0x12345678u);

    float* out_inj_ptr = out_inj_null ? nullptr : out_inj.data();
    const dim3 g_fin(unsigned(rows), 1u, 1u);
    for (int r = 0; r < rows; ++r) {
        rt.run(dim3(unsigned(r), 0, 0), [&]() {
            imma_gr_finish_lo_quant_kernel(
                partials.data(), wd_scales.data(), down_out_scale, n_pad,
                use_gr_lo ? gr_lo.data() : nullptr, out_inj_ptr, fused_inj,
                lo_u32.data(), lo_sc_out.data(), lo_su_out.data(),
                up_out_scale, hc_lr);
        }, g_fin);
    }

    // Reference computation
    for (int r = 0; r < rows; ++r) {
        // out_inj
        if (fused_inj && !out_inj_null) {
            for (int tid = 0; tid < 4; ++tid) {
                const float ref = ref_finish_dot(partials, r, n_pad, wd_scales, down_out_scale, hc_lr + tid);
                if (!fbits_eq(out_inj[size_t(r) * 4u + size_t(tid)], ref)) {
                    std::printf("FAIL out_inj r=%d tid=%d\n", r, tid);
                    return 1;
                }
            }
        } else {
            for (size_t i = 0; i < out_inj_n + 64u; ++i) {
                if (!fbits_eq(out_inj[i], -777.0f)) {
                    std::printf("FAIL out_inj must stay sentinel when disabled/null\n");
                    return 1;
                }
            }
        }
        // compute y[tid], u[tid]
        std::vector<float> y(256, 0.0f);
        for (int tid = 0; tid < 256; ++tid) {
            if (tid < hc_lr) {
                const float v = ref_finish_dot(partials, r, n_pad, wd_scales, down_out_scale, tid) * 0.25f;
#ifdef __MUSA_ARCH__
                const float sig = 1.0f / (1.0f + ::expf(-v));
                y[tid] = v * sig;
#else
                y[tid] = v / (1.0f + ::expf(-v));
#endif
                if (use_gr_lo) {
                    if (!fbits_eq(gr_lo[size_t(r) * size_t(hc_lr) + size_t(tid)], y[tid])) {
                        std::printf("FAIL gr_lo r=%d tid=%d\n", r, tid);
                        return 1;
                    }
                }
            }
        }
        float row_amax = 0.0f;
        for (int tid = 0; tid < 256; ++tid) row_amax = std::fmax(row_amax, std::fabs(y[tid]));
        const float lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
        const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        std::vector<uint32_t> u(256, 0u);
        for (int tid = 0; tid < 256; ++tid) {
            if (tid < hc_lr) {
                if (row_amax > 0.0f) {
                    int q = __float2int_rn(y[tid] * lo_inv);
                    q = q < -127 ? -127 : (q > 127 ? 127 : q);
                    u[tid] = uint32_t(q + 128);
                } else {
                    u[tid] = 128u;
                }
            } else {
                u[tid] = 0u;
            }
        }
        uint32_t lo_su = 0u;
        for (int tid = 0; tid < 256; ++tid) lo_su += u[tid];
        if (!fbits_eq(lo_sc_out[r], lo_sc) || lo_su_out[r] != lo_su) {
            std::printf("FAIL lo_sc/lo_su r=%d sc_got=%g ref=%g su_got=%u ref=%u\n",
                        r, lo_sc_out[r], lo_sc, lo_su_out[r], lo_su);
            return 1;
        }
        for (int i = 0; i < hc_lr / 4; ++i) {
            const uint32_t b0 = u[i * 4 + 0] & 0xFFu;
            const uint32_t b1 = u[i * 4 + 1] & 0xFFu;
            const uint32_t b2 = u[i * 4 + 2] & 0xFFu;
            const uint32_t b3 = u[i * 4 + 3] & 0xFFu;
            const uint32_t ref = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            if (lo_u32[size_t(r) * 64u + size_t(i)] != ref) {
                std::printf("FAIL lo_u32 r=%d i=%d got=%08x ref=%08x\n",
                            r, i, lo_u32[size_t(r) * 64u + size_t(i)], ref);
                return 1;
            }
        }
        for (int i = hc_lr / 4; i < 64; ++i) {
            if (lo_u32[size_t(r) * 64u + size_t(i)] != 0xA5A5A5A5u) {
                std::printf("FAIL lo_u32 must leave upper half untouched r=%d i=%d\n", r, i);
                return 1;
            }
        }
    }
    for (size_t i = size_t(rows) * 64u; i < lo_u32.size(); ++i) {
        if (lo_u32[i] != 0xA5A5A5A5u) { std::printf("FAIL lo_u32 guard corrupted\n"); return 1; }
    }
    for (size_t i = out_inj_n; i < out_inj.size(); ++i) {
        if (!fbits_eq(out_inj[i], -777.0f)) { std::printf("FAIL out_inj guard corrupted\n"); return 1; }
    }
    return 0;
}
int main() {
    CtaRuntime rt;
    rt.fixed_mode = 1; // hostile Reverse warp order every epoch (catches missing barriers)
    int fails = 0;
    int count = 0;
    try {
        const int hcs[2] = {128, 256};
        // patterns: 0=zeros(row_amax==0), 1=normal, 2=huge/clamp, 3=tiny/tie, 4=neg-large
        const int pats[5] = {0, 1, 2, 3, 4};
        for (int hi = 0; hi < 2; ++hi) {
            const int hc = hcs[hi];
            for (int fi = 0; fi < 2; ++fi) {
                for (int gi = 0; gi < 2; ++gi) {
                    // rows: 5 patterns (for pattern 0 all-zero row)
                    for (int p = 0; p < 5; ++p) {
                        const bool fused = (fi == 1);
                        const bool gr = (gi == 1);
                        const bool out_null = (fi == 1 && p == 4 && gi == 1);
                        char nm[128];
                        std::snprintf(nm, sizeof(nm), "h%d_f%d_g%d_p%d_n%d", hc, fi, gi, p, int(out_null));
                        const uint32_t seed = 0x33F0u + uint32_t(count) * 37u;
                        const int rc = run_finish_case(5, hc, fused, gr, out_null, p, seed, rt);
                        if (rc != 0) { std::printf("CASE_FAIL %s\n", nm); fails += 1; }
                        ++count;
                    }
                }
            }
        }
    } catch (const std::exception& e) {
        std::printf("ORACLE_EXCEPTION: %s\n", e.what());
        return 2;
    }
    if (fails == 0) std::printf("X33E_FINISH_ORACLE_OK cases=%d\n", count);
    return fails == 0 ? 0 : 1;
}
'''


def _extract_oracle_funcs(clean: str) -> Tuple[Optional[List[Tuple[str, Optional[str]]]], str]:
    specs: List[Tuple[str, Optional[str]]] = [
        ("imma_tree32_max_f", extract_function(clean, "imma_tree32_max_f")),
        ("imma_tree32_sum_u", extract_function(clean, "imma_tree32_sum_u")),
        ("imma_block_max_256_smem", extract_function(clean, "imma_block_max_256_smem")),
        ("imma_block_sum_u_256_smem", extract_function(clean, "imma_block_sum_u_256_smem")),
        ("imma_reduce4_u32_smem", extract_function(clean, "imma_reduce4_u32_smem")),
        ("imma_reduce4_u32_pair_smem", extract_function(clean, "imma_reduce4_u32_pair_smem")),
        (DG_LEGACY, extract_template_fn(clean, DG_LEGACY)),
        (DG_KERNEL, extract_template_fn(clean, DG_KERNEL)),
        (FL_KERNEL, extract_function(clean, FL_KERNEL)),
    ]
    missing = [nm for nm, fn in specs if fn is None]
    return (specs if not missing else None), (f"missing functions for oracle: {missing}")


def run_r3_down_oracle() -> Tuple[bool, str]:
    clean = strip_comments(HIP.read_text())
    specs, msg = _extract_oracle_funcs(clean)
    if specs is None:
        return False, msg
    code = (
        FIBER_PRELUDE
        + "\n// === EXTRACTED LIVE KERNELS ===\n"
        + "\n\n".join(fn for _, fn in specs if fn is not None)
        + DOWN_ORACLE_MAIN
    )
    exe, err = compile_cached_cpp(code, "x33e_down_oracle",
                                  ["-O1", "-fsanitize=undefined", "-fno-sanitize-recover=undefined"],
                                  ["-lm"])
    if exe is None:
        return False, err
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=600)
    out = f"rc={r.returncode}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr[:2000]}"
    return (r.returncode == 0 and "X33E_DOWN_ORACLE_OK" in r.stdout), out


def run_r4_finish_oracle(musa_arch: bool) -> Tuple[bool, str]:
    clean = strip_comments(HIP.read_text())
    specs, msg = _extract_oracle_funcs(clean)
    if specs is None:
        return False, msg
    keep_names = {"imma_tree32_max_f", "imma_tree32_sum_u", "imma_block_max_256_smem",
                  "imma_block_sum_u_256_smem", FL_KERNEL}
    code = (
        FIBER_PRELUDE
        + "\n// === EXTRACTED LIVE KERNELS ===\n"
        + "\n\n".join(fn for nm, fn in specs if fn is not None and nm in keep_names)
        + FINISH_ORACLE_MAIN
    )
    flags = ["-O1", "-fsanitize=undefined", "-fno-sanitize-recover=undefined"]
    if musa_arch:
        flags.append("-D__MUSA_ARCH__=210")
    tag = "x33e_finish_oracle_musa" if musa_arch else "x33e_finish_oracle_host"
    exe, err = compile_cached_cpp(code, tag, flags, ["-lm"])
    if exe is None:
        return False, err
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
    out = f"rc={r.returncode}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr[:2000]}"
    return (r.returncode == 0 and "X33E_FINISH_ORACLE_OK" in r.stdout), out


# ---------------------------------------------------------------------------
# R5 single-fault mutants on live source
# ---------------------------------------------------------------------------

def _apply_in_fn(src: str, name: str, mutator) -> Optional[str]:
    sp = find_function_span(src, name)
    if sp is None:
        return None
    start, end, fn = sp
    new_fn = mutator(fn)
    if new_fn is None or new_fn == fn:
        return None
    return src[:start] + new_fn + src[end:]


def _remove_between_barrier(fn: str) -> Optional[str]:
    zb = extract_if_constexpr_block(fn, "PIGGYBACK_INJ")
    if zb is None:
        return None
    pb, pb_start, pb_open, pb_close = zb
    before = fn[:pb_start]
    tid16_end = -1
    for m16 in re.finditer(r"\bif\s*\(\s*tid\s*<\s*16\s*\)", before):
        i = m16.end()
        while i < len(before) and before[i].isspace():
            i += 1
        if i < len(before) and before[i] == "{":
            e = match_delim(before, i, "{", "}")
            if e > i:
                tid16_end = e + 1
    if tid16_end < 0:
        return None
    region = fn[tid16_end:]
    cut = region.find("imma_reduce4_u32_pair_smem")
    if cut < 0:
        cut = region.find("sm.sx")
    if cut < 0:
        cut = len(region)
    prefix = region[:cut]
    m = re.search(r"__syncthreads\s*\(\s*\)\s*;", prefix)
    if not m:
        return None
    abs_start = tid16_end + m.start()
    abs_end = tid16_end + m.end()
    return fn[:abs_start] + fn[abs_end:]


def _mutate_finish_sb_barrier(fn: str) -> Optional[str]:
    m_decl = re.search(r"__shared__[^;]*\bs_b\s*\[[^\]]*\]\s*;", fn)
    if not m_decl:
        return None
    decl_end = m_decl.end()
    w_m = re.search(r"\bs_b\s*\[", fn[decl_end:])
    if not w_m:
        return None
    w_pos = decl_end + w_m.start()
    sync_m = re.search(r"__syncthreads\s*\(\s*\)\s*;", fn[w_pos:])
    if not sync_m:
        return None
    s0 = w_pos + sync_m.start()
    s1 = w_pos + sync_m.end()
    return fn[:s0] + fn[s1:]


def build_mutants(live_src: str) -> List[Tuple[str, str, str]]:
    clean = strip_comments(live_src)
    muts: List[Tuple[str, str, str]] = []

    def add(name: str, mutated: Optional[str], expected: str) -> None:
        if mutated is None or mutated == clean:
            raise AssertionError(f"mutant {name}: mutation anchor not found or no-op")
        muts.append((name, mutated, expected))

    def mut_env(transform):
        return _apply_in_fn(clean, ENV_FN_NAME, lambda f: transform(f))

    # --- env fn mutants ---
    add("M01_ENV_DEFAULT_TRUE",
        mut_env(lambda f: re.sub(r"(if\s*\(\s*!\s*v[^)]*\)\s*return\s+)false(\s*;)",
                                 r"\1true\2", f, count=1) if re.search(
            r"if\s*\(\s*!\s*v[^)]*\)\s*return\s+false\s*;", f) else None),
        "R1_ENV_DEFAULT_FALSE_MISSING")
    add("M02_ENV_NO_ABORT",
        mut_env(lambda f: re.sub(r"\b(?:std::)?abort\s*\(\s*\)\s*;", "return false;", f, count=1)
                if re.search(r"\b(?:std::)?abort\s*\(\s*\)", f) else None),
        "R1_ENV_ABORT_MISSING")
    add("M03_ENV_WRONG_VAR",
        mut_env(lambda f: f.replace(ENV_VAR, "HERD_WRONG_ENV") if ENV_VAR in f else None),
        "R1_ENV_VAR_MISSING")
    add("M04_ENV_NO_STDERR",
        mut_env(lambda f: re.sub(r"(?:std::)?fprintf\s*\(\s*stderr[\s\S]*?\);",
                                 "/*no stderr*/;", f, count=1)
                if re.search(r"fprintf\s*\(\s*stderr", f) else None),
        "R1_ENV_STDERR_MISSING")

    # --- down_grid mutants ---
    def mut_dg(transform):
        return _apply_in_fn(clean, DG_KERNEL, lambda f: transform(f))

    add("M05_DG_TEMPLATE_NO_DEFAULT",
        mut_dg(lambda f: re.sub(r"bool\s+PIGGYBACK_INJ\s*=\s*false", "bool PIGGYBACK_INJ", f, count=1)
                if re.search(r"bool\s+PIGGYBACK_INJ\s*=\s*false", f) else None),
        "R1_DG_TEMPLATE_BAD")
    add("M06_DG_TRAILING_PARAM_DEFAULT_REMOVED",
        mut_dg(lambda f: re.sub(r"int\s+n_in_inj\s*=\s*0", "int n_in_inj", f, count=1)
                if re.search(r"int\s+n_in_inj\s*=\s*0", f) else None),
        "R1_DG_TRAILING_PARAMS_BAD")
    add("M07_DG_NO_SUBG_GUARD",
        mut_dg(lambda f: _mut_dg_pb(f, lambda pb: re.sub(
            r"if\s*\(\s*\w*sub_g\w*\s*<\s*4\s*\)", "if (false)", pb, count=1)
            if re.search(r"if\s*\(\s*\w*sub_g\w*\s*<\s*4\s*\)", pb) else None)),
        "R1_DG_PIGGYBACK_SUBG_GUARD_MISSING")
    add("M08_DG_NO_WAR_SYNC",
        mut_dg(lambda f: _remove_between_barrier(f)),
        "R1_DG_PIGGYBACK_WAR_BARRIER_MISSING")
    add("M09_DG_HARDCODE_8192",
        mut_dg(lambda f: _mut_dg_pb(f, lambda pb: pb.replace("n_in_inj", "8192")
                if "n_in_inj" in pb else None)),
        "R1_DG_PIGGYBACK_HARDCODED_8192")
    add("M10_DG_NO_UNROLL",
        mut_dg(lambda f: _mut_dg_pb(f, lambda pb: re.sub(
            r"#\s*pragma\s+unroll\s+1\s*(for\s*\([^)]*<\s*64\b)", r"\1", pb, count=1)
            if re.search(r"#\s*pragma\s+unroll\s+1\s*for\s*\([^)]*<\s*64\b", pb) else None)),
        "R1_DG_PIGGYBACK_UNROLL_MISSING")
    add("M11_DG_BAD_ROW_BASE",
        mut_dg(lambda f: _mut_dg_pb(f, lambda pb: re.sub(
            r"(\b(?:inj_row_base(?:_l)?)\s*=\s*)([^;]+);",
            r"\1(int(gridDim.x)) * 16;", pb, count=1)
            if re.search(r"\b(?:inj_row_base(?:_l)?)\s*=\s*[^;]+;", pb) else None)),
        "R1_DG_PIGGYBACK_ROW_BASE_BAD")
    add("M12_DG_SHFL_INJECT",
        mut_dg(lambda f: _inject_after_open(f, "(void)__shfl_xor_sync(0xffffffffu, 0u, 1);")),
        "R1_DG_SHFL_FORBIDDEN")

    # --- finish_lo mutants ---
    def mut_fl(transform):
        return _apply_in_fn(clean, FL_KERNEL, lambda f: transform(f))

    add("M13_FL_SHFL_INJECT",
        mut_fl(lambda f: _inject_after_open(f, "(void)__shfl_xor_sync(0xffffffffu, 0u, 1);")),
        "R1_FINISH_LO_SHFL_FORBIDDEN")
    add("M14_FL_NO_SMEM_HELPER",
        mut_fl(lambda f: f.replace("imma_block_max_256_smem", "imma_block_max_256_shfl", 1)
                if "imma_block_max_256_smem" in f else None),
        "R1_FINISH_LO_SMEM_HELPER_MISSING")
    add("M15_FL_NO_SB_BARRIER",
        mut_fl(lambda f: _mutate_finish_sb_barrier(f)),
        "R1_FINISH_LO_SB_BARRIER_MISSING")
    add("M16_FL_REINTERPRET",
        mut_fl(lambda f: _inject_after_open(f, "(void)reinterpret_cast<uint32_t*>(nullptr);")),
        "R1_FINISH_LO_REINTERPRET_CAST_FORBIDDEN")
    add("M17_FL_NO_SFU",
        mut_fl(lambda f: f.replace("herd::musa_math::sigmoidf_fast(v)",
                                   "(1.0f / (1.0f + ::expf(-v)))", 1)
                if "herd::musa_math::sigmoidf_fast(v)" in f else None),
        "R1_FINISH_LO_SFU_MISSING")
    add("M18_FL_SLOW_EXP_MUSA",
        mut_fl(lambda f: _mut_musa_arch_exp(f)),
        "R1_FINISH_LO_SLOW_EXP_IN_MUSA_ARCH")
    add("M19_FL_SMEM_BLOAT",
        mut_fl(lambda f: _inject_after_open(f, "__shared__ float s_bloat[128];")),
        "R1_FINISH_LO_SMEM_EXCEEDED")

    # --- host mutants ---
    def mut_host(transform):
        return _apply_in_fn(clean, HOST_FN, lambda f: transform(f))

    add("M20_HOST_DROP_PIGGY_CALL",
        mut_host(lambda f: f.replace("musa_gr_r16_piggyback_inj_enabled()", "false", 1)
                 if "musa_gr_r16_piggyback_inj_enabled()" in f else None),
        "R1_HOST_PIGGYBACK_ENV_CALL_MISSING")
    add("M21_HOST_DROP_PIGGY_LAUNCH",
        mut_host(lambda f: _strip_piggy_template_true(f)),
        "R1_HOST_PIGGYBACK_LAUNCH_MISSING")
    add("M22_HOST_PIGGY_GRID_BAD",
        mut_host(lambda f: _mutate_piggy_grid_bad(f)),
        "R1_HOST_PIGGYBACK_GRID_BAD")
    add("M23_HOST_PIGGY_ARGS_DROP",
        mut_host(lambda f: _drop_piggy_last3_args(f)),
        "R1_HOST_PIGGYBACK_ARGS_BAD")
    add("M24_HOST_DROP_FUSED_GUARD",
        mut_host(lambda f: _drop_fused_guard(f)),
        "R1_HOST_PIGGYBACK_FUSED_GUARD_MISSING")
    add("M25_HOST_PRECEDENCE_SWAP",
        mut_host(lambda f: _swap_env_call_names(f)),
        "R1_HOST_PRECEDENCE_BAD")

    return muts


def _inject_after_open(fn: str, snippet: str) -> Optional[str]:
    # Find opening brace of the function body (after closing paren of signature)
    name = ENV_FN_NAME if "musa_gr_r16_piggyback_inj_enabled" in fn else None
    m = re.search(r"\b(?:void|float|uint32_t|bool|int)\b[^{;]*\{", fn)
    if not m:
        idx = fn.find("{")
    else:
        idx = fn.rfind("{", 0, m.end())
    if idx < 0:
        return None
    return fn[: idx + 1] + "\n    " + snippet + "\n" + fn[idx + 1 :]


def _mut_dg_pb(fn: str, mutator) -> Optional[str]:
    zb = extract_if_constexpr_block(fn, "PIGGYBACK_INJ")
    if zb is None:
        return None
    pb, pb_start, pb_open, pb_close = zb
    new_pb = mutator(pb)
    if new_pb is None or new_pb == pb:
        return None
    return fn[:pb_open] + "{" + new_pb + "}" + fn[pb_close + 1 :]


def _mut_musa_arch_exp(fn: str) -> Optional[str]:
    m = re.search(r"#if\s+defined\s*\(\s*__MUSA_ARCH__\s*\)(.*?)(#else|#endif)", fn, re.S)
    if not m:
        return None
    seg = m.group(1)
    if "sigmoidf_fast" not in seg:
        return None
    new_seg = seg.replace("herd::musa_math::sigmoidf_fast(v)", "::expf(-v)")
    # Fallback if expression differs
    if new_seg == seg:
        new_seg = re.sub(r"herd::musa_math::sigmoidf_fast\s*\([^)]*\)", "::expf(-v)", seg, count=1)
    if new_seg == seg:
        return None
    return fn[:m.start(1)] + new_seg + fn[m.end(1):]


def _strip_piggy_template_true(fn: str) -> Optional[str]:
    new = re.sub(rf"({DG_KERNEL}\s*<\s*(?:true|false))\s*,\s*true\s*>", r"\1>", fn)
    return new if new != fn else None


def _mutate_piggy_grid_bad(fn: str) -> Optional[str]:
    launches = find_kernel_launches(fn, DG_KERNEL)
    piggy = [l for l in launches if len(l["tmpl"]) >= 2 and str(l["tmpl"][1]).strip() == "true"]
    if not piggy or not piggy[0]["dims"]:
        return None
    grid_expr = str(piggy[0]["dims"][0]).strip()
    if re.fullmatch(r"[A-Za-z_]\w*", grid_expr):
        m = re.search(rf"(\b(?:const\s+)?dim3\s+{re.escape(grid_expr)}\s*\()([^;]*?)(\))", fn)
        if not m:
            return None
        args = split_top_level(m.group(2))
        if not args:
            return None
        new_x = re.sub(r"(hc_lr\s*/\s*)16\b", r"\g<1>32", args[0])
        if new_x == args[0]:
            return None
        args[0] = new_x
        return fn[: m.start(2)] + ", ".join(args) + fn[m.end(2) :]
    new_expr = re.sub(r"(hc_lr\s*/\s*)16\b", r"\g<1>32", grid_expr)
    if new_expr == grid_expr:
        return None
    return fn.replace(grid_expr, new_expr, 1)


def _drop_piggy_last3_args(fn: str) -> Optional[str]:
    launches = find_kernel_launches(fn, DG_KERNEL)
    piggy = [l for l in launches if len(l["tmpl"]) >= 2 and str(l["tmpl"][1]).strip() == "true"]
    if not piggy:
        return None
    l = piggy[0]
    args = l["args"]
    if len(args) <= 8:
        return None
    new_args = ", ".join(args[:8])
    return fn[: l["lparen"] + 1] + new_args + fn[l["rparen"] :]


def _drop_fused_guard(fn: str) -> Optional[str]:
    ws = re.sub(r"\s+", " ", fn)
    if re.search(r"musa_gr_r16_piggyback_inj_enabled\s*\(\s*\)\s*&&\s*fused_inj", ws):
        return re.sub(r"(musa_gr_r16_piggyback_inj_enabled\s*\(\s*\))\s*&&\s*fused_inj",
                      r"\1", fn, count=1)
    if re.search(r"fused_inj\s*&&\s*musa_gr_r16_piggyback_inj_enabled\s*\(\s*\)", ws):
        return re.sub(r"fused_inj\s*&&\s*(musa_gr_r16_piggyback_inj_enabled\s*\(\s*\))",
                      r"\1", fn, count=1)
    return None


def _swap_env_call_names(fn: str) -> Optional[str]:
    a, b = "musa_gr_r16_split_inj4_enabled()", "musa_gr_r16_piggyback_inj_enabled()"
    if a not in fn or b not in fn:
        return None
    return fn.replace(a, "__TMP_ENV_A__").replace(b, a).replace("__TMP_ENV_A__", b)


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

class TestWaveX33EGrPiggybackAndFinishLo0Shfl(unittest.TestCase):
    maxDiff = None

    def test_r1_static_contract_audit(self) -> None:
        clean = strip_comments(HIP.read_text())
        errs = audit_source(clean)
        if errs:
            msg = "\n".join(f"[{rid}] {detail}" for rid, detail in errs)
            self.fail(f"Wave X33-E static audit failed ({len(errs)} rule violations):\n{msg}")

    def test_r2_env_cct_fail_closed(self) -> None:
        ok, msg = run_env_cct()
        self.assertTrue(ok, msg)

    def test_r3_down_grid_piggyback_oracle(self) -> None:
        ok, msg = run_r3_down_oracle()
        self.assertTrue(ok, f"down_grid piggyback oracle failed:\n{msg}")

    def test_r4_finish_lo_0shfl_oracle_host_and_musa_arch(self) -> None:
        for musa_arch in (False, True):
            ok, msg = run_r4_finish_oracle(musa_arch)
            self.assertTrue(ok, f"finish_lo oracle failed (musa_arch={musa_arch}):\n{msg}")

    def test_r5_adversarial_single_fault_mutants(self) -> None:
        src = HIP.read_text()
        muts = build_mutants(src)
        self.assertGreaterEqual(len(muts), 14, f"expected >=14 mutants, got {len(muts)}")
        unkilled: List[str] = []
        for name, mutated, expected in muts:
            errs = audit_source(mutated)
            ids = {rid for rid, _ in errs}
            if expected not in ids:
                unkilled.append(f"{name}: expected {expected}, got {sorted(ids)}")
        self.assertFalse(unkilled, "unkilled mutants:\n" + "\n".join(unkilled))


if __name__ == "__main__":
    unittest.main(verbosity=2)
