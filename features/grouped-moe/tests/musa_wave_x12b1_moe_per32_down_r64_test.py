#!/usr/bin/env python3
"""Wave X12-B1 Independent Adversarial TDD RED/GREEN Verification Suite.

Target: 32-CTA/expert single-tile PerGroup32 MoE DOWN (`down_per32_r64`, zero `SERIAL_TILE`)
in `features/grouped-moe/src/imma_u4_experts.hip`:
  - Fail-closed env gate `imma_musa_moe_per32_down_r64_enabled()` (`HERD_MUSA_MOE_PER32_DOWN_R64`, 0|1)
    strictly orthogonal to `HERD_MUSA_MOE_PER32_H` (preserving 0|1 domain of `x10b1`)
  - 32-CTA single-64-row-tile kernel
    `imma_u4_moe_decode_down_r64_dedup_per32_rN_kernel<R, HAS_SHARED>` (R in {2, 4, 8},
    `__launch_bounds__(256, 4)`, no `SERIAL_TILE` parameter or 2-tile loop, SMEM <= 1920/2048 B,
    0-shfl / 0-ballot / 0-atomic / 0 local stack arrays, halved epilogue barriers)
  - Wired inside `imma_try_launch_moe_dedup_per32<R>` with grid `dim3(info.n_embd / 64, y_dn_lpt)`
    when both `HERD_MUSA_MOE_PER32_H=1` and `HERD_MUSA_MOE_PER32_DOWN_R64=1` (e.g. b2 -> (32,17)=544 CTAs
    = 17.00 exact Full Waves); preserves legacy 16-CTA `down_fw256_per32` when `PER32_DOWN_R64=0`.

Ordered Requirement List (N = 4):
  R1_ENV_FAILCLOSED_STATIC_SMEM_AND_NO_SERIAL_TILE
  R2_DOWN_R64_256FIBER_0ULP_AND_BARRIER_BUDGET
  R3_DISPATCHER_CCT_AND_END2END_GU_DOWN_R64
  R4_ADVERSARIAL_SINGLE_FAULT_MUTANTS

Pure local CPU (g++ -std=c++20 256-fiber ucontext + Byte-Granular Guarded SMEM + PROT_NONE mmap guards).
Never modifies source files; never touches remote GPU.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
U4_SRC_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
FAST_MATH_HDR_DIR = REPO_ROOT / "features" / "musa-compat" / "include"

K_ENV_R64_FN = "imma_musa_moe_per32_down_r64_enabled"
K_ENV_PER32_FN = "imma_musa_moe_per32_h_enabled"
K_DOWN_R64 = "imma_u4_moe_decode_down_r64_dedup_per32_rN_kernel"
K_DOWN_FW256 = "imma_u4_moe_decode_down_fw256_dedup_per32_rN_kernel"
K_GU_PER32 = "imma_u4_moe_decode_gu_sk2_dedup_per32_rN_256_kernel"
K_RED_F32 = "u4_reduce4_f32_smem128"
K_TRY_LAUNCH = "imma_try_launch_moe_dedup_per32"

ORDERED_REQS = (
    "R1_ENV_FAILCLOSED_STATIC_SMEM_AND_NO_SERIAL_TILE",
    "R2_DOWN_R64_256FIBER_0ULP_AND_BARRIER_BUDGET",
    "R3_DISPATCHER_CCT_AND_END2END_GU_DOWN_R64",
    "R4_ADVERSARIAL_SINGLE_FAULT_MUTANTS",
)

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

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x12b1_down_r64_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)

SHFL_RE = re.compile(r"\b__shfl(?:_sync|_up_sync|_down_sync|_xor_sync|_up|_down|_xor)?\s*\(")
BALLOT_RE = re.compile(r"\b__(?:ballot|all|any)(?:_sync)?\s*\(")
ATOMIC_RE = re.compile(r"\batomic(?:Add|Sub|Max|Min|Exch|CAS|And|Or|Xor|Inc|Dec)\s*\(")
MUSA_INTRINSIC_RE = re.compile(r"\b__musa_[A-Za-z0-9_]+\b")
PLUS_R_RE = re.compile(r'"\+R"')
MID_MEM_ASM_RE = re.compile(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)')


# =============================================================================
# Section 1: Comment Stripping, Preprocessor Slicing & Extraction Utilities
# =============================================================================

def strip_comments(src: str) -> str:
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
    s = strip_comments(expr).strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if macros.get(name) is not None else "0"

    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_defined, s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)

    def repl_ident(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        v = macros.get(tok)
        return str(v if v is not None else 0)

    s = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_view(src: str, macros: Dict[str, Optional[int]]) -> str:
    lines = src.splitlines(keepends=True)
    out: List[str] = []
    stack: List[List[bool]] = []
    for line in lines:
        s = line.lstrip()
        if s.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", s)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent = all(st[2] for st in stack)
                if kw == "ifdef":
                    cond = macros.get(rest.split()[0]) is not None if rest else False
                    stack.append([parent, parent and cond, parent and cond])
                    out.append("\n")
                    continue
                if kw == "ifndef":
                    cond = macros.get(rest.split()[0]) is None if rest else False
                    stack.append([parent, parent and cond, parent and cond])
                    out.append("\n")
                    continue
                if kw == "if":
                    cond = _eval_pp_expr(rest, macros)
                    stack.append([parent, parent and cond, parent and cond])
                    out.append("\n")
                    continue
                if kw == "elif" and stack:
                    p, taken, _ = stack[-1]
                    cond = (not taken) and _eval_pp_expr(rest, macros)
                    stack[-1] = [p, taken or (p and cond), p and cond]
                    out.append("\n")
                    continue
                if kw == "else" and stack:
                    p, taken, _ = stack[-1]
                    stack[-1] = [p, True, p and (not taken)]
                    out.append("\n")
                    continue
                if kw == "endif" and stack:
                    stack.pop()
                    out.append("\n")
                    continue
        active = stack[-1][2] if stack else True
        out.append(line if active else "\n")
    return "".join(out)


def find_matching_brace(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i = open_idx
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
    raise ValueError(f"Unmatched {open_ch!r} at index {open_idx}")


def extract_definition(src: str, name: str, required: bool = True) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        pos = m.start()
        line_start = src.rfind("\n", 0, pos) + 1
        prefix = src[line_start:pos]
        if re.search(r"(?:->|\.|return\b|==|!=|\(|\+|-|\*|&|\||!|,|\?|:)\s*$", prefix):
            continue
        lp = m.end() - 1
        try:
            rp = find_matching_brace(src, lp, "(", ")")
        except ValueError:
            continue
        rest = src[rp + 1 :]
        m_end = re.match(r"\s*(?:const\b\s*)?(?:noexcept\b\s*)?(?:->\s*[^{;]+)?([{;])", rest)
        if not m_end or m_end.group(1) != "{":
            continue
        open_b = rp + 1 + m_end.start(1)
        close_b = find_matching_brace(src, open_b, "{", "}")
        hdr_start = line_start
        while hdr_start > 0:
            prev_end = hdr_start - 1
            prev_start = src.rfind("\n", 0, prev_end) + 1
            prev_line = src[prev_start:prev_end].strip()
            if not prev_line:
                break
            if (
                prev_line.startswith("template")
                or prev_line.startswith("__global__")
                or prev_line.startswith("__device__")
                or prev_line.startswith("__host__")
                or prev_line.startswith("static")
                or prev_line.startswith("inline")
                or prev_line.startswith("__launch_bounds__")
                or prev_line.endswith(">")
            ):
                hdr_start = prev_start
            else:
                break
        return src[hdr_start : close_b + 1]
    if required:
        raise AssertionError(f"Definition of `{name}` not found")
    return None


def extract_param_list(fn_def: str, name: str) -> List[Tuple[str, str]]:
    m = re.search(rf"\b{re.escape(name)}\s*\(", fn_def)
    assert m, f"Function header `{name}` not found"
    lp = m.end() - 1
    rp = find_matching_brace(fn_def, lp, "(", ")")
    raw = fn_def[lp + 1 : rp].strip()
    if not raw:
        return []
    parts: List[str] = []
    depth = 0
    cur: List[str] = []
    for ch in raw:
        if ch in "(<[":
            depth += 1
        elif ch in ")>]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    out: List[Tuple[str, str]] = []
    for p in parts:
        p = p.split("=")[0].strip()
        p = re.sub(r"\b__restrict__\b", "", p).strip()
        nm = re.search(r"([A-Za-z_]\w*)\s*$", p)
        assert nm, f"Cannot parse param name from `{p}`"
        out.append((p[: nm.start()].strip(), nm.group(1)))
    return out


def find_local_stack_arrays(fn_def: str) -> List[str]:
    b0 = fn_def.find("{")
    body = fn_def[b0 + 1 : -1]
    out_chunks: List[str] = []
    pos = 0
    while True:
        m = re.search(r"(?:alignas\s*\([^)]*\)\s*)?\b__shared__\b", body[pos:])
        if not m:
            out_chunks.append(body[pos:])
            break
        out_chunks.append(body[pos : pos + m.start()])
        rest = body[pos + m.end() :]
        sm = re.search(r"[{;]", rest)
        if not sm:
            break
        if sm.group(0) == ";":
            pos = pos + m.end() + sm.end()
        else:
            cb = find_matching_brace(body, pos + m.end() + sm.start())
            semi = body.find(";", cb)
            pos = (semi + 1) if semi >= 0 else (cb + 1)
    body_no_smem = "".join(out_chunks)
    hits: List[str] = []
    arr_re = re.compile(
        r"\b(?:const\s+)?(?:float|double|int|int32_t|int64_t|uint32_t|uint64_t|uint16_t|uint8_t|unsigned\s+int|uint4|float4)\s+"
        r"([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]\s*(?:=|;|\{)"
    )
    for m in arr_re.finditer(body_no_smem):
        ls = body_no_smem.rfind("\n", 0, m.start()) + 1
        lp = body_no_smem[ls : m.start()]
        if "constexpr" in lp or "static" in lp:
            continue
        hits.append(f"{m.group(1)}[{m.group(2).strip()}]")
    return hits


def strip_inline_asm(src: str) -> str:
    s = re.sub(r"asm\s+volatile\s*\([^;]*\)\s*;", "", src)
    s = re.sub(r"static_assert\s*\([^;]*\bsizeof\b[^;]*\)\s*;", "", s)
    return s


def compile_cached_cpp(cpp_code: str, tag: str) -> pathlib.Path:
    h = hashlib.sha256(cpp_code.encode("utf-8")).hexdigest()[:16]
    src_p = BUILD_CACHE / f"{tag}_{h}.cpp"
    exe_p = BUILD_CACHE / f"{tag}_{h}.bin"
    if exe_p.exists():
        return exe_p
    src_p.write_text(cpp_code, encoding="utf-8")
    tmp_exe = BUILD_CACHE / f"{tag}_{h}_{os.getpid()}.tmp"
    cmd = ["g++", "-std=c++20", "-O2", f"-I{FAST_MATH_HDR_DIR}", str(src_p), "-o", str(tmp_exe)]
    res = subprocess.run(cmd, text=True, capture_output=True)
    if res.returncode != 0:
        raise AssertionError(
            f"g++ compile failed for {tag} ({src_p}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    os.replace(tmp_exe, exe_p)
    return exe_p


def measure_kernel_smem_gpp(kdef_musa: str, tag: str) -> Tuple[Dict[int, int], Dict[int, Dict[str, int]]]:
    """Exact g++ `sizeof` probe across R in {2, 4, 8} for every `__shared__` declaration."""
    b0 = kdef_musa.find("{")
    body = kdef_musa[b0 + 1 : -1]
    constexpr_lines: List[str] = []
    for cm in re.finditer(r"\bconstexpr\s+[^;]+;", body):
        stmt = cm.group(0).strip()
        if stmt.startswith("constexpr bool") and ("SERIAL" in stmt or "SPLIT" in stmt):
            continue
        if "if constexpr" in body[max(0, cm.start() - 6) : cm.start() + 12]:
            continue
        constexpr_lines.append(stmt)
    decls: List[str] = []
    var_names: List[str] = []
    pos = 0
    while True:
        m = re.search(r"(?:alignas\s*\([^)]*\)\s*)?\b__shared__\b", body[pos:])
        if not m:
            break
        start = pos + m.start()
        rest = body[pos + m.end() :]
        sm = re.search(r"[{;]", rest)
        if not sm:
            break
        if sm.group(0) == ";":
            end = pos + m.end() + sm.end()
        else:
            cb = find_matching_brace(body, pos + m.end() + sm.start())
            semi = body.find(";", cb)
            end = (semi + 1) if semi >= 0 else (cb + 1)
        d = body[start:end].replace("__shared__", "").strip()
        nm = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\])*\s*;$", d)
        assert nm, f"Cannot parse __shared__ var name from: {d}"
        decls.append(d)
        var_names.append(nm.group(1))
        pos = end
    assert decls, f"No __shared__ declarations found in {tag}"
    sa_lines = [m.group(0).strip() for m in re.finditer(r"static_assert\s*\([^;]*\bsizeof\b[^;]*\)\s*;", body)]
    sum_expr = " + ".join(f"sizeof({v})" for v in var_names)
    per_var = "\n".join(f'    std::printf(" %s=%zu", "{v}", sizeof({v}));' for v in var_names)
    cpp = (
        "#include <cstdint>\n#include <cstddef>\n#include <cstdio>\n"
        "union U4Red128Smem { float f[128]; uint32_t u[128]; uint16_t u16[256]; };\n"
        "template <int R> void probe() {\n"
        + "\n".join("    " + c for c in constexpr_lines) + "\n"
        + "\n".join("    " + d for d in decls) + "\n"
        + "\n".join("    " + s for s in sa_lines) + "\n"
        + f'    std::printf("%d %zu", R, size_t({sum_expr}));\n'
        + per_var + '\n    std::printf("\\n");\n}\n'
        "int main() { probe<2>(); probe<4>(); probe<8>(); return 0; }\n"
    )
    exe = compile_cached_cpp(cpp, f"{tag}_smem")
    res = subprocess.run([str(exe)], text=True, capture_output=True, check=True)
    totals: Dict[int, int] = {}
    details: Dict[int, Dict[str, int]] = {}
    for line in res.stdout.strip().splitlines():
        toks = line.split()
        r = int(toks[0])
        totals[r] = int(toks[1])
        details[r] = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in toks[2:]}
    return totals, details


# =============================================================================
# Section 2: R1 Static Tri-View Auditor & Fail-Closed Env Probes
# =============================================================================

ENV_CCT_CASES: Tuple[Tuple[Optional[str], Optional[int]], ...] = (
    (None, 0),
    ("", 0),
    ("0", 0),
    ("1", 1),
    ("2", None),
    ("-1", None),
    ("true", None),
    ("false", None),
    ("01", None),
    ("10", None),
    ("1 ", None),
    (" 1", None),
)


def audit_r1_static(u4_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    host = strip_comments(preprocess_view(u4_src, MUSA_HOST_MACROS))
    non = strip_comments(preprocess_view(u4_src, NON_MUSA_MACROS))

    # 1. New env toggle & legacy HERD_MUSA_MOE_PER32_H untouched
    env_r64 = extract_definition(dev, K_ENV_R64_FN, required=False)
    if env_r64 is None:
        errs.append(("R1_ENV_R64_MISSING", f"{K_ENV_R64_FN}() missing"))
    else:
        if "HERD_MUSA_MOE_PER32_DOWN_R64" not in env_r64:
            errs.append(("R1_ENV_R64_NAME_MISSING", f"{K_ENV_R64_FN} must read HERD_MUSA_MOE_PER32_DOWN_R64"))
        if "abort()" not in env_r64:
            errs.append(("R1_ENV_R64_NOT_FAILCLOSED", f"{K_ENV_R64_FN} must abort() on invalid values"))

    env_per32 = extract_definition(dev, K_ENV_PER32_FN, required=False)
    if env_per32 is None:
        errs.append(("R1_ENV_PER32_MISSING", f"{K_ENV_PER32_FN}() missing"))
    else:
        if "HERD_MUSA_MOE_PER32_H" not in env_per32 or "abort()" not in env_per32:
            errs.append(("R1_ENV_PER32_CORRUPTED", f"{K_ENV_PER32_FN} must stay fail-closed 0|1"))

    # 2. Legacy 16-CTA down_fw256_per32 must remain intact
    leg_dn = extract_definition(dev, K_DOWN_FW256, required=False)
    if leg_dn is None:
        errs.append(("R1_LEGACY_DOWN_FW256_MISSING", f"Legacy 16-CTA {K_DOWN_FW256} must remain intact"))
    elif "SERIAL_TILE" not in leg_dn[: leg_dn.find("{")]:
        errs.append(("R1_LEGACY_DOWN_FW256_SIG_CHANGED", f"Legacy {K_DOWN_FW256} lost SERIAL_TILE template param"))

    # 3. New 32-CTA down_r64_per32 kernel tri-view audit
    k_dev = extract_definition(dev, K_DOWN_R64, required=False)
    if k_dev is None:
        errs.append(("R1_DOWN_R64_KERNEL_MISSING", f"{K_DOWN_R64} missing"))
        return errs

    hdr = k_dev[: k_dev.find("{")]
    body = k_dev[k_dev.find("{") :]

    if not re.search(r"template\s*<\s*int\s+R\s*,\s*bool\s+HAS_SHARED\s*>", hdr):
        errs.append(("R1_DOWN_R64_TEMPLATE_SIG", f"{K_DOWN_R64} must have exact `template <int R, bool HAS_SHARED>` (no SERIAL_TILE)"))
    if "SERIAL_TILE" in k_dev:
        errs.append(("R1_SERIAL_TILE_FORBIDDEN", f"{K_DOWN_R64} must not contain SERIAL_TILE"))
    if re.search(r"\bfor\s*\(\s*int\s+tile\s*=\s*0\s*;\s*tile\s*<\s*2\b", body):
        errs.append(("R1_TWO_TILE_LOOP_FORBIDDEN", f"{K_DOWN_R64} must be single-tile (no 2-tile loop)"))
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", hdr):
        errs.append(("R1_LAUNCH_BOUNDS_MISMATCH", f"{K_DOWN_R64} must declare __launch_bounds__(256, 4)"))
    if not re.search(r"static_assert\s*\(\s*R\s*==\s*2\s*\|\|\s*R\s*==\s*4\s*\|\|\s*R\s*==\s*8\s*\)", body):
        errs.append(("R1_R_STATIC_ASSERT_MISSING", f"{K_DOWN_R64} must static_assert(R == 2 || R == 4 || R == 8)"))
    if SHFL_RE.search(body):
        errs.append(("R1_SHFL_FORBIDDEN", f"{K_DOWN_R64} uses forbidden __shfl*"))
    if BALLOT_RE.search(body):
        errs.append(("R1_BALLOT_FORBIDDEN", f"{K_DOWN_R64} uses forbidden __ballot/__all/__any"))
    if ATOMIC_RE.search(body):
        errs.append(("R1_ATOMIC_FORBIDDEN", f"{K_DOWN_R64} uses forbidden atomic*"))
    larrs = find_local_stack_arrays(k_dev)
    if larrs:
        errs.append(("R1_LOCAL_STACK_ARRAY", f"{K_DOWN_R64} has local stack arrays: {larrs}"))
    if len(MID_MEM_ASM_RE.findall(body)) < 3:
        errs.append(("R1_DP_U4_PER32_MID_ASM_LT3", f"{K_DOWN_R64} must keep >= 3 asm memory fences inside 4-word dp_u4_per32"))

    # Host / non-MUSA leakage checks (imma_u4_experts.hip is guarded by `#if defined(__MUSA_BUILD__)`,
    # so MUSA_HOST must define the kernel with 0 device leaks, while NON_MUSA is legitimately empty).
    for vtag, vsrc in (("MUSA_HOST", host), ("NON_MUSA", non)):
        kv = extract_definition(vsrc, K_DOWN_R64, required=False)
        if kv is None:
            if vtag == "MUSA_HOST":
                errs.append((f"R1_{vtag}_MISSING", f"{K_DOWN_R64} vanished in {vtag} view"))
            continue
        if PLUS_R_RE.search(kv) or MUSA_INTRINSIC_RE.search(kv):
            errs.append((f"R1_{vtag}_DEVICE_LEAK", f"{K_DOWN_R64} leaks +R or __musa_* in {vtag} view"))

    # Exact g++ sizeof SMEM check
    try:
        totals, details = measure_kernel_smem_gpp(k_dev, "x12b1_down_r64")
        for r, cap in ((2, 1920), (4, 1920), (8, 2048)):
            if totals[r] > cap:
                errs.append((f"R1_SMEM_EXCEEDS_R{r}", f"R={r} SMEM={totals[r]} B > {cap} B ({details[r]})"))
    except Exception as exc:
        errs.append(("R1_SMEM_PROBE_FAIL", str(exc)))

    return errs


def run_env_failclosed_cct(u4_src: str, fn_name: str, env_var: str, tag: str) -> List[str]:
    pp = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    env_fn = extract_definition(pp, fn_name, required=False)
    if env_fn is None:
        return [f"MISSING_ENV_FN:{fn_name}"]
    cpp = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n"
        + env_fn
        + f'\nint main() {{ std::printf("VAL=%d\\n", {fn_name}() ? 1 : 0); return 0; }}\n'
    )
    exe = compile_cached_cpp(cpp, tag)
    failures: List[str] = []
    for raw_val, expected in ENV_CCT_CASES:
        env = dict(os.environ)
        env.pop(env_var, None)
        if raw_val is not None:
            env[env_var] = raw_val
        res = subprocess.run([str(exe)], env=env, text=True, capture_output=True)
        if expected is None:
            aborted = (res.returncode != 0) and (
                res.returncode == -signal.SIGABRT
                or res.returncode == 128 + signal.SIGABRT
                or res.returncode < 0
            )
            if not aborted or not res.stderr.strip():
                failures.append(
                    f"{env_var}={raw_val!r}: expected abort + non-empty stderr, got rc={res.returncode} stderr={res.stderr!r}"
                )
        else:
            if res.returncode != 0 or f"VAL={expected}" not in res.stdout:
                failures.append(
                    f"{env_var}={raw_val!r}: expected rc=0 VAL={expected}, got rc={res.returncode} out={res.stdout!r} err={res.stderr!r}"
                )
    return failures


# =============================================================================
# Section 3: 256-Fiber Byte-Granular Guarded SMEM Engine & Instrumentation
# =============================================================================

FIBER_ENGINE_PRELUDE = r'''
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#include <utility>
#include <vector>

#include "herd_musa_fast_math.cuh"

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__ __restrict
#define __launch_bounds__(...)

using std::fabsf;
using std::fmaf;
using std::fmaxf;
using std::fminf;
using std::min;
using std::max;

struct dim3 { unsigned x, y, z; constexpr dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }

static inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline int __float2int_rn(float x) {
    if (!std::isfinite(x)) throw std::runtime_error("NON_FINITE_FLOAT2INT_RN");
    return int(std::nearbyint(double(x)));
}

static inline unsigned int __dp4a(unsigned int a, unsigned int b, unsigned int c) {
    unsigned int acc = c;
    for (int i = 0; i < 4; ++i) {
        const unsigned int ba = (a >> (i * 8)) & 0xFFu;
        const unsigned int bb = (b >> (i * 8)) & 0xFFu;
        acc += ba * bb;
    }
    return acc;
}
static inline int __dp4a(int, int, int) {
    throw std::runtime_error("SIGNED_DP4A_FORBIDDEN");
}

static inline void require(bool cond, const char* msg) { if (!cond) throw std::runtime_error(msg); }
static inline void require_s(bool cond, const std::string& msg) { if (!cond) throw std::runtime_error(msg); }
static inline bool eq_f32_bits(float a, float b) { return __float_as_uint(a) == __float_as_uint(b); }

struct GuardedBuf {
    void* base = nullptr;
    size_t map_bytes = 0;
    uint8_t* ptr = nullptr;
    size_t elem_bytes = 0;

    void alloc(size_t nbytes) {
        free_buf();
        const size_t pg = size_t(sysconf(_SC_PAGESIZE));
        const size_t data_pages = (nbytes == 0) ? 0 : ((nbytes + pg - 1) / pg);
        const size_t guard_pages = 64u;
        map_bytes = (data_pages + guard_pages) * pg;
        void* p = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        require(p != MAP_FAILED, "mmap failed");
        uint8_t* guard = static_cast<uint8_t*>(p) + data_pages * pg;
        require(mprotect(guard, guard_pages * pg, PROT_NONE) == 0, "mprotect PROT_NONE failed");
        base = p;
        elem_bytes = nbytes;
        ptr = (nbytes == 0) ? guard : (guard - nbytes);
    }
    void free_buf() {
        if (base) {
            munmap(base, map_bytes);
            base = nullptr; ptr = nullptr; map_bytes = 0; elem_bytes = 0;
        }
    }
    template <typename T> T* as() const { return reinterpret_cast<T*>(ptr); }
    ~GuardedBuf() { free_buf(); }
    GuardedBuf() = default;
    GuardedBuf(const GuardedBuf&) = delete;
    GuardedBuf& operator=(const GuardedBuf&) = delete;
};

static constexpr int kThreads = 256;
static constexpr int kWarpSize = 32;
static constexpr int kWarps = kThreads / kWarpSize;

static dim3 blockIdx{0, 0, 0};
static dim3 gridDim{1, 1, 1};
static dim3 threadIdx{0, 0, 0};
static constexpr dim3 blockDim{kThreads, 1, 1};

enum class Phase { ready, barrier, done };

struct Lane {
    ucontext_t ctx{};
    alignas(16) char stack[65536];
    Phase phase = Phase::done;
    int key = 0;
};

struct ByteArena {
    std::string label;
    int size = 0;
    std::vector<uint8_t> data;
    std::vector<uint8_t> init;
    std::vector<int> w_epoch;
    std::vector<int16_t> w_tid;
    std::vector<int> r_epoch;
    std::vector<std::array<uint64_t, 4>> r_mask;

    void reset(const char* lbl, int nbytes) {
        label = lbl;
        size = nbytes;
        data.assign(size_t(nbytes), 0xCDu);
        init.assign(size_t(nbytes), 0u);
        w_epoch.assign(size_t(nbytes), -1);
        w_tid.assign(size_t(nbytes), -1);
        r_epoch.assign(size_t(nbytes), -1);
        r_mask.assign(size_t(nbytes), {0, 0, 0, 0});
    }

    static bool has_other_reader(const std::array<uint64_t, 4>& m, int tid) {
        const int w = tid >> 6;
        const uint64_t bit = 1ULL << (tid & 63);
        for (int i = 0; i < 4; ++i) {
            const uint64_t v = (i == w) ? (m[i] & ~bit) : m[i];
            if (v != 0ULL) return true;
        }
        return false;
    }

    void check_read_bytes(int byte_off, int nbytes, int tid, int epoch) {
        if (byte_off < 0 || byte_off + nbytes > size) {
            std::ostringstream os;
            os << "SMEM_OOB_READ(" << label << " off=" << byte_off << " sz=" << nbytes << " cap=" << size << ")";
            throw std::runtime_error(os.str());
        }
        for (int k = 0; k < nbytes; ++k) {
            const int b = byte_off + k;
            if (!init[b]) {
                std::ostringstream os;
                os << "SMEM_UNINIT_READ(" << label << "[" << b << "] tid=" << tid << " epoch=" << epoch << ")";
                throw std::runtime_error(os.str());
            }
            if (w_epoch[b] == epoch && w_tid[b] != tid) {
                std::ostringstream os;
                os << "SMEM_RAW_RACE(" << label << "[" << b << "] epoch=" << epoch
                   << " writer=" << w_tid[b] << " reader=" << tid << ")";
                throw std::runtime_error(os.str());
            }
            if (r_epoch[b] != epoch) { r_epoch[b] = epoch; r_mask[b] = {0, 0, 0, 0}; }
            r_mask[b][tid >> 6] |= (1ULL << (tid & 63));
        }
    }

    void check_write_bytes(int byte_off, int nbytes, int tid, int epoch) {
        if (byte_off < 0 || byte_off + nbytes > size) {
            std::ostringstream os;
            os << "SMEM_OOB_WRITE(" << label << " off=" << byte_off << " sz=" << nbytes << " cap=" << size << ")";
            throw std::runtime_error(os.str());
        }
        for (int k = 0; k < nbytes; ++k) {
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
                   << " writer=" << tid << " after same-epoch cross-thread read)";
                throw std::runtime_error(os.str());
            }
            init[b] = 1u;
            w_epoch[b] = epoch;
            w_tid[b] = int16_t(tid);
        }
    }

    template <typename T>
    T read_at(int byte_off, int tid, int epoch) {
        check_read_bytes(byte_off, int(sizeof(T)), tid, epoch);
        T val{};
        std::memcpy(&val, data.data() + byte_off, sizeof(T));
        return val;
    }

    template <typename T>
    void write_at(int byte_off, T val, int tid, int epoch) {
        check_write_bytes(byte_off, int(sizeof(T)), tid, epoch);
        std::memcpy(data.data() + byte_off, &val, sizeof(T));
    }
};

struct CtaRuntime {
    std::array<Lane, kThreads> lanes;
    ucontext_t host{};
    std::function<void()> step;
    std::exception_ptr error;
    int epoch = 0;
    int barrier_count = 0;
    std::array<ByteArena, 64> arenas;
    std::array<bool, 64> arena_ready{};
    alignas(64) std::array<uint8_t, 512> sel_raw{};

    void reset_all() {
        epoch = 0;
        barrier_count = 0;
        arena_ready.fill(false);
        sel_raw.fill(0);
    }

    ByteArena* slot(int id, const char* lbl, int nbytes) {
        require(id >= 0 && id < 64, "too many __shared__ arenas");
        if (!arena_ready[id]) {
            arenas[id].reset(lbl, nbytes);
            arena_ready[id] = true;
        }
        return &arenas[id];
    }
};
static CtaRuntime* cta = nullptr;

template <typename T> struct BPtr;

template <typename T>
struct BRef {
    ByteArena* arena;
    int byte_off;
    int logical_end_bytes;
    operator T() const {
        if (byte_off < 0 || byte_off + int(sizeof(T)) > logical_end_bytes) {
            throw std::runtime_error("SMEM_LOGICAL_OOB_READ(" + arena->label + ")");
        }
        return arena->read_at<T>(byte_off, int(threadIdx.x), cta->epoch);
    }
    BRef& operator=(T v) {
        if (byte_off < 0 || byte_off + int(sizeof(T)) > logical_end_bytes) {
            throw std::runtime_error("SMEM_LOGICAL_OOB_WRITE(" + arena->label + ")");
        }
        arena->write_at<T>(byte_off, v, int(threadIdx.x), cta->epoch);
        return *this;
    }
    BRef& operator=(const BRef& rhs) { return (*this = T(rhs)); }
    BRef& operator+=(T v) { return (*this = T(*this) + v); }
    BPtr<T> operator&() const;
};

template <typename T>
struct BPtr {
    ByteArena* arena;
    int byte_off;
    int logical_end_bytes;
    BPtr operator+(int d) const { return {arena, byte_off + d * int(sizeof(T)), logical_end_bytes}; }
    BPtr operator+(size_t d) const { return {arena, byte_off + int(d) * int(sizeof(T)), logical_end_bytes}; }
    BRef<T> operator[](int d) const { return {arena, byte_off + d * int(sizeof(T)), logical_end_bytes}; }
    BRef<T> operator[](size_t d) const { return {arena, byte_off + int(d) * int(sizeof(T)), logical_end_bytes}; }
    BRef<T> operator*() const { return {arena, byte_off, logical_end_bytes}; }
};

template <typename T> BPtr<T> BRef<T>::operator&() const { return {arena, byte_off, logical_end_bytes}; }

template <typename Dst, typename Src>
static inline BPtr<Dst> bptr_cast(BPtr<Src> p) { return {p.arena, p.byte_off, p.logical_end_bytes}; }

template <typename T, int N>
struct TrackedSmem1D {
    ByteArena* arena;
    int base_bytes;
    TrackedSmem1D(ByteArena* a, int b = 0) : arena(a), base_bytes(b) {}
    BRef<T> operator[](int i) const { return {arena, base_bytes + i * int(sizeof(T)), base_bytes + N * int(sizeof(T))}; }
    BRef<T> operator[](size_t i) const { return {arena, base_bytes + int(i) * int(sizeof(T)), base_bytes + N * int(sizeof(T))}; }
    operator BPtr<T>() const { return {arena, base_bytes, base_bytes + N * int(sizeof(T))}; }
    BPtr<T> operator+(int d) const { return {arena, base_bytes + d * int(sizeof(T)), base_bytes + N * int(sizeof(T))}; }
    BPtr<T> operator+(size_t d) const { return {arena, base_bytes + int(d) * int(sizeof(T)), base_bytes + N * int(sizeof(T))}; }
};

template <typename Dst, typename Src, int N>
static inline BPtr<Dst> bptr_cast(TrackedSmem1D<Src, N> p) {
    return {p.arena, p.base_bytes, p.base_bytes + N * int(sizeof(Src))};
}

template <typename T, int M, int N>
struct TrackedSmem2D {
    ByteArena* arena;
    int base_bytes;
    TrackedSmem2D(ByteArena* a, int b = 0) : arena(a), base_bytes(b) {}
    TrackedSmem1D<T, N> operator[](int r) const {
        if (r < 0 || r >= M) throw std::runtime_error("SMEM_2D_ROW_OOB(" + arena->label + ")");
        return TrackedSmem1D<T, N>(arena, base_bytes + r * N * int(sizeof(T)));
    }
};

struct U4Red128Smem {
    TrackedSmem1D<float, 128> f;
    TrackedSmem1D<uint32_t, 128> u;
    TrackedSmem1D<uint16_t, 256> u16;
    explicit U4Red128Smem(ByteArena* a) : f(a, 0), u(a, 0), u16(a, 0) {}
};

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

static int execute_cta(dim3 bx, dim3 gd, std::function<void()> fn, int sched_seed = 0) {
    blockIdx = bx;
    gridDim = gd;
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
        const int* order = kOrders[(cta->epoch + sched_seed) & 3];
        for (int wi = 0; wi < kWarps; ++wi) {
            const int w = order[wi];
            auto* lanes = cta->lanes.data() + w * kWarpSize;
            for (int t = 0; t < kWarpSize; ++t) {
                if (lanes[t].phase != Phase::ready) continue;
                threadIdx = {unsigned(w * kWarpSize + t), 0, 0};
                require(swapcontext(&cta->host, &lanes[t].ctx) == 0, "swapcontext to lane failed");
                if (cta->error) std::rethrow_exception(cta->error);
            }
        }
        int n_bar = 0, n_done = 0, n_ready = 0;
        for (int i = 0; i < kThreads; ++i) {
            if (cta->lanes[i].phase == Phase::barrier) ++n_bar;
            else if (cta->lanes[i].phase == Phase::done) ++n_done;
            else if (cta->lanes[i].phase == Phase::ready) ++n_ready;
        }
        if (n_done == kThreads) return cta->barrier_count;
        if (n_ready > 0) continue;
        if (n_bar == kThreads) {
            ++cta->barrier_count;
            ++cta->epoch;
            for (int i = 0; i < kThreads; ++i) cta->lanes[i].phase = Phase::ready;
            continue;
        }
        throw std::runtime_error("DIVERGENT_BARRIER_DEADLOCK");
    }
}
'''


def _replace_sti_union_if_present(k: str, arena_id: int, proxy_name: str, default_words: str) -> str:
    m_sti = re.search(r"(?:alignas\s*\(\s*\d+\s*\)\s*)?__shared__\s+union\s*\{", k)
    if not m_sti:
        return k
    cb = find_matching_brace(k, m_sti.end() - 1)
    semi = k.find(";", cb)
    orig = k[m_sti.start() : semi + 1]
    m_ids = re.search(r"int32_t\s+ids\s*\[\s*([^\]]+)\s*\]\s*;", orig)
    words_expr = m_ids.group(1).strip() if m_ids else default_words
    ms = re.search(r"struct\s*\{(.*?)\}\s*selected\s*;", orig, re.DOTALL)
    m_vname = re.search(r"\}\s*([A-Za-z_]\w*)\s*;$", orig)
    vname = m_vname.group(1) if m_vname else "s_ti_u"
    if not ms:
        proxy = (
            f'    ByteArena* _stia_{arena_id} = cta->slot({arena_id}, "{vname}", int({words_expr}) * 4);\n'
            f'    struct _StiSimple_{arena_id} {{\n'
            f'        TrackedSmem1D<int32_t, {words_expr}> ids;\n'
            f'        explicit _StiSimple_{arena_id}(ByteArena* a) : ids(a, 0) {{}}\n'
            f'    }} {vname}(_stia_{arena_id});'
        )
        return k[: m_sti.start()] + proxy + k[semi + 1 :]
    sel_fields = ms.group(1)
    proxy = (
        f'    ByteArena* _stia_{arena_id} = cta->slot({arena_id}, "{vname}", int({words_expr}) * 4);\n'
        f'    struct {proxy_name} {{\n{sel_fields}\n    }};\n'
        f'    static_assert(sizeof({proxy_name}) <= 512u, "selected exceeds sel_raw");\n'
        f'    struct _StiProxy_{arena_id} {{\n'
        f'        TrackedSmem1D<int32_t, {words_expr}> ids;\n'
        f'        ByteArena* arena;\n'
        f'        struct _SelSlot {{\n'
        f'            ByteArena* a;\n'
        f'            _SelSlot& operator=(const {proxy_name}& v) {{\n'
        f'                a->check_write_bytes(0, int({words_expr}) * 4, int(threadIdx.x), cta->epoch);\n'
        f'                std::memcpy(cta->sel_raw.data(), &v, sizeof(v));\n'
        f'                return *this;\n'
        f'            }}\n'
        f'            operator {proxy_name}() const {{\n'
        f'                a->check_read_bytes(0, int({words_expr}) * 4, int(threadIdx.x), cta->epoch);\n'
        f'                {proxy_name} out{{}};\n'
        f'                std::memcpy(&out, cta->sel_raw.data(), sizeof(out));\n'
        f'                return out;\n'
        f'            }}\n'
        f'        }} selected;\n'
        f'        explicit _StiProxy_{arena_id}(ByteArena* a) : ids(a, 0), arena(a), selected{{a}} {{}}\n'
        f'    }} {vname}(_stia_{arena_id});'
    )
    k = k[: m_sti.start()] + proxy + k[semi + 1 :]
    k = re.sub(
        rf"const\s+volatile\s+auto\s*&\s*sel\s*=\s*{re.escape(vname)}\.selected\s*;",
        f"{proxy_name} sel = {vname}.selected;",
        k,
    )
    return k


def _instrument_sm_union_gu_per32(k: str) -> str:
    m_sm = re.search(r"__shared__\s+union\s*\{", k)
    assert m_sm, "Missing `sm` union in gu_per32"
    cb_sm = find_matching_brace(k, m_sm.end() - 1)
    semi_sm = k.find(";", cb_sm)
    orig = k[m_sm.start() : semi_sm + 1]
    p32_member = "p32"
    p32_fields: List[Tuple[str, str, str, Optional[str]]] = []
    inner_pos = orig.find("{") + 1
    while True:
        ms = re.search(r"\bstruct\s*\{", orig[inner_pos:])
        if not ms:
            break
        s_open = inner_pos + ms.end() - 1
        s_close = find_matching_brace(orig, s_open)
        m_nm = re.match(r"\s*([A-Za-z_]\w*)\s*;", orig[s_close + 1 :])
        if not m_nm:
            inner_pos = s_close + 1
            continue
        sname = m_nm.group(1)
        sbody = orig[s_open + 1 : s_close]
        if sname != "sp":
            p32_member = sname
            for fm in re.finditer(
                r"\b(float|uint32_t|int32_t|unsigned\s+int)\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\](?:\s*\[\s*([^\]]+)\s*\])?\s*;",
                sbody,
            ):
                p32_fields.append((fm.group(1), fm.group(2), fm.group(3).strip(), fm.group(4).strip() if fm.group(4) else None))
        inner_pos = s_close + 1 + m_nm.end()
    decls, inits = [], []
    off = "0"
    for ftype, fname, d1, d2 in p32_fields:
        if d2 is not None:
            decls.append(f"            TrackedSmem2D<{ftype}, {d1}, {d2}> {fname};")
            inits.append(f"{fname}(a, {off})")
            off = f"({off}) + ({d1}) * ({d2}) * 4"
        else:
            decls.append(f"            TrackedSmem1D<{ftype}, {d1}> {fname};")
            inits.append(f"{fname}(a, {off})")
            off = f"({off}) + ({d1}) * 4"
    p32_block = (
        f"        struct _P32 {{\n" + "\n".join(decls)
        + f"\n            explicit _P32(ByteArena* a) : {', '.join(inits)} {{}}\n        }} {p32_member};\n"
    ) if p32_fields else ""
    sm_proxy = (
        '    ByteArena* _sma = cta->slot(0, "sm", 2048);\n'
        '    struct _SmProxy {\n'
        '        TrackedSmem1D<uint32_t, kSxWords> sx;\n'
        '        struct _Sp {\n'
        '            TrackedSmem1D<unsigned int, kSubR * 32> sp_g;\n'
        '            TrackedSmem1D<unsigned int, kSubR * 32> sp_u;\n'
        '            explicit _Sp(ByteArena* a) : sp_g(a, 0), sp_u(a, kSubR * 32 * 4) {}\n'
        '        } sp;\n'
        + p32_block
        + (f'        explicit _SmProxy(ByteArena* a) : sx(a, 0), sp(a), {p32_member}(a) {{}}\n' if p32_fields else '        explicit _SmProxy(ByteArena* a) : sx(a, 0), sp(a) {}\n')
        + '    } sm(_sma);'
    )
    return k[: m_sm.start()] + sm_proxy + k[semi_sm + 1 :]


def _instrument_flat_smem(k: str, start_arena_id: int) -> str:
    aid_box = [start_arena_id]

    def _repl(m: re.Match[str]) -> str:
        aid = aid_box[0]
        aid_box[0] += 1
        full = m.group(0)
        if "U4Red128Smem" in full:
            vn = re.search(r"U4Red128Smem\s+([A-Za-z_]\w*)\s*;", full).group(1)
            return f'ByteArena* _a{aid} = cta->slot({aid}, "{vn}", 512); U4Red128Smem {vn}(_a{aid});'
        m2d = re.search(
            r"__shared__\s+(float|uint32_t|int32_t|unsigned\s+int)\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\](?:\s*\[\s*([^\]]+)\s*\])\s*;",
            full,
        )
        if m2d:
            ty, vn, d1, d2 = m2d.group(1), m2d.group(2), m2d.group(3).strip(), m2d.group(4).strip()
            return (
                f'ByteArena* _a{aid} = cta->slot({aid}, "{vn}", int(({d1}) * ({d2}) * sizeof({ty}))); '
                f'TrackedSmem2D<{ty}, {d1}, {d2}> {vn}(_a{aid});'
            )
        m1d = re.search(
            r"__shared__\s+(float|uint32_t|int32_t|unsigned\s+int)\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]\s*;",
            full,
        )
        if m1d:
            ty, vn, d1 = m1d.group(1), m1d.group(2), m1d.group(3).strip()
            return (
                f'ByteArena* _a{aid} = cta->slot({aid}, "{vn}", int(({d1}) * sizeof({ty}))); '
                f'TrackedSmem1D<{ty}, {d1}> {vn}(_a{aid});'
            )
        raise AssertionError(f"Unsupported __shared__ decl: {full!r}")

    return re.sub(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+[^;{}]+;", _repl, k)


def _rewrite_smem_ptr_locals(k: str) -> str:
    k = re.sub(
        r"reinterpret_cast\s*<\s*(?:const\s+)?(float|uint32_t|int32_t)\s*\*\s*>\s*\(\s*(sh|sm\.sx)\s*\)",
        r"bptr_cast<\1>(\2)",
        k,
    )
    k = re.sub(
        r"\b(?:const\s+)?(?:float|uint32_t|int32_t)\s*\*\s*(?:const\s+)?([A-Za-z_]\w*)\s*=\s*(?=(?:&?\s*(?:sm\.|sh\b|s_hsc\b|s_hbi\b|s_red\b)|bptr_cast<))",
        r"auto \1 = ",
        k,
    )
    k = k.replace("const uint32_t* xp,", "BPtr<uint32_t> xp,")
    return k


def _bind_gu_args(params: List[Tuple[str, str]]) -> str:
    args: List[str] = []
    for _, pname in params:
        pl = pname.lower()
        if "slots_layer" in pl: args.append("slots_layer.data()")
        elif "d_ids" in pl or pl == "ids": args.append("d_ids.data()")
        elif "x_u32" in pl: args.append("x_raw")
        elif "x_scale" in pl: args.append("x_scales.data()")
        elif "x_sum" in pl: args.append("x_sums.data()")
        elif ("h_u32" in pl) or ("u32_out" in pl): args.append("h_u32.data()")
        elif ("h_sc" in pl) or ("sc_out" in pl): args.append("h_sc.data()")
        elif ("h_bi" in pl) or ("bi_out" in pl): args.append("h_bi.data()")
        elif "gate_off" in pl: args.append("gate_off")
        elif "up_off" in pl: args.append("up_off")
        elif "gu_scales_off" in pl: args.append("gu_sc_off")
        elif "gu_wsums_off" in pl: args.append("gu_su_off")
        elif pl == "n": args.append("n")
        elif pl == "rr": args.append("rr")
        elif "clamp" in pl: args.append("cl")
        elif "sh_g_scale" in pl: args.append("sh_gs")
        elif "sh_u_scale" in pl: args.append("sh_us")
        elif "sh_gate" in pl: args.append("sh_gate_ptr")
        elif "sh_g_sc" in pl: args.append("gu_sc_off")
        elif "sh_g_su" in pl: args.append("gu_su_off")
        elif "sh_up" in pl: args.append("sh_up_ptr")
        elif "sh_u_sc" in pl: args.append("gu_sc_off")
        elif "sh_u_su" in pl: args.append("gu_su_off")
        else: raise AssertionError(f"Unrecognized gu_per32 param: {pname!r}")
    return ", ".join(args)


def _bind_down_args(params: List[Tuple[str, str]], d_buf_expr: str, sh_out_expr: str) -> str:
    args: List[str] = []
    for _, pname in params:
        pl = pname.lower()
        if "slots_layer" in pl: args.append("slots_layer.data()")
        elif "d_ids" in pl or pl == "ids": args.append("d_ids.data()")
        elif "h_u32" in pl: args.append("h_u32_in")
        elif "h_sc" in pl: args.append("h_sc_in")
        elif "h_bi" in pl: args.append("h_bi_in")
        elif "d_buf" in pl: args.append(d_buf_expr)
        elif "down_off" in pl: args.append("down_off")
        elif "d_scales_off" in pl: args.append("d_sc_off")
        elif "d_wsums_off" in pl: args.append("size_t(0)")
        elif "n_embd" in pl: args.append("n_embd")
        elif pl == "n": args.append("n")
        elif pl == "rr": args.append("rr")
        elif "sh_d_scale" in pl: args.append("sh_ds")
        elif "sh_down" in pl: args.append("sh_down_ptr")
        elif "sh_d_sc" in pl: args.append("d_sc_off")
        elif "sh_d_su" in pl: args.append("size_t(0)")
        elif "sh_out" in pl: args.append(sh_out_expr)
        else: raise AssertionError(f"Unrecognized down_per32 param: {pname!r}")
    return ", ".join(args)


def _instrument_all_kernels(u4_src: str, include_r64: bool = True) -> Tuple[str, List[Tuple[str, str]], List[Tuple[str, str]], Optional[List[Tuple[str, str]]]]:
    pp = strip_inline_asm(strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS)))
    pack4_fn = extract_definition(pp, "u4_pack4_u8")
    red_pair_fn = extract_definition(pp, "u4_reduce4_u32_pair_smem")
    red_f32_fn = extract_definition(pp, K_RED_F32)
    k_gu = extract_definition(pp, K_GU_PER32)
    k_fw = extract_definition(pp, K_DOWN_FW256)
    assert pack4_fn and red_pair_fn and red_f32_fn and k_gu and k_fw

    red_pair_fn = red_pair_fn.replace("uint32_t* s512", "BPtr<uint32_t> s512")

    gu_params = extract_param_list(k_gu, K_GU_PER32)
    fw_params = extract_param_list(k_fw, K_DOWN_FW256)

    k_gu = _rewrite_smem_ptr_locals(_replace_sti_union_if_present(_instrument_sm_union_gu_per32(k_gu), 1, "_GuSel", "kTiWords"))
    k_fw = _rewrite_smem_ptr_locals(_instrument_flat_smem(_replace_sti_union_if_present(k_fw, 10, "_FwSel", "kTiWords"), 11))

    parts = [pack4_fn, red_pair_fn, red_f32_fn, k_gu, k_fw]
    r64_params: Optional[List[Tuple[str, str]]] = None
    if include_r64:
        k_r64 = extract_definition(pp, K_DOWN_R64, required=False)
        if k_r64 is None:
            raise AssertionError(f"MISSING_TARGET_KERNEL:{K_DOWN_R64}")
        r64_params = extract_param_list(k_r64, K_DOWN_R64)
        k_r64 = _rewrite_smem_ptr_locals(
            _instrument_flat_smem(_replace_sti_union_if_present(k_r64, 25, "_R64Sel", "kTiWords"), 26)
        )
        parts.append(k_r64)

    return "\n\n".join(parts), gu_params, fw_params, r64_params


LIVE_HARNESS_BODY = r'''
static uint32_t g_rng = 0x9E3779B9u;
static uint32_t next_u32() { g_rng = g_rng * 1664525u + 1013904223u; return g_rng; }
static float rand_f() { return float(int32_t(next_u32() >> 8) - (1 << 23)) * (1.0f / float(1 << 23)); }

static void pack_contig64_u4(const std::vector<uint8_t>& q4_mat, int n_out, int n_in,
                             std::vector<uint4>& w_packed, std::vector<uint32_t>& w_sums) {
    const int nb64 = n_out / 64;
    const int k128 = n_in / 128;
    w_packed.assign(size_t(nb64) * size_t(k128) * 256u, make_uint4(0, 0, 0, 0));
    w_sums.assign(size_t(n_out), 0u);
    for (int b64 = 0; b64 < nb64; ++b64) {
        for (int kt = 0; kt < k128; ++kt) {
            for (int tid = 0; tid < 256; ++tid) {
                const int r64 = tid >> 2;
                const int k4 = tid & 3;
                const int row = b64 * 64 + r64;
                uint32_t words[4] = {0, 0, 0, 0};
                for (int wi = 0; wi < 4; ++wi) {
                    uint32_t w = 0u;
                    const int k_word_lo = kt * 32 + wi * 8 + k4;
                    const int k_word_hi = k_word_lo + 4;
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t lo = q4_mat[size_t(row) * size_t(n_in) + size_t(k_word_lo * 4 + b)] & 0xFu;
                        const uint8_t hi = q4_mat[size_t(row) * size_t(n_in) + size_t(k_word_hi * 4 + b)] & 0xFu;
                        w |= uint32_t(lo | (hi << 4)) << (b * 8);
                        w_sums[row] += uint32_t(lo) + uint32_t(hi);
                    }
                    words[wi] = w;
                }
                w_packed[(size_t(b64) * size_t(k128) + size_t(kt)) * 256u + size_t(tid)] =
                    make_uint4(words[0], words[1], words[2], words[3]);
            }
        }
    }
}

static double ref_down_per32_double(const std::vector<uint8_t>& d_q4, int row,
                                    const uint32_t* h_u32_slot, const float* h_sc_slot,
                                    float wd_sc, float d_oscale) {
    double total = 0.0;
    for (int g = 0; g < 16; ++g) {
        int64_t gdot = 0;
        for (int j = 0; j < 32; ++j) {
            const int k = g * 32 + j;
            const int w = int(d_q4[size_t(row) * 512u + size_t(k)]) - 8;
            const int q = int((h_u32_slot[k >> 2] >> ((k & 3) * 8)) & 0xFFu) - 128;
            gdot += int64_t(w) * int64_t(q);
        }
        total += double(gdot) * double(h_sc_slot[g]);
    }
    return total * double(wd_sc * d_oscale);
}

enum class DownPat { MixedGroups, UniformPer512, ExtremeSatAndZeros, AllZeroH };

// Algorithm G witness: runs 32-CTA down_r64 on BOTH halves (2*bx128, 2*bx128+1) vs 16-CTA down_fw256 (SERIAL_TILE=true),
// checks exact 0-ULP bit-equality, FP64 golden, PROT_NONE weight tail, canary isolation, and strict barrier reduction!
template <int R, bool HAS_SHARED>
static void run_down_r64_witness(const char* name, int n, int n_embd, int bx128, bool test_shared,
                                 const std::vector<int>& route_toks, bool dup_same_tok,
                                 DownPat pat, int sched_seed = 0, int shared_by_override = -1) {
    constexpr int kNIn = 512;
    const int rr = n * 8;
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const int tot_h = rr + (HAS_SHARED ? n : 0);

    std::vector<uint8_t> d_q4(size_t(n_embd) * kNIn);
    for (size_t i = 0; i < d_q4.size(); ++i) {
        d_q4[i] = (pat == DownPat::ExtremeSatAndZeros) ? (((i & 1u) == 0u) ? 0u : 15u) : uint8_t(next_u32() & 15u);
    }
    std::vector<uint4> d_w;
    std::vector<uint32_t> d_su;
    pack_contig64_u4(d_q4, n_embd, kNIn, d_w, d_su);
    std::vector<float> d_sc(static_cast<size_t>(n_embd));
    for (int i = 0; i < n_embd; ++i) d_sc[i] = 0.01f + 0.04f * fabsf(rand_f());

    const size_t w_bytes = d_w.size() * sizeof(uint4);
    const size_t sc_bytes = size_t(n_embd) * sizeof(float);
    const size_t down_off = 0u;
    const size_t d_sc_off = w_bytes;
    // Exact tight allocation (w + sc, NO wd_sum): any OOB read hits 256 KiB PROT_NONE -> SIGSEGV!
    GuardedBuf exp_guard;
    exp_guard.alloc(w_bytes + sc_bytes);
    std::memcpy(exp_guard.ptr, d_w.data(), w_bytes);
    std::memcpy(exp_guard.ptr + d_sc_off, d_sc.data(), sc_bytes);

    std::vector<const void*> slots_layer(16, nullptr);
    slots_layer[5] = exp_guard.ptr;

    GuardedBuf hu_guard, hs_guard, hb_guard;
    hu_guard.alloc(size_t(tot_h) * 128u * sizeof(uint32_t));
    hs_guard.alloc(size_t(tot_h) * 16u * sizeof(float));
    hb_guard.alloc(size_t(tot_h) * 16u * sizeof(int32_t));
    uint32_t* h_u32_in = hu_guard.as<uint32_t>();
    float* h_sc_in = hs_guard.as<float>();
    int32_t* h_bi_in = hb_guard.as<int32_t>();

    for (int s = 0; s < tot_h; ++s) {
        for (int g = 0; g < 16; ++g) {
            if (pat == DownPat::AllZeroH || (pat == DownPat::ExtremeSatAndZeros && (g % 3 == 0))) {
                for (int w = 0; w < 8; ++w) h_u32_in[size_t(s) * 128u + size_t(g) * 8u + size_t(w)] = 0x80808080u;
                h_sc_in[size_t(s) * 16u + size_t(g)] = 0.0f;
                h_bi_in[size_t(s) * 16u + size_t(g)] = 0;
                continue;
            }
            uint32_t hsu = 0u;
            for (int w = 0; w < 8; ++w) {
                uint32_t word = 0u;
                for (int b = 0; b < 4; ++b) {
                    uint32_t u = (pat == DownPat::ExtremeSatAndZeros)
                                     ? (((w + b + g) & 1) ? 255u : 1u)
                                     : (1u + (next_u32() % 255u));
                    hsu += u;
                    word |= (u << (b * 8));
                }
                h_u32_in[size_t(s) * 128u + size_t(g) * 8u + size_t(w)] = word;
            }
            h_sc_in[size_t(s) * 16u + size_t(g)] =
                (pat == DownPat::UniformPer512)
                    ? 0.03125f
                    : (0.004f * float((g + 1) * (g + 1)) * (1.0f + 0.3f * fabsf(rand_f())));
            h_bi_in[size_t(s) * 16u + size_t(g)] = int32_t(32768u - (hsu << 3));
        }
    }

    std::vector<int32_t> d_ids(size_t(rr), 7);
    int target_a = -1;
    std::vector<int> expected_slots;
    if (dup_same_tok) {
        // Test non-first occurrence of same eid within the SAME token (`first_in_tok == false` -> cnt == 1)
        const int tk = route_toks.front();
        d_ids[size_t(tk * 8 + 1)] = 5;
        d_ids[size_t(tk * 8 + 4)] = 5;
        target_a = tk * 8 + 4;
        expected_slots.push_back(target_a);
    } else {
        for (int tk : route_toks) {
            const int a = tk * 8 + (tk % 7);
            d_ids[size_t(a)] = 5;
            if (target_a < 0) target_a = a;
            expected_slots.push_back(a);
        }
    }

    const uint32_t kCanaryBits = 0x7FC0BEEFu;
    float kCanary;
    std::memcpy(&kCanary, &kCanaryBits, 4);
    std::vector<float> d_buf_fw(size_t(rr + 2) * size_t(n_embd), kCanary);
    std::vector<float> sh_out_fw(size_t(n + 2) * size_t(n_embd), kCanary);
    std::vector<float> d_buf_r64(size_t(rr + 2) * size_t(n_embd), kCanary);
    std::vector<float> sh_out_r64(size_t(n + 2) * size_t(n_embd), kCanary);

    const uint8_t* sh_down_ptr = HAS_SHARED ? exp_guard.ptr : nullptr;
    const float sh_ds = 0.77f;
    const int by = test_shared
                       ? (shared_by_override >= 0 ? shared_by_override : (sh_slots - 1))
                       : (sh_slots + target_a);

    // 1) Reference 16-CTA down_fw256 (SERIAL_TILE=true) on bx128
    const int fw_bars = execute_cta(
        dim3(unsigned(bx128), unsigned(by), 0),
        dim3(unsigned(n_embd / 128), unsigned(sh_slots + rr), 1),
        [&]() {
            imma_u4_moe_decode_down_fw256_dedup_per32_rN_kernel<R, HAS_SHARED, true>(@FW_CALL_ARGS@);
        },
        sched_seed);

    // 2) Candidate 32-CTA down_r64 on BOTH halves: bx_r64 = 2*bx128 and 2*bx128 + 1
    const int r64_bars0 = execute_cta(
        dim3(unsigned(bx128 * 2), unsigned(by), 0),
        dim3(unsigned(n_embd / 64), unsigned(sh_slots + rr), 1),
        [&]() {
            imma_u4_moe_decode_down_r64_dedup_per32_rN_kernel<R, HAS_SHARED>(@R64_CALL_ARGS@);
        },
        (sched_seed + 1) & 3);
    const int r64_bars1 = execute_cta(
        dim3(unsigned(bx128 * 2 + 1), unsigned(by), 0),
        dim3(unsigned(n_embd / 64), unsigned(sh_slots + rr), 1),
        [&]() {
            imma_u4_moe_decode_down_r64_dedup_per32_rN_kernel<R, HAS_SHARED>(@R64_CALL_ARGS@);
        },
        (sched_seed + 2) & 3);

    // Determine exact `cnt` and assert strict barrier budget vs 16-CTA SERIAL_TILE!
    int cnt = 0;
    std::vector<std::pair<int, int>> checks;
    if (test_shared) {
        const int r0 = by * 2;
        cnt = std::min(2, n - r0);
        for (int i = 0; i < cnt; ++i) checks.push_back({r0 + i, rr + r0 + i});
    } else {
        cnt = int(expected_slots.size());
        for (int a : expected_slots) checks.push_back({a, a});
    }
    const int chunks = (cnt + 1) / 2;
    const int has1_chunks = cnt / 2;
    const int odd_chunks = chunks - has1_chunks;
    const int max_r64_bars = (test_shared ? 2 : 3) + chunks + has1_chunks * 3 + odd_chunks * 2;
    for (int rb : {r64_bars0, r64_bars1}) {
        if (rb >= fw_bars) {
            std::ostringstream os;
            os << name << " BARRIER_NOT_REDUCED(r64=" << rb << " vs fw16_serial=" << fw_bars << " cnt=" << cnt << ")";
            throw std::runtime_error(os.str());
        }
        if (rb > max_r64_bars) {
            std::ostringstream os;
            os << name << " BARRIER_BUDGET_EXCEEDED(r64=" << rb << " > max=" << max_r64_bars << " cnt=" << cnt << ")";
            throw std::runtime_error(os.str());
        }
    }

    const float* got_ptr = test_shared ? sh_out_r64.data() : d_buf_r64.data();
    const float* ref_ptr = test_shared ? sh_out_fw.data() : d_buf_fw.data();
    const float dos = test_shared ? sh_ds : 1.0f;

    for (auto [out_idx, h_slot] : checks) {
        const uint32_t* hu_s = h_u32_in + size_t(h_slot) * 128u;
        const float* hs_s = h_sc_in + size_t(h_slot) * 16u;
        for (int off_r = 0; off_r < 128; ++off_r) {
            const int row = bx128 * 128 + off_r;
            const float got = got_ptr[size_t(out_idx) * size_t(n_embd) + size_t(row)];
            const float fw = ref_ptr[size_t(out_idx) * size_t(n_embd) + size_t(row)];
            if (!eq_f32_bits(got, fw)) {
                std::ostringstream os;
                os << name << " R64_VS_FW16_0ULP_MISMATCH(out=" << out_idx << " row=" << row
                   << " r64=" << got << " fw16=" << fw << ")";
                throw std::runtime_error(os.str());
            }
            const double ref_d = ref_down_per32_double(d_q4, row, hu_s, hs_s, d_sc[size_t(row)], dos);
            const double tol = std::max(1e-4, 2e-5 * std::fabs(ref_d));
            if (!std::isfinite(got) || std::fabs(double(got) - ref_d) > tol) {
                std::ostringstream os;
                os << name << " R64_GOLDEN_MISMATCH(out=" << out_idx << " row=" << row
                   << " got=" << got << " want=" << ref_d << ")";
                throw std::runtime_error(os.str());
            }
            if (pat == DownPat::AllZeroH && got != 0.0f) {
                throw std::runtime_error(std::string(name) + ": ALL_ZERO_H_NONZERO_OUT");
            }
        }
    }

    // Verify untouched rows/cols & tail canaries are 100% clean
    const int tail_start = test_shared ? n : rr;
    for (int i = 0; i < 2 * n_embd; ++i) {
        require_s(__float_as_uint(got_ptr[size_t(tail_start) * size_t(n_embd) + size_t(i)]) == kCanaryBits,
                  std::string(name) + ": TAIL_CANARY_CORRUPTED");
    }
    if (test_shared && (cnt == 1) && (n > (by * 2))) {
        // Verify odd shared slot did NOT write into row (r0 + 1) == n!
        for (int c = 0; c < n_embd; ++c) {
            require_s(__float_as_uint(sh_out_r64[size_t(n) * size_t(n_embd) + size_t(c)]) == kCanaryBits,
                      std::string(name) + ": ODD_SHARED_OVERFLOW_WRITE");
        }
    }
}

// Early-exit adversarial witness: neg eid, duplicate later-token eid, and null d_slots_layer[eid]
static void run_down_r64_early_exit_witnesses() {
    constexpr int R = 4;
    const int n = 4, rr = 32, n_embd = 256, sh_slots = 2;
    std::vector<int32_t> d_ids(size_t(rr), 7);
    d_ids[0] = -1;       // negative eid at a=0
    d_ids[2] = 4;        // first occurrence at tok=0
    d_ids[10] = 4;       // duplicate in later token tok=1 -> must early-exit!
    d_ids[5] = 9;        // eid=9 has nullptr slot -> must early-exit!
    std::vector<const void*> slots_layer(16, nullptr);

    GuardedBuf hu_g, hs_g, hb_g;
    hu_g.alloc(0); hs_g.alloc(0); hb_g.alloc(0); // 0B PROT_NONE: any early-exit failure crashes with SIGSEGV!
    const uint32_t* h_u32_in = hu_g.as<uint32_t>();
    const float* h_sc_in = hs_g.as<float>();
    const int32_t* h_bi_in = hb_g.as<int32_t>();

    const uint32_t kCanaryBits = 0x7FC0CAFEu;
    float kCanary; std::memcpy(&kCanary, &kCanaryBits, 4);
    std::vector<float> d_buf_r64(size_t(rr) * size_t(n_embd), kCanary);
    std::vector<float> sh_out_r64(size_t(n) * size_t(n_embd), kCanary);
    const size_t down_off = 0, d_sc_off = 0;
    const uint8_t* sh_down_ptr = nullptr;
    const float sh_ds = 1.0f;

    for (int a : {0, 10, 5}) {
        execute_cta(
            dim3(0, unsigned(sh_slots + a), 0),
            dim3(unsigned(n_embd / 64), unsigned(sh_slots + rr), 1),
            [&]() {
                imma_u4_moe_decode_down_r64_dedup_per32_rN_kernel<R, true>(@R64_CALL_ARGS@);
            },
            a & 3);
    }
    for (float v : d_buf_r64) require(__float_as_uint(v) == kCanaryBits, "EARLY_EXIT_POLLUTED_DBUF");
    for (float v : sh_out_r64) require(__float_as_uint(v) == kCanaryBits, "EARLY_EXIT_POLLUTED_SHOUT");
}

// End-to-end chain: gu_per32 (all 16 bx) -> down_r64_per32 (bx=6,7) vs down_fw256_per32 (bx=3)
template <int R>
static void run_e2e_gu_to_down_r64(const char* name, int n, const std::vector<int>& route_toks,
                                   bool test_shared, float cl) {
    constexpr int kNFF = 512;
    const int n_embd = 2048;
    const int rr = n * 8;
    const int sh_slots = (n + 1) >> 1;
    const int tot_h = rr + n;

    std::vector<uint8_t> g_q4(size_t(kNFF) * size_t(n_embd)), u_q4(size_t(kNFF) * size_t(n_embd)), d_q4(size_t(n_embd) * kNFF);
    for (auto& v : g_q4) v = uint8_t(next_u32() & 15u);
    for (auto& v : u_q4) v = uint8_t(next_u32() & 15u);
    for (auto& v : d_q4) v = uint8_t(next_u32() & 15u);
    std::vector<float> g_sc(kNFF), u_sc(kNFF), d_sc_v(static_cast<size_t>(n_embd));
    for (int i = 0; i < kNFF; ++i) { g_sc[i] = 0.01f + 0.02f * fabsf(rand_f()); u_sc[i] = 0.01f + 0.02f * fabsf(rand_f()); }
    for (int i = 0; i < n_embd; ++i) d_sc_v[i] = 0.01f + 0.03f * fabsf(rand_f());

    std::vector<uint4> g_w, u_w, d_w;
    std::vector<uint32_t> g_su, u_su, d_su;
    pack_contig64_u4(g_q4, kNFF, n_embd, g_w, g_su);
    pack_contig64_u4(u_q4, kNFF, n_embd, u_w, u_su);
    pack_contig64_u4(d_q4, n_embd, kNFF, d_w, d_su);

    const size_t gw_b = g_w.size() * sizeof(uint4);
    const size_t gsc_b = size_t(kNFF) * sizeof(float);
    const size_t gsu_b = size_t(kNFF) * sizeof(uint32_t);
    const size_t dw_b = d_w.size() * sizeof(uint4);
    const size_t dsc_b = size_t(n_embd) * sizeof(float);
    const size_t gate_off = 0u;
    const size_t up_off = gw_b + gsc_b + gsu_b;
    const size_t gu_sc_off = gw_b;
    const size_t gu_su_off = gw_b + gsc_b;
    const size_t down_off = 2u * up_off;
    const size_t d_sc_off = dw_b;

    std::vector<uint8_t> blob(down_off + dw_b + dsc_b, 0u);
    std::memcpy(blob.data() + gate_off, g_w.data(), gw_b);
    std::memcpy(blob.data() + gate_off + gu_sc_off, g_sc.data(), gsc_b);
    std::memcpy(blob.data() + gate_off + gu_su_off, g_su.data(), gsu_b);
    std::memcpy(blob.data() + up_off, u_w.data(), gw_b);
    std::memcpy(blob.data() + up_off + gu_sc_off, u_sc.data(), gsc_b);
    std::memcpy(blob.data() + up_off + gu_su_off, u_su.data(), gsu_b);
    std::memcpy(blob.data() + down_off, d_w.data(), dw_b);
    std::memcpy(blob.data() + down_off + d_sc_off, d_sc_v.data(), dsc_b);

    std::vector<const void*> slots_layer(16, nullptr);
    slots_layer[2] = blob.data();

    GuardedBuf x_guard;
    x_guard.alloc(size_t(n) * 512u * sizeof(uint32_t));
    uint32_t* x_raw = x_guard.as<uint32_t>();
    std::vector<float> x_scales(static_cast<size_t>(n));
    std::vector<uint32_t> x_sums(static_cast<size_t>(n));
    for (int t = 0; t < n; ++t) {
        x_scales[t] = 0.02f + 0.03f * fabsf(rand_f());
        uint32_t s = 0u;
        for (int w = 0; w < 512; ++w) {
            uint32_t v = 0u;
            for (int b = 0; b < 4; ++b) { uint32_t bv = 1u + (next_u32() % 255u); v |= bv << (b * 8); s += bv; }
            x_raw[size_t(t) * 512u + size_t(w)] = v;
        }
        x_sums[t] = s;
    }

    std::vector<int32_t> d_ids(size_t(rr), 7);
    int first_a = -1;
    std::vector<int> exp_slots;
    for (int tk : route_toks) {
        const int a = tk * 8 + (tk % 7);
        d_ids[size_t(a)] = 2;
        if (first_a < 0) first_a = a;
        exp_slots.push_back(a);
    }

    std::vector<uint32_t> h_u32(size_t(tot_h) * 128u, 0u);
    std::vector<float> h_sc(size_t(tot_h) * 16u, 0.0f);
    std::vector<int32_t> h_bi(size_t(tot_h) * 16u, 0);
    const uint8_t* sh_gate_ptr = blob.data() + gate_off;
    const uint8_t* sh_up_ptr = blob.data() + up_off;
    const uint8_t* sh_down_ptr = blob.data() + down_off;
    const float sh_gs = 0.9f, sh_us = 1.1f, sh_ds = 0.8f;
    const int by = test_shared ? (sh_slots - 1) : (sh_slots + first_a);

    for (int bx = 0; bx < 16; ++bx) {
        execute_cta(dim3(unsigned(bx), unsigned(by), 0), dim3(16, unsigned(sh_slots + rr), 1), [&]() {
            imma_u4_moe_decode_gu_sk2_dedup_per32_rN_256_kernel<R, true, true>(@GU_CALL_ARGS@);
        }, bx & 3);
    }

    const uint32_t* h_u32_in = h_u32.data();
    const float* h_sc_in = h_sc.data();
    const int32_t* h_bi_in = h_bi.data();
    std::vector<float> d_buf_fw(size_t(rr) * size_t(n_embd), 0.0f), sh_out_fw(size_t(n) * size_t(n_embd), 0.0f);
    std::vector<float> d_buf_r64(size_t(rr) * size_t(n_embd), 0.0f), sh_out_r64(size_t(n) * size_t(n_embd), 0.0f);
    const int bx128 = 3;
    execute_cta(dim3(unsigned(bx128), unsigned(by), 0), dim3(16, unsigned(sh_slots + rr), 1), [&]() {
        imma_u4_moe_decode_down_fw256_dedup_per32_rN_kernel<R, true, true>(@FW_CALL_ARGS@);
    }, 1);
    for (int half = 0; half < 2; ++half) {
        execute_cta(dim3(unsigned(bx128 * 2 + half), unsigned(by), 0), dim3(32, unsigned(sh_slots + rr), 1), [&]() {
            imma_u4_moe_decode_down_r64_dedup_per32_rN_kernel<R, true>(@R64_CALL_ARGS@);
        }, half + 2);
    }

    std::vector<std::pair<int, int>> checks;
    if (test_shared) {
        const int r0 = by * 2;
        const int cnt = std::min(2, n - r0);
        for (int i = 0; i < cnt; ++i) checks.push_back({r0 + i, rr + r0 + i});
    } else {
        for (int a : exp_slots) checks.push_back({a, a});
    }
    const float* pf = test_shared ? sh_out_fw.data() : d_buf_fw.data();
    const float* pr = test_shared ? sh_out_r64.data() : d_buf_r64.data();
    const float dos = test_shared ? sh_ds : 1.0f;
    for (auto [out_idx, h_slot] : checks) {
        for (int off_r = 0; off_r < 128; ++off_r) {
            const int row = bx128 * 128 + off_r;
            const float vf = pf[size_t(out_idx) * size_t(n_embd) + size_t(row)];
            const float vr = pr[size_t(out_idx) * size_t(n_embd) + size_t(row)];
            if (!eq_f32_bits(vf, vr)) {
                std::ostringstream os;
                os << name << " E2E_R64_VS_FW16_0ULP(out=" << out_idx << " row=" << row << " r64=" << vr << " fw16=" << vf << ")";
                throw std::runtime_error(os.str());
            }
            const double gd = ref_down_per32_double(d_q4, row,
                                                    h_u32.data() + size_t(h_slot) * 128u,
                                                    h_sc.data() + size_t(h_slot) * 16u,
                                                    d_sc_v[size_t(row)], dos);
            const double tol = std::max(1e-4, 2e-5 * std::fabs(gd));
            if (std::fabs(double(vr) - gd) > tol) {
                std::ostringstream os;
                os << name << " E2E_GOLDEN(out=" << out_idx << " row=" << row << " got=" << vr << " want=" << gd << ")";
                throw std::runtime_error(os.str());
            }
        }
    }
}
'''


def _run_live_suite(u4_src: str, mode: str, tag: str) -> subprocess.CompletedProcess[str]:
    inst_code, gu_p, fw_p, r64_p = _instrument_all_kernels(u4_src, include_r64=True)
    assert r64_p is not None
    body = (
        LIVE_HARNESS_BODY
        .replace("@GU_CALL_ARGS@", _bind_gu_args(gu_p))
        .replace("@FW_CALL_ARGS@", _bind_down_args(fw_p, "d_buf_fw.data()", "sh_out_fw.data()"))
        .replace("@R64_CALL_ARGS@", _bind_down_args(r64_p, "d_buf_r64.data()", "sh_out_r64.data()"))
    )
    if mode == "r2_down_r64":
        main_cpp = r'''
int main() {
    auto rt = std::make_unique<CtaRuntime>(); cta = rt.get();
    // 18 distinct Algorithm G witnesses across R in {2,4,8}, HAS_SHARED, n in {1,2,3,4,5,7,8},
    // n_embd in {128,256,512,2048}, cnt in {1,2,3,4,5,8}, same-tok dup, odd shared, extreme/zero, early-exit!
    run_down_r64_witness<2, true> ("w01_r2_sh_routed_cnt2_2048",    2, 2048,  0, false, {0, 1},                 false, DownPat::MixedGroups, 0);
    run_down_r64_witness<2, true> ("w02_r2_sh_shared_cnt2_2048",    2, 2048, 15, true,  {0},                    false, DownPat::MixedGroups, 1);
    run_down_r64_witness<2, true> ("w03_r2_odd_n1_shared_has1F",    1,  512,  3, true,  {0},                    false, DownPat::MixedGroups, 2);
    run_down_r64_witness<2, false>("w04_r2_nosh_per512_128",        2,  128,  0, false, {0, 1},                 false, DownPat::UniformPer512, 3);
    run_down_r64_witness<2, true> ("w05_r2_dup_same_tok",           2,  256,  1, false, {1},                    true,  DownPat::MixedGroups, 0);
    run_down_r64_witness<4, true> ("w06_r4_routed_cnt1_2048",       4, 2048,  7, false, {3},                    false, DownPat::MixedGroups, 1);
    run_down_r64_witness<4, true> ("w07_r4_routed_cnt3_chunk_war",  4, 2048,  8, false, {0, 1, 3},              false, DownPat::MixedGroups, 2);
    run_down_r64_witness<4, true> ("w08_r4_routed_cnt4_extreme",    4,  512,  3, false, {0, 1, 2, 3},           false, DownPat::ExtremeSatAndZeros, 3);
    run_down_r64_witness<4, true> ("w09_r4_odd_n3_shared_has1F",    3,  512,  2, true,  {0},                    false, DownPat::MixedGroups, 0);
    run_down_r64_witness<4, false>("w10_r4_nosh_allzero_h",         4,  256,  1, false, {0, 2},                 false, DownPat::AllZeroH, 1);
    run_down_r64_witness<4, true> ("w11_r4_dup_same_tok_cnt1",      4,  512,  0, false, {2},                    true,  DownPat::MixedGroups, 2);
    run_down_r64_witness<8, true> ("w12_r8_routed_cnt5_chunk_war",  8, 2048,  0, false, {0, 1, 3, 5, 7},        false, DownPat::MixedGroups, 3);
    run_down_r64_witness<8, true> ("w13_r8_routed_cnt8_max_chunks", 8,  256,  1, false, {0, 1, 2, 3, 4, 5, 6, 7},false, DownPat::ExtremeSatAndZeros, 0);
    run_down_r64_witness<8, true> ("w14_r8_shared_last_b8_2048",    8, 2048, 15, true,  {0},                    false, DownPat::MixedGroups, 1);
    run_down_r64_witness<8, true> ("w15_r8_odd_n5_shared_has1F",    5,  512,  3, true,  {0},                    false, DownPat::MixedGroups, 2);
    run_down_r64_witness<8, true> ("w16_r8_odd_n7_shared_has1F",    7,  128,  0, true,  {0},                    false, DownPat::UniformPer512, 3);
    run_down_r64_witness<8, false>("w17_r8_nosh_cnt4_allzero",      8,  512,  2, false, {1, 2, 4, 6},           false, DownPat::AllZeroH, 0);
    run_down_r64_early_exit_witnesses();
    std::printf("DOWN_R64_ALL_OK count=18\n");
    return 0;
}
'''
    elif mode == "r3_e2e":
        main_cpp = r'''
int main() {
    auto rt = std::make_unique<CtaRuntime>(); cta = rt.get();
    run_e2e_gu_to_down_r64<2>("e01_r2_routed_cnt2",       2, {0, 1},          false, 0.0f);
    run_e2e_gu_to_down_r64<2>("e02_r2_shared_clamp",      2, {0},             true,  2.5f);
    run_e2e_gu_to_down_r64<4>("e03_r4_routed_cnt3_clamp", 4, {0, 2, 3},       false, 3.5f);
    run_e2e_gu_to_down_r64<4>("e04_r4_odd_n3_shared",     3, {0},             true,  2.0f);
    run_e2e_gu_to_down_r64<8>("e05_r8_routed_cnt4",       8, {0, 3, 5, 7},    false, 3.0f);
    run_e2e_gu_to_down_r64<8>("e06_r8_odd_n5_shared",     5, {0},             true,  0.0f);
    std::printf("E2E_GU_DOWN_R64_OK count=6\n");
    return 0;
}
'''
    elif mode == "mut_fast":
        main_cpp = r'''
int main() {
    auto rt = std::make_unique<CtaRuntime>(); cta = rt.get();
    run_down_r64_witness<4, true>("mf1_cnt3_routed", 4, 256, 1, false, {0, 1, 3}, false, DownPat::MixedGroups, 0);
    run_down_r64_witness<4, true>("mf2_odd_n3_sh",   3, 256, 1, true,  {0},       false, DownPat::MixedGroups, 1);
    run_down_r64_early_exit_witnesses();
    std::printf("MUT_FAST_OK\n");
    return 0;
}
'''
    else:
        raise ValueError(mode)

    cpp = FIBER_ENGINE_PRELUDE + "\n" + inst_code + "\n" + body + "\n" + main_cpp
    exe = compile_cached_cpp(cpp, tag)
    return subprocess.run([str(exe)], text=True, capture_output=True)


# =============================================================================
# Section 4: R3 Live Dispatcher CCT Matrix Harness
# =============================================================================

def _rewrite_cuda_launches(src: str) -> str:
    out: List[str] = []
    pos = 0
    pat = re.compile(r"([A-Za-z_]\w*)\s*(<[^;{}<>]+>)?\s*<<<")
    while True:
        m = pat.search(src, pos)
        if not m:
            out.append(src[pos:])
            break
        out.append(src[pos : m.start()])
        kname = m.group(1)
        targs = m.group(2) or ""
        end_cfg = src.find(">>>", m.end())
        assert end_cfg >= 0
        cfg = src[m.end() : end_cfg]
        lp = src.find("(", end_cfg + 3)
        rp = find_matching_brace(src, lp, "(", ")")
        call_args = src[lp + 1 : rp]
        out.append(f'trace_launch("{kname}", "{targs}", dim3_cfg({cfg}), {call_args})')
        pos = rp + 1
    return "".join(out)


def _run_dispatcher_cct(u4_src: str, tag: str) -> subprocess.CompletedProcess[str]:
    pp = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    try_fn = extract_definition(pp, K_TRY_LAUNCH, required=False)
    if try_fn is None:
        raise AssertionError(f"MISSING_DISPATCHER:{K_TRY_LAUNCH}")
    if K_ENV_R64_FN not in try_fn or K_DOWN_R64 not in try_fn:
        raise AssertionError(
            f"DISPATCHER_NOT_WIRED:{K_TRY_LAUNCH} missing {K_ENV_R64_FN} or {K_DOWN_R64}"
        )
    try_rw = (
        _rewrite_cuda_launches(try_fn)
        .replace(f"{K_ENV_PER32_FN}()", "g_per32_on")
        .replace(f"{K_ENV_R64_FN}()", "g_per32_r64_on")
    )
    cpp = r'''
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using cudaStream_t = void*;
enum cudaError_t { cudaSuccess = 0 };
struct dim3 { unsigned x, y, z; explicit constexpr dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
static inline size_t imma_align16(size_t n) noexcept { return (n + 15u) & ~size_t(15u); }

struct ImmaU4ExpertLayer {
    size_t gate_off = 0, up_off = 0, gu_scales_off = 0, gu_wsums_off = 0;
    size_t down_off = 0, d_scales_off = 0, d_wsums_off = 0;
    int n_embd = 2048;
    int n_ff = 512;
};
struct ImmaCompactX { const uint32_t* x_u32 = nullptr; const float* x_scales = nullptr; const uint32_t* x_sums = nullptr; };
struct ImmaU4DenseMeta { const void* base = nullptr; size_t scales_off = 0, wsums_off = 0; };
struct ImmaU4SharedAppend { const ImmaU4DenseMeta* w_down = nullptr; float* sh_h_buf = nullptr; float* sh_out = nullptr; float down_scale = 1.0f; };

static bool g_per32_on = false;
static bool g_per32_r64_on = false;
static bool g_legacy_r64_on = false;
static bool g_scratch_ok = true;
static unsigned g_subr2_layout = 3u;
alignas(64) static uint8_t g_fake_scratch[65536];

struct LaunchRec {
    std::string kernel, targs;
    unsigned gx, gy, bx;
    uintptr_t u32_ptr = 0, sc_ptr = 0, bi_ptr = 0;
};
static std::vector<LaunchRec> g_log;
struct GridCfg { unsigned gx, gy, bx; };
static GridCfg dim3_cfg(dim3 g, int b, size_t, cudaStream_t) { return {g.x, g.y, unsigned(b)}; }
static GridCfg dim3_cfg(unsigned gx, int b, size_t, cudaStream_t) { return {gx, 1u, unsigned(b)}; }

template <typename T>
static void record_if_scratch(LaunchRec& rec, const T& v) {
    if constexpr (std::is_pointer_v<std::decay_t<T>>) {
        using Elem = std::remove_cv_t<std::remove_pointer_t<std::decay_t<T>>>;
        const uintptr_t p = reinterpret_cast<uintptr_t>(v);
        const uintptr_t base = reinterpret_cast<uintptr_t>(g_fake_scratch);
        if (p >= base && p < base + sizeof(g_fake_scratch)) {
            if constexpr (std::is_same_v<Elem, uint32_t>) { if (!rec.u32_ptr) rec.u32_ptr = p; }
            else if constexpr (std::is_same_v<Elem, float>) { if (!rec.sc_ptr) rec.sc_ptr = p; }
            else if constexpr (std::is_same_v<Elem, int32_t>) { if (!rec.bi_ptr) rec.bi_ptr = p; }
        }
    }
}
template <typename... Args>
static void trace_launch(const char* name, const char* targs, GridCfg cfg, Args&&... args) {
    LaunchRec rec{name, targs, cfg.gx, cfg.gy, cfg.bx, 0, 0, 0};
    (record_if_scratch(rec, args), ...);
    g_log.push_back(std::move(rec));
}

static cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
static uint8_t* imma_moe_h_preq_scratch(int, cudaStream_t) noexcept { return g_scratch_ok ? g_fake_scratch : nullptr; }
static bool imma_musa_moe_dedup_down_r64_enabled() noexcept { return g_legacy_r64_on; }
static unsigned imma_musa_moe_subr2_layout() noexcept { return g_subr2_layout; }

''' + try_rw + r'''

struct CctRow {
    const char* name;
    int R, n, n_embd, n_ff;
    bool per32, per32_r64, leg_r64, append_sh, run_sh_gu, gu_only, scratch_ok;
    bool exp_ok;
    const char* exp_dn_kernel;
    unsigned exp_dn_gx, exp_dn_gy;
};

static void run_row(const CctRow& c) {
    g_log.clear();
    g_per32_on = c.per32;
    g_per32_r64_on = c.per32_r64;
    g_legacy_r64_on = c.leg_r64;
    g_scratch_ok = c.scratch_ok;

    ImmaU4ExpertLayer info{};
    info.n_embd = c.n_embd;
    info.n_ff = c.n_ff;
    ImmaCompactX cx{};
    uint8_t dummy_w[64]{};
    float dummy_out[64]{};
    ImmaU4DenseMeta w_down{dummy_w, 0, 0};
    ImmaU4SharedAppend sh_app{&w_down, nullptr, dummy_out, 1.0f};
    const void* slots[4]{};
    int32_t ids[64]{};
    const int rr = c.n * 8;

    auto call = [&](auto tag) -> bool {
        constexpr int R = decltype(tag)::value;
        return imma_try_launch_moe_dedup_per32<R>(
            slots, info, cx, ids, c.append_sh ? &sh_app : nullptr,
            c.append_sh, c.run_sh_gu, dummy_out, c.n, rr, 0.0f,
            dummy_w, 0, 0, dummy_w, 0, 0, 0.0f, 1.0f, 1.0f, 1u, c.gu_only, nullptr);
    };
    bool ok = (c.R == 2) ? call(std::integral_constant<int, 2>{})
            : (c.R == 4) ? call(std::integral_constant<int, 4>{})
                         : call(std::integral_constant<int, 8>{});
    if (ok != c.exp_ok) {
        std::ostringstream os;
        os << c.name << ": return=" << ok << " expected=" << c.exp_ok;
        throw std::runtime_error(os.str());
    }
    if (!c.exp_ok) {
        if (!g_log.empty()) throw std::runtime_error(std::string(c.name) + ": leaked launch on false return");
        return;
    }
    if (g_log.size() != 2u) {
        std::ostringstream os;
        os << c.name << ": expected 2 launches (gu + down), got " << g_log.size();
        throw std::runtime_error(os.str());
    }
    const auto& gu = g_log[0];
    const auto& dn = g_log[1];
    if (gu.kernel != "imma_u4_moe_decode_gu_sk2_dedup_per32_rN_256_kernel") {
        throw std::runtime_error(std::string(c.name) + ": wrong gu kernel " + gu.kernel);
    }
    if (dn.kernel != c.exp_dn_kernel) {
        std::ostringstream os;
        os << c.name << ": dn kernel=" << dn.kernel << " expected=" << c.exp_dn_kernel;
        throw std::runtime_error(os.str());
    }
    if (dn.gx != c.exp_dn_gx || dn.gy != c.exp_dn_gy || dn.bx != 256u) {
        std::ostringstream os;
        os << c.name << ": dn grid=(" << dn.gx << "," << dn.gy << "," << dn.bx
           << ") expected=(" << c.exp_dn_gx << "," << c.exp_dn_gy << ",256)";
        throw std::runtime_error(os.str());
    }
    if (gu.u32_ptr == 0 || gu.u32_ptr != dn.u32_ptr || gu.sc_ptr != dn.sc_ptr || gu.bi_ptr != dn.bi_ptr) {
        throw std::runtime_error(std::string(c.name) + ": scratch pointer mismatch between gu & down");
    }
    if ((gu.u32_ptr & 15u) || (gu.sc_ptr & 15u) || (gu.bi_ptr & 15u)) {
        throw std::runtime_error(std::string(c.name) + ": scratch pointers not 16B aligned");
    }
}

int main() {
    const char* K_R64 = "imma_u4_moe_decode_down_r64_dedup_per32_rN_kernel";
    const char* K_FW  = "imma_u4_moe_decode_down_fw256_dedup_per32_rN_kernel";
    const std::vector<CctRow> rows = {
        // R64 enabled + PER32 enabled across B=2/4/8 & shared/noshared (b2 -> 32x17 = 544 CTAs = 17.00 Full Waves!)
        {"c01_b2_r64_sh",      2, 2, 2048, 512, true,  true,  false, true,  true,  false, true,  true,  K_R64, 32, 17},
        {"c02_b2_r64_nosh",    2, 2, 2048, 512, true,  true,  false, false, false, false, true,  true,  K_R64, 32, 16},
        {"c03_b4_r64_sh",      4, 4, 2048, 512, true,  true,  false, true,  true,  false, true,  true,  K_R64, 32, 34},
        {"c04_b4_r64_odd_n3",  4, 3, 2048, 512, true,  true,  false, true,  true,  false, true,  true,  K_R64, 32, 26},
        {"c05_b8_r64_sh",      8, 8, 2048, 512, true,  true,  false, true,  true,  false, true,  true,  K_R64, 32, 68},
        {"c06_b8_r64_nosh",    8, 8, 2048, 512, true,  true,  false, false, true,  false, true,  true,  K_R64, 32, 64},
        {"c07_b4_r64_embd512", 4, 4,  512, 512, true,  true,  false, true,  true,  false, true,  true,  K_R64,  8, 34},
        // PER32 enabled + R64 OFF -> strictly legacy 16-CTA fw256_per32
        {"c08_b2_fw16_sh",     2, 2, 2048, 512, true,  false, false, true,  true,  false, true,  true,  K_FW,  16, 17},
        {"c09_b4_fw16_sh",     4, 4, 2048, 512, true,  false, false, true,  true,  false, true,  true,  K_FW,  16, 34},
        {"c10_b8_fw16_sh",     8, 8, 2048, 512, true,  false, false, true,  true,  false, true,  true,  K_FW,  16, 68},
        // Master gate OFF with R64 ON -> MUST NOT LEAK!
        {"c11_per32_off_r64",  2, 2, 2048, 512, false, true,  false, true,  true,  false, true,  false, "",     0,  0},
        {"c12_per32_off_b4",   4, 4, 2048, 512, false, true,  false, true,  true,  false, true,  false, "",     0,  0},
        // Fail-closed rejections even with both PER32 & R64 ON
        {"c13_gu_only",        4, 4, 2048, 512, true,  true,  false, true,  true,  true,  true,  false, "",     0,  0},
        {"c14_bad_nff",        4, 4, 2048, 256, true,  true,  false, true,  true,  false, true,  false, "",     0,  0},
        {"c15_bad_embd_192",   4, 4,  192, 512, true,  true,  false, true,  true,  false, true,  false, "",     0,  0},
        {"c16_bad_embd_0",     4, 4,    0, 512, true,  true,  false, true,  true,  false, true,  false, "",     0,  0},
        {"c17_legacy_r64_on",  4, 4, 2048, 512, true,  true,  true,  true,  true,  false, true,  false, "",     0,  0},
        {"c18_null_scratch",   4, 4, 2048, 512, true,  true,  false, true,  true,  false, false, false, "",     0,  0},
        {"c19_append_no_gu",   4, 4, 2048, 512, true,  true,  false, true,  false, false, true,  false, "",     0,  0},
    };
    for (const auto& r : rows) run_row(r);
    std::printf("DISPATCH_CCT_ALL_OK count=%zu\n", rows.size());
    return 0;
}
'''
    exe = compile_cached_cpp(cpp, tag)
    return subprocess.run([str(exe)], text=True, capture_output=True)


# =============================================================================
# Section 5: R4 Adversarial Single-Fault Mutants (15 Surgical Mutants)
# =============================================================================

@dataclass(frozen=True)
class MutantSpec:
    mid: str
    desc: str
    mode: str  # "r1_static" | "r1_env_r64" | "r1_env_per32" | "r2_live" | "r3_dispatch"
    mutate: Callable[[str], str]


def _replace_in_fn(src: str, fn_name: str, transform: Callable[[str], str], tag: str) -> str:
    fn = extract_definition(src, fn_name)
    assert fn is not None, f"Mutant {tag}: `{fn_name}` not found"
    mut = transform(fn)
    assert mut != fn, f"Mutant {tag}: transform was a no-op inside `{fn_name}`"
    return src.replace(fn, mut, 1)


def _mut_m01_env_no_abort(src: str) -> str:
    return _replace_in_fn(src, K_ENV_R64_FN, lambda s: re.sub(r"\bstd::abort\s*\(\s*\)\s*;", "return false;", s, count=1), "M01")


def _mut_m02_pollute_per32_domain(src: str) -> str:
    return _replace_in_fn(
        src,
        K_ENV_PER32_FN,
        lambda s: re.sub(
            r"(if\s*\(\s*v\[0\]\s*==\s*'1'\s*&&\s*v\[1\]\s*==\s*'\\0'\s*\)\s*return\s+true\s*;)",
            r"\1 if (v[0] == '2' && v[1] == '\\0') return true;",
            s,
            count=1,
        ),
        "M02",
    )


def _mut_m03_b64_stride_bx2(src: str) -> str:
    def _tr(s: str) -> str:
        s2, n = re.subn(r"\bconst\s+int\s+bx\s*=\s*int\s*\(\s*blockIdx\.x\s*\)\s*;", "const int bx = int(blockIdx.x) * 2;", s, count=1)
        if n == 0:
            s2, n = re.subn(r"size_t\s*\(\s*bx\s*\)\s*\*\s*4u\s*\*\s*256u", "size_t(bx * 2) * 4u * 256u", s, count=1)
        return s2
    return _replace_in_fn(src, K_DOWN_R64, _tr, "M03")


def _mut_m04_grid_div128(src: str) -> str:
    return _replace_in_fn(
        src,
        K_TRY_LAUNCH,
        lambda s: re.sub(
            rf"({K_DOWN_R64}\s*<[^>]+>\s*<<<\s*dim3\s*\(\s*info\.n_embd\s*/\s*)64\b",
            r"\g<1>128",
            s,
        ),
        "M04",
    )


def _mut_m05_drop_load_sync(src: str) -> str:
    def _tr(s: str) -> str:
        # Remove the first `__syncthreads();` after loading `sh` / `s_hsc` / `s_hbi` inside the chunk loop
        m_loop = re.search(r"\bfor\s*\(\s*int\s+off\s*=\s*0\b", s)
        assert m_loop
        head, tail = s[: m_loop.start()], s[m_loop.start() :]
        tail2, n = re.subn(r"\b__syncthreads\s*\(\s*\)\s*;", "/* M05_NO_LOAD_SYNC */", tail, count=1)
        assert n == 1
        return head + tail2
    return _replace_in_fn(src, K_DOWN_R64, _tr, "M05")


def _mut_m06_drop_pre_red_sync(src: str) -> str:
    def _tr(s: str) -> str:
        m_loop = re.search(r"\bfor\s*\(\s*int\s+off\s*=\s*0\b", s)
        assert m_loop
        head, tail = s[: m_loop.start()], s[m_loop.start() :]
        # Drop the 2nd __syncthreads() in the chunk loop (WAR barrier before overwriting `sh` with `sh_f[tid] = a0_0`)
        matches = list(re.finditer(r"\b__syncthreads\s*\(\s*\)\s*;", tail))
        assert len(matches) >= 3, f"Expected >=3 syncs in chunk loop, got {len(matches)}"
        m = matches[1]
        return head + tail[: m.start()] + "/* M06_NO_PRE_RED_SYNC */" + tail[m.end() :]
    return _replace_in_fn(src, K_DOWN_R64, _tr, "M06")


def _mut_m07_drop_post_red_sync(src: str) -> str:
    def _tr(s: str) -> str:
        m_loop = re.search(r"\bfor\s*\(\s*int\s+off\s*=\s*0\b", s)
        assert m_loop
        head, tail = s[: m_loop.start()], s[m_loop.start() :]
        matches = list(re.finditer(r"\b__syncthreads\s*\(\s*\)\s*;", tail))
        assert len(matches) >= 3
        m = matches[2]
        return head + tail[: m.start()] + "/* M07_NO_POST_RED_SYNC */" + tail[m.end() :]
    return _replace_in_fn(src, K_DOWN_R64, _tr, "M07")


def _mut_m08_drop_interchunk_war_sync(src: str) -> str:
    def _tr(s: str) -> str:
        # Drop the convergent __syncthreads() inside `if (has1)` (causes both s_red.f RAW and inter-chunk sh WAR race!)
        m_loop = re.search(r"\bfor\s*\(\s*int\s+off\s*=", s)
        assert m_loop
        head, tail = s[: m_loop.start()], s[m_loop.start() :]
        matches = list(re.finditer(r"\b__syncthreads\s*\(\s*\)\s*;", tail))
        assert len(matches) >= 4
        m = matches[3]
        return head + tail[: m.start()] + "/* M08_NO_HAS1_AND_WAR_SYNC */" + tail[m.end() :]
    return _replace_in_fn(src, K_DOWN_R64, _tr, "M08")


def _mut_m09_ignore_has1_emit(src: str) -> str:
    def _tr(s: str) -> str:
        # Remove `if (has1)` before emitting the 2nd output row (`emit` / `(ep_d >> 8)`)
        s2, n = re.subn(r"\bif\s*\(\s*has1\s*\)\s*(?=[^;\n]*>>\s*8)", "if (true) ", s, count=1)
        if n == 0:
            s2, n = re.subn(r"const\s+bool\s+has1\s*=\s*\(\s*off\s*\+\s*1\s*<\s*cnt\w*\s*\)\s*;", "const bool has1 = true;", s, count=1)
        return s2
    return _replace_in_fn(src, K_DOWN_R64, _tr, "M09")


def _mut_m10_drop_lane_k4_zero_bias(src: str) -> str:
    return _replace_in_fn(
        src,
        K_DOWN_R64,
        lambda s: re.sub(r"\(\s*\(\s*(?:lane_)?k4\s*==\s*0\s*\)\s*\?\s*(s_hbi\[[^\]]+\]\[[^\]]+\])\s*:\s*0\s*\)", r"(\1)", s),
        "M10",
    )


def _mut_m11_inject_shfl(src: str) -> str:
    return _replace_in_fn(
        src,
        K_DOWN_R64,
        lambda s: s.replace("const int tid = int(threadIdx.x);", "const int tid = int(threadIdx.x); float _bad = __shfl_xor_sync(0xffffffffu, 1.0f, 1); (void)_bad;", 1),
        "M11",
    )


def _mut_m12_inject_local_array(src: str) -> str:
    return _replace_in_fn(
        src,
        K_DOWN_R64,
        lambda s: s.replace("const int tid = int(threadIdx.x);", "const int tid = int(threadIdx.x); float spill[4] = {0,0,0,0}; (void)spill;", 1),
        "M12",
    )


def _mut_m13_drop_sh_d_scale(src: str) -> str:
    return _replace_in_fn(
        src,
        K_DOWN_R64,
        lambda s: re.sub(r"\b(?:is_sh|ep_is_sh)\s*\?\s*sh_d_scale\s*:\s*1\.0f", "1.0f", s),
        "M13",
    )


def _mut_m14_drop_neg_eid_exit(src: str) -> str:
    return _replace_in_fn(
        src,
        K_DOWN_R64,
        lambda s: re.sub(r"\bif\s*\(\s*eid\s*<\s*0\s*\)\s*return\s*;", "if (eid < -999999) return;", s, count=1),
        "M14",
    )


def _mut_m15_bypass_per32_master_gate(src: str) -> str:
    return _replace_in_fn(
        src,
        K_TRY_LAUNCH,
        lambda s: re.sub(
            rf"if\s*\(\s*!\s*{K_ENV_PER32_FN}\s*\(\s*\)\s*\)\s*return\s+false\s*;",
            f"if (!{K_ENV_PER32_FN}() && !{K_ENV_R64_FN}()) return false;",
            s,
            count=1,
        ),
        "M15",
    )


MUTANTS: Tuple[MutantSpec, ...] = (
    MutantSpec("M01", "env invalid value returns false instead of abort()", "r1_env_r64", _mut_m01_env_no_abort),
    MutantSpec("M02", "HERD_MUSA_MOE_PER32_H polluted to accept '2'", "r1_env_per32", _mut_m02_pollute_per32_domain),
    MutantSpec("M03", "down_r64 b64 stride bug (bx * 2)", "r2_live", _mut_m03_b64_stride_bx2),
    MutantSpec("M04", "dispatcher launches down_r64 with grid.x=n_embd/128", "r3_dispatch", _mut_m04_grid_div128),
    MutantSpec("M05", "drop post-load __syncthreads() (RAW race)", "r2_live", _mut_m05_drop_load_sync),
    MutantSpec("M06", "drop pre-sh-reduction __syncthreads() (WAR race)", "r2_live", _mut_m06_drop_pre_red_sync),
    MutantSpec("M07", "drop post-sh-reduction __syncthreads() (RAW race)", "r2_live", _mut_m07_drop_post_red_sync),
    MutantSpec("M08", "drop inter-chunk WAR __syncthreads()", "r2_live", _mut_m08_drop_interchunk_war_sync),
    MutantSpec("M09", "has1==false writes/reads row 1 out of bounds", "r2_live", _mut_m09_ignore_has1_emit),
    MutantSpec("M10", "drop lane_k4==0 guard (4x s_hbi bias)", "r2_live", _mut_m10_drop_lane_k4_zero_bias),
    MutantSpec("M11", "inject forbidden __shfl_xor_sync", "r1_static", _mut_m11_inject_shfl),
    MutantSpec("M12", "inject forbidden local stack array", "r1_static", _mut_m12_inject_local_array),
    MutantSpec("M13", "drop sh_d_scale on shared expert", "r2_live", _mut_m13_drop_sh_d_scale),
    MutantSpec("M14", "drop eid < 0 early exit", "r2_live", _mut_m14_drop_neg_eid_exit),
    MutantSpec("M15", "bypass PER32_H master gate when PER32_DOWN_R64=1", "r3_dispatch", _mut_m15_bypass_per32_master_gate),
)


# =============================================================================
# Section 6: Unit Test Suite
# =============================================================================

class TestWaveX12B1MoePer32DownR64(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.u4_src = U4_SRC_PATH.read_text(encoding="utf-8")

    def test_r1_env_failclosed_static_smem_and_no_serial_tile(self) -> None:
        """Covers (R1,): tri-view static audit, exact SMEM <= 1920/2048 B, 12-row fail-closed env CCT."""
        errs = audit_r1_static(self.u4_src)
        env_r64_fails = run_env_failclosed_cct(self.u4_src, K_ENV_R64_FN, "HERD_MUSA_MOE_PER32_DOWN_R64", "x12b1_env_r64")
        env_p32_fails = run_env_failclosed_cct(self.u4_src, K_ENV_PER32_FN, "HERD_MUSA_MOE_PER32_H", "x12b1_env_p32")
        all_msgs = [f"{k}: {v}" for k, v in errs] + env_r64_fails + env_p32_fails
        self.assertFalse(all_msgs, "R1 violations:\n  " + "\n  ".join(all_msgs))

    def test_r2_down_r64_256fiber_0ulp_and_barrier_budget(self) -> None:
        """Covers (R1, R2): 18 Algorithm G 256-fiber Guarded-SMEM + PROT_NONE witnesses vs 16-CTA & FP64."""
        res = _run_live_suite(self.u4_src, "r2_down_r64", "x12b1_r2_live")
        self.assertEqual(
            res.returncode,
            0,
            f"R2 live 256-fiber failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
        )
        self.assertIn("DOWN_R64_ALL_OK count=18", res.stdout)

    def test_r3_dispatcher_cct_and_end2end_gu_down_r64(self) -> None:
        """Covers (R1, R2, R3): 19-row dispatcher CCT + 6 end-to-end gu_per32 -> down_r64_per32 0-ULP chains."""
        dres = _run_dispatcher_cct(self.u4_src, "x12b1_r3_dispatch")
        self.assertEqual(
            dres.returncode,
            0,
            f"R3 dispatcher CCT failed (rc={dres.returncode}):\nSTDOUT:\n{dres.stdout}\nSTDERR:\n{dres.stderr}",
        )
        self.assertIn("DISPATCH_CCT_ALL_OK count=19", dres.stdout)

        eres = _run_live_suite(self.u4_src, "r3_e2e", "x12b1_r3_e2e")
        self.assertEqual(
            eres.returncode,
            0,
            f"R3 end-to-end gu->down_r64 failed (rc={eres.returncode}):\nSTDOUT:\n{eres.stdout}\nSTDERR:\n{eres.stderr}",
        )
        self.assertIn("E2E_GU_DOWN_R64_OK count=6", eres.stdout)

    def test_r4_adversarial_single_fault_mutants(self) -> None:
        """Covers (R1, R2, R3, R4): 15/15 surgical single-fault mutants must all be killed (0 survivors)."""
        base_errs = audit_r1_static(self.u4_src)
        self.assertFalse(base_errs, f"Baseline R1 must pass before mutant sweep: {base_errs}")

        survivors: List[str] = []
        for m in MUTANTS:
            mut_src = m.mutate(self.u4_src)
            killed = False
            if m.mode == "r1_static":
                killed = bool(audit_r1_static(mut_src))
            elif m.mode == "r1_env_r64":
                killed = bool(run_env_failclosed_cct(mut_src, K_ENV_R64_FN, "HERD_MUSA_MOE_PER32_DOWN_R64", f"x12b1_mut_{m.mid}"))
            elif m.mode == "r1_env_per32":
                killed = bool(run_env_failclosed_cct(mut_src, K_ENV_PER32_FN, "HERD_MUSA_MOE_PER32_H", f"x12b1_mut_{m.mid}"))
            elif m.mode == "r2_live":
                try:
                    res = _run_live_suite(mut_src, "mut_fast", f"x12b1_mut_{m.mid}")
                    killed = (res.returncode != 0) or ("MUT_FAST_OK" not in res.stdout)
                except AssertionError:
                    killed = True
            elif m.mode == "r3_dispatch":
                try:
                    res = _run_dispatcher_cct(mut_src, f"x12b1_mut_{m.mid}")
                    killed = (res.returncode != 0) or ("DISPATCH_CCT_ALL_OK" not in res.stdout)
                except AssertionError:
                    killed = True
            else:
                raise ValueError(m.mode)
            if not killed:
                survivors.append(f"{m.mid} ({m.desc})")
        self.assertFalse(survivors, "Mutants survived:\n  " + "\n  ".join(survivors))


if __name__ == "__main__":
    unittest.main()
