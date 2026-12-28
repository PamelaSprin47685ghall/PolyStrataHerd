#!/usr/bin/env python3
"""Wave X12-B2 Independent Adversarial TDD Verification Suite.

Target: `route_top8_and_compact_dedup` compact LPT dedup plan + 0-SMEM/0-barrier early-exit
`subr2` consumers in `features/grouped-moe/src/imma_u4_experts.hip`:
  - Fail-closed toggle `imma_musa_moe_compact_dedup_enabled()` (`HERD_MUSA_MOE_COMPACT_DEDUP`, 0|1)
  - `struct alignas(16) ImmaCompactDedupPlan` (exact 1,536 B) placed at offset 64,000 B inside
    the existing 64 KiB `imma_moe_h_preq_scratch` (0 extra VRAM, 0 overlap with front buffers)
  - Single-CTA 256T `imma_u4_route_top8_and_compact_dedup_kernel` (`__launch_bounds__(256, 4)`,
    SMEM <= 2,300 B, 0-shfl/0-ballot/0-atomic/0-LMEM, bit-exact Top-8 + deterministic descending
    LPT cnt sort with ascending-slot tie-breaking bijection + full 64-slot zeroing across reuse)
  - Thin `subr2` plan consumers:
      * `imma_u4_moe_decode_gu_sk2_plan_subr2_rN_256_kernel<R, HAS_SHARED, SPLIT_PROJ>`
      * `imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel<R, HAS_SHARED, SERIAL_TILE, PREQUANT_H>`
    executing 1-instruction `plan->cnt[a] <= 0`, `eid < 0`, and `!d_slots_layer[eid]` early exit
    with strictly 0 `__syncthreads()`, 0 SMEM writes, and 0 global data/weight touches (verified
    with `PROT_NONE` mmap poison pointers + byte-exact SMEM poisoning)
  - Standalone dispatcher `imma_try_launch_moe_compact_dedup<R>` wired in `imma_u4_moe_decode`
    for `R in {4, 8}` (`n in [3..8]`) while leaving `n == 2`, `imma_u4_route_top8_batch_kernel`,
    and `imma_launch_moe_dedup_rN` 100% untouched.

Ordered Requirement List (N = 4):
  R1_ENV_FAILCLOSED_PLAN_LAYOUT_STATIC_AND_LEGACY_UNTOUCHED
  R2_ROUTE_COMPACT_PLAN_256FIBER_0ULP_AND_LPT_BIJECTION
  R3_PLAN_CONSUMERS_0SYNC_EARLY_EXIT_AND_E2E_0ULP
  R4_DISPATCHER_CCT_AND_ADVERSARIAL_SINGLE_FAULT_MUTANTS

Pure local CPU (g++ -std=c++20 256-fiber ucontext + Byte-Granular Guarded SMEM + PROT_NONE mmap guards).
Never modifies source files; never touches remote GPU.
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
from typing import Callable, Dict, List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
U4_SRC_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
FAST_MATH_HDR_DIR = REPO_ROOT / "features" / "musa-compat" / "include"

K_ENV_FN = "imma_musa_moe_compact_dedup_enabled"
K_PLAN_STRUCT = "ImmaCompactDedupPlan"
K_PLAN_OFF_CONST = "kImmaCompactDedupPlanOffset"
K_ROUTE_COMPACT = "imma_u4_route_top8_and_compact_dedup_kernel"
K_GU_PLAN = "imma_u4_moe_decode_gu_sk2_plan_subr2_rN_256_kernel"
K_DOWN_PLAN = "imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel"
K_TRY_COMPACT = "imma_try_launch_moe_compact_dedup"

LEGACY_ROUTE_BATCH = "imma_u4_route_top8_batch_kernel"
LEGACY_DEDUP_RN = "imma_launch_moe_dedup_rN"
LEGACY_GU_SUBR2 = "imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel"
LEGACY_DOWN_SUBR2 = "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel"
LEGACY_QUANT_H512 = "imma_u4_quant_h512_batch_kernel"
LEGACY_MOE_DECODE = "imma_u4_moe_decode"
K_SORTABLE_HELPER = "u4_route_float_to_sortable_u32"

ORDERED_REQS = (
    "R1_ENV_FAILCLOSED_PLAN_LAYOUT_STATIC_AND_LEGACY_UNTOUCHED",
    "R2_ROUTE_COMPACT_PLAN_256FIBER_0ULP_AND_LPT_BIJECTION",
    "R3_PLAN_CONSUMERS_0SYNC_EARLY_EXIT_AND_E2E_0ULP",
    "R4_DISPATCHER_CCT_AND_ADVERSARIAL_SINGLE_FAULT_MUTANTS",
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

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x12b2_compact_dedup_v2_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)

SHFL_RE = re.compile(r"\b__shfl(?:_sync|_up_sync|_down_sync|_xor_sync|_up|_down|_xor)?\s*\(")
BALLOT_RE = re.compile(r"\b__(?:ballot|all|any)(?:_sync)?\s*\(")
ATOMIC_RE = re.compile(r"\batomic(?:Add|Sub|Max|Min|Exch|CAS|And|Or|Xor|Inc|Dec)\s*\(")
MUSA_INTRINSIC_RE = re.compile(r"\b__musa_[A-Za-z0-9_]+\b")
PLUS_R_RE = re.compile(r'"\+R"')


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
    s = strip_comments(expr).strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if (name in macros and macros[name] is not None) else "0"

    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_defined, s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)

    def repl_ident(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        val = macros.get(tok)
        return str(val if val is not None else 0)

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
                parent_act = all(st[2] for st in stack)
                if kw == "ifdef":
                    sym = rest.split()[0] if rest else ""
                    cond = sym in macros and macros[sym] is not None
                    stack.append([parent_act, parent_act and cond, parent_act and cond])
                elif kw == "ifndef":
                    sym = rest.split()[0] if rest else ""
                    cond = not (sym in macros and macros[sym] is not None)
                    stack.append([parent_act, parent_act and cond, parent_act and cond])
                elif kw == "if":
                    cond = _eval_pp_expr(rest, macros)
                    stack.append([parent_act, parent_act and cond, parent_act and cond])
                elif kw == "elif" and stack:
                    p_act, taken, _ = stack[-1]
                    cond = (not taken) and _eval_pp_expr(rest, macros)
                    stack[-1] = [p_act, taken or (p_act and cond), p_act and cond]
                elif kw == "else" and stack:
                    p_act, taken, _ = stack[-1]
                    stack[-1] = [p_act, True, p_act and (not taken)]
                elif kw == "endif" and stack:
                    stack.pop()
                out.append("\n")
                continue
        if all(st[2] for st in stack):
            out.append(line)
        else:
            out.append("\n")
    return "".join(out)


def find_matching_delim(s: str, start: int, op: str = "{", cl: str = "}") -> int:
    depth = 0
    i = start
    n = len(s)
    in_str: Optional[str] = None
    while i < n:
        ch = s[i]
        if in_str is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            i += 1
            continue
        if ch == op:
            depth += 1
        elif ch == cl:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"Unmatched {op!r} at offset {start}")


def extract_function_def(
    src: str,
    name: str,
    required: bool = True,
    param_substr: Optional[str] = None,
) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        pos = m.start()
        p_open = src.find("(", pos)
        try:
            p_close = find_matching_delim(src, p_open, "(", ")")
        except ValueError:
            continue
        if param_substr is not None and param_substr not in src[p_open : p_close + 1]:
            continue
        after = src[p_close + 1 :]
        hm = re.match(r"\s*(?:noexcept\s*)?(?:const\s*)?\{", after)
        if not hm:
            continue
        b_open = p_close + 1 + hm.end() - 1
        b_close = find_matching_delim(src, b_open, "{", "}")
        # Scan backward cleanly, stopping at previous ';', '}', '{', or preprocessor line '#'
        scan = pos - 1
        while scan > 0:
            ch = src[scan]
            if ch in (";", "}", "{"):
                scan += 1
                break
            if ch == "\n":
                # Check if previous line starts with '#'
                prev_nl = src.rfind("\n", 0, scan)
                prev_line = src[prev_nl + 1 : scan].lstrip()
                if prev_line.startswith("#"):
                    scan += 1
                    break
            scan -= 1
        while scan < pos and src[scan].isspace():
            scan += 1
        fn_text = src[scan : b_close + 1]
        # Defensive: strip any leading preprocessor lines if somehow attached
        fn_lines = fn_text.splitlines(keepends=True)
        while fn_lines and fn_lines[0].lstrip().startswith("#"):
            fn_lines.pop(0)
        return "".join(fn_lines).lstrip()
    if required:
        raise AssertionError(f"Missing function definition: {name}")
    return None


def extract_struct_def(src: str, name: str, required: bool = True) -> Optional[str]:
    pat = re.compile(rf"(?:alignas\s*\([^)]*\)\s*)?\bstruct\s+(?:alignas\s*\([^)]*\)\s*)?{re.escape(name)}\s*\{{")
    m = pat.search(src)
    if not m:
        if required:
            raise AssertionError(f"Missing struct definition: {name}")
        return None
    bo = src.find("{", m.start())
    bc = find_matching_delim(src, bo, "{", "}")
    semi = src.find(";", bc)
    return src[m.start() : (semi + 1 if semi >= 0 else bc + 1)]


def _strip_shared_and_type_blocks(body: str) -> str:
    """Remove all __shared__ declarations (single-line or multi-line struct/union blocks) before local-array scan."""
    out: List[str] = []
    pos = 0
    while True:
        m = re.search(r"(?:alignas\s*\([^)]*\)\s*)?\b__shared__\b", body[pos:])
        if not m:
            out.append(body[pos:])
            break
        out.append(body[pos : pos + m.start()])
        rest = body[pos + m.end() :]
        sm = re.search(r"[{;]", rest)
        if not sm:
            break
        if sm.group(0) == ";":
            pos = pos + m.end() + sm.end()
        else:
            cb = find_matching_delim(body, pos + m.end() + sm.start(), "{", "}")
            semi = body.find(";", cb)
            pos = (semi + 1) if semi >= 0 else (cb + 1)
    return "".join(out)


def find_local_stack_arrays(fn_src: str) -> List[str]:
    body = fn_src[fn_src.find("{") :]
    cleaned = _strip_shared_and_type_blocks(body)
    hits: List[str] = []
    pat = re.compile(
        r"(?<!constexpr\s)(?<!static\s)"
        r"\b(?:float|double|int|unsigned|int32_t|uint32_t|int64_t|uint64_t|uint8_t|int8_t|uint16_t|int16_t|uint4|float4)\s+"
        r"([A-Za-z_]\w*)\s*\[[^\]]+\]"
    )
    for line in cleaned.splitlines():
        ls = line.strip()
        if not ls or "static " in ls or "constexpr " in ls or "struct " in ls or "union " in ls:
            continue
        if ls.startswith(("typedef ", "using ")):
            continue
        for m in pat.finditer(ls):
            hits.append(m.group(0))
    return hits


def compile_cached_cpp(cpp_code: str, tag: str) -> pathlib.Path:
    digest = hashlib.sha256(cpp_code.encode("utf-8")).hexdigest()[:16]
    src_file = BUILD_CACHE / f"{tag}_{digest}.cpp"
    bin_file = BUILD_CACHE / f"{tag}_{digest}.bin"
    if not bin_file.exists():
        src_file.write_text(cpp_code, encoding="utf-8")
        cmd = [
            "g++", "-std=c++20", "-O2", "-Wno-unknown-pragmas", "-Wno-unused-function",
            "-Wno-unused-variable", "-Wno-unused-parameter",
            f"-I{FAST_MATH_HDR_DIR}",
            str(src_file), "-o", str(bin_file), "-lm",
        ]
        res = subprocess.run(cmd, text=True, capture_output=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"g++ compile failed for {tag} ({src_file}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
    return bin_file


def measure_kernel_smem_gpp(fn_src: str, tag: str, template_r_values: Optional[Tuple[int, ...]] = None) -> Dict[int, int]:
    body = fn_src[fn_src.find("{") + 1 : fn_src.rfind("}")]
    constexpr_lines = [
        m.group(0).strip()
        for m in re.finditer(r"\bconstexpr\s+(?:int|size_t|unsigned|uint32_t|int32_t)\s+[A-Za-z_]\w*\s*=\s*[^;]+;", body)
        if not any(tok in m.group(0) for tok in ("SPLIT_PROJ", "SERIAL_TILE", "HAS_SHARED", "PREQUANT_H"))
    ]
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
            cb = find_matching_delim(body, pos + m.end() + sm.start(), "{", "}")
            semi = body.find(";", cb)
            end = (semi + 1) if semi >= 0 else (cb + 1)
        d = body[start:end].replace("__shared__", "").strip()
        nm = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\])*\s*;$", d)
        if not nm:
            raise AssertionError(f"Cannot parse __shared__ var name from: {d}")
        decls.append(d)
        var_names.append(nm.group(1))
        pos = end
    if not decls:
        raise AssertionError(f"No __shared__ declarations in {tag}")
    sa_lines = [m.group(0).strip() for m in re.finditer(r"static_assert\s*\([^;]*\bsizeof\b[^;]*\)\s*;", body)]
    sum_expr = " + ".join(f"sizeof({v})" for v in var_names)
    if template_r_values is None:
        cpp = (
            "#include <cstdint>\n#include <cstddef>\n#include <cstdio>\n"
            "union U4Red128Smem { float f[128]; uint32_t u[128]; uint16_t u16[256]; };\n"
            "void probe() {\n"
            + "\n".join("    " + c for c in constexpr_lines)
            + "\n"
            + "\n".join("    " + d for d in decls)
            + "\n"
            + "\n".join("    " + s for s in sa_lines)
            + f'\n    std::printf("0 %zu\\n", size_t({sum_expr}));\n}}\n'
            "int main() { probe(); return 0; }\n"
        )
    else:
        calls = " ".join(f"probe<{r}>();" for r in template_r_values)
        cpp = (
            "#include <cstdint>\n#include <cstddef>\n#include <cstdio>\n"
            "union U4Red128Smem { float f[128]; uint32_t u[128]; uint16_t u16[256]; };\n"
            "template <int R> void probe() {\n"
            + "\n".join("    " + c for c in constexpr_lines)
            + "\n"
            + "\n".join("    " + d for d in decls)
            + "\n"
            + "\n".join("    " + s for s in sa_lines)
            + f'\n    std::printf("%d %zu\\n", R, size_t({sum_expr}));\n}}\n'
            f"int main() {{ {calls} return 0; }}\n"
        )
    exe = compile_cached_cpp(cpp, f"{tag}_smem")
    res = subprocess.run([str(exe)], text=True, capture_output=True, check=True)
    out: Dict[int, int] = {}
    for line in res.stdout.strip().splitlines():
        r_s, b_s = line.split()[:2]
        out[int(r_s)] = int(b_s)
    return out


# =============================================================================
# Section 2: R1 Static Tri-View Auditor, Plan Layout Probe & Env Fail-Closed CCT
# =============================================================================

ENV_CCT_CASES: Tuple[Tuple[str, Optional[str], Optional[int]], ...] = (
    ("unset",     None,     0),
    ("empty",     "",       0),
    ("zero",      "0",      0),
    ("one",       "1",      1),
    ("bad_two",   "2",      None),
    ("bad_neg",   "-1",     None),
    ("bad_true",  "true",   None),
    ("bad_false", "false",  None),
    ("bad_on",    "on",     None),
    ("bad_01",    "01",     None),
    ("bad_10",    "10",     None),
    ("bad_sp",    "1 ",     None),
)


def run_env_failclosed_cct(u4_src: str) -> List[Tuple[str, str]]:
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    env_fn = extract_function_def(dev, K_ENV_FN, required=False)
    if env_fn is None:
        return [("R1_ENV_FN_MISSING", f"{K_ENV_FN}() missing")]
    cpp = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n"
        + env_fn
        + f'\nint main() {{ std::printf("VAL=%d\\n", {K_ENV_FN}() ? 1 : 0); return 0; }}\n'
    )
    exe = compile_cached_cpp(cpp, "x12b2_env_cct")
    errs: List[Tuple[str, str]] = []
    for label, val, exp in ENV_CCT_CASES:
        env = dict(os.environ)
        env.pop("HERD_MUSA_MOE_COMPACT_DEDUP", None)
        if val is not None:
            env["HERD_MUSA_MOE_COMPACT_DEDUP"] = val
        res = subprocess.run([str(exe)], env=env, text=True, capture_output=True)
        if exp is None:
            if res.returncode == 0:
                errs.append(("R1_ENV_DID_NOT_ABORT", f"[{label}] val={val!r} returned 0 instead of abort()"))
            elif not res.stderr.strip():
                errs.append(("R1_ENV_SILENT_ABORT", f"[{label}] val={val!r} aborted with empty stderr"))
        else:
            if res.returncode != 0 or res.stdout.strip() != f"VAL={exp}":
                errs.append((
                    "R1_ENV_BAD_VALUE",
                    f"[{label}] val={val!r} expected VAL={exp}, got rc={res.returncode} out={res.stdout!r} err={res.stderr!r}",
                ))
    return errs


def audit_r1_static_and_layout(u4_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    host = strip_comments(preprocess_view(u4_src, MUSA_HOST_MACROS))
    non = strip_comments(preprocess_view(u4_src, NON_MUSA_MACROS))

    # 1. Env switch presence
    env_fn = extract_function_def(dev, K_ENV_FN, required=False)
    if env_fn is None:
        errs.append(("R1_ENV_FN_MISSING", f"{K_ENV_FN}() missing"))
    else:
        if "HERD_MUSA_MOE_COMPACT_DEDUP" not in env_fn:
            errs.append(("R1_ENV_NAME_MISSING", f"{K_ENV_FN}() must read HERD_MUSA_MOE_COMPACT_DEDUP"))
        if "abort()" not in env_fn:
            errs.append(("R1_ENV_NO_ABORT", f"{K_ENV_FN}() must call std::abort() on invalid value"))

    # 2. Plan struct layout & offset non-overlap (g++ sizeof/offsetof/alignof probe)
    plan_def = extract_struct_def(dev, K_PLAN_STRUCT, required=False)
    off_m = re.search(rf"static\s+constexpr\s+size_t\s+{K_PLAN_OFF_CONST}\s*=\s*[^;]+;", dev)
    if plan_def is None:
        errs.append(("R1_PLAN_STRUCT_MISSING", f"struct {K_PLAN_STRUCT} missing"))
    if off_m is None:
        errs.append(("R1_PLAN_OFFSET_MISSING", f"constant {K_PLAN_OFF_CONST} missing"))
    if plan_def is not None and off_m is not None:
        cpp = (
            "#include <cstdint>\n#include <cstddef>\n#include <cstdio>\n"
            + plan_def + "\n"
            + off_m.group(0) + "\n"
            f"static_assert(sizeof({K_PLAN_STRUCT}) == 1536u, \"size\");\n"
            f"static_assert(alignof({K_PLAN_STRUCT}) >= 16u, \"align\");\n"
            f"static_assert(sizeof({K_PLAN_STRUCT}::eid) == 256u);\n"
            f"static_assert(sizeof({K_PLAN_STRUCT}::cnt) == 256u);\n"
            f"static_assert(sizeof({K_PLAN_STRUCT}::dst_pack) == 512u);\n"
            f"static_assert(sizeof({K_PLAN_STRUCT}::tok_pack) == 512u);\n"
            "int main() {\n"
            f'    std::printf("SZ=%zu AL=%zu OFF=%zu\\n", sizeof({K_PLAN_STRUCT}), alignof({K_PLAN_STRUCT}), {K_PLAN_OFF_CONST});\n'
            "    return 0;\n}\n"
        )
        try:
            exe = compile_cached_cpp(cpp, "x12b2_plan_layout")
            res = subprocess.run([str(exe)], text=True, capture_output=True, check=True)
            kv = dict(tok.split("=") for tok in res.stdout.strip().split())
            sz, al, off = int(kv["SZ"]), int(kv["AL"]), int(kv["OFF"])
            if sz != 1536 or al < 16:
                errs.append(("R1_PLAN_SIZE_ALIGN", f"Expected sz=1536 align>=16, got sz={sz} align={al}"))
            if off != 64000 or off + sz > 65536:
                errs.append(("R1_PLAN_OFFSET_BAD", f"Expected offset=64000 inside 65536 B scratch, got off={off} end={off+sz}"))
            if off < 46080:
                errs.append(("R1_PLAN_SCRATCH_OVERLAP", f"offset={off} overlaps front prequant/per32 scratch peak 46080 B"))
        except Exception as exc:
            errs.append(("R1_PLAN_LAYOUT_PROBE_FAIL", str(exc)))

    # 3. Three new kernels: tri-view static checks, SMEM cap, 0 forbidden primitives, early-exit before sync/SMEM
    for kname, is_consumer in (
        (K_ROUTE_COMPACT, False),
        (K_GU_PLAN, True),
        (K_DOWN_PLAN, True),
    ):
        kdev = extract_function_def(dev, kname, required=False)
        if kdev is None:
            errs.append((f"R1_MISSING_{kname}", f"Kernel {kname} missing in MUSA device view"))
            continue
        if "__launch_bounds__(256, 4)" not in kdev:
            errs.append(("R1_LAUNCH_BOUNDS", f"{kname} must declare __launch_bounds__(256, 4)"))
        if SHFL_RE.search(kdev):
            errs.append(("R1_SHFL_FORBIDDEN", f"{kname} uses forbidden __shfl*"))
        if BALLOT_RE.search(kdev):
            errs.append(("R1_BALLOT_FORBIDDEN", f"{kname} uses forbidden __ballot/__all/__any"))
        if ATOMIC_RE.search(kdev):
            errs.append(("R1_ATOMIC_FORBIDDEN", f"{kname} uses forbidden atomic*"))
        larrs = find_local_stack_arrays(kdev)
        if larrs:
            errs.append(("R1_LOCAL_STACK_ARRAY", f"{kname} declares local stack array(s): {larrs}"))

        for vtag, vsrc in (("MUSA_HOST", host), ("NON_MUSA", non)):
            kv = extract_function_def(vsrc, kname, required=False)
            if kv is None:
                if vtag == "MUSA_HOST":
                    errs.append((f"R1_{vtag}_MISSING", f"{kname} missing in {vtag} view"))
                continue
            if PLUS_R_RE.search(kv) or MUSA_INTRINSIC_RE.search(kv):
                errs.append((f"R1_{vtag}_DEVICE_LEAK", f"{kname} leaks +R or __musa_* in {vtag} view"))

        if not is_consumer:
            if "expf_fast" not in kdev:
                errs.append(("R1_ROUTE_NO_EXPF_FAST", f"{kname} must use herd::musa_math::expf_fast in MUSA dev view"))
            if "6.103515625e-5f" not in kdev:
                errs.append(("R1_ROUTE_NO_SOFTMAX_FLOOR", f"{kname} missing exact 6.103515625e-5f softmax floor"))
            try:
                sm = measure_kernel_smem_gpp(kdev, "x12b2_route_compact")
                if sm[0] > 2300:
                    errs.append(("R1_ROUTE_SMEM_EXCEEDS_2300", f"{kname} SMEM={sm[0]} B > 2300 B"))
            except Exception as exc:
                errs.append(("R1_ROUTE_SMEM_PROBE_FAIL", str(exc)))
        else:
            if "static_assert(R == 4 || R == 8" not in kdev:
                errs.append(("R1_CONSUMER_STATIC_ASSERT_R", f"{kname} must enforce static_assert(R == 4 || R == 8)"))
            body = kdev[kdev.find("{") + 1 :]
            first_sync = body.find("__syncthreads()")
            m_exit = re.search(r"plan\s*->\s*cnt\s*\[\s*[A-Za-z_]\w*\s*\]", body)
            if not m_exit:
                errs.append(("R1_CONSUMER_NO_PLAN_CNT", f"{kname} missing plan->cnt[a] early-exit check"))
            elif first_sync >= 0 and m_exit.start() > first_sync:
                errs.append(("R1_CONSUMER_EXIT_AFTER_SYNC", f"{kname} checks plan->cnt[a] AFTER __syncthreads()"))
            if not re.search(r"if\s*\(\s*cnt\s*<=\s*0\s*\)\s*return\s*;|if\s*\(\s*plan\s*->\s*cnt\s*\[[^\]]+\]\s*<=\s*0\s*\)\s*return\s*;", body):
                errs.append(("R1_CONSUMER_NO_ZERO_RETURN", f"{kname} missing immediate `if (cnt <= 0) return;`"))
            # Verify SMEM budget stays strictly <= legacy subr2 (GU <= 2176 B, DOWN <= 1744 B)
            try:
                sm_c = measure_kernel_smem_gpp(kdev, f"x12b2_{kname}", (4, 8))
                cap = 2176 if kname == K_GU_PLAN else 1744
                for rv, sb in sm_c.items():
                    if sb > cap:
                        errs.append(("R1_CONSUMER_SMEM_BLOAT", f"{kname}<R={rv}> SMEM={sb} B > {cap} B"))
            except Exception as exc:
                errs.append(("R1_CONSUMER_SMEM_PROBE_FAIL", str(exc)))

    # 4. Dispatcher & zero-collision legacy guards
    try_fn = extract_function_def(dev, K_TRY_COMPACT, required=False)
    if try_fn is None:
        errs.append(("R1_TRY_DISPATCH_MISSING", f"{K_TRY_COMPACT} missing"))
    else:
        if "cudaMalloc" in try_fn:
            errs.append(("R1_TRY_FORBIDDEN_CUDAMALLOC", f"{K_TRY_COMPACT} must not call cudaMalloc (0 extra VRAM)"))
        if "imma_moe_h_preq_scratch" not in try_fn:
            errs.append(("R1_TRY_NO_SCRATCH_REUSE", f"{K_TRY_COMPACT} must reuse imma_moe_h_preq_scratch"))
        if K_PLAN_OFF_CONST not in try_fn:
            errs.append(("R1_TRY_NO_PLAN_OFFSET", f"{K_TRY_COMPACT} must place plan at {K_PLAN_OFF_CONST}"))

    leg_rt = extract_function_def(dev, LEGACY_ROUTE_BATCH, required=False)
    if leg_rt is None:
        errs.append(("R1_LEGACY_ROUTE_MISSING", f"{LEGACY_ROUTE_BATCH} missing"))
    else:
        if K_PLAN_STRUCT in leg_rt or "s_out_slot" in leg_rt:
            errs.append(("R1_LEGACY_ROUTE_POLLUTED", f"{LEGACY_ROUTE_BATCH} must remain untouched"))
        try:
            sm_leg = measure_kernel_smem_gpp(leg_rt, "x12b2_leg_route")
            if sm_leg[0] != 1120:
                errs.append(("R1_LEGACY_ROUTE_SMEM_CHANGED", f"{LEGACY_ROUTE_BATCH} SMEM changed to {sm_leg[0]} B (expected 1120 B)"))
        except Exception as exc:
            errs.append(("R1_LEGACY_ROUTE_SMEM_ERR", str(exc)))

    leg_dn = extract_function_def(dev, LEGACY_DEDUP_RN, required=False)
    if leg_dn is None:
        errs.append(("R1_LEGACY_DEDUP_RN_MISSING", f"{LEGACY_DEDUP_RN} missing"))
    else:
        for bad in (K_TRY_COMPACT, K_ROUTE_COMPACT, K_GU_PLAN, K_DOWN_PLAN, K_ENV_FN, K_PLAN_STRUCT):
            if bad in leg_dn:
                errs.append(("R1_LEGACY_DEDUP_RN_POLLUTED", f"{LEGACY_DEDUP_RN} must NOT reference {bad}"))

    dec_fn = extract_function_def(dev, LEGACY_MOE_DECODE, required=False)
    if dec_fn is None:
        errs.append(("R1_MOE_DECODE_MISSING", f"{LEGACY_MOE_DECODE} missing"))
    else:
        m_ud = re.search(r"if\s*\(\s*use_dedup\s*\)\s*\{", dec_fn)
        if not m_ud:
            errs.append(("R1_MOE_DECODE_USE_DEDUP_MISSING", "Cannot locate `if (use_dedup)` in imma_u4_moe_decode"))
        else:
            bo = dec_fn.find("{", m_ud.start())
            bc = find_matching_delim(dec_fn, bo, "{", "}")
            ud_blk = dec_fn[bo + 1 : bc]
            m_n2 = re.search(r"if\s*\(\s*n\s*==\s*2\s*\)\s*\{", ud_blk)
            if not m_n2:
                errs.append(("R1_DECODE_N2_BRANCH_MISSING", "Missing `if (n == 2)` inside use_dedup"))
            else:
                b2o = ud_blk.find("{", m_n2.start())
                b2c = find_matching_delim(ud_blk, b2o, "{", "}")
                if K_TRY_COMPACT in ud_blk[b2o : b2c + 1]:
                    errs.append(("R1_DECODE_N2_POLLUTED", "n == 2 branch must NOT call imma_try_launch_moe_compact_dedup"))
            for r_val in (4, 8):
                p_try = ud_blk.find(f"{K_TRY_COMPACT}<{r_val}>")
                p_leg = ud_blk.find(f"{LEGACY_DEDUP_RN}<{r_val}>")
                if p_try < 0:
                    errs.append((f"R1_DECODE_NO_TRY_R{r_val}", f"Missing {K_TRY_COMPACT}<{r_val}> in use_dedup"))
                elif p_leg >= 0 and p_try > p_leg:
                    errs.append((f"R1_DECODE_TRY_AFTER_LEG_R{r_val}", f"{K_TRY_COMPACT}<{r_val}> must run BEFORE {LEGACY_DEDUP_RN}<{r_val}>"))

    return errs


# =============================================================================
# Section 3: Generic 256-Fiber Byte-Granular Guarded SMEM C++20 Runtime & Rewriter
# =============================================================================

FIBER_PRELUDE = r'''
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
#include <vector>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

struct dim3 { unsigned int x = 1, y = 1, z = 1; };
struct uint4 { unsigned int x = 0, y = 0, z = 0, w = 0; };
struct float2 { float x = 0, y = 0; };
struct float4 { float x = 0, y = 0, z = 0, w = 0; };

static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
static inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline int __float2int_rn(float x) {
    if (!std::isfinite(x)) throw std::runtime_error("NON_FINITE_FLOAT2INT_RN");
    return int(std::nearbyint(double(x)));
}

namespace herd { namespace musa_math {
static inline float expf_fast(float x) { return std::exp(x); }
static inline float sigmoidf_fast(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float rsqrtf_fast(float x) { return 1.0f / std::sqrt(x); }
static inline float rcpf_fast(float x) { return 1.0f / x; }
}}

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
        const size_t pg = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        const size_t data_pages = (nbytes == 0) ? 0 : ((nbytes + pg - 1) / pg);
        const size_t guard_pages = 32u;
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

static constexpr int kMaxThreads = 256;
static constexpr int kWarpSize = 32;

static dim3 blockIdx{0, 0, 0};
static dim3 gridDim{1, 1, 1};
static dim3 threadIdx{0, 0, 0};
static dim3 blockDim{256, 1, 1};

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
    uint64_t* write_counter = nullptr;

    void reset(const char* lbl, int nbytes, uint64_t* wc) {
        label = lbl;
        size = nbytes;
        write_counter = wc;
        data.assign(static_cast<size_t>(nbytes), 0xCDu);
        init.assign(static_cast<size_t>(nbytes), 0u);
        w_epoch.assign(static_cast<size_t>(nbytes), -1);
        w_tid.assign(static_cast<size_t>(nbytes), -1);
        r_epoch.assign(static_cast<size_t>(nbytes), -1);
        r_mask.assign(static_cast<size_t>(nbytes), {0, 0, 0, 0});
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
        if (write_counter) ++(*write_counter);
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
    std::array<Lane, kMaxThreads> lanes;
    ucontext_t host{};
    std::function<void()> step;
    std::exception_ptr error;
    int epoch = 0;
    int barrier_count = 0;
    uint64_t smem_writes = 0;
    std::array<ByteArena, 64> arenas;
    std::array<bool, 64> arena_ready{};
    alignas(64) std::array<uint8_t, 512> sel_raw{};

    void reset_all() {
        epoch = 0;
        barrier_count = 0;
        smem_writes = 0;
        arena_ready.fill(false);
        sel_raw.fill(0xCDu);
    }

    bool sel_raw_untouched() const {
        for (uint8_t b : sel_raw) if (b != 0xCDu) return false;
        return true;
    }

    ByteArena* slot(int id, const char* lbl, int nbytes) {
        require(id >= 0 && id < 64, "too many __shared__ arenas");
        if (!arena_ready[id]) {
            arenas[id].reset(lbl, nbytes, &smem_writes);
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

struct U4Red128Smem {
    TrackedSmem1D<float, 128> f;
    TrackedSmem1D<uint32_t, 128> u;
    TrackedSmem1D<uint16_t, 256> u16;
    explicit U4Red128Smem(ByteArena* a) : f(a, 0), u(a, 0), u16(a, 0) {}
};

// Pure POD aggregate reference backed by 0xCD-poisoned cta->sel_raw (verified byte-for-byte via sel_raw_untouched()).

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

struct CtaStats {
    int barriers = 0;
    uint64_t smem_writes = 0;
    bool sel_untouched = true;
};

static CtaStats execute_cta_n(int n_threads, dim3 bx, dim3 gd, std::function<void()> fn, int sched_seed = 0) {
    require(n_threads == 128 || n_threads == 256, "n_threads must be 128 or 256");
    blockDim = dim3{unsigned(n_threads), 1, 1};
    blockIdx = bx;
    gridDim = gd;
    cta->reset_all();
    cta->error = {};
    cta->step = std::move(fn);
    for (int i = 0; i < n_threads; ++i) {
        auto& l = cta->lanes[i];
        require(getcontext(&l.ctx) == 0, "getcontext failed");
        l.phase = Phase::ready;
        l.ctx.uc_stack.ss_sp = l.stack;
        l.ctx.uc_stack.ss_size = sizeof(l.stack);
        l.ctx.uc_link = &cta->host;
        makecontext(&l.ctx, lane_entry, 0);
    }
    const int n_warps = n_threads / kWarpSize;
    static constexpr int kOrders8[4][8] = {
        {7, 6, 5, 4, 3, 2, 1, 0},
        {1, 3, 5, 7, 0, 2, 4, 6},
        {0, 7, 1, 6, 2, 5, 3, 4},
        {3, 4, 2, 5, 1, 6, 0, 7},
    };
    static constexpr int kOrders4[4][4] = {
        {3, 2, 1, 0},
        {1, 3, 0, 2},
        {0, 3, 1, 2},
        {2, 1, 3, 0},
    };
    int round = 0;
    for (;;) {
        const int ord = (sched_seed + round) & 3;
        const bool rev_lane = (((sched_seed >> 2) + round) & 1) != 0;
        for (int wi = 0; wi < n_warps; ++wi) {
            const int w = (n_warps == 8) ? kOrders8[ord][wi] : kOrders4[ord][wi];
            for (int li = 0; li < kWarpSize; ++li) {
                const int lane = rev_lane ? (kWarpSize - 1 - li) : li;
                const int t = w * kWarpSize + lane;
                if (cta->lanes[t].phase != Phase::ready) continue;
                threadIdx = {unsigned(t), 0, 0};
                require(swapcontext(&cta->host, &cta->lanes[t].ctx) == 0, "swapcontext host->lane failed");
                if (cta->error) std::rethrow_exception(cta->error);
            }
        }
        int n_done = 0, n_bar = 0, bkey = -1;
        for (int t = 0; t < n_threads; ++t) {
            if (cta->lanes[t].phase == Phase::done) ++n_done;
            else if (cta->lanes[t].phase == Phase::barrier) {
                if (bkey < 0) bkey = cta->lanes[t].key;
                else if (cta->lanes[t].key != bkey) throw std::runtime_error("DIVERGENT_BARRIER_SITE");
                ++n_bar;
            }
        }
        if (n_done == n_threads) return {cta->barrier_count, cta->smem_writes, cta->sel_raw_untouched()};
        if (n_bar == n_threads) {
            ++cta->barrier_count;
            ++cta->epoch;
            for (int t = 0; t < n_threads; ++t) cta->lanes[t].phase = Phase::ready;
            ++round;
            continue;
        }
        if (n_bar > 0 && n_done > 0) throw std::runtime_error("DIVERGENT_PARTIAL_BARRIER");
        throw std::runtime_error("DEADLOCK_IN_CTA");
    }
}

static inline int min(int a, int b) { return a < b ? a : b; }
static inline int max(int a, int b) { return a > b ? a : b; }

static inline uint32_t u4_pack4_u8(float4 v, float inv, uint32_t& lsum) {
    auto q_one = [&](float x) -> uint32_t {
        int q = __float2int_rn(x * inv);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        uint32_t u = uint32_t(q + 128);
        lsum += u;
        return u;
    };
    const uint32_t b0 = q_one(v.x);
    const uint32_t b1 = q_one(v.y);
    const uint32_t b2 = q_one(v.z);
    const uint32_t b3 = q_one(v.w);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

static inline float u4_block_max_128_smem(float v, U4Red128Smem& red, BPtr<float> sw4) {
    const int tid = int(threadIdx.x);
    red.f[tid] = v;
    __syncthreads();
    if (tid < 4) {
        BPtr<float> p = red.f + tid * 32;
        float m = fmaxf(fmaxf(float(p[0]), float(p[16])), fmaxf(float(p[8]), float(p[24])));
        for (int j = 1; j < 8; ++j) {
            const float mj = fmaxf(fmaxf(float(p[j]), float(p[j + 16])), fmaxf(float(p[j + 8]), float(p[j + 24])));
            m = fmaxf(m, mj);
        }
        sw4[tid] = m;
    }
    __syncthreads();
    return fmaxf(fmaxf(float(sw4[0]), float(sw4[1])), fmaxf(float(sw4[2]), float(sw4[3])));
}

static inline uint32_t u4_block_sum_128_smem(uint32_t v, U4Red128Smem& red, BPtr<uint32_t> sw4) {
    const int tid = int(threadIdx.x);
    red.u[tid] = v;
    __syncthreads();
    if (tid < 4) {
        BPtr<uint32_t> p = red.u + tid * 32;
        uint32_t s = 0u;
        for (int j = 0; j < 32; ++j) s += uint32_t(p[j]);
        sw4[tid] = s;
    }
    __syncthreads();
    return (uint32_t(sw4[0]) + uint32_t(sw4[1])) + (uint32_t(sw4[2]) + uint32_t(sw4[3]));
}

static inline float u4_block_max_256_smem128(float v, U4Red128Smem& red, BPtr<float> sw8) {
    const int tid = int(threadIdx.x);
    if (tid < 128) red.f[tid] = v;
    __syncthreads();
    if (tid >= 128) {
        const int i = tid - 128;
        red.f[i] = fmaxf(float(red.f[i]), v);
    }
    __syncthreads();
    if (tid < 4) {
        BPtr<float> p = red.f + tid * 32;
        float m = fmaxf(fmaxf(float(p[0]), float(p[16])), fmaxf(float(p[8]), float(p[24])));
        for (int j = 1; j < 8; ++j) {
            const float mj = fmaxf(fmaxf(float(p[j]), float(p[j + 16])), fmaxf(float(p[j + 8]), float(p[j + 24])));
            m = fmaxf(m, mj);
        }
        sw8[tid] = m;
    }
    __syncthreads();
    return fmaxf(fmaxf(float(sw8[0]), float(sw8[1])), fmaxf(float(sw8[2]), float(sw8[3])));
}

static inline uint32_t u4_block_sum_256_smem128(uint32_t v, U4Red128Smem& red, BPtr<uint32_t> sw8) {
    const int tid = int(threadIdx.x);
    if (tid < 128) red.u[tid] = v;
    __syncthreads();
    if (tid >= 128) red.u[tid - 128] += v;
    __syncthreads();
    if (tid < 4) {
        BPtr<uint32_t> p = red.u + tid * 32;
        uint32_t s = 0u;
        for (int j = 0; j < 32; ++j) s += uint32_t(p[j]);
        sw8[tid] = s;
    }
    __syncthreads();
    return (uint32_t(sw8[0]) + uint32_t(sw8[1])) + (uint32_t(sw8[2]) + uint32_t(sw8[3]));
}

static inline void u4_quant_h512_256t_smem128(const float* h_row_ptr,
                                              BPtr<uint32_t> sh,
                                              BPtr<float> s_wmax,
                                              BPtr<uint32_t> s_wsum,
                                              U4Red128Smem& s_red,
                                              int tid,
                                              float& out_hsc,
                                              uint32_t& out_hsu) {
    const float2 v2 = reinterpret_cast<const float2*>(h_row_ptr)[tid];
    const float am = fmaxf(fabsf(v2.x), fabsf(v2.y));
    const float row_amax = u4_block_max_256_smem128(am, s_red, s_wmax);
    out_hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t pair16 = 0x8080u;
    uint32_t lsum = 2u * 128u;
    if (row_amax > 0.0f) {
        int q0 = __float2int_rn(v2.x * hinv); q0 = max(-127, min(127, q0));
        int q1 = __float2int_rn(v2.y * hinv); q1 = max(-127, min(127, q1));
        const uint32_t u0 = uint32_t(q0 + 128);
        const uint32_t u1 = uint32_t(q1 + 128);
        pair16 = u0 | (u1 << 8);
        lsum = u0 + u1;
    }
    s_red.u16[tid] = static_cast<uint16_t>(pair16);
    __syncthreads();
    if ((tid & 1) == 0) {
        sh[tid >> 1] = uint32_t(uint16_t(s_red.u16[tid])) | (uint32_t(uint16_t(s_red.u16[tid + 1])) << 16);
    }
    __syncthreads();
    out_hsu = u4_block_sum_256_smem128(lsum, s_red, s_wsum);
    __syncthreads();
}

static inline unsigned int u4_reduce4_u32_smem128(unsigned int v, U4Red128Smem& red) {
    const int tid = int(threadIdx.x);
    if ((tid & 1) == 0) red.u[tid >> 1] = v;
    __syncthreads();
    if ((tid & 1) == 1) red.u[tid >> 1] += v;
    __syncthreads();
    if ((tid & 3) == 0) v = uint32_t(red.u[tid >> 1]) + uint32_t(red.u[(tid >> 1) + 1]);
    __syncthreads();
    return v;
}

static inline void u4_reduce4_u32_pair_smem(unsigned int& a, unsigned int& b, BPtr<uint32_t> s512) {
    const int tid = int(threadIdx.x);
    s512[tid] = a;
    s512[256 + tid] = b;
    __syncthreads();
    if ((tid & 3) == 0) {
        a = (uint32_t(s512[tid]) + uint32_t(s512[tid + 1])) + (uint32_t(s512[tid + 2]) + uint32_t(s512[tid + 3]));
        b = (uint32_t(s512[256 + tid]) + uint32_t(s512[256 + tid + 1])) + (uint32_t(s512[256 + tid + 2]) + uint32_t(s512[256 + tid + 3]));
    }
    __syncthreads();
}
'''


def _parse_struct_fields_to_tracked(inner: str, arena_var: str, base_off_expr: str) -> Tuple[str, str]:
    lines: List[str] = []
    init_list: List[str] = []
    off_parts: List[str] = [base_off_expr]
    field_re = re.compile(
        r"\b(uint32_t|int32_t|unsigned\s+int|float|uint64_t|int64_t|uint16_t|int16_t|uint8_t)\s+"
        r"([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]\s*;"
    )
    for m in field_re.finditer(inner):
        ctype = m.group(1)
        fname = m.group(2)
        fdim = m.group(3).strip()
        cur_off = " + ".join(off_parts)
        lines.append(f"TrackedSmem1D<{ctype}, ({fdim})> {fname};")
        init_list.append(f"{fname}({arena_var}, int({cur_off}))")
        off_parts.append(f"sizeof({ctype}) * ({fdim})")
    return "\n        ".join(lines), ", ".join(init_list)


def _rewrite_shared_block_generic(fn_src: str, arena_base_id: int) -> Tuple[str, int]:
    """Rewrite all __shared__ declarations in an extracted HIP kernel to ByteArena-tracked views."""
    s = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", fn_src)
    s = re.sub(r"\b(?:__global__|__device__|__forceinline__|__restrict__)\b", "", s)
    s = re.sub(r"^\s*#\s*pragma\s+unroll[^\n]*$", "", s, flags=re.M)
    s = re.sub(r'asm\s+volatile\s*\([^;]*\)\s*;', "(void)0;", s)
    s = re.sub(r"static_assert\s*\([^;]*\bsizeof\s*\(\s*s_ti_u\s*\)[^;]*\)\s*;", "", s)
    s = re.sub(r"static_assert\s*\([^;]*\bsizeof\s*\(\s*sm\s*\)[^;]*\)\s*;", "", s)
    s = re.sub(r"const\s+uint32_t\s*\*\s*xp\b", "BPtr<uint32_t> xp", s)
    s = re.sub(r"auto\s*&\s*s_ti\s*=\s*s_ti_u\.ids\s*;", "auto s_ti = s_ti_u.ids;", s)

    aid = arena_base_id
    out: List[str] = []
    pos = 0
    while True:
        m = re.search(r"(?:alignas\s*\([^)]*\)\s*)?\b__shared__\b", s[pos:])
        if not m:
            out.append(s[pos:])
            break
        out.append(s[pos : pos + m.start()])
        rest = s[pos + m.end() :]
        sm = re.search(r"[{;]", rest)
        if not sm:
            out.append(s[pos + m.start() :])
            break
        if sm.group(0) == ";":
            end = pos + m.end() + sm.end()
            decl = s[pos + m.end() : end].strip()
            m_red = re.match(r"U4Red128Smem\s+([A-Za-z_]\w*)\s*;$", decl)
            m_arr = re.match(
                r"(uint32_t|int32_t|unsigned\s+int|float|uint64_t|int64_t|uint16_t|int16_t|uint8_t)\s+"
                r"([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]\s*;$",
                decl,
            )
            if m_red:
                vname = m_red.group(1)
                out.append(f'U4Red128Smem {vname}(cta->slot({aid}, "{vname}", 512));')
                aid += 1
            elif m_arr:
                ctype, vname, dim = m_arr.group(1), m_arr.group(2), m_arr.group(3).strip()
                out.append(
                    f'TrackedSmem1D<{ctype}, ({dim})> {vname}'
                    f'(cta->slot({aid}, "{vname}", int(sizeof({ctype}) * ({dim}))), 0);'
                )
                aid += 1
            else:
                raise AssertionError(f"Unsupported __shared__ simple decl: {decl}")
            pos = end
            continue

        brace_open = pos + m.end() + sm.start()
        brace_close = find_matching_delim(s, brace_open, "{", "}")
        semi = s.find(";", brace_close)
        if semi < 0:
            raise AssertionError("Unterminated __shared__ block declaration")
        hdr = s[pos + m.end() : brace_open].strip()
        inner = s[brace_open + 1 : brace_close]
        vname = s[brace_close + 1 : semi].strip()

        if "struct" in hdr and "union" not in hdr:
            out.append(
                f"struct _SelBase_{aid} {{\n{inner}\n}};\n"
                f"_SelBase_{aid}& {vname} = *reinterpret_cast<_SelBase_{aid}*>(cta->sel_raw.data());"
            )
            aid += 1
            pos = semi + 1
            continue

        if "selected" in inner and "ids" in inner:
            m_ids = re.search(r"int32_t\s+ids\s*\[\s*([^\]]+)\s*\]\s*;", inner)
            m_sel = re.search(r"struct\s*\{", inner)
            assert m_ids and m_sel
            so = inner.find("{", m_sel.start())
            sc = find_matching_delim(inner, so, "{", "}")
            sel_inner = inner[so + 1 : sc]
            ids_dim = m_ids.group(1).strip()
            out.append(
                f"struct _SelBase_{aid} {{\n{sel_inner}\n}};\n"
                f"struct _TiU_{aid} {{\n"
                f"    TrackedSmem1D<int32_t, ({ids_dim})> ids;\n"
                f"    _SelBase_{aid}& selected;\n"
                f"    _TiU_{aid}(ByteArena* a, void* raw)\n"
                f"        : ids(a, 0), selected(*reinterpret_cast<_SelBase_{aid}*>(raw)) {{}}\n"
                f"}} {vname}(cta->slot({aid}, \"{vname}\", int(sizeof(int32_t) * ({ids_dim}))), cta->sel_raw.data());"
            )
            aid += 1
            pos = semi + 1
            continue

        sub_defs: List[str] = []
        sub_members: List[str] = []
        sub_inits: List[str] = []
        size_terms: List[str] = ["1"]

        ipos = 0
        sub_idx = 0
        while ipos < len(inner):
            while ipos < len(inner) and inner[ipos].isspace():
                ipos += 1
            if ipos >= len(inner):
                break
            if inner[ipos:].startswith("struct"):
                so = inner.find("{", ipos)
                sc = find_matching_delim(inner, so, "{", "}")
                ssemi = inner.find(";", sc)
                sub_inner = inner[so + 1 : sc]
                sname = inner[sc + 1 : ssemi].strip()
                fields_decl, fields_init = _parse_struct_fields_to_tracked(sub_inner, "a", "0")
                sz_parts: List[str] = []
                for fm in re.finditer(
                    r"\b(uint32_t|int32_t|unsigned\s+int|float|uint64_t|int64_t|uint16_t|int16_t|uint8_t)\s+[A-Za-z_]\w*\s*\[\s*([^\]]+)\s*\]\s*;",
                    sub_inner,
                ):
                    sz_parts.append(f"sizeof({fm.group(1)}) * ({fm.group(2).strip()})")
                if sz_parts:
                    size_terms.append("(" + " + ".join(sz_parts) + ")")
                sub_ty = f"_Sub_{aid}_{sub_idx}"
                sub_defs.append(
                    f"struct {sub_ty} {{\n        {fields_decl}\n"
                    f"        explicit {sub_ty}(ByteArena* a) : {fields_init} {{}}\n    }};"
                )
                sub_members.append(f"{sub_ty} {sname};")
                sub_inits.append(f"{sname}(a)")
                sub_idx += 1
                ipos = ssemi + 1
            else:
                ssemi = inner.find(";", ipos)
                if ssemi < 0:
                    break
                item = inner[ipos : ssemi + 1].strip()
                ma = re.match(
                    r"(uint32_t|int32_t|unsigned\s+int|float|uint64_t|int64_t|uint16_t|int16_t|uint8_t)\s+"
                    r"([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]\s*;$",
                    item,
                )
                if not ma:
                    raise AssertionError(f"Unsupported union member in {vname}: {item}")
                ctype, fname, fdim = ma.group(1), ma.group(2), ma.group(3).strip()
                sub_members.append(f"TrackedSmem1D<{ctype}, ({fdim})> {fname};")
                sub_inits.append(f"{fname}(a, 0)")
                size_terms.append(f"(sizeof({ctype}) * ({fdim}))")
                ipos = ssemi + 1

        max_expr = size_terms[0]
        for t in size_terms[1:]:
            max_expr = f"((size_t({max_expr}) > size_t({t})) ? size_t({max_expr}) : size_t({t}))"
        u_ty = f"_Union_{aid}"
        out.append(
            f"struct {u_ty} {{\n    "
            + "\n    ".join(sub_defs)
            + "\n    "
            + "\n    ".join(sub_members)
            + f"\n    explicit {u_ty}(ByteArena* a) : {', '.join(sub_inits)} {{}}\n"
            f"}} {vname}(cta->slot({aid}, \"{vname}\", int({max_expr})));"
        )
        aid += 1
        pos = semi + 1

    return "".join(out), aid


# =============================================================================
# Section 4: R2 256-Fiber Route+Compact Plan Live Harness (18 Algorithm G Cases)
# =============================================================================

R2_DRIVER_MAIN = r'''
struct RouteCase {
    const char* name;
    int n;
    int n_expert;
    int pattern; // 0=mixed, 1=all_same, 2=all_disjoint, 3=heavy_tail_ties, 4=exact_logit_ties, 5=floor_neg, 6=signed_zero, 7=cnt_1_to_8_spectrum
    uint32_t seed;
};

static uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

static void fill_router_logits(const RouteCase& rc, std::vector<float>& rl) {
    const int n = rc.n, E = rc.n_expert;
    rl.assign(static_cast<size_t>(n) * static_cast<size_t>(E), -5.0f);
    uint32_t rng = rc.seed;
    auto randf = [&]() -> float {
        return (float(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 3.0f;
    };
    if (rc.pattern == 0) {
        for (int t = 0; t < n; ++t) {
            for (int e = 0; e < E; ++e) rl[size_t(t) * size_t(E) + size_t(e)] = randf();
            for (int k = 0; k < 4 && k < E; ++k) {
                int hot = (k * 7 + (t % 2) * 3) % E;
                rl[size_t(t) * size_t(E) + size_t(hot)] = 6.0f + float(k) * 0.25f + 0.05f * float(t);
            }
        }
    } else if (rc.pattern == 1) {
        for (int t = 0; t < n; ++t) {
            for (int e = 0; e < E; ++e) rl[size_t(t) * size_t(E) + size_t(e)] = -10.0f - 0.01f * float(e);
            const int picks[8] = {200 % E, 13 % E, 97 % E, 255 % E, 42 % E, 128 % E, 5 % E, 177 % E};
            for (int k = 0; k < 8 && k < E; ++k) {
                rl[size_t(t) * size_t(E) + size_t(picks[(k + t) & 7])] = 12.0f - 0.3f * float(k);
            }
        }
    } else if (rc.pattern == 2) {
        for (int t = 0; t < n; ++t) {
            for (int e = 0; e < E; ++e) rl[size_t(t) * size_t(E) + size_t(e)] = -8.0f - 0.001f * float(e);
            for (int k = 0; k < 8 && (t * 8 + k) < E; ++k) {
                rl[size_t(t) * size_t(E) + size_t(t * 8 + k)] = 10.0f - 0.2f * float(k);
            }
        }
    } else if (rc.pattern == 3) {
        for (int t = 0; t < n; ++t) {
            for (int e = 0; e < E; ++e) rl[size_t(t) * size_t(E) + size_t(e)] = -20.0f - 0.001f * float(e);
        }
        int sets[8][8] = {
            {10, 11, 12, 50, 51, 52, 53, 90},
            {10, 11, 20, 21, 60, 61, 62, 90},
            {10, 11, 20, 21, 22, 70, 71, 90},
            {10, 11, 20, 22, 80, 81, 82, 90},
            {10, 11, 22, 30, 31, 83, 84, 90},
            {30, 31, 32, 85, 86, 87, 88, 90},
            {32, 33, 34, 91, 92, 93, 94, 90},
            {32, 33, 35, 95, 96, 97, 98, 90},
        };
        for (int t = 0; t < n; ++t) {
            for (int k = 0; k < 8; ++k) {
                int e = sets[t][k] % E;
                rl[size_t(t) * size_t(E) + size_t(e)] = 15.0f - float(k) * 0.5f;
            }
        }
    } else if (rc.pattern == 4) {
        for (int t = 0; t < n; ++t) {
            for (int e = 0; e < E; ++e) rl[size_t(t) * size_t(E) + size_t(e)] = -3.0f;
            const int eq_ids[12] = {0, 1, 31, 32, 33, 63, 64, 127, 128, 191, 223, 255};
            for (int id : eq_ids) {
                if (id < E) rl[size_t(t) * size_t(E) + size_t(id)] = 4.25f;
            }
            if (E > 70) rl[size_t(t) * size_t(E) + 70] = 5.0f;
        }
    } else if (rc.pattern == 5) {
        for (int t = 0; t < n; ++t) {
            for (int e = 0; e < E; ++e) rl[size_t(t) * size_t(E) + size_t(e)] = -1.0e30f;
            for (int k = 0; k < 8 && k < E; ++k) {
                rl[size_t(t) * size_t(E) + size_t((t * 3 + k * 5) % E)] = (k == 0) ? -1.0e20f : -1.0e29f;
            }
            if (t == 1) {
                for (int k = 0; k < 8 && k < E; ++k) {
                    rl[size_t(t) * size_t(E) + size_t((k * 11) % E)] = -500.0f - 100.0f * float(k);
                }
            }
        }
    } else if (rc.pattern == 6) {
        for (int t = 0; t < n; ++t) {
            for (int e = 0; e < E; ++e) {
                if (e % 4 == 0) rl[size_t(t) * size_t(E) + size_t(e)] = -0.0f;
                else if (e % 4 == 1) rl[size_t(t) * size_t(E) + size_t(e)] = +0.0f;
                else if (e % 4 == 2) rl[size_t(t) * size_t(E) + size_t(e)] = -1e-40f;
                else rl[size_t(t) * size_t(E) + size_t(e)] = -1000.0f + float(e);
            }
        }
    } else {
        // Pattern 7: Reverse-ordered full cnt spectrum {1, 2, 3, 4, 5, 6, 7, 8} across slots 0..7!
        // Expert 200+k appears in (k+1) tokens, placed at slot k of token 0 -> forces full reverse sort!
        for (int t = 0; t < n; ++t) {
            for (int e = 0; e < E; ++e) rl[size_t(t) * size_t(E) + size_t(e)] = -20.0f - 0.001f * float(e);
            for (int k = 0; k < 8; ++k) {
                int e = (t <= k) ? (200 + k) : (10 + t * 8 + k);
                rl[size_t(t) * size_t(E) + size_t(e % E)] = 15.0f - float(k) * 0.5f;
            }
        }
    }
}

static void check_plan_against_ref(const char* name, int n,
                                   const int32_t* ids_ref, const float* wts_ref,
                                   const int32_t* ids_got, const float* wts_got,
                                   const ImmaCompactDedupPlan& pl) {
    const int rr = n * 8;
    for (int i = 0; i < rr; ++i) {
        if (ids_got[i] != ids_ref[i]) {
            std::ostringstream os;
            os << "R2_IDS_MISMATCH[" << name << "] i=" << i << " got=" << ids_got[i] << " ref=" << ids_ref[i];
            throw std::runtime_error(os.str());
        }
        if (!eq_f32_bits(wts_got[i], wts_ref[i]) || !std::isfinite(wts_got[i])) {
            std::ostringstream os;
            os << "R2_WTS_0ULP_MISMATCH[" << name << "] i=" << i << " got=" << wts_got[i] << " ref=" << wts_ref[i];
            throw std::runtime_error(os.str());
        }
    }

    struct Entry { int orig_a; int32_t eid; int32_t cnt; uint64_t dst_pack; uint64_t tok_pack; };
    std::vector<Entry> gold;
    for (int a = 0; a < rr; ++a) {
        const int tok = a >> 3;
        const int slot = a & 7;
        const int32_t eid = ids_ref[a];
        if (eid < 0) continue;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (ids_ref[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            bool seen_prev = false;
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (ids_ref[idx] == eid) { seen_prev = true; break; }
            }
            if (seen_prev) continue;
            int cnt = 1;
            uint64_t dp = uint64_t(a);
            uint64_t tp = uint64_t(tok);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (ids_ref[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dp |= uint64_t(da) << (cnt * 8);
                        tp |= uint64_t(tn) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
            gold.push_back({a, eid, cnt, dp, tp});
        } else {
            gold.push_back({a, eid, 1, uint64_t(a), uint64_t(tok)});
        }
    }
    std::stable_sort(gold.begin(), gold.end(), [](const Entry& x, const Entry& y) {
        if (x.cnt != y.cnt) return x.cnt > y.cnt;
        return x.orig_a < y.orig_a;
    });

    const int U = int(gold.size());
    std::vector<int> dst_seen(static_cast<size_t>(rr), 0);

    // Check ALL 64 slots of ImmaCompactDedupPlan (including [rr..63] tail clearing!)
    for (int i = 0; i < 64; ++i) {
        if (i < U) {
            const auto& g = gold[static_cast<size_t>(i)];
            if (pl.eid[i] != g.eid || pl.cnt[i] != g.cnt ||
                pl.dst_pack[i] != g.dst_pack || pl.tok_pack[i] != g.tok_pack) {
                std::ostringstream os;
                os << "R2_PLAN_LPT_MISMATCH[" << name << "] slot=" << i
                   << " got(eid=" << pl.eid[i] << ",cnt=" << pl.cnt[i]
                   << ",dp=0x" << std::hex << pl.dst_pack[i] << ",tp=0x" << pl.tok_pack[i] << std::dec
                   << ") exp(eid=" << g.eid << ",cnt=" << g.cnt
                   << ",dp=0x" << std::hex << g.dst_pack << ",tp=0x" << g.tok_pack << std::dec << ")";
                throw std::runtime_error(os.str());
            }
            if (i > 0) require_s(pl.cnt[i - 1] >= pl.cnt[i], std::string("R2_NOT_DESCENDING:") + name);
            for (int c = 0; c < pl.cnt[i]; ++c) {
                const int d = int((pl.dst_pack[i] >> (c * 8)) & 0xFFu);
                const int tk = int((pl.tok_pack[i] >> (c * 8)) & 0xFFu);
                require_s(d >= 0 && d < rr, std::string("R2_DST_OOB:") + name);
                require_s(tk == (d >> 3), std::string("R2_TOK_MISMATCH:") + name);
                require_s(ids_ref[d] == pl.eid[i], std::string("R2_EID_MISMATCH:") + name);
                dst_seen[static_cast<size_t>(d)]++;
            }
        } else {
            if (pl.cnt[i] != 0 || pl.eid[i] != -1 || pl.dst_pack[i] != 0ULL || pl.tok_pack[i] != 0ULL) {
                std::ostringstream os;
                os << "R2_TAIL_SLOT_NOT_ZERO[" << name << "] slot=" << i
                   << " eid=" << pl.eid[i] << " cnt=" << pl.cnt[i]
                   << " dp=" << pl.dst_pack[i] << " tp=" << pl.tok_pack[i];
                throw std::runtime_error(os.str());
            }
        }
    }
    for (int d = 0; d < rr; ++d) {
        if (dst_seen[static_cast<size_t>(d)] != 1) {
            std::ostringstream os;
            os << "R2_BIJECTION_BROKEN[" << name << "] dst=" << d << " count=" << dst_seen[static_cast<size_t>(d)];
            throw std::runtime_error(os.str());
        }
    }
}

static void verify_route_case(const RouteCase& rc, int sched_seed, GuardedBuf* shared_plan = nullptr) {
    const int n = rc.n, E = rc.n_expert, rr = n * 8;
    std::vector<float> rl_v;
    fill_router_logits(rc, rl_v);

    GuardedBuf rl_g, ids_ref_g, wts_ref_g, ids_got_g, wts_got_g, local_plan_g;
    rl_g.alloc(rl_v.size() * sizeof(float));
    std::memcpy(rl_g.as<float>(), rl_v.data(), rl_v.size() * sizeof(float));
    ids_ref_g.alloc(static_cast<size_t>(rr) * sizeof(int32_t));
    wts_ref_g.alloc(static_cast<size_t>(rr) * sizeof(float));
    ids_got_g.alloc(static_cast<size_t>(rr) * sizeof(int32_t));
    wts_got_g.alloc(static_cast<size_t>(rr) * sizeof(float));
    GuardedBuf* plan_g = shared_plan;
    if (!plan_g) {
        local_plan_g.alloc(sizeof(ImmaCompactDedupPlan));
        std::memset(local_plan_g.as<uint8_t>(), 0xA5, sizeof(ImmaCompactDedupPlan));
        plan_g = &local_plan_g;
    }

    for (int tok = 0; tok < n; ++tok) {
        execute_cta_n(256, {unsigned(tok), 0, 0}, {unsigned(n), 1, 1}, [&]() {
            imma_u4_route_top8_batch_kernel(rl_g.as<float>(), E, ids_ref_g.as<int32_t>(), wts_ref_g.as<float>());
        }, sched_seed + tok);
    }

    execute_cta_n(256, {0, 0, 0}, {1, 1, 1}, [&]() {
        imma_u4_route_top8_and_compact_dedup_kernel(
            rl_g.as<float>(), E, n, ids_got_g.as<int32_t>(), wts_got_g.as<float>(), plan_g->as<ImmaCompactDedupPlan>());
    }, sched_seed);

    check_plan_against_ref(
        rc.name, n,
        ids_ref_g.as<int32_t>(), wts_ref_g.as<float>(),
        ids_got_g.as<int32_t>(), wts_got_g.as<float>(),
        *plan_g->as<ImmaCompactDedupPlan>());
}

int main() {
    static CtaRuntime rt;
    cta = &rt;
    const RouteCase cases[] = {
        {"r01_n3_e256_mixed",                3, 256, 0, 101u},
        {"r02_n4_e256_b4_typical",           4, 256, 0, 202u},
        {"r03_n4_e256_all_same_cnt4",        4, 256, 1, 303u},
        {"r04_n4_e256_all_disjoint",         4, 256, 2, 404u},
        {"r05_n5_e256_odd_rows",             5, 256, 0, 505u},
        {"r06_n7_e256_odd_rows",             7, 256, 0, 606u},
        {"r07_n8_e256_all_same_cnt8_multi",  8, 256, 1, 707u},
        {"r08_n8_e256_all_disjoint_u64",     8, 256, 2, 808u},
        {"r09_n8_e256_heavy_tail_lpt_ties",  8, 256, 3, 909u},
        {"r10_n4_e256_exact_logit_ties",     4, 256, 4, 1010u},
        {"r11_n8_e32_high_overlap",          8,  32, 0, 1111u},
        {"r12_n4_e8_minimal",                4,   8, 0, 1212u},
        {"r13_n3_e6_lt8_sentinel",           3,   6, 0, 1313u},
        {"r14_n4_e256_softmax_floor_denorm", 4, 256, 5, 1414u},
        {"r15_n8_e256_signed_zero_and_neg",  8, 256, 6, 1515u},
        {"r16_n8_e256_cnt_1_to_8_spectrum",  8, 256, 7, 1616u},
        {"r17_n4_e1_single_expert_sentinel", 4,   1, 0, 1717u},
    };
    int count = 0;
    for (const auto& c : cases) {
        verify_route_case(c, count);
        ++count;
    }
    // r18: Stateful reuse / idempotency across n=8 (64 active slots) -> n=3 (8 active slots) on SAME buffer!
    {
        GuardedBuf reused_plan;
        reused_plan.alloc(sizeof(ImmaCompactDedupPlan));
        std::memset(reused_plan.as<uint8_t>(), 0xFF, sizeof(ImmaCompactDedupPlan));
        verify_route_case({"r18a_fill_n8_u64", 8, 256, 2, 1818u}, 2, &reused_plan);
        verify_route_case({"r18b_shrink_n3_u8_same_plan", 3, 256, 1, 1819u}, 3, &reused_plan);
        ++count;
    }
    std::printf("R2_ROUTE_COMPACT_ALL_OK count=%d\n", count);
    return 0;
}
'''


def run_r2_route_compact_live(u4_src: str) -> Tuple[bool, str]:
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    helper = extract_function_def(dev, K_SORTABLE_HELPER, required=False)
    plan_s = extract_struct_def(dev, K_PLAN_STRUCT, required=False)
    leg_rt = extract_function_def(dev, LEGACY_ROUTE_BATCH, required=False)
    new_rt = extract_function_def(dev, K_ROUTE_COMPACT, required=False)
    if not (helper and plan_s and leg_rt and new_rt):
        missing = [n for n, v in (
            (K_SORTABLE_HELPER, helper), (K_PLAN_STRUCT, plan_s),
            (LEGACY_ROUTE_BATCH, leg_rt), (K_ROUTE_COMPACT, new_rt)
        ) if not v]
        return False, f"R2_MISSING_SYMBOLS:{missing}"

    h_rw = re.sub(r"\b(?:__device__|__forceinline__|__restrict__)\b", "", helper)
    leg_rw, aid = _rewrite_shared_block_generic(leg_rt, 0)
    new_rw, _ = _rewrite_shared_block_generic(new_rt, aid)
    cpp = FIBER_PRELUDE + "\n" + plan_s + "\n" + h_rw + "\n" + leg_rw + "\n" + new_rw + "\n" + R2_DRIVER_MAIN
    exe = compile_cached_cpp(cpp, "x12b2_r2_live")
    res = subprocess.run([str(exe)], text=True, capture_output=True)
    ok = (res.returncode == 0) and ("R2_ROUTE_COMPACT_ALL_OK count=18" in res.stdout)
    return ok, f"rc={res.returncode} out={res.stdout.strip()!r} err={res.stderr.strip()!r}"


# =============================================================================
# Section 5: R3 256-Fiber Consumers 0-SMEM/0-Barrier Early Exit + E2E 0-ULP
# =============================================================================

R3_DRIVER_MAIN = r'''
static uint32_t rng_u32(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
static float rng_f(uint32_t& s) { return (float(rng_u32(s) & 0xFFFFu) / 32768.0f - 1.0f) * 1.5f; }

static void pack_contig64_u4(const std::vector<uint8_t>& q4, int n_out, int n_in,
                             std::vector<uint8_t>& w_out, std::vector<uint32_t>& wsums) {
    require((n_out % 64) == 0 && (n_in % 128) == 0, "pack_contig64_u4 alignment");
    const int nb64 = n_out / 64;
    const int k128 = n_in / 128;
    w_out.assign(static_cast<size_t>(nb64) * static_cast<size_t>(k128) * 256u * 16u, 0u);
    wsums.assign(static_cast<size_t>(n_out), 0u);
    uint4* dst4 = reinterpret_cast<uint4*>(w_out.data());
    for (int b64 = 0; b64 < nb64; ++b64) {
        for (int r = 0; r < 64; ++r) {
            uint32_t s = 0u;
            for (int c = 0; c < n_in; ++c) s += q4[size_t(b64 * 64 + r) * size_t(n_in) + size_t(c)];
            wsums[static_cast<size_t>(b64 * 64 + r)] = s;
        }
        for (int kt = 0; kt < k128; ++kt) {
            for (int tid = 0; tid < 256; ++tid) {
                const int r = tid >> 2;
                const int k4 = tid & 3;
                const int row = b64 * 64 + r;
                uint32_t words[4] = {0, 0, 0, 0};
                for (int wi = 0; wi < 4; ++wi) {
                    const int col_lo = kt * 128 + wi * 32 + k4 * 4;
                    const int col_hi = col_lo + 16;
                    uint32_t wv = 0u;
                    for (int b = 0; b < 4; ++b) {
                        uint32_t lo = q4[size_t(row) * size_t(n_in) + size_t(col_lo + b)] & 15u;
                        uint32_t hi = q4[size_t(row) * size_t(n_in) + size_t(col_hi + b)] & 15u;
                        wv |= (lo | (hi << 4)) << (b * 8);
                    }
                    words[wi] = wv;
                }
                dst4[(size_t(b64) * size_t(k128) + size_t(kt)) * 256u + size_t(tid)] =
                    make_uint4(words[0], words[1], words[2], words[3]);
            }
        }
    }
}

struct E2eCase {
    const char* name;
    int R;
    int n;
    bool has_shared;
    bool split_proj;
    bool serial_tile;
    bool prequant_h;
    int pattern; // 0=mixed, 1=all_same_cnt_n, 2=heavy_tail, 3=cnt_1_to_8_spectrum
    float clamp_lim;
    bool null_one_expert;
    uint32_t seed;
};

static void verify_three_early_exit_guards() {
    // Prove strictly 0 barriers, 0 SMEM writes, 0 sel_raw mutations, and 0 PROT_NONE derefs
    // across all 3 early-exit paths: (1) plan->cnt[a] <= 0, (2) plan->eid[a] < 0, (3) d_slots_layer[eid] == nullptr.
    GuardedBuf poison0;
    poison0.alloc(0);

    ImmaCompactDedupPlan p_zero{};
    p_zero.cnt[0] = 0; p_zero.eid[0] = 0;
    ImmaCompactDedupPlan p_neg_cnt{};
    p_neg_cnt.cnt[0] = -3; p_neg_cnt.eid[0] = 0;
    ImmaCompactDedupPlan p_neg_eid{};
    p_neg_eid.cnt[0] = 2; p_neg_eid.eid[0] = -1;
    ImmaCompactDedupPlan p_null_slot{};
    p_null_slot.cnt[0] = 4; p_null_slot.eid[0] = 5;
    const void* slots_null[32] = {}; // all nullptr

    auto check_zero = [](const CtaStats& st, const char* lbl) {
        require_s(st.barriers == 0, std::string("EARLY_EXIT_BARRIER:") + lbl);
        require_s(st.smem_writes == 0, std::string("EARLY_EXIT_SMEM_WRITE:") + lbl);
        require_s(st.sel_untouched, std::string("EARLY_EXIT_SEL_MUTATED:") + lbl);
    };

    const ImmaCompactDedupPlan* bad_plans[3] = {&p_zero, &p_neg_cnt, &p_neg_eid};
    const char* bad_names[3] = {"cnt_zero", "cnt_neg", "eid_neg"};
    for (int i = 0; i < 3; ++i) {
        check_zero(execute_cta_n(256, {0, 0, 0}, {16, 32, 1}, [&]() {
            imma_u4_moe_decode_gu_sk2_plan_subr2_rN_256_kernel<4, false, true>(
                poison0.as<const void* const>(), bad_plans[i],
                poison0.as<uint32_t>(), poison0.as<float>(), poison0.as<uint32_t>(), poison0.as<float>(),
                0, 0, 0, 0, 4, 32, 3.0f,
                poison0.as<uint8_t>(), 0, 0, poison0.as<uint8_t>(), 0, 0, poison0.as<float>(), 0.0f, 1.0f, 1.0f);
        }, i), bad_names[i]);
        check_zero(execute_cta_n(256, {0, 0, 0}, {2, 64, 1}, [&]() {
            imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel<8, false, true, true>(
                poison0.as<const void* const>(), bad_plans[i], poison0.as<float>(), poison0.as<float>(),
                0, 0, 0, 256, 8, 64,
                poison0.as<uint8_t>(), 0, 0, poison0.as<float>(), poison0.as<float>(), 1.0f,
                poison0.as<uint32_t>(), poison0.as<float>(), poison0.as<uint32_t>());
        }, i + 1), bad_names[i]);
    }
    // Null expert slot guard (valid slots_null, all other data/weight pointers are PROT_NONE!)
    check_zero(execute_cta_n(256, {0, 2, 0}, {16, 34, 1}, [&]() {
        imma_u4_moe_decode_gu_sk2_plan_subr2_rN_256_kernel<4, true, false>(
            slots_null, &p_null_slot,
            poison0.as<uint32_t>(), poison0.as<float>(), poison0.as<uint32_t>(), poison0.as<float>(),
            0, 0, 0, 0, 4, 32, 3.0f,
            poison0.as<uint8_t>(), 0, 0, poison0.as<uint8_t>(), 0, 0, poison0.as<float>(), 0.0f, 1.0f, 1.0f);
    }, 3), "gu_null_exp_slot");
    check_zero(execute_cta_n(256, {0, 4, 0}, {2, 68, 1}, [&]() {
        imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel<8, true, false, false>(
            slots_null, &p_null_slot, poison0.as<float>(), poison0.as<float>(),
            0, 0, 0, 256, 8, 64,
            poison0.as<uint8_t>(), 0, 0, poison0.as<float>(), poison0.as<float>(), 1.0f,
            poison0.as<uint32_t>(), poison0.as<float>(), poison0.as<uint32_t>());
    }, 4), "down_null_exp_slot");
}

template <int R, bool HAS_SHARED, bool SPLIT_PROJ, bool SERIAL_TILE, bool PREQUANT_H>
static void run_e2e_impl(const E2eCase& tc) {
    constexpr int kNEmbd = 256;
    constexpr int kGuIn = 2048;
    constexpr int kNFF = 512;
    const int n = tc.n;
    const int rr = n * 8;
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const int y_lpt = rr + sh_slots;
    const int E = 32;
    uint32_t rng = tc.seed;

    std::vector<float> rl(static_cast<size_t>(n) * static_cast<size_t>(E), -8.0f);
    if (tc.pattern == 1) {
        const int picks[8] = {3, 7, 11, 15, 19, 23, 27, 31};
        for (int t = 0; t < n; ++t) {
            for (int k = 0; k < 8; ++k) rl[size_t(t) * size_t(E) + size_t(picks[(k + t) & 7])] = 10.0f - 0.3f * float(k);
        }
    } else if (tc.pattern == 2) {
        for (int t = 0; t < n; ++t) {
            for (int e = 0; e < E; ++e) rl[size_t(t) * size_t(E) + size_t(e)] = rng_f(rng);
            for (int k = 0; k < 5; ++k) rl[size_t(t) * size_t(E) + size_t((k * 3) % E)] = 8.0f - 0.4f * float(k);
        }
    } else if (tc.pattern == 3) {
        // Odd+even full cnt spectrum {1..n} (exercises odd cnt=3,5,7 multi-chunk + cnt=8!)
        for (int t = 0; t < n; ++t) {
            for (int e = 0; e < E; ++e) rl[size_t(t) * size_t(E) + size_t(e)] = -20.0f - 0.001f * float(e);
            for (int k = 0; k < 8; ++k) {
                int e = (t <= k) ? (24 + k) : ((t * 3 + k) % 24);
                rl[size_t(t) * size_t(E) + size_t(e)] = 12.0f - float(k) * 0.4f;
            }
        }
    } else {
        for (int t = 0; t < n; ++t) {
            for (int e = 0; e < E; ++e) rl[size_t(t) * size_t(E) + size_t(e)] = rng_f(rng);
        }
    }

    std::vector<int32_t> d_ids_ref(static_cast<size_t>(rr), -1), d_ids_got(static_cast<size_t>(rr), -1);
    std::vector<float> d_wts_ref(static_cast<size_t>(rr), 0.0f), d_wts_got(static_cast<size_t>(rr), 0.0f);
    ImmaCompactDedupPlan plan{};
    std::memset(&plan, 0x5A, sizeof(plan));

    for (int t = 0; t < n; ++t) {
        execute_cta_n(256, {unsigned(t), 0, 0}, {unsigned(n), 1, 1}, [&]() {
            imma_u4_route_top8_batch_kernel(rl.data(), E, d_ids_ref.data(), d_wts_ref.data());
        }, int(tc.seed) + t);
    }
    execute_cta_n(256, {0, 0, 0}, {1, 1, 1}, [&]() {
        imma_u4_route_top8_and_compact_dedup_kernel(rl.data(), E, n, d_ids_got.data(), d_wts_got.data(), &plan);
    }, int(tc.seed));
    require_s(d_ids_ref == d_ids_got, std::string("R3_IDS_MISMATCH:") + tc.name);

    constexpr int kNumSlabs = 4;
    std::vector<std::vector<uint8_t>> slabs(static_cast<size_t>(kNumSlabs));
    size_t gate_off = 0, up_off = 0, gu_sc_off = 0, gu_su_off = 0, down_off = 0, d_sc_off = 0, d_su_off = 0;
    for (int s = 0; s < kNumSlabs; ++s) {
        std::vector<uint8_t> g_q(static_cast<size_t>(kNFF) * kGuIn), u_q(static_cast<size_t>(kNFF) * kGuIn), d_q(static_cast<size_t>(kNEmbd) * kNFF);
        for (auto& v : g_q) v = uint8_t(rng_u32(rng) & 15u);
        for (auto& v : u_q) v = uint8_t(rng_u32(rng) & 15u);
        for (auto& v : d_q) v = uint8_t(rng_u32(rng) & 15u);
        std::vector<uint8_t> gw, uw, dw;
        std::vector<uint32_t> gsu, usu, dsu;
        pack_contig64_u4(g_q, kNFF, kGuIn, gw, gsu);
        pack_contig64_u4(u_q, kNFF, kGuIn, uw, usu);
        pack_contig64_u4(d_q, kNEmbd, kNFF, dw, dsu);
        std::vector<float> gsc(static_cast<size_t>(kNFF)), usc(static_cast<size_t>(kNFF)), dsc(static_cast<size_t>(kNEmbd));
        for (int i = 0; i < kNFF; ++i) { gsc[static_cast<size_t>(i)] = 0.01f + 0.02f * std::fabs(rng_f(rng)); usc[static_cast<size_t>(i)] = 0.01f + 0.02f * std::fabs(rng_f(rng)); }
        for (int i = 0; i < kNEmbd; ++i) dsc[static_cast<size_t>(i)] = 0.01f + 0.03f * std::fabs(rng_f(rng));

        gate_off = 0;
        gu_sc_off = gw.size();
        gu_su_off = gu_sc_off + gsc.size() * sizeof(float);
        const size_t block_gu = gu_su_off + gsu.size() * sizeof(uint32_t);
        up_off = block_gu;
        down_off = up_off + block_gu;
        d_sc_off = dw.size();
        d_su_off = d_sc_off + dsc.size() * sizeof(float);
        const size_t total_b = down_off + d_su_off + dsu.size() * sizeof(uint32_t);
        slabs[static_cast<size_t>(s)].assign(total_b, 0u);
        uint8_t* p = slabs[static_cast<size_t>(s)].data();
        std::memcpy(p + gate_off, gw.data(), gw.size());
        std::memcpy(p + gate_off + gu_sc_off, gsc.data(), gsc.size() * sizeof(float));
        std::memcpy(p + gate_off + gu_su_off, gsu.data(), gsu.size() * sizeof(uint32_t));
        std::memcpy(p + up_off, uw.data(), uw.size());
        std::memcpy(p + up_off + gu_sc_off, usc.data(), usc.size() * sizeof(float));
        std::memcpy(p + up_off + gu_su_off, usu.data(), usu.size() * sizeof(uint32_t));
        std::memcpy(p + down_off, dw.data(), dw.size());
        std::memcpy(p + down_off + d_sc_off, dsc.data(), dsc.size() * sizeof(float));
        std::memcpy(p + down_off + d_su_off, dsu.data(), dsu.size() * sizeof(uint32_t));
    }
    std::vector<const void*> slots_layer(static_cast<size_t>(E), nullptr);
    for (int e = 0; e < E; ++e) slots_layer[static_cast<size_t>(e)] = slabs[static_cast<size_t>(e % kNumSlabs)].data();
    if (tc.null_one_expert && plan.eid[0] >= 0) {
        slots_layer[static_cast<size_t>(plan.eid[0])] = nullptr;
    }

    const uint8_t* sh_g = slabs[0].data() + gate_off;
    const uint8_t* sh_u = slabs[0].data() + up_off;
    const uint8_t* sh_d = slabs[0].data() + down_off;

    // Place activations and outputs in PROT_NONE-tailed GuardedBufs to catch ANY 1-byte OOB access on odd n!
    GuardedBuf x_u32_g, x_sc_g, x_su_g, h_ref_g, h_got_g, sh_h_ref_g, sh_h_got_g, d_ref_g, d_got_g, sh_d_ref_g, sh_d_got_g;
    x_u32_g.alloc(static_cast<size_t>(n) * 512u * sizeof(uint32_t));
    x_sc_g.alloc(static_cast<size_t>(n) * sizeof(float));
    x_su_g.alloc(static_cast<size_t>(n) * sizeof(uint32_t));
    for (int t = 0; t < n; ++t) {
        x_sc_g.as<float>()[t] = 0.02f + 0.02f * std::fabs(rng_f(rng));
        uint32_t s = 0u;
        for (int w = 0; w < 512; ++w) {
            uint32_t b0 = 1u + (rng_u32(rng) % 254u);
            uint32_t b1 = 1u + (rng_u32(rng) % 254u);
            uint32_t b2 = 1u + (rng_u32(rng) % 254u);
            uint32_t b3 = 1u + (rng_u32(rng) % 254u);
            x_u32_g.as<uint32_t>()[size_t(t) * 512u + size_t(w)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            s += b0 + b1 + b2 + b3;
        }
        x_su_g.as<uint32_t>()[t] = s;
    }

    const size_t h_cnt = static_cast<size_t>(rr) * kNFF;
    const size_t sh_h_cnt = static_cast<size_t>(n) * kNFF;
    const size_t d_cnt = static_cast<size_t>(rr) * kNEmbd;
    const size_t sh_d_cnt = static_cast<size_t>(n) * kNEmbd;
    h_ref_g.alloc(h_cnt * sizeof(float)); h_got_g.alloc(h_cnt * sizeof(float));
    sh_h_ref_g.alloc(sh_h_cnt * sizeof(float)); sh_h_got_g.alloc(sh_h_cnt * sizeof(float));
    d_ref_g.alloc(d_cnt * sizeof(float)); d_got_g.alloc(d_cnt * sizeof(float));
    sh_d_ref_g.alloc(sh_d_cnt * sizeof(float)); sh_d_got_g.alloc(sh_d_cnt * sizeof(float));
    std::fill_n(h_ref_g.as<float>(), h_cnt, -77.0f); std::fill_n(h_got_g.as<float>(), h_cnt, -77.0f);
    std::fill_n(sh_h_ref_g.as<float>(), sh_h_cnt, -88.0f); std::fill_n(sh_h_got_g.as<float>(), sh_h_cnt, -88.0f);
    std::fill_n(d_ref_g.as<float>(), d_cnt, -55.0f); std::fill_n(d_got_g.as<float>(), d_cnt, -55.0f);
    std::fill_n(sh_d_ref_g.as<float>(), sh_d_cnt, -66.0f); std::fill_n(sh_d_got_g.as<float>(), sh_d_cnt, -66.0f);

    GuardedBuf poison0;
    poison0.alloc(0);
    int empty_ctas_tested_gu = 0;
    int empty_ctas_tested_dn = 0;

    // 1. Launch GU (all 16 bx x all y_lpt CTAs!)
    for (int bx = 0; bx < 16; ++bx) {
        for (int by = 0; by < y_lpt; ++by) {
            execute_cta_n(256, {unsigned(bx), unsigned(by), 0}, {16u, unsigned(y_lpt), 1u}, [&]() {
                imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, HAS_SHARED, SPLIT_PROJ>(
                    slots_layer.data(), d_ids_ref.data(),
                    x_u32_g.as<uint32_t>(), x_sc_g.as<float>(), x_su_g.as<uint32_t>(), h_ref_g.as<float>(),
                    gate_off, up_off, gu_sc_off, gu_su_off, n, rr, tc.clamp_lim,
                    HAS_SHARED ? sh_g : nullptr, gu_sc_off, gu_su_off,
                    HAS_SHARED ? sh_u : nullptr, gu_sc_off, gu_su_off,
                    HAS_SHARED ? sh_h_ref_g.as<float>() : nullptr, tc.clamp_lim, 0.9f, 1.1f);
            }, int(tc.seed) + bx + by);

            const bool is_sh = HAS_SHARED && (by < sh_slots);
            const int a = by - sh_slots;
            const bool is_empty_slot = (!is_sh) && (plan.cnt[a] <= 0);
            if (is_empty_slot) {
                CtaStats st = execute_cta_n(256, {unsigned(bx), unsigned(by), 0}, {16u, unsigned(y_lpt), 1u}, [&]() {
                    imma_u4_moe_decode_gu_sk2_plan_subr2_rN_256_kernel<R, HAS_SHARED, SPLIT_PROJ>(
                        poison0.as<const void* const>(), &plan,
                        poison0.as<uint32_t>(), poison0.as<float>(), poison0.as<uint32_t>(), poison0.as<float>(),
                        gate_off, up_off, gu_sc_off, gu_su_off, n, rr, tc.clamp_lim,
                        poison0.as<uint8_t>(), gu_sc_off, gu_su_off,
                        poison0.as<uint8_t>(), gu_sc_off, gu_su_off,
                        poison0.as<float>(), tc.clamp_lim, 0.9f, 1.1f);
                }, int(tc.seed) + bx + by);
                require_s(st.barriers == 0, std::string("R3_GU_EMPTY_CTA_NONZERO_BARRIERS:") + tc.name);
                require_s(st.smem_writes == 0, std::string("R3_GU_EMPTY_CTA_NONZERO_SMEM_WRITES:") + tc.name);
                require_s(st.sel_untouched, std::string("R3_GU_EMPTY_CTA_SEL_MUTATED:") + tc.name);
                ++empty_ctas_tested_gu;
            } else {
                execute_cta_n(256, {unsigned(bx), unsigned(by), 0}, {16u, unsigned(y_lpt), 1u}, [&]() {
                    imma_u4_moe_decode_gu_sk2_plan_subr2_rN_256_kernel<R, HAS_SHARED, SPLIT_PROJ>(
                        slots_layer.data(), &plan,
                        x_u32_g.as<uint32_t>(), x_sc_g.as<float>(), x_su_g.as<uint32_t>(), h_got_g.as<float>(),
                        gate_off, up_off, gu_sc_off, gu_su_off, n, rr, tc.clamp_lim,
                        HAS_SHARED ? sh_g : nullptr, gu_sc_off, gu_su_off,
                        HAS_SHARED ? sh_u : nullptr, gu_sc_off, gu_su_off,
                        HAS_SHARED ? sh_h_got_g.as<float>() : nullptr, tc.clamp_lim, 0.9f, 1.1f);
                }, int(tc.seed) + bx + by);
            }
        }
    }
    for (size_t i = 0; i < h_cnt; ++i) {
        if (!eq_f32_bits(h_got_g.as<float>()[i], h_ref_g.as<float>()[i])) {
            std::ostringstream os;
            os << "R3_GU_H_0ULP_MISMATCH[" << tc.name << "] idx=" << i
               << " got=" << h_got_g.as<float>()[i] << " ref=" << h_ref_g.as<float>()[i];
            throw std::runtime_error(os.str());
        }
    }
    if (HAS_SHARED) {
        for (size_t i = 0; i < sh_h_cnt; ++i) {
            require_s(eq_f32_bits(sh_h_got_g.as<float>()[i], sh_h_ref_g.as<float>()[i]),
                      std::string("R3_GU_SH_H_0ULP_MISMATCH:") + tc.name);
        }
    }

    // 2. Optional prequant_h512 (also GuardedBuf!)
    const int tot_h = rr + (HAS_SHARED ? n : 0);
    GuardedBuf h_u32_g, h_sc_g, h_su_g;
    if constexpr (PREQUANT_H) {
        h_u32_g.alloc(static_cast<size_t>(tot_h) * 128u * sizeof(uint32_t));
        h_sc_g.alloc(static_cast<size_t>(tot_h) * sizeof(float));
        h_su_g.alloc(static_cast<size_t>(tot_h) * sizeof(uint32_t));
        for (int b = 0; b < tot_h; ++b) {
            execute_cta_n(128, {unsigned(b), 0, 0}, {unsigned(tot_h), 1, 1}, [&]() {
                imma_u4_quant_h512_batch_kernel(
                    h_got_g.as<float>(), HAS_SHARED ? sh_h_got_g.as<float>() : nullptr, rr, HAS_SHARED ? n : 0,
                    h_u32_g.as<uint32_t>(), h_sc_g.as<float>(), h_su_g.as<uint32_t>());
            }, int(tc.seed) + b);
        }
    }

    // 3. Launch DOWN (all kNEmbd/128 == 2 bx x all y_lpt CTAs)
    const int n_bx = kNEmbd / 128;
    for (int bx = 0; bx < n_bx; ++bx) {
        for (int by = 0; by < y_lpt; ++by) {
            execute_cta_n(256, {unsigned(bx), unsigned(by), 0}, {unsigned(n_bx), unsigned(y_lpt), 1u}, [&]() {
                imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, HAS_SHARED, SERIAL_TILE, PREQUANT_H>(
                    slots_layer.data(), d_ids_ref.data(), h_ref_g.as<float>(), d_ref_g.as<float>(),
                    down_off, d_sc_off, d_su_off, kNEmbd, n, rr,
                    HAS_SHARED ? sh_d : nullptr, d_sc_off, d_su_off,
                    HAS_SHARED ? sh_h_ref_g.as<float>() : nullptr, HAS_SHARED ? sh_d_ref_g.as<float>() : nullptr, 0.85f,
                    PREQUANT_H ? h_u32_g.as<uint32_t>() : nullptr,
                    PREQUANT_H ? h_sc_g.as<float>() : nullptr,
                    PREQUANT_H ? h_su_g.as<uint32_t>() : nullptr);
            }, int(tc.seed) + bx * 17 + by);

            const bool is_sh = HAS_SHARED && (by < sh_slots);
            const int a = by - sh_slots;
            const bool is_empty_slot = (!is_sh) && (plan.cnt[a] <= 0);
            if (is_empty_slot) {
                CtaStats st = execute_cta_n(256, {unsigned(bx), unsigned(by), 0}, {unsigned(n_bx), unsigned(y_lpt), 1u}, [&]() {
                    imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel<R, HAS_SHARED, SERIAL_TILE, PREQUANT_H>(
                        poison0.as<const void* const>(), &plan, poison0.as<float>(), poison0.as<float>(),
                        down_off, d_sc_off, d_su_off, kNEmbd, n, rr,
                        poison0.as<uint8_t>(), d_sc_off, d_su_off,
                        poison0.as<float>(), poison0.as<float>(), 0.85f,
                        poison0.as<uint32_t>(), poison0.as<float>(), poison0.as<uint32_t>());
                }, int(tc.seed) + bx * 17 + by);
                require_s(st.barriers == 0, std::string("R3_DOWN_EMPTY_CTA_NONZERO_BARRIERS:") + tc.name);
                require_s(st.smem_writes == 0, std::string("R3_DOWN_EMPTY_CTA_NONZERO_SMEM_WRITES:") + tc.name);
                require_s(st.sel_untouched, std::string("R3_DOWN_EMPTY_CTA_SEL_MUTATED:") + tc.name);
                ++empty_ctas_tested_dn;
            } else {
                execute_cta_n(256, {unsigned(bx), unsigned(by), 0}, {unsigned(n_bx), unsigned(y_lpt), 1u}, [&]() {
                    imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel<R, HAS_SHARED, SERIAL_TILE, PREQUANT_H>(
                        slots_layer.data(), &plan, h_got_g.as<float>(), d_got_g.as<float>(),
                        down_off, d_sc_off, d_su_off, kNEmbd, n, rr,
                        HAS_SHARED ? sh_d : nullptr, d_sc_off, d_su_off,
                        HAS_SHARED ? sh_h_got_g.as<float>() : nullptr, HAS_SHARED ? sh_d_got_g.as<float>() : nullptr, 0.85f,
                        PREQUANT_H ? h_u32_g.as<uint32_t>() : nullptr,
                        PREQUANT_H ? h_sc_g.as<float>() : nullptr,
                        PREQUANT_H ? h_su_g.as<uint32_t>() : nullptr);
                }, int(tc.seed) + bx * 17 + by);
            }
        }
    }

    for (size_t i = 0; i < d_cnt; ++i) {
        if (!eq_f32_bits(d_got_g.as<float>()[i], d_ref_g.as<float>()[i])) {
            std::ostringstream os;
            os << "R3_DOWN_D_0ULP_MISMATCH[" << tc.name << "] idx=" << i
               << " got=" << d_got_g.as<float>()[i] << " ref=" << d_ref_g.as<float>()[i];
            throw std::runtime_error(os.str());
        }
    }
    if (HAS_SHARED) {
        for (size_t i = 0; i < sh_d_cnt; ++i) {
            require_s(eq_f32_bits(sh_d_got_g.as<float>()[i], sh_d_ref_g.as<float>()[i]),
                      std::string("R3_DOWN_SH_D_0ULP_MISMATCH:") + tc.name);
        }
    }
    if (tc.pattern == 1) {
        require_s(empty_ctas_tested_gu > 0 && empty_ctas_tested_dn > 0, std::string("R3_NO_EMPTY_CTA_TESTED:") + tc.name);
    }
}

int main() {
    static CtaRuntime rt;
    cta = &rt;
    verify_three_early_exit_guards();
    // 12 Algorithm G witnesses covering R={4,8} x HAS_SHARED x SPLIT_PROJ x SERIAL_TILE x PREQUANT_H x odd n x odd cnt x cnt=8 x null_expert!
    run_e2e_impl<4, true,  true,  true,  true >({"e01_r4_n4_sh_split_ser_preq",    4, 4, true,  true,  true,  true,  0, 3.0f, false, 11u});
    run_e2e_impl<4, true,  false, false, false>({"e02_r4_n3_odd_sh_inter_nopreq",  4, 3, true,  false, false, false, 2, 0.0f, false, 22u});
    run_e2e_impl<4, false, true,  true,  false>({"e03_r4_n4_nosh_all_same_cnt4",   4, 4, false, true,  true,  false, 1, 2.5f, false, 33u});
    run_e2e_impl<4, true,  true,  false, true >({"e04_r4_n4_null_expert_early",    4, 4, true,  true,  false, true,  2, 3.5f, true,  44u});
    run_e2e_impl<4, true,  false, true,  true >({"e05_r4_n3_odd_cnt_spectrum",     4, 3, true,  false, true,  true,  3, 2.0f, false, 45u});
    run_e2e_impl<8, true,  true,  true,  true >({"e06_r8_n8_cnt8_multistep_preq",  8, 8, true,  true,  true,  true,  1, 3.0f, false, 55u});
    run_e2e_impl<8, true,  false, true,  false>({"e07_r8_n5_odd_sh_nopreq",        8, 5, true,  false, true,  false, 2, 0.0f, false, 66u});
    run_e2e_impl<8, true,  true,  false, true >({"e08_r8_n7_odd_sh_preq",          8, 7, true,  true,  false, true,  0, 4.0f, false, 77u});
    run_e2e_impl<8, false, false, false, true >({"e09_r8_n8_nosh_cnt8_all_same",   8, 8, false, false, false, true,  1, 2.0f, false, 88u});
    run_e2e_impl<8, true,  true,  true,  false>({"e10_r8_n8_heavy_tail_nopreq",    8, 8, true,  true,  true,  false, 2, 3.0f, false, 99u});
    run_e2e_impl<8, true,  true,  true,  true >({"e11_r8_n6_null_expert_preq",     8, 6, true,  true,  true,  true,  1, 2.25f, true, 111u});
    run_e2e_impl<8, true,  false, true,  true >({"e12_r8_n8_cnt_1_to_8_spectrum",  8, 8, true,  false, true,  true,  3, 3.0f, false, 122u});
    std::printf("R3_E2E_PLAN_CONSUMERS_ALL_OK count=12\n");
    return 0;
}
'''


def run_r3_consumers_and_e2e_live(u4_src: str) -> Tuple[bool, str]:
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    helper = extract_function_def(dev, K_SORTABLE_HELPER, required=False)
    plan_s = extract_struct_def(dev, K_PLAN_STRUCT, required=False)
    leg_rt = extract_function_def(dev, LEGACY_ROUTE_BATCH, required=False)
    new_rt = extract_function_def(dev, K_ROUTE_COMPACT, required=False)
    leg_gu = extract_function_def(dev, LEGACY_GU_SUBR2, required=False)
    leg_dn = extract_function_def(dev, LEGACY_DOWN_SUBR2, required=False)
    new_gu = extract_function_def(dev, K_GU_PLAN, required=False)
    new_dn = extract_function_def(dev, K_DOWN_PLAN, required=False)
    q_h512 = extract_function_def(dev, LEGACY_QUANT_H512, required=False, param_substr="int rr")

    needed = (
        (K_SORTABLE_HELPER, helper), (K_PLAN_STRUCT, plan_s),
        (LEGACY_ROUTE_BATCH, leg_rt), (K_ROUTE_COMPACT, new_rt),
        (LEGACY_GU_SUBR2, leg_gu), (LEGACY_DOWN_SUBR2, leg_dn),
        (K_GU_PLAN, new_gu), (K_DOWN_PLAN, new_dn), (LEGACY_QUANT_H512, q_h512),
    )
    missing = [n for n, v in needed if not v]
    if missing:
        return False, f"R3_MISSING_SYMBOLS:{missing}"

    h_rw = re.sub(r"\b(?:__device__|__forceinline__|__restrict__)\b", "", helper)
    parts: List[str] = [FIBER_PRELUDE, plan_s, h_rw]
    aid = 0
    for fn in (leg_rt, new_rt, leg_gu, leg_dn, new_gu, new_dn, q_h512):
        rw, aid = _rewrite_shared_block_generic(fn, aid)
        parts.append(rw)
    parts.append(R3_DRIVER_MAIN)
    cpp = "\n".join(parts)
    exe = compile_cached_cpp(cpp, "x12b2_r3_live")
    res = subprocess.run([str(exe)], text=True, capture_output=True)
    ok = (res.returncode == 0) and ("R3_E2E_PLAN_CONSUMERS_ALL_OK count=12" in res.stdout)
    return ok, f"rc={res.returncode} out={res.stdout.strip()!r} err={res.stderr.strip()!r}"


# =============================================================================
# Section 6: R4 Dispatcher CCT Matrix (26 Rows incl. 4 Layouts & Asymmetric Shared)
# =============================================================================

def _rewrite_launches_to_recorder(fn_src: str) -> str:
    """Replace `kernel<T><<<grid, block, shmem, st>>>(args)` with `record_launch("kernel", ..., args)`."""
    out: List[str] = []
    pos = 0
    pat = re.compile(r"\b([A-Za-z_]\w*)\s*(?:<([^>]+)>)?\s*<<<")
    while True:
        m = pat.search(fn_src, pos)
        if not m:
            out.append(fn_src[pos:])
            break
        out.append(fn_src[pos : m.start()])
        kname = m.group(1)
        targs = (m.group(2) or "").strip()
        cfg_end = fn_src.find(">>>", m.end())
        if cfg_end < 0:
            raise AssertionError(f"Unclosed <<< for {kname}")
        cfg = fn_src[m.end() : cfg_end]
        p_open = fn_src.find("(", cfg_end + 3)
        p_close = find_matching_delim(fn_src, p_open, "(", ")")
        call_args = fn_src[p_open + 1 : p_close]
        cfg_parts: List[str] = []
        depth = 0
        start = 0
        for idx, ch in enumerate(cfg):
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            elif ch == "," and depth == 0:
                cfg_parts.append(cfg[start:idx].strip())
                start = idx + 1
        cfg_parts.append(cfg[start:].strip())
        grid_expr = cfg_parts[0]
        blk_expr = cfg_parts[1] if len(cfg_parts) > 1 else "256"
        # Convert template boolean expression variables to runtime string via helper
        tparts = [p.strip() for p in targs.split(",")] if targs else []
        tvec = ", ".join(f'int({p})' for p in tparts)
        out.append(f'record_launch("{kname}", std::vector<int>{{{tvec}}}, dim3({grid_expr}), dim3({blk_expr}), {call_args})')
        pos = p_close + 1
    return "".join(out)


R4_DISPATCH_MAIN = r'''
struct CctRow {
    const char* name;
    int R;
    int n;
    int rr;
    bool compact_on;
    bool per32_on;
    bool legacy_r64_on;
    bool subr2_on;
    bool preq_on;
    unsigned layout;
    bool dev_ok;
    bool scratch_ok;
    bool has_inline_route;
    bool do_inline_route;
    int n_expert;
    bool gu_only;
    int n_embd;
    int n_ff;
    bool append_sh;
    bool sh_ptr_valid;
    bool run_sh_gu;
    bool expect_ok;
};

int main() {
    const CctRow rows[] = {
        // Positive cases: R={4,8} x layout={0,1,2,3} x preq={0,1} x shared symmetric/asymmetric/off
        {"c01_r4_n4_sh_lay3_preq",       4, 4, 32, true,  false, false, true,  true,  3u, true,  true,  true,  true,  256, false, 2048, 512, true,  true,  true,  true },
        {"c02_r4_n3_odd_sh_lay0_nopreq", 4, 3, 24, true,  false, false, true,  false, 0u, true,  true,  true,  true,  256, false, 2048, 512, true,  true,  true,  true },
        {"c03_r4_n4_nosh_lay1_preq",     4, 4, 32, true,  false, false, true,  true,  1u, true,  true,  true,  true,  128, false, 2048, 512, false, false, false, true },
        {"c04_r8_n8_sh_lay3_preq",       8, 8, 64, true,  false, false, true,  true,  3u, true,  true,  true,  true,  256, false, 2048, 512, true,  true,  true,  true },
        {"c05_r8_n5_odd_sh_lay2_nopreq", 8, 5, 40, true,  false, false, true,  false, 2u, true,  true,  true,  true,  256, false, 2048, 512, true,  true,  true,  true },
        {"c06_r8_n7_nosh_lay0_preq",     8, 7, 56, true,  false, false, true,  true,  0u, true,  true,  true,  true,  256, false, 2048, 512, false, false, false, true },
        {"c07_r8_n8_asym_sh_gu0_dn1",    8, 8, 64, true,  false, false, true,  true,  3u, true,  true,  true,  true,  256, false, 2048, 512, true,  true,  false, true },
        {"c08_r4_n4_embd256_lay2_preq",  4, 4, 32, true,  false, false, true,  true,  2u, true,  true,  true,  true,    8, false,  256, 512, true,  true,  true,  true },
        // Fail-closed rejections (MUST return false with strictly 0 kernel launches!)
        {"c09_env_off",                  4, 4, 32, false, false, false, true,  true,  3u, true,  true,  true,  true,  256, false, 2048, 512, true,  true,  true,  false},
        {"c10_per32_mutex",              4, 4, 32, true,  true,  false, true,  true,  3u, true,  true,  true,  true,  256, false, 2048, 512, true,  true,  true,  false},
        {"c11_legacy_r64_mutex",         4, 4, 32, true,  false, true,  true,  true,  3u, true,  true,  true,  true,  256, false, 2048, 512, true,  true,  true,  false},
        {"c12_subr2_off_mutex",          8, 8, 64, true,  false, false, false, true,  3u, true,  true,  true,  true,  256, false, 2048, 512, true,  true,  true,  false},
        {"c13_null_scratch_graph",       4, 4, 32, true,  false, false, true,  true,  3u, true,  false, true,  true,  256, false, 2048, 512, true,  true,  true,  false},
        {"c14_cuda_get_device_fail",     4, 4, 32, true,  false, false, true,  true,  3u, false, true,  true,  true,  256, false, 2048, 512, true,  true,  true,  false},
        {"c15_n2_rejected",              4, 2, 16, true,  false, false, true,  true,  3u, true,  true,  true,  true,  256, false, 2048, 512, true,  true,  true,  false},
        {"c16_n5_gt_r4_rejected",        4, 5, 40, true,  false, false, true,  true,  3u, true,  true,  true,  true,  256, false, 2048, 512, true,  true,  true,  false},
        {"c17_n9_gt_r8_rejected",        8, 9, 72, true,  false, false, true,  true,  3u, true,  true,  true,  true,  256, false, 2048, 512, true,  true,  true,  false},
        {"c18_no_inline_route_ptr",      4, 4, 32, true,  false, false, true,  true,  3u, true,  true,  false, true,  256, false, 2048, 512, true,  true,  true,  false},
        {"c19_do_inline_route_false",    4, 4, 32, true,  false, false, true,  true,  3u, true,  true,  true,  false, 256, false, 2048, 512, true,  true,  true,  false},
        {"c20_n_expert_0_rejected",      4, 4, 32, true,  false, false, true,  true,  3u, true,  true,  true,  true,    0, false, 2048, 512, true,  true,  true,  false},
        {"c21_n_expert_257_rejected",    8, 8, 64, true,  false, false, true,  true,  3u, true,  true,  true,  true,  257, false, 2048, 512, true,  true,  true,  false},
        {"c22_gu_only_rejected",         4, 4, 32, true,  false, false, true,  true,  3u, true,  true,  true,  true,  256, true,  2048, 512, true,  true,  true,  false},
        {"c23_n_embd_192_unaligned",     4, 4, 32, true,  false, false, true,  true,  3u, true,  true,  true,  true,  256, false,  192, 512, true,  true,  true,  false},
        {"c24_n_ff_256_rejected",        4, 4, 32, true,  false, false, true,  true,  3u, true,  true,  true,  true,  256, false, 2048, 256, true,  true,  true,  false},
        {"c25_rr_mismatch",              4, 4, 24, true,  false, false, true,  true,  3u, true,  true,  true,  true,  256, false, 2048, 512, true,  true,  true,  false},
        {"c26_append_sh_null_meta",      4, 4, 32, true,  false, false, true,  true,  3u, true,  true,  true,  true,  256, false, 2048, 512, true,  false, true,  false},
    };

    float dummy_f[16] = {};
    int32_t dummy_i[16] = {};
    uint32_t dummy_u[16] = {};
    uint8_t dummy_b[16] = {};
    const void* slots[4] = {};
    ImmaU4DenseMeta sh_w_dn{dummy_b, 0, 0};
    ImmaU4SharedAppend sh_app{&sh_w_dn, dummy_f, dummy_f, 1.0f};
    ImmaCompactX cx{dummy_u, dummy_f, dummy_u};

    int count = 0;
    for (const auto& c : rows) {
        g_log.clear();
        g_compact_on = c.compact_on;
        g_per32_on = c.per32_on;
        g_legacy_r64_on = c.legacy_r64_on;
        g_subr2_on = c.subr2_on;
        g_preq_on = c.preq_on;
        g_layout = c.layout;
        g_dev_ok = c.dev_ok;
        g_scratch_ok = c.scratch_ok;

        ImmaU4ExpertLayer info{c.n_embd, c.n_ff, 0, 0, 0, 0, 0, 0, 0};
        ImmaU4InlineRoute ir{dummy_f, dummy_i, dummy_f, c.n_expert};
        const ImmaU4InlineRoute* ir_p = c.has_inline_route ? &ir : nullptr;
        const ImmaU4SharedAppend* sh_p = (c.append_sh && c.sh_ptr_valid) ? &sh_app : nullptr;

        bool ok = false;
        if (c.R == 4) {
            ok = imma_try_launch_moe_compact_dedup<4>(
                slots, info, cx, ir_p, c.do_inline_route,
                sh_p, c.append_sh, c.run_sh_gu,
                dummy_f, dummy_f, c.n, c.rr, 3.0f,
                dummy_b, 0, 0, dummy_b, 0, 0, dummy_f, 3.0f, 1.0f, 1.0f, nullptr, c.gu_only);
        } else {
            ok = imma_try_launch_moe_compact_dedup<8>(
                slots, info, cx, ir_p, c.do_inline_route,
                sh_p, c.append_sh, c.run_sh_gu,
                dummy_f, dummy_f, c.n, c.rr, 3.0f,
                dummy_b, 0, 0, dummy_b, 0, 0, dummy_f, 3.0f, 1.0f, 1.0f, nullptr, c.gu_only);
        }

        if (ok != c.expect_ok) {
            std::fprintf(stderr, "DISPATCH_CCT_FAIL[%s]: got=%d exp=%d launches=%zu\n",
                         c.name, int(ok), int(c.expect_ok), g_log.size());
            return 1;
        }
        if (!c.expect_ok) {
            if (!g_log.empty()) {
                std::fprintf(stderr, "DISPATCH_CCT_LEAK_LAUNCH[%s]: %zu launches on false\n", c.name, g_log.size());
                return 1;
            }
        } else {
            const size_t exp_n = c.preq_on ? 4u : 3u;
            if (g_log.size() != exp_n) {
                std::fprintf(stderr, "DISPATCH_CCT_COUNT[%s]: got=%zu exp=%zu\n", c.name, g_log.size(), exp_n);
                return 1;
            }
            const uintptr_t exp_plan = reinterpret_cast<uintptr_t>(g_fake_scratch + kImmaCompactDedupPlanOffset);
            const int sh_slots = (c.n + 1) >> 1;
            const unsigned exp_y_gu = unsigned(c.run_sh_gu ? (c.rr + sh_slots) : c.rr);
            const unsigned exp_y_dn = unsigned(c.append_sh ? (c.rr + sh_slots) : c.rr);
            const int exp_split = (c.layout & 1u) ? 1 : 0;
            const int exp_ser = (c.layout & 2u) ? 1 : 0;

            // 0: route_top8_and_compact_dedup<<<1, 256>>>
            if (g_log[0].kernel != "imma_u4_route_top8_and_compact_dedup_kernel" ||
                g_log[0].gx != 1 || g_log[0].gy != 1 || g_log[0].bx != 256 || g_log[0].plan_ptr != exp_plan) {
                std::fprintf(stderr, "DISPATCH_CCT_RT[%s] bad route launch\n", c.name);
                return 1;
            }
            // 1: gu_sk2_plan_subr2<R, run_sh_gu, split_proj><<<(16, exp_y_gu), 256>>>
            const std::vector<int> exp_gu_t{c.R, int(c.run_sh_gu), exp_split};
            if (g_log[1].kernel != "imma_u4_moe_decode_gu_sk2_plan_subr2_rN_256_kernel" ||
                g_log[1].targs != exp_gu_t ||
                g_log[1].gx != 16 || g_log[1].gy != exp_y_gu || g_log[1].bx != 256 || g_log[1].plan_ptr != exp_plan) {
                std::fprintf(stderr, "DISPATCH_CCT_GU[%s] bad gu launch\n", c.name);
                return 1;
            }
            size_t dn_idx = 2;
            if (c.preq_on) {
                const int tot_h = c.rr + (c.append_sh ? c.n : 0);
                const size_t preq_tail = g_log[2].max_scratch_off + imma_align16(size_t(tot_h) * sizeof(uint32_t));
                if (g_log[2].kernel != "imma_u4_quant_h512_batch_kernel" ||
                    g_log[2].gx != unsigned(tot_h) || g_log[2].bx != 128) {
                    std::fprintf(stderr, "DISPATCH_CCT_Q512[%s] bad quant_h512 launch\n", c.name);
                    return 1;
                }
                if (preq_tail > kImmaCompactDedupPlanOffset) {
                    std::fprintf(stderr, "DISPATCH_CCT_OVERLAP[%s] preq_tail=%zu > plan_off=%zu\n",
                                 c.name, preq_tail, kImmaCompactDedupPlanOffset);
                    return 1;
                }
                dn_idx = 3;
            }
            // down_fw256_plan_subr2<R, append_sh, serial_tile, preq_on>
            const std::vector<int> exp_dn_t{c.R, int(c.append_sh), exp_ser, int(c.preq_on)};
            if (g_log[dn_idx].kernel != "imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel" ||
                g_log[dn_idx].targs != exp_dn_t ||
                g_log[dn_idx].gx != unsigned(c.n_embd / 128) || g_log[dn_idx].gy != exp_y_dn ||
                g_log[dn_idx].bx != 256 || g_log[dn_idx].plan_ptr != exp_plan) {
                std::fprintf(stderr, "DISPATCH_CCT_DN[%s] bad down launch\n", c.name);
                return 1;
            }
        }
        ++count;
    }
    std::printf("R4_DISPATCH_CCT_ALL_OK count=%d\n", count);
    return 0;
}
'''


def run_r4_dispatcher_cct(u4_src: str) -> Tuple[bool, str]:
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    plan_s = extract_struct_def(dev, K_PLAN_STRUCT, required=False)
    off_m = re.search(rf"static\s+constexpr\s+size_t\s+{K_PLAN_OFF_CONST}\s*=\s*[^;]+;", dev)
    try_fn = extract_function_def(dev, K_TRY_COMPACT, required=False)
    if not (plan_s and off_m and try_fn):
        return False, "R4_MISSING_DISPATCH_OR_PLAN"

    try_rw = _rewrite_launches_to_recorder(try_fn)
    prelude = r'''
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>
#include <vector>

struct dim3 {
    unsigned x = 1, y = 1, z = 1;
    dim3() = default;
    dim3(unsigned ax, unsigned ay = 1, unsigned az = 1) : x(ax), y(ay), z(az) {}
    dim3(int ax, int ay = 1, int az = 1) : x(unsigned(ax)), y(unsigned(ay)), z(unsigned(az)) {}
};
using cudaStream_t = void*;
enum cudaError_t { cudaSuccess = 0, cudaErrorUnknown = 1 };
static inline size_t imma_align16(size_t n) { return (n + 15u) & ~size_t(15u); }

struct ImmaU4ExpertLayer {
    int n_embd, n_ff;
    size_t gate_off, up_off, gu_scales_off, gu_wsums_off, down_off, d_scales_off, d_wsums_off;
};
struct ImmaCompactX { const uint32_t* x_u32; const float* x_scales; const uint32_t* x_sums; };
struct ImmaU4InlineRoute { const float* rl; int32_t* d_ids; float* d_wts; int n_expert; };
struct ImmaU4DenseMeta { const void* base; size_t scales_off; size_t wsums_off; };
struct ImmaU4SharedAppend { const ImmaU4DenseMeta* w_down; const float* sh_h_buf; float* sh_out; float down_scale; };
''' + plan_s + "\n" + off_m.group(0) + r'''
struct LaunchRec {
    std::string kernel;
    std::vector<int> targs;
    unsigned gx = 0, gy = 0, bx = 0;
    uintptr_t plan_ptr = 0;
    size_t max_scratch_off = 0;
};
static std::vector<LaunchRec> g_log;
alignas(64) static uint8_t g_fake_scratch[65536];
static bool g_compact_on = false;
static bool g_per32_on = false;
static bool g_legacy_r64_on = false;
static bool g_subr2_on = true;
static bool g_preq_on = true;
static unsigned g_layout = 3u;
static bool g_dev_ok = true;
static bool g_scratch_ok = true;

static cudaError_t cudaGetDevice(int* d) { *d = 0; return g_dev_ok ? cudaSuccess : cudaErrorUnknown; }
static uint8_t* imma_moe_h_preq_scratch(int, cudaStream_t) noexcept { return g_scratch_ok ? g_fake_scratch : nullptr; }
static bool imma_musa_moe_compact_dedup_enabled() noexcept { return g_compact_on; }
static bool imma_musa_moe_per32_h_enabled() noexcept { return g_per32_on; }
static bool imma_musa_moe_dedup_down_r64_enabled() noexcept { return g_legacy_r64_on; }
static bool imma_musa_moe_dedup_subr2_enabled() noexcept { return g_subr2_on; }
static bool imma_musa_moe_down_prequant_enabled() noexcept { return g_preq_on; }
static unsigned imma_musa_moe_subr2_layout() noexcept { return g_layout; }

template <typename T>
static void inspect_arg(LaunchRec& rec, const T& arg) {
    if constexpr (std::is_pointer_v<T>) {
        uintptr_t p = reinterpret_cast<uintptr_t>(arg);
        uintptr_t sb = reinterpret_cast<uintptr_t>(g_fake_scratch);
        if (p >= sb && p < sb + sizeof(g_fake_scratch)) {
            if constexpr (std::is_same_v<std::remove_cv_t<std::remove_pointer_t<T>>, ImmaCompactDedupPlan>) {
                rec.plan_ptr = p;
            } else {
                size_t off = size_t(p - sb);
                if (off > rec.max_scratch_off) rec.max_scratch_off = off;
            }
        }
    }
}

template <typename... Args>
static void record_launch(const char* k, std::vector<int> targs, dim3 g, dim3 b, const Args&... args) {
    LaunchRec rec{k, std::move(targs), g.x, g.y, b.x, 0, 0};
    (inspect_arg(rec, args), ...);
    g_log.push_back(std::move(rec));
}
'''
    cpp = prelude + "\n" + try_rw + "\n" + R4_DISPATCH_MAIN
    exe = compile_cached_cpp(cpp, "x12b2_r4_dispatch")
    res = subprocess.run([str(exe)], text=True, capture_output=True)
    ok = (res.returncode == 0) and ("R4_DISPATCH_CCT_ALL_OK count=26" in res.stdout)
    return ok, f"rc={res.returncode} out={res.stdout.strip()!r} err={res.stderr.strip()!r}"


# =============================================================================
# Section 7: 18 Surgical Single-Fault Adversarial Mutants (0 Survivors!)
# =============================================================================

def _replace_in_fn(src: str, fn_name: str, tr: Callable[[str], str], label: str) -> str:
    fn = extract_function_def(src, fn_name, required=False)
    if fn is None:
        raise AssertionError(f"Mutant {label}: function {fn_name} not found")
    mut = tr(fn)
    if mut == fn:
        raise AssertionError(f"Mutant {label}: transform was a no-op in {fn_name}")
    return src.replace(fn, mut, 1)


def _drop_nth_sync(fn_body: str, nth: int, tag: str) -> str:
    ms = list(re.finditer(r"\b__syncthreads\s*\(\s*\)\s*;", fn_body))
    if len(ms) <= abs(nth) and nth >= 0:
        raise AssertionError(f"{tag}: fewer than {nth + 1} __syncthreads() (found {len(ms)})")
    m = ms[nth]
    return fn_body[: m.start()] + f"/* {tag}_DROPPED_SYNC */" + fn_body[m.end() :]


@dataclass(frozen=True)
class MutantSpec:
    name: str
    desc: str
    mutate: Callable[[str], str]
    gate: str  # "env" | "r1" | "r2" | "r3" | "dispatch"


MUTANTS: Tuple[MutantSpec, ...] = (
    MutantSpec(
        "M01_ENV_NO_ABORT",
        "Remove std::abort() from imma_musa_moe_compact_dedup_enabled -> invalid env silently passes",
        lambda s: _replace_in_fn(s, K_ENV_FN, lambda f: re.sub(r"\b(?:std::)?abort\s*\(\s*\)\s*;", "return false;", f, count=1), "M01"),
        "env",
    ),
    MutantSpec(
        "M02_PLAN_OFFSET_OVERLAP",
        "Move kImmaCompactDedupPlanOffset to 32768 overlapping subr2/per32 scratch",
        lambda s: re.sub(
            rf"(static\s+constexpr\s+size_t\s+{K_PLAN_OFF_CONST}\s*=\s*)[^;]+;",
            r"\g<1>32768u;",
            s,
            count=1,
        ),
        "r1",
    ),
    MutantSpec(
        "M03_LPT_ASCENDING_SORT",
        "Reverse LPT cnt comparator (`cb > c` -> `cb < c`) so smallest cnt sorts first",
        lambda s: _replace_in_fn(
            s, K_ROUTE_COMPACT,
            lambda f: re.sub(r"(\b(?:cb|s_u_cnt\s*\[\s*[A-Za-z_]\w*\s*\])\s*)>(\s*c\b)", r"\1<\2", f, count=1),
            "M03",
        ),
        "r2",
    ),
    MutantSpec(
        "M04_LPT_TIE_COLLISION",
        "Drop `< tid` tie-breaker in LPT rank-count -> duplicate slot overwrite / broken bijection",
        lambda s: _replace_in_fn(
            s, K_ROUTE_COMPACT,
            lambda f: re.sub(r"&&\s*[A-Za-z_]\w*\s*<\s*tid\b", "&& false", f, count=1),
            "M04",
        ),
        "r2",
    ),
    MutantSpec(
        "M05_ROUTE_DROP_PHASE1_TO_2_SYNC",
        "Drop Phase 1->2 __syncthreads() in route_top8_and_compact_dedup -> SMEM WAR/RAW race",
        lambda s: _replace_in_fn(s, K_ROUTE_COMPACT, lambda f: _drop_nth_sync(f, 3, "M05"), "M05"),
        "r2",
    ),
    MutantSpec(
        "M06_ROUTE_DROP_PHASE2A_SYNC",
        "Drop Phase 2A->2B __syncthreads() in route_top8_and_compact_dedup -> SMEM RAW race",
        lambda s: _replace_in_fn(s, K_ROUTE_COMPACT, lambda f: _drop_nth_sync(f, -2, "M06"), "M06"),
        "r2",
    ),
    MutantSpec(
        "M07_ROUTE_DROP_PHASE2B_SYNC",
        "Drop Phase 2B->2C __syncthreads() in route_top8_and_compact_dedup -> SMEM RAW race",
        lambda s: _replace_in_fn(s, K_ROUTE_COMPACT, lambda f: _drop_nth_sync(f, -1, "M07"), "M07"),
        "r2",
    ),
    MutantSpec(
        "M08_ROUTE_DROP_SOFTMAX_FLOOR",
        "Corrupt 6.103515625e-5f floor in route_top8_and_compact_dedup",
        lambda s: _replace_in_fn(s, K_ROUTE_COMPACT, lambda f: f.replace("6.103515625e-5f", "0.0f", 1), "M08"),
        "r1",
    ),
    MutantSpec(
        "M09_GU_PLAN_NO_EARLY_EXIT",
        "Disable `if (cnt <= 0) return;` in gu_sk2_plan_subr2 -> empty CTA hits PROT_NONE / nonzero sync",
        lambda s: _replace_in_fn(
            s, K_GU_PLAN,
            lambda f: re.sub(r"if\s*\(\s*cnt\s*<=\s*0\s*\)\s*return\s*;", "if (false) return;", f, count=1),
            "M09",
        ),
        "r3",
    ),
    MutantSpec(
        "M10_DOWN_PLAN_NO_EARLY_EXIT",
        "Disable `if (cnt <= 0) return;` in down_fw256_plan_subr2 -> empty CTA hits PROT_NONE / nonzero sync",
        lambda s: _replace_in_fn(
            s, K_DOWN_PLAN,
            lambda f: re.sub(r"if\s*\(\s*cnt\s*<=\s*0\s*\)\s*return\s*;", "if (false) return;", f, count=1),
            "M10",
        ),
        "r3",
    ),
    MutantSpec(
        "M11_PACK_TRUNC_32BIT",
        "Truncate dst_pack shift to 32-bit `uint32_t(da)` -> corrupts cnt=8 high bytes on r07/r16",
        lambda s: _replace_in_fn(
            s, K_ROUTE_COMPACT,
            lambda f: re.sub(r"uint64_t\s*\(\s*([A-Za-z_]\w*)\s*\)\s*<<\s*\(\s*([A-Za-z_]\w*)\s*\*\s*8\s*\)",
                             r"(uint32_t(\1) << ((\2) * 8))", f, count=1),
            "M11",
        ),
        "r2",
    ),
    MutantSpec(
        "M12_INJECT_SHFL_IN_ROUTE",
        "Inject forbidden __shfl_xor_sync into route_top8_and_compact_dedup",
        lambda s: _replace_in_fn(
            s, K_ROUTE_COMPACT,
            lambda f: f.replace("__syncthreads();", "(void)__shfl_xor_sync(0xffffffffu, tid, 1);\n    __syncthreads();", 1),
            "M12",
        ),
        "r1",
    ),
    MutantSpec(
        "M13_INJECT_ATOMIC_IN_ROUTE",
        "Inject forbidden atomicAdd into route_top8_and_compact_dedup",
        lambda s: _replace_in_fn(
            s, K_ROUTE_COMPACT,
            lambda f: f.replace("__syncthreads();", "(void)atomicAdd((unsigned*)0, 0u);\n    __syncthreads();", 1),
            "M13",
        ),
        "r1",
    ),
    MutantSpec(
        "M14_DISPATCH_IGNORE_NULL_SCRATCH",
        "Skip null-scratch guard in imma_try_launch_moe_compact_dedup -> fails c13_null_scratch_graph",
        lambda s: _replace_in_fn(
            s, K_TRY_COMPACT,
            lambda f: re.sub(r"if\s*\(\s*!\s*([A-Za-z_]\w*)\s*\)\s*return\s+false\s*;", "if (false && !\\1) return false;", f, count=1),
            "M14",
        ),
        "dispatch",
    ),
    MutantSpec(
        "M15_POLLUTE_LEGACY_DEDUP_RN",
        "Pollute legacy imma_launch_moe_dedup_rN with imma_musa_moe_compact_dedup_enabled reference",
        lambda s: _replace_in_fn(
            s, LEGACY_DEDUP_RN,
            lambda f: f.replace("{", "{\n    (void)imma_musa_moe_compact_dedup_enabled();", 1),
            "M15",
        ),
        "r1",
    ),
    MutantSpec(
        "M16_GU_DROP_INTER_CHUNK_SYNC",
        "Drop inter-chunk WAR barrier `if (off + kSubR < cnt) __syncthreads();` in gu_sk2_plan_subr2 -> SMEM_WAR_RACE",
        lambda s: _replace_in_fn(
            s, K_GU_PLAN,
            lambda f: re.sub(r"if\s*\(\s*off\s*\+\s*kSubR\s*<\s*cnt\s*\)\s*__syncthreads\s*\(\s*\)\s*;", "/* M16_NO_SYNC */", f, count=1),
            "M16",
        ),
        "r3",
    ),
    MutantSpec(
        "M17_DOWN_DROP_INTER_CHUNK_SYNC",
        "Drop inter-chunk WAR barrier `if (off + kSubR < cnt) __syncthreads();` in down_fw256_plan_subr2 -> SMEM_WAR_RACE",
        lambda s: _replace_in_fn(
            s, K_DOWN_PLAN,
            lambda f: re.sub(r"if\s*\(\s*off\s*\+\s*kSubR\s*<\s*cnt\s*\)\s*__syncthreads\s*\(\s*\)\s*;", "/* M17_NO_SYNC */", f, count=1),
            "M17",
        ),
        "r3",
    ),
    MutantSpec(
        "M18_INJECT_LOCAL_STACK_ARRAY",
        "Inject forbidden local stack array `int32_t bad_lmem[8];` into route_top8_and_compact_dedup -> R1 LMEM gate",
        lambda s: _replace_in_fn(
            s, K_ROUTE_COMPACT,
            lambda f: f.replace("const int rr = n * 8;", "const int rr = n * 8;\n    int32_t bad_lmem[8] = {};", 1),
            "M18",
        ),
        "r1",
    ),
)


# =============================================================================
# Section 8: Unittest Suite (Ordered Requirement Subsets)
# =============================================================================

class TestWaveX12B2MoeCompactDedup(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = U4_SRC_PATH.read_text(encoding="utf-8")

    def test_r1_env_failclosed_plan_layout_static_and_legacy_untouched(self) -> None:
        """Covers (R1,): 12-row env fail-closed CCT, 1536B@64000B plan layout, tri-view static, legacy untouched."""
        errs = audit_r1_static_and_layout(self.raw_src) + run_env_failclosed_cct(self.raw_src)
        self.assertEqual([], errs, f"{ORDERED_REQS[0]} violations:\n" + "\n".join(f"  [{c}] {m}" for c, m in errs))

    def test_r2_route_compact_plan_256fiber_0ulp_and_lpt_bijection(self) -> None:
        """Covers (R1, R2): 18 Algorithm G 256-fiber Guarded-SMEM + PROT_NONE witnesses (incl. cnt=1..8 & n8->n3 reuse)."""
        ok, msg = run_r2_route_compact_live(self.raw_src)
        self.assertTrue(ok, f"{ORDERED_REQS[1]} failed: {msg}")

    def test_r3_plan_consumers_0sync_early_exit_and_e2e_0ulp(self) -> None:
        """Covers (R1, R2, R3): 12 E2E 0-ULP chains + 3-level 0-barrier/0-SMEM/PROT_NONE early-exit proof."""
        ok, msg = run_r3_consumers_and_e2e_live(self.raw_src)
        self.assertTrue(ok, f"{ORDERED_REQS[2]} failed: {msg}")

    def test_r4_dispatcher_cct_and_adversarial_single_fault_mutants(self) -> None:
        """Covers (R1, R2, R3, R4): 26-row dispatcher CCT (4 layouts) + 18/18 surgical single-fault mutants killed."""
        ok_d, msg_d = run_r4_dispatcher_cct(self.raw_src)
        self.assertTrue(ok_d, f"{ORDERED_REQS[3]} dispatcher CCT failed: {msg_d}")

        base_r1 = audit_r1_static_and_layout(self.raw_src) + run_env_failclosed_cct(self.raw_src)
        self.assertEqual([], base_r1, f"Baseline R1 not GREEN before mutants: {base_r1}")

        survivors: List[str] = []
        for m in MUTANTS:
            mut_src = m.mutate(self.raw_src)
            if mut_src == self.raw_src:
                raise AssertionError(f"Mutant {m.name} produced identical source")
            if m.gate == "env":
                killed = bool(run_env_failclosed_cct(mut_src))
            elif m.gate == "r1":
                killed = bool(audit_r1_static_and_layout(mut_src))
            elif m.gate == "r2":
                ok_m, _ = run_r2_route_compact_live(mut_src)
                killed = not ok_m
            elif m.gate == "r3":
                ok_m, _ = run_r3_consumers_and_e2e_live(mut_src)
                killed = not ok_m
            elif m.gate == "dispatch":
                ok_m, _ = run_r4_dispatcher_cct(mut_src)
                killed = not ok_m
            else:
                raise AssertionError(f"Unknown gate {m.gate}")
            if not killed:
                survivors.append(f"{m.name} ({m.desc})")

        self.assertEqual([], survivors, "Mutant survivors:\n" + "\n".join(survivors))


if __name__ == "__main__":
    unittest.main(verbosity=2)
