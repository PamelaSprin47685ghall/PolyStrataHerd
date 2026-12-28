#!/usr/bin/env python3
"""Wave X40-2a Independent Adversarial TDD RED Test Suite:
192-CTA SLC-Direct Fused Single-Seq GDN U4 wqkv_gate + U8 beta_alpha +
Causal Conv4 + Arbitrary Snaps Bitmask for rows in [5..8]
(`imma_mixed2_u4u8_prequant_gdn_conv_r8_kernel`,
 `imma_mixed2_u4u8_prequant_gdn_conv_r8`,
 `herd_imma_gdn_mixed2_conv_gates_r8`).

Ordered Requirement Set (N = 4, R1..R4):
  R1_STATIC_CONTRACT_AND_LEGACY_FENCE:
    - Exact presence and ABI match of `imma_mixed2_u4u8_prequant_gdn_conv_r8_kernel`
      (`.hip`), `imma_mixed2_u4u8_prequant_gdn_conv_r8` (`.hpp` + `.hip`), and
      `herd_imma_gdn_mixed2_conv_gates_r8` (`seams.cpp` visibility=default C ABI
      matching `features/leapquant-v3/src/seams_qwen4.cpp` weak extern "C" decl
      parameter-for-parameter).
    - Kernel invariants: `__launch_bounds__(256, 4)`, 0 `__shfl*`, 0 `atomic*`,
      0 thread-local arrays (0 B/T LMEM), `__shared__ union <= 2,048 B` with
      `static_assert`, causal conv4 `fmaf` + `__fmul_rn`, arbitrary `snaps`
      bitmask via `__popc`, `herd::musa_math::{sigmoidf_fast, expf_fast,
      softplusf_fast}` under `__MUSA_ARCH__`, exact `expf`/`logf` + `> 20.0f`
      softplus saturation guard in host/fallback branch (no `__expf`).
    - Legacy fence (protects Wave M10-D / X30-D / X31-D locks): old
      `imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel`,
      `imma_mixed2_u4u8_prequant_gdn_conv_rN`,
      `imma_mixed2_gdn_conv_gates_rN`, and `herd_imma_gdn_mixed2_conv_gates_rN`
      remain strictly bounded to `rows <= 4`.
  R2_KERNEL_256FIBER_0ULP_AND_MPROTECT_ORACLE:
    - Real-extracted host launcher + real-extracted kernel + real-extracted
      reduction helpers compiled with `c++ -std=c++20 -O2 -ffp-contract=off`
      running inside a 256-fiber `ucontext` cooperative scheduler (forward,
      reverse, and shuffled schedules; 0xA5 SMEM poisoning before every CTA).
    - Constrained Combinatorial table across Algorithm G axes:
      `rows in {5, 6, 7, 8}` x `snaps` (`0`, `0x1`, `0x15`, `0x55`, `0xAA`,
      `0xFF`, `0x80`, high-bit `0xF0`, and `snap_past=nullptr` with `snaps!=0`)
      x geometries (`(2,4)` 24-CTA, `(4,8)` 48-CTA, real Qwen4 `(16,32)`
      full 192-CTA covering `blk=0, 63, 64, 127, 128, 191`) x extreme values
      (all-0, all-15, `0x80`, `0xFF`, negative scales, `dt > 20` softplus sat,
      FMA catastrophic-cancellation witnesses).
    - Bit-exact (`memcmp`, 0-ULP) match for `qkv_out`, `past`, compact popcount
      `snap_past` slots (plus untouched stride gaps), `qkv_gate_out` (plus
      untouched `mr < conv_dim` canary region), `beta_out`, and `alpha_out`.
    - Tight `mprotect(PROT_NONE)` guard-page subprocesses (preceded by a 1-word
      OOB `SIGSEGV` positive witness) on all 7 buffers (`x_scales`, `x_sums`,
      `x_u32`, `qkv_out`, `qkv_gate_out`, `alpha_out`/`beta_out`, `snap_past`).
  R3_HOST_DISPATCH_AND_C_ABI_CCT:
    - Real-extracted `imma_mixed2_u4u8_prequant_gdn_conv_r8` host dispatch &
      fail-closed rejection CCT (invalid rows `0,1,4,9,16`, bad U4/U8/U3 flags,
      bad `n_in`/`n_out`/`ba_np`/`k_heads`/`v_heads`, every null pointer, valid
      `rows in 5..8` with `grid == nb_wqkv`, `block == 256`, `sn_p` masking on
      `snap_past == nullptr`).
    - Real-extracted `herd_imma_gdn_mixed2_conv_gates_r8` (`seams.cpp`) C ABI
      routing & rejection CCT (`rows < 5 || rows > 8`, `tp2`, `is_u3`, missing
      meta, dim mismatch, quant failure, `HERD_MUSA_GDN_FUSE_CONV_EPILOGUE=0`).
  R4_ADVERSARIAL_SINGLE_FAULT_MUTANTS:
    - 14 surgical single-fault mutants applied directly to live extracted code
      (static + 256-fiber 0-ULP + `mprotect` SIGSEGV + host CCT) — 14/14 killed.

Pure local CPU + `c++ -std=c++20`. Never modifies repo files or touches remote GPU.
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import signal
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
REPACK_HPP = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hpp"
REPACK_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
SEAMS_CPP = ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
SEAMS_QWEN4_CPP = ROOT / "features" / "leapquant-v3" / "src" / "seams_qwen4.cpp"

KERNEL_NAME = "imma_mixed2_u4u8_prequant_gdn_conv_r8_kernel"
HOST_NAME = "imma_mixed2_u4u8_prequant_gdn_conv_r8"
C_ABI_NAME = "herd_imma_gdn_mixed2_conv_gates_r8"


# =============================================================================
# Source parsing, extraction, and launch-rewriting utilities
# =============================================================================

def mask_source(src: str) -> str:
    """Blank out comments and string/char literal contents while preserving length & newlines."""
    out = list(src)
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            out[i] = out[i + 1] = " "
            i += 2
            while i < n and src[i] != "\n":
                out[i] = " "
                i += 1
            continue
        if c == "/" and nxt == "*":
            out[i] = out[i + 1] = " "
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] != "\n":
                    out[i] = " "
                i += 1
            if i + 1 < n:
                out[i] = out[i + 1] = " "
                i += 2
            continue
        if c in ('"', "'"):
            q = c
            out[i] = " "
            i += 1
            while i < n:
                if src[i] == "\\":
                    out[i] = " "
                    if i + 1 < n:
                        out[i + 1] = " "
                    i += 2
                    continue
                if src[i] == q:
                    out[i] = " "
                    i += 1
                    break
                if src[i] != "\n":
                    out[i] = " "
                i += 1
            continue
        i += 1
    return "".join(out)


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
        out.append(c)
        i += 1
    return "".join(out)


def find_matching(src: str, open_idx: int, oc: str = "{", cc: str = "}") -> int:
    depth = 0
    n = len(src)
    i = open_idx
    while i < n:
        ch = src[i]
        if ch == oc:
            depth += 1
        elif ch == cc:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _find_sig_start(masked: str, name_pos: int) -> int:
    """Walk backwards from function name to capture template/attributes/return type."""
    line_start = masked.rfind("\n", 0, name_pos) + 1
    cur = line_start
    for _ in range(8):
        prev_nl = masked.rfind("\n", 0, max(0, cur - 1))
        prev_start = 0 if prev_nl < 0 else prev_nl + 1
        prev_line = masked[prev_start:cur].strip()
        if not prev_line:
            break
        if prev_line.endswith(";") or prev_line.endswith("}") or prev_line.startswith("#"):
            break
        if re.search(
            r"\b(template|__global__|__device__|__forceinline__|__launch_bounds__|extern|static|inline|bool|void|uint32_t|int|float)\b|__attribute__",
            prev_line,
        ):
            cur = prev_start
            if prev_line.startswith("template") or prev_line.startswith("extern"):
                break
        else:
            break
    return cur


def extract_function_def(src: str, name: str) -> Optional[Tuple[str, str, str]]:
    """Return (full_def_text, param_list_text, body_text) for function definition `name(...) { ... }`."""
    masked = mask_source(src)
    pat = re.compile(r"\b" + re.escape(name) + r"\s*\(")
    for m in pat.finditer(masked):
        paren = masked.find("(", m.start())
        if paren < 0:
            continue
        pclose = find_matching(masked, paren, "(", ")")
        if pclose < 0:
            continue
        j = pclose + 1
        while j < len(masked) and masked[j].isspace():
            j += 1
        while j < len(masked):
            qm = re.match(r"(?:const|noexcept|override|final|volatile)\b", masked[j:])
            if not qm:
                break
            j += qm.end()
            while j < len(masked) and masked[j].isspace():
                j += 1
            if j < len(masked) and masked[j] == "(":
                c2 = find_matching(masked, j, "(", ")")
                if c2 > 0:
                    j = c2 + 1
                    while j < len(masked) and masked[j].isspace():
                        j += 1
        if j < len(masked) and masked[j] == "{":
            bend = find_matching(masked, j, "{", "}")
            if bend > 0:
                sig_start = _find_sig_start(masked, m.start())
                return src[sig_start : bend + 1], src[paren + 1 : pclose], src[j : bend + 1]
    return None


def extract_function_decl(src: str, name: str) -> Optional[Tuple[str, str]]:
    """Return (full_decl_text, param_list_text) for declaration `name(...) ... ;`."""
    masked = mask_source(src)
    pat = re.compile(r"\b" + re.escape(name) + r"\s*\(")
    for m in pat.finditer(masked):
        paren = masked.find("(", m.start())
        if paren < 0:
            continue
        pclose = find_matching(masked, paren, "(", ")")
        if pclose < 0:
            continue
        j = pclose + 1
        while j < len(masked) and masked[j].isspace():
            j += 1
        while j < len(masked):
            qm = re.match(r"(?:const|noexcept|override|final|volatile)\b", masked[j:])
            if not qm:
                break
            j += qm.end()
            while j < len(masked) and masked[j].isspace():
                j += 1
            if j < len(masked) and masked[j] == "(":
                c2 = find_matching(masked, j, "(", ")")
                if c2 > 0:
                    j = c2 + 1
                    while j < len(masked) and masked[j].isspace():
                        j += 1
        if j < len(masked) and masked[j] == ";":
            sig_start = _find_sig_start(masked, m.start())
            return src[sig_start : j + 1], src[paren + 1 : pclose]
    return None


def split_top_level(text: str, sep: str = ",") -> List[str]:
    parts: List[str] = []
    depth_p = depth_b = depth_a = 0
    cur: List[str] = []
    for ch in text:
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p -= 1
        elif ch == "[":
            depth_b += 1
        elif ch == "]":
            depth_b -= 1
        elif ch == "<":
            depth_a += 1
        elif ch == ">":
            if depth_a > 0:
                depth_a -= 1
        if ch == sep and depth_p == 0 and depth_b == 0 and depth_a == 0:
            s = "".join(cur).strip()
            if s:
                parts.append(s)
            cur = []
        else:
            cur.append(ch)
    s = "".join(cur).strip()
    if s:
        parts.append(s)
    return parts


def normalize_param_type(param: str) -> str:
    """Strip default value, parameter name, and qualifiers like __restrict__ to compare C/C++ ABI types."""
    p = strip_comments(param).strip()
    # Drop default argument
    eq = p.find("=")
    if eq >= 0:
        p = p[:eq].strip()
    p = re.sub(r"\b__restrict__\b|\brestrict\b", "", p)
    p = re.sub(r"\bstd::size_t\b", "size_t", p)
    p = re.sub(r"\bunsigned\s+int\b", "unsigned", p)
    p = re.sub(r"\s+", " ", p).strip()
    # Strip trailing identifier if it's a param name (not a type keyword or pointer/ref)
    type_keywords = {
        "void", "bool", "char", "short", "int", "long", "float", "double",
        "unsigned", "signed", "size_t", "const", "volatile", "uint8_t",
        "uint16_t", "uint32_t", "uint64_t", "int32_t", "int64_t",
        "ImmaGrMatDesc", "ImmaCompactX",
    }
    m = re.match(r"^(.*?)([A-Za-z_]\w*)$", p)
    if m and m.group(2) not in type_keywords:
        prefix = m.group(1).strip()
        if prefix:
            p = prefix
    # Canonical spacing around * and &
    p = re.sub(r"\s*([*&])\s*", r"\1", p)
    p = re.sub(r"\bconst\s+([A-Za-z_]\w*)\*", r"const \1*", p)
    p = re.sub(r"\b([A-Za-z_]\w*)\s+const\*", r"const \1*", p)
    return p.strip()


def extract_param_names(param_list: str) -> List[Tuple[str, str]]:
    """Return [(norm_type, param_name)] for a function definition parameter list."""
    out: List[Tuple[str, str]] = []
    for raw in split_top_level(param_list):
        p = strip_comments(raw).strip()
        eq = p.find("=")
        if eq >= 0:
            p = p[:eq].strip()
        m = re.match(r"^(.*?)([A-Za-z_]\w*)$", p)
        name = m.group(2) if m else ""
        out.append((normalize_param_type(p), name))
    return out


def rewrite_cuda_launches(src: str, target_kernel: str, dispatcher_name: str) -> Tuple[str, int]:
    """Rewrite `target_kernel [<tmpl>] <<< grid, block [, smem [, stream]] >>> ( args )`
    into `dispatcher_name(grid, block, smem, stream, [&]() { target_kernel [<tmpl>] ( args ); })`.
    """
    masked = mask_source(src)
    pat = re.compile(r"\b" + re.escape(target_kernel) + r"\b")
    pieces: List[str] = []
    pos = 0
    count = 0
    for m in pat.finditer(masked):
        if m.start() < pos:
            continue
        i = m.end()
        while i < len(masked) and masked[i].isspace():
            i += 1
        tmpl = ""
        if i < len(masked) and masked[i] == "<" and masked[i : i + 3] != "<<<":
            tend = find_matching(masked, i, "<", ">")
            if tend < 0:
                continue
            tmpl = src[i : tend + 1]
            i = tend + 1
            while i < len(masked) and masked[i].isspace():
                i += 1
        if masked[i : i + 3] != "<<<":
            continue
        cfg_start = i + 3
        cfg_end = masked.find(">>>", cfg_start)
        if cfg_end < 0:
            continue
        cfg_parts = split_top_level(src[cfg_start:cfg_end])
        if len(cfg_parts) < 2:
            continue
        grid_expr = cfg_parts[0]
        block_expr = cfg_parts[1]
        smem_expr = cfg_parts[2] if len(cfg_parts) >= 3 else "0u"
        stream_expr = cfg_parts[3] if len(cfg_parts) >= 4 else "nullptr"
        j = cfg_end + 3
        while j < len(masked) and masked[j].isspace():
            j += 1
        if j >= len(masked) or masked[j] != "(":
            continue
        aend = find_matching(masked, j, "(", ")")
        if aend < 0:
            continue
        args_text = src[j + 1 : aend]
        pieces.append(src[pos : m.start()])
        pieces.append(
            f"{dispatcher_name}(({grid_expr}), ({block_expr}), ({smem_expr}), ({stream_expr}), "
            f"[&]() {{ {target_kernel}{tmpl}({args_text}); }})"
        )
        pos = aend + 1
        count += 1
    pieces.append(src[pos:])
    return "".join(pieces), count


def bind_shared_union_to_pool(kernel_src: str, pool_name: str = "g_smem_pool") -> str:
    """Bind `__shared__ union [Tag] { ... } sm;` to external 0xA5-poisonable backing buffer
    while preserving exact `sizeof(sm)` for kernel `static_assert`."""
    masked = mask_source(kernel_src)
    m = re.search(r"\b__shared__\s+union(?:\s+\w+)?\s*\{", masked)
    if not m:
        raise AssertionError("could not find `__shared__ union { ... } sm;` in kernel for SMEM poisoning")
    brace_open = masked.find("{", m.start())
    brace_close = find_matching(masked, brace_open, "{", "}")
    if brace_close < 0:
        raise AssertionError("unmatched brace in `__shared__ union`")
    semi = masked.find(";", brace_close + 1)
    if semi < 0:
        raise AssertionError("missing semicolon after `__shared__ union`")
    var_name = kernel_src[brace_close + 1 : semi].strip()
    if not re.fullmatch(r"[A-Za-z_]\w*", var_name):
        raise AssertionError(f"unexpected shared union variable name: {var_name!r}")
    union_body = kernel_src[brace_open : brace_close + 1]
    replacement = (
        f"union _GdnR8SmemTy {union_body};\n"
        f"    static_assert(sizeof(_GdnR8SmemTy) <= sizeof({pool_name}), \"SMEM union exceeds 2,048 B pool\");\n"
        f"    _GdnR8SmemTy& {var_name} = *reinterpret_cast<_GdnR8SmemTy*>({pool_name});"
    )
    return kernel_src[: m.start()] + replacement + kernel_src[semi + 1 :]


def find_local_arrays_in_body(body: str) -> List[str]:
    """Detect thread-local array declarations (excluding `__shared__` and struct/union fields)."""
    clean = mask_source(body)
    # Remove any `__shared__ union { ... } name;` blocks so their interior fields aren't flagged.
    while True:
        m = re.search(r"\b__shared__\s+(?:union|struct)(?:\s+\w+)?\s*\{", clean)
        if not m:
            break
        bo = clean.find("{", m.start())
        bc = find_matching(clean, bo, "{", "}")
        if bc < 0:
            break
        semi = clean.find(";", bc + 1)
        end = semi + 1 if semi >= 0 else bc + 1
        clean = clean[: m.start()] + " " * (end - m.start()) + clean[end:]
    # Strip single-line `__shared__` declarations
    clean = re.sub(r"\b__shared__\b[^;]*;", " ", clean)
    bad: List[str] = []
    pat = re.compile(
        r"(?:^|[;{])\s*(?:const\s+)?(?:float|double|int|unsigned(?:\s+int)?|uint\d+_t|int\d+_t|half2?|float[24]|uint[24]|int[24])\s+([A-Za-z_]\w*)\s*\[\s*[^\]]+\s*\]"
    )
    for m in pat.finditer(clean):
        bad.append(m.group(0).strip())
    return bad


# =============================================================================
# R1: Static Contract, ABI Lock, and Legacy Fence Audit
# =============================================================================

def audit_static_contract(
    hpp_src: str,
    hip_src: str,
    seams_src: str,
    seams_qwen4_src: str,
) -> List[Tuple[str, str]]:
    """Return list of (rule_id, detail) violations. Empty list == PASS."""
    errs: List[Tuple[str, str]] = []

    def add(rid: str, msg: str) -> None:
        errs.append((rid, msg))

    # --- 1. Header declaration & legacy preservation ---
    decl_r8 = extract_function_decl(hpp_src, HOST_NAME)
    if not decl_r8:
        add("R1-HPP-DECL", f"missing `{HOST_NAME}` declaration in imma_repack.hpp")
    else:
        expected_hpp_types = [
            "const ImmaGrMatDesc&", "const ImmaGrMatDesc&",
            "const ImmaCompactX&", "float*",
            "const float*", "float*", "float*",
            "const float*", "const float*",
            "float*", "float*",
            "int", "int",
            "float*", "size_t", "unsigned",
            "void*",
        ]
        got_types = [normalize_param_type(p) for p in split_top_level(decl_r8[1])]
        if got_types != expected_hpp_types:
            add("R1-HPP-SIG", f"`{HOST_NAME}` param types mismatch:\n  exp={expected_hpp_types}\n  got={got_types}")

    for legacy in ("imma_mixed2_gdn_conv_gates_r1", "imma_mixed2_gdn_conv_gates_r2", "imma_mixed2_gdn_conv_gates_rN"):
        if not extract_function_decl(hpp_src, legacy):
            add("R1-LEGACY-HPP", f"legacy declaration `{legacy}` missing from imma_repack.hpp")

    # --- 2. Kernel static invariants ---
    kdef = extract_function_def(hip_src, KERNEL_NAME)
    if not kdef:
        add("R1-KERNEL-MISSING", f"missing `{KERNEL_NAME}` definition in imma_repack.hip")
    else:
        kfull, _kparams, kbody = kdef
        kmasked = mask_source(kfull)
        kbmasked = mask_source(kbody)

        if not re.search(r"__global__\s+void\s+__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", kmasked):
            add("R1-KERNEL-LB", f"`{KERNEL_NAME}` must declare `__global__ void __launch_bounds__(256, 4)`")
        if re.search(r"\b__shfl\w*\s*\(", kbmasked):
            add("R1-KERNEL-0SHFL", f"`{KERNEL_NAME}` must be 0-__shfl (found __shfl call)")
        if re.search(r"\batomic[A-Za-z0-9_]*\s*\(", kbmasked):
            add("R1-KERNEL-0ATOMIC", f"`{KERNEL_NAME}` must be 0-atomic (found atomic* call)")
        local_arrs = find_local_arrays_in_body(kbody)
        if local_arrs:
            add("R1-KERNEL-0LMEM", f"`{KERNEL_NAME}` must have 0 thread-local arrays (found {local_arrs})")
        if not re.search(r"\b__shared__\s+union(?:\s+\w+)?\s*\{", kbmasked):
            add("R1-KERNEL-SMEM-UNION", f"`{KERNEL_NAME}` must use `__shared__ union` (sx[512] / sv[8][64])")
        if not re.search(r"static_assert\s*\(\s*sizeof\s*\([^)]+\)\s*(?:==|<=)\s*2048u?\b", kbmasked):
            add("R1-KERNEL-SMEM-ASSERT", f"`{KERNEL_NAME}` must `static_assert(sizeof(sm) <= 2048u)` (or == 2048u)")
        if not re.search(r"\bfmaf\s*\(", kbmasked) or not re.search(r"\b__fmul_rn\s*\(", kbmasked):
            add("R1-KERNEL-FMA", f"`{KERNEL_NAME}` single-seq conv4 must use `fmaf` + `__fmul_rn` for 0-ULP")
        if not re.search(r"\b(?:__popc|__builtin_popcount)\s*\(", kbmasked):
            add("R1-KERNEL-POPC", f"`{KERNEL_NAME}` arbitrary `snaps` bitmask must use compact `__popc` slot indexing")
        if re.search(r"\b__expf\s*\(", kbmasked):
            add("R1-KERNEL-NO-FASTEXPF", f"`{KERNEL_NAME}` must not use `__expf` (use `herd::musa_math::*` under __MUSA_ARCH__ and exact `expf` on host)")
        for fn in ("sigmoidf_fast", "expf_fast", "softplusf_fast"):
            if not re.search(r"herd::musa_math::" + fn + r"\s*\(", kbmasked):
                add("R1-KERNEL-SFU", f"`{KERNEL_NAME}` missing `herd::musa_math::{fn}` under `__MUSA_ARCH__`")
        if not re.search(r">\s*20\.0*f\b", kbmasked):
            add("R1-KERNEL-SOFTPLUS-GUARD", f"`{KERNEL_NAME}` missing `> 20.0f` softplus overflow saturation guard")
        # Ensure `if (blk >= nb_wqkv) return;` guard exists
        if not re.search(r"if\s*\(\s*\w+\s*>=\s*\w+\s*\)\s*return\s*;", kbmasked):
            add("R1-KERNEL-BLK-GUARD", f"`{KERNEL_NAME}` missing `blk >= nb_wqkv` early return guard")

    # --- 3. Host launcher definition ---
    hdef = extract_function_def(hip_src, HOST_NAME)
    if not hdef:
        add("R1-HOST-MISSING", f"missing `{HOST_NAME}` definition in imma_repack.hip")
    else:
        _, hparams, hbody = hdef
        hbmasked = mask_source(hbody)
        if KERNEL_NAME not in hbmasked:
            add("R1-HOST-LAUNCH", f"`{HOST_NAME}` does not launch `{KERNEL_NAME}`")
        # Ensure grid is nb_wqkv (192-CTA LPT), NEVER nb_wqkv + 1
        if re.search(r"nb_wqkv\s*\+\s*1", hbmasked):
            add("R1-HOST-GRID-LPT", f"`{HOST_NAME}` must launch exact `nb_wqkv` CTAs, never `nb_wqkv + 1`")

    # --- 4. C ABI export in seams.cpp & exact parity with seams_qwen4.cpp weak decl ---
    weak_decl = extract_function_decl(seams_qwen4_src, C_ABI_NAME)
    if not weak_decl:
        add("R1-QWEN4-WEAK-MISSING", f"weak declaration `{C_ABI_NAME}` missing in features/leapquant-v3/src/seams_qwen4.cpp")
    cdef = extract_function_def(seams_src, C_ABI_NAME)
    if not cdef:
        add("R1-SEAMS-CABI-MISSING", f"missing `{C_ABI_NAME}` export in features/grouped-moe/src/seams.cpp")
    else:
        cfull, cparams, cbody = cdef
        cmasked = mask_source(cfull)
        cbmasked = mask_source(cbody)
        if not re.search(r'extern\s+"C"', cfull):
            add("R1-SEAMS-EXTERNC", f"`{C_ABI_NAME}` must be `extern \"C\"`")
        if not re.search(r'visibility\s*\(\s*"default"\s*\)', cfull):
            add("R1-SEAMS-VIS", f"`{C_ABI_NAME}` must carry `__attribute__((visibility(\"default\")))`")
        if not re.search(r"\bnoexcept\b", cfull[: cfull.find("{")]):
            add("R1-SEAMS-NOEXCEPT", f"`{C_ABI_NAME}` must be `noexcept`")
        if weak_decl:
            w_types = [normalize_param_type(p) for p in split_top_level(weak_decl[1])]
            c_types = [normalize_param_type(p) for p in split_top_level(cparams)]
            if w_types != c_types:
                add(
                    "R1-SEAMS-ABI-PARITY",
                    f"`{C_ABI_NAME}` ABI mismatch vs seams_qwen4.cpp weak decl:\n"
                    f"  seams_qwen4={w_types}\n  seams_cpp  ={c_types}",
                )
        if not re.search(r"rows\s*<\s*5\s*\|\|\s*rows\s*>\s*8|rows\s*>=\s*5\s*&&\s*rows\s*<=\s*8", cbmasked):
            add("R1-SEAMS-ROWS-GATE", f"`{C_ABI_NAME}` must gate `rows in [5..8]`")
        if "tp2_lookup_dense" not in cbmasked:
            add("R1-SEAMS-TP2-GUARD", f"`{C_ABI_NAME}` must reject TP2 weights via `tp2_lookup_dense`")
        if "imma_lookup_u4_dense" not in cbmasked or "imma_lookup_u8" not in cbmasked:
            add("R1-SEAMS-LOOKUP", f"`{C_ABI_NAME}` must look up U4 dense + U8 metadata")
        if "is_u3" not in cbmasked:
            add("R1-SEAMS-U3-REJECT", f"`{C_ABI_NAME}` must reject `u4_wqkv->is_u3`")
        if not re.search(r"imma_quant_compact_u8(?:_gdn_scratch)?|imma_mixed2_gdn_conv_gates_r8", cbmasked):
            add("R1-SEAMS-QUANT", f"`{C_ABI_NAME}` must quantize `x` via compact U8 quantizer")
        if not re.search(r"imma_mixed2_(?:u4u8_prequant_gdn_conv_r8|gdn_conv_gates_r8)", cbmasked):
            add("R1-SEAMS-DISPATCH", f"`{C_ABI_NAME}` must dispatch to `{HOST_NAME}` (or r8 wrapper)")

    # --- 5. Legacy rN fence (must remain strictly <= 4 to preserve m10d/x30d/x31d locks) ---
    old_preq = extract_function_def(hip_src, "imma_mixed2_u4u8_prequant_gdn_conv_rN")
    if not old_preq:
        add("R1-LEGACY-PRN-MISSING", "legacy `imma_mixed2_u4u8_prequant_gdn_conv_rN` missing")
    else:
        b = mask_source(old_preq[2])
        if re.search(r"rows\s*<=\s*[5-9]|rows\s*==\s*[5-8]|rows\s*>\s*[5-9]", b):
            add("R1-LEGACY-PRN-WIDENED", "legacy `imma_mixed2_u4u8_prequant_gdn_conv_rN` must remain strictly rows 3..4")

    old_cabi = extract_function_def(seams_src, "herd_imma_gdn_mixed2_conv_gates_rN")
    if not old_cabi:
        add("R1-LEGACY-CABI-MISSING", "legacy `herd_imma_gdn_mixed2_conv_gates_rN` missing in seams.cpp")
    else:
        b = mask_source(old_cabi[2])
        if not re.search(r"rows\s*<\s*1\s*\|\|\s*rows\s*>\s*4", b):
            add("R1-LEGACY-CABI-WIDENED", "legacy `herd_imma_gdn_mixed2_conv_gates_rN` must keep `rows < 1 || rows > 4` fence")

    return errs


# =============================================================================
# C++20 256-Fiber ucontext 0-ULP + mprotect Oracle Harness (R2)
# =============================================================================

FIBER_256_PRELUDE = r'''
#define _GNU_SOURCE
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <stdexcept>
#include <functional>
#include <ucontext.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static

using std::size_t;
using cudaStream_t = void*;

struct Dim3 { int x, y, z; };
static Dim3 threadIdx{0, 0, 0};
static Dim3 blockIdx{0, 0, 0};

struct alignas(16) uint4 {
    uint32_t x, y, z, w;
    uint4() = default;
    uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) : x(a), y(b), z(c), w(d) {}
};
static inline uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return uint4(a, b, c, d);
}

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t s = c;
    s += ((a >>  0) & 0xFFu) * ((b >>  0) & 0xFFu);
    s += ((a >>  8) & 0xFFu) * ((b >>  8) & 0xFFu);
    s += ((a >> 16) & 0xFFu) * ((b >> 16) & 0xFFu);
    s += ((a >> 24) & 0xFFu) * ((b >> 24) & 0xFFu);
    return s;
}

static inline int __popc(unsigned int x) {
    return __builtin_popcount(x);
}

// Strict single-rounding multiply matching CUDA/MUSA __fmul_rn (compiled with -ffp-contract=off).
static inline float __fmul_rn(float a, float b) {
    volatile float p = a * b;
    return p;
}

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
};

struct ImmaCompactX {
    const uint32_t* x_u32 = nullptr;
    const float* x_scales = nullptr;
    const uint32_t* x_sums = nullptr;
    int rows = 0;
    int n_in = 0;
};

// 2,048 B shared memory pool poisoned to 0xA5 before every CTA execution.
alignas(16) static uint8_t g_smem_pool[2048];

static constexpr int kFib = 256;
static constexpr size_t kStackSz = 128 * 1024;
struct Fiber {
    ucontext_t ctx;
    char* stack;
    int state; // 0=ready, 1=barrier, 2=done
};
static Fiber g_fib[kFib];
static ucontext_t g_sched_ctx;
static std::function<void()> g_cta_body;
static int g_current_lane = 0;
static long long g_swaps = 0;
static int g_deadlock = 0;
static bool g_stacks_ready = false;

static int g_sched_mode = 0;
static bool g_poison_smem = true;
static int g_last_grid = 0;
static int g_last_block = 0;
static size_t g_last_smem = 0;
static int g_launch_count = 0;

static void sched_alloc_stacks() {
    if (g_stacks_ready) return;
    for (int i = 0; i < kFib; ++i) {
        void* p = mmap(nullptr, kStackSz, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) { std::perror("mmap stack"); std::abort(); }
        g_fib[i].stack = static_cast<char*>(p);
    }
    g_stacks_ready = true;
}

static void fiber_entry() {
    const int lane = g_current_lane;
    g_cta_body();
    g_fib[lane].state = 2;
    swapcontext(&g_fib[lane].ctx, &g_sched_ctx);
    std::abort();
}

static inline void __syncthreads() {
    const int lane = g_current_lane;
    g_fib[lane].state = 1;
    swapcontext(&g_fib[lane].ctx, &g_sched_ctx);
}

static void run_cta_256(int bx, int sched_mode, bool poison_smem, const std::function<void()>& fn) {
    sched_alloc_stacks();
    if (poison_smem) {
        std::memset(g_smem_pool, 0xA5, sizeof(g_smem_pool));
    }
    g_cta_body = fn;
    g_deadlock = 0;
    g_swaps = 0;
    blockIdx = {bx, 0, 0};
    for (int i = 0; i < kFib; ++i) {
        g_fib[i].state = 0;
        if (getcontext(&g_fib[i].ctx) != 0) { std::perror("getcontext"); std::abort(); }
        g_fib[i].ctx.uc_stack.ss_sp = g_fib[i].stack;
        g_fib[i].ctx.uc_stack.ss_size = kStackSz;
        g_fib[i].ctx.uc_link = &g_sched_ctx;
        makecontext(&g_fib[i].ctx, fiber_entry, 0);
    }
    int phase = 0;
    while (true) {
        int ready = 0, barr = 0, done = 0;
        for (int i = 0; i < kFib; ++i) {
            if (g_fib[i].state == 0) ++ready;
            else if (g_fib[i].state == 1) ++barr;
            else if (g_fib[i].state == 2) ++done;
        }
        if (done == kFib) break;
        if (g_swaps > 80000000LL) { g_deadlock = 1; break; }
        if (ready == 0) {
            if (barr == kFib) {
                for (int i = 0; i < kFib; ++i) g_fib[i].state = 0;
                ++phase;
                continue;
            }
            g_deadlock = 1;
            break;
        }
        int pick = -1;
        if (sched_mode == 0) {
            for (int i = 0; i < kFib; ++i) if (g_fib[i].state == 0) { pick = i; break; }
        } else if (sched_mode == 1) {
            for (int i = kFib - 1; i >= 0; --i) if (g_fib[i].state == 0) { pick = i; break; }
        } else {
            const int start = (phase * 73 + 19) & (kFib - 1);
            for (int k = 0; k < kFib; ++k) {
                const int idx = (start + k * 101) & (kFib - 1);
                if (g_fib[idx].state == 0) { pick = idx; break; }
            }
        }
        if (pick < 0) { g_deadlock = 1; break; }
        g_current_lane = pick;
        threadIdx = {pick, 0, 0};
        swapcontext(&g_sched_ctx, &g_fib[pick].ctx);
        ++g_swaps;
    }
    if (g_deadlock) throw std::runtime_error("256-fiber barrier deadlock (divergent __syncthreads)");
}

template <typename Fn>
static void dispatch_256fiber_grid(unsigned grid, unsigned block, size_t smem, cudaStream_t, Fn&& fn) {
    g_last_grid = int(grid);
    g_last_block = int(block);
    g_last_smem = smem;
    ++g_launch_count;
    if (block != 256u) {
        throw std::runtime_error("unexpected blockDim != 256: " + std::to_string(block));
    }
    std::function<void()> body = std::forward<Fn>(fn);
    for (int bx = 0; bx < int(grid); ++bx) {
        run_cta_256(bx, g_sched_mode, g_poison_smem, body);
    }
}
'''

FIBER_256_ORACLE_MAIN = r'''
// ============================================================================
// Independent Pure-Scalar U4/U8 Contig64 Packers & 0-ULP Ground-Truth Oracle
// ============================================================================

struct Lcg {
    uint32_t s;
    explicit Lcg(uint32_t seed) : s(seed) {}
    uint32_t next() {
        s = s * 1664525u + 1013904223u;
        return s;
    }
    float uniform(float lo, float hi) {
        const float u = float(next() & 0xFFFFFFu) / float(0x1000000u);
        return lo + u * (hi - lo);
    }
};

struct PackedU4Buf {
    std::vector<uint8_t> raw; // [packed uint4 data | scales | wsums]
    size_t scales_off = 0;
    size_t wsums_off = 0;
    int n_out = 0;
    int n_pad = 0;
};

struct PackedU8Buf {
    std::vector<uint8_t> raw;
    size_t scales_off = 0;
    size_t wsums_off = 0;
    int n_out = 0;
    int n_pad = 0;
};

// Pack logical U4 weights w_u4[mr * 2048 + c] (values 0..15) into Contig64 layout:
//   uint4 index = blk * 16 * 256 + kt * 256 + (r64 * 4 + k4)
//   word wo = c >> 2; kt = wo >> 5; rem = wo & 31; k4 = rem & 3; g8 = rem >> 3; is_hi = (rem >> 2) & 1; b = c & 3.
static PackedU4Buf pack_u4_contig64_2048(const std::vector<uint8_t>& w_u4,
                                         const std::vector<float>& scales,
                                         int n_out, int n_pad) {
    PackedU4Buf out;
    out.n_out = n_out;
    out.n_pad = n_pad;
    const int nb = n_pad >> 6;
    const size_t data_bytes = size_t(nb) * 16u * 256u * sizeof(uint4);
    out.scales_off = (data_bytes + 15u) & ~size_t(15u);
    const size_t scales_bytes = size_t(n_pad) * sizeof(float);
    out.wsums_off = (out.scales_off + scales_bytes + 15u) & ~size_t(15u);
    const size_t total = out.wsums_off + size_t(n_pad) * sizeof(uint32_t);
    out.raw.assign(total, 0u);

    auto* wp = reinterpret_cast<uint4*>(out.raw.data());
    auto* sc = reinterpret_cast<float*>(out.raw.data() + out.scales_off);
    auto* ws = reinterpret_cast<uint32_t*>(out.raw.data() + out.wsums_off);

    for (int mr = 0; mr < n_out; ++mr) {
        sc[mr] = scales[mr];
        uint32_t sum = 0u;
        const int blk = mr >> 6;
        const int r64 = mr & 63;
        for (int c = 0; c < 2048; ++c) {
            const uint8_t nib = w_u4[size_t(mr) * 2048u + size_t(c)] & 0xFu;
            sum += uint32_t(nib);
            const int wo = c >> 2;
            const int b = c & 3;
            const int kt = wo >> 5;
            const int rem = wo & 31;
            const int k4 = rem & 3;
            const int g8 = rem >> 3;
            const int is_hi = (rem >> 2) & 1;
            uint4& cell = wp[(size_t(blk) * 16u + size_t(kt)) * 256u + size_t(r64 * 4 + k4)];
            uint32_t* lane = (g8 == 0) ? &cell.x : (g8 == 1) ? &cell.y : (g8 == 2) ? &cell.z : &cell.w;
            *lane |= uint32_t(nib) << (b * 8 + is_hi * 4);
        }
        ws[mr] = sum;
    }
    return out;
}

// Pack logical U8 weights w_u8[mr * 2048 + c] (values 0..255) into Contig64 layout (ba_np = 64):
//   uint4 index = j * 256 + mr * 4 + k4i
//   word wo = c >> 2; j = wo >> 4 (0..31); rem = wo & 15; k4i = rem & 3; g4 = rem >> 2; b = c & 3.
static PackedU8Buf pack_u8_contig64_2048(const std::vector<uint8_t>& w_u8,
                                         const std::vector<float>& scales,
                                         int n_out, int n_pad) {
    PackedU8Buf out;
    out.n_out = n_out;
    out.n_pad = n_pad;
    const size_t data_bytes = 32u * 256u * sizeof(uint4); // n_pad == 64 -> 1 block of 64 rows
    out.scales_off = (data_bytes + 15u) & ~size_t(15u);
    const size_t scales_bytes = size_t(n_pad) * sizeof(float);
    out.wsums_off = (out.scales_off + scales_bytes + 15u) & ~size_t(15u);
    const size_t total = out.wsums_off + size_t(n_pad) * sizeof(uint32_t);
    out.raw.assign(total, 0u);

    auto* wp = reinterpret_cast<uint4*>(out.raw.data());
    auto* sc = reinterpret_cast<float*>(out.raw.data() + out.scales_off);
    auto* ws = reinterpret_cast<uint32_t*>(out.raw.data() + out.wsums_off);

    for (int mr = 0; mr < n_out; ++mr) {
        sc[mr] = scales[mr];
        uint32_t sum = 0u;
        for (int c = 0; c < 2048; ++c) {
            const uint8_t val = w_u8[size_t(mr) * 2048u + size_t(c)];
            sum += uint32_t(val);
            const int wo = c >> 2;
            const int b = c & 3;
            const int j = wo >> 4;
            const int rem = wo & 15;
            const int k4i = rem & 3;
            const int g4 = rem >> 2;
            uint4& cell = wp[size_t(j) * 256u + size_t(mr * 4 + k4i)];
            uint32_t* lane = (g4 == 0) ? &cell.x : (g4 == 1) ? &cell.y : (g4 == 2) ? &cell.z : &cell.w;
            *lane |= uint32_t(val) << (b * 8);
        }
        ws[mr] = sum;
    }
    return out;
}

template <typename T>
struct GuardedBuf {
    void* map_base = nullptr;
    size_t map_len = 0;
    T* ptr = nullptr;
    size_t count = 0;

    void alloc(size_t n) {
        release();
        count = n;
        const size_t ps = size_t(sysconf(_SC_PAGESIZE));
        const size_t bytes = n * sizeof(T);
        const size_t data_pages = (bytes == 0) ? 1u : ((bytes + ps - 1u) / ps);
        map_len = (data_pages + 1u) * ps;
        map_base = mmap(nullptr, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (map_base == MAP_FAILED) { std::perror("mmap guarded"); std::abort(); }
        uint8_t* guard = static_cast<uint8_t*>(map_base) + data_pages * ps;
        if (mprotect(guard, ps, PROT_NONE) != 0) { std::perror("mprotect guard"); std::abort(); }
        ptr = reinterpret_cast<T*>(guard - bytes);
    }
    void release() {
        if (map_base) {
            munmap(map_base, map_len);
            map_base = nullptr;
            ptr = nullptr;
            map_len = 0;
            count = 0;
        }
    }
    ~GuardedBuf() { release(); }
};

struct OracleCase {
    const char* name;
    int rows;
    int k_heads;
    int v_heads;
    unsigned snaps;
    bool null_snap_ptr;
    size_t extra_snap_gap; // extra floats added to snap_stride beyond conv_dim*3
    int val_profile;       // 0=random, 1=all0/x80, 2=all15/xFF, 3=all0/x00, 4=neg+dt>20, 5=fma_cancel
    float wqkv_os;
    float ba_os;
    int sched_mode;
    bool use_mprotect;
};

static std::string cmp_f32_exact(const char* tag, const float* exp, const float* got, size_t n) {
    if (std::memcmp(exp, got, n * sizeof(float)) == 0) return "";
    for (size_t i = 0; i < n; ++i) {
        uint32_t ue = 0u, ug = 0u;
        std::memcpy(&ue, exp + i, 4);
        std::memcpy(&ug, got + i, 4);
        if (ue != ug) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "%s 0-ULP mismatch at idx=%zu: exp=%.9g(0x%08x) got=%.9g(0x%08x)",
                          tag, i, exp[i], ue, got[i], ug);
            return std::string(buf);
        }
    }
    return std::string(tag) + " memcmp mismatch";
}

static std::string run_oracle_case(const OracleCase& cs, uint32_t seed) {
    Lcg rng(seed);
    const int rows = cs.rows;
    const int k_heads = cs.k_heads;
    const int v_heads = cs.v_heads;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    const int wqkv_n_out = conv_dim + d_inner;
    const int ba_n_out = 2 * v_heads;
    const int nb_wqkv = wqkv_n_out >> 6;

    // 1. Construct logical weights & activations
    std::vector<uint8_t> w_u4(size_t(wqkv_n_out) * 2048u);
    std::vector<float> w_u4_sc(wqkv_n_out);
    std::vector<uint8_t> w_u8(size_t(ba_n_out) * 2048u);
    std::vector<float> w_u8_sc(ba_n_out);
    std::vector<uint8_t> x_u8(size_t(rows) * 2048u);
    std::vector<float> x_sc(rows);
    std::vector<float> conv_w(size_t(conv_dim) * 4u);
    std::vector<float> past_init(size_t(conv_dim) * 3u);
    std::vector<float> dt(v_heads), a(v_heads);

    for (size_t i = 0; i < w_u4.size(); ++i) {
        if (cs.val_profile == 1 || cs.val_profile == 3) w_u4[i] = 0u;
        else if (cs.val_profile == 2) w_u4[i] = 15u;
        else if (cs.val_profile == 5) w_u4[i] = uint8_t((i & 1u) ? 9u : 7u);
        else w_u4[i] = uint8_t(rng.next() & 0xFu);
    }
    for (size_t i = 0; i < w_u8.size(); ++i) {
        if (cs.val_profile == 1) w_u8[i] = 128u;
        else if (cs.val_profile == 2) w_u8[i] = 255u;
        else if (cs.val_profile == 3) w_u8[i] = 0u;
        else w_u8[i] = uint8_t(rng.next() & 0xFFu);
    }
    for (size_t i = 0; i < x_u8.size(); ++i) {
        if (cs.val_profile == 1) x_u8[i] = 128u;
        else if (cs.val_profile == 2) x_u8[i] = 255u;
        else if (cs.val_profile == 3) x_u8[i] = 0u;
        else if (cs.val_profile == 5) x_u8[i] = uint8_t(128u + ((i & 3u) ? 3u : 0u));
        else x_u8[i] = uint8_t(rng.next() & 0xFFu);
    }
    for (int m = 0; m < wqkv_n_out; ++m) {
        w_u4_sc[m] = (cs.val_profile == 5) ? (1.0f / 2048.0f) : rng.uniform(1e-4f, 5e-3f);
    }
    for (int m = 0; m < ba_n_out; ++m) {
        w_u8_sc[m] = rng.uniform(1e-5f, 3e-4f);
    }
    for (int r = 0; r < rows; ++r) {
        x_sc[r] = (cs.val_profile == 5) ? 1.0f : rng.uniform(0.01f, 0.25f);
    }
    for (int h = 0; h < v_heads; ++h) {
        if (cs.val_profile == 4) {
            // Alternate extreme dt > 20 (triggers softplus saturation guard) and normal dt
            dt[h] = (h & 1) ? 95.5f : -1.75f;
            a[h] = (h & 1) ? -0.02f : -0.35f;
        } else {
            dt[h] = (h % 5 == 0) ? 24.5f : rng.uniform(-2.0f, 3.0f);
            a[h] = rng.uniform(-0.5f, -0.01f);
        }
    }
    for (int mr = 0; mr < conv_dim; ++mr) {
        if (cs.val_profile == 5) {
            // Craft catastrophic-cancellation FMA-sensitive taps:
            // s0*wc0 + s1*wc1 cancels near 0 while carrying fractional low bits where
            // fmaf(s1, wc1, __fmul_rn(s0, wc0)) differs by >= 1 ULP from non-FMA mul+add.
            const float base = 1.0f + float((mr & 7) + 1) * 1.1920929e-7f; // 1 + k*2^-23
            conv_w[size_t(mr) * 4u + 0u] = base;
            conv_w[size_t(mr) * 4u + 1u] = -base;
            conv_w[size_t(mr) * 4u + 2u] = 1.0f + 3.0f * 1.1920929e-7f;
            conv_w[size_t(mr) * 4u + 3u] = -1.0f + 5.0f * 1.1920929e-7f;
            past_init[size_t(mr) * 3u + 0u] = base;
            past_init[size_t(mr) * 3u + 1u] = base;
            past_init[size_t(mr) * 3u + 2u] = 1.0f - 7.0f * 1.1920929e-7f;
        } else {
            for (int t = 0; t < 4; ++t) conv_w[size_t(mr) * 4u + size_t(t)] = rng.uniform(-0.6f, 0.6f);
            for (int t = 0; t < 3; ++t) past_init[size_t(mr) * 3u + size_t(t)] = rng.uniform(-1.2f, 1.2f);
        }
    }

    auto packed_u4 = pack_u4_contig64_2048(w_u4, w_u4_sc, wqkv_n_out, wqkv_n_out);
    auto packed_u8 = pack_u8_contig64_2048(w_u8, w_u8_sc, ba_n_out, 64);

    // Pack compact X
    std::vector<uint32_t> x_u32_vec(size_t(rows) * 512u);
    std::vector<uint32_t> x_sums_vec(rows, 0u);
    for (int r = 0; r < rows; ++r) {
        uint32_t s = 0u;
        for (int wo = 0; wo < 512; ++wo) {
            const uint8_t b0 = x_u8[size_t(r) * 2048u + size_t(wo * 4 + 0)];
            const uint8_t b1 = x_u8[size_t(r) * 2048u + size_t(wo * 4 + 1)];
            const uint8_t b2 = x_u8[size_t(r) * 2048u + size_t(wo * 4 + 2)];
            const uint8_t b3 = x_u8[size_t(r) * 2048u + size_t(wo * 4 + 3)];
            s += uint32_t(b0) + uint32_t(b1) + uint32_t(b2) + uint32_t(b3);
            x_u32_vec[size_t(r) * 512u + size_t(wo)] =
                uint32_t(b0) | (uint32_t(b1) << 8) | (uint32_t(b2) << 16) | (uint32_t(b3) << 24);
        }
        x_sums_vec[r] = s;
    }

    // 2. Pure scalar mathematical ground-truth
    const float kCanary = -13.375f;
    const unsigned active_snaps = cs.null_snap_ptr ? 0u : (cs.snaps & ((1u << unsigned(rows)) - 1u));
    const size_t n_snap_slots = size_t(__builtin_popcount(active_snaps));
    const size_t snap_stride = size_t(conv_dim) * 3u + cs.extra_snap_gap;

    std::vector<float> exp_qkv_gate(size_t(rows) * size_t(wqkv_n_out), kCanary);
    std::vector<float> exp_qkv_out(size_t(rows) * size_t(conv_dim), kCanary);
    std::vector<float> exp_past = past_init;
    std::vector<float> exp_snap(n_snap_slots * snap_stride, kCanary);
    std::vector<float> exp_beta(size_t(rows) * size_t(v_heads), kCanary);
    std::vector<float> exp_alpha(size_t(rows) * size_t(v_heads), kCanary);

    // U8 beta_alpha ground-truth
    for (int ba_row = 0; ba_row < ba_n_out; ++ba_row) {
        const float ws = w_u8_sc[ba_row] * cs.ba_os;
        for (int r = 0; r < rows; ++r) {
            int64_t sdot = 0;
            for (int c = 0; c < 2048; ++c) {
                const int64_t wv = int64_t(w_u8[size_t(ba_row) * 2048u + size_t(c)]) - 128;
                const int64_t xv = int64_t(x_u8[size_t(r) * 2048u + size_t(c)]) - 128;
                sdot += wv * xv;
            }
            const float vb = float(int32_t(sdot)) * (ws * x_sc[r]);
            if (ba_row < v_heads) {
                exp_beta[size_t(r) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + std::expf(-vb));
            } else {
                const int h = ba_row - v_heads;
                const float g = vb + dt[h];
                const float sp = (g > 20.0f) ? g : std::logf(1.0f + std::expf(g));
                exp_alpha[size_t(r) * size_t(v_heads) + size_t(h)] = std::expf(sp * a[h]);
            }
        }
    }

    // U4 wqkv_gate + single-seq causal conv4 + arbitrary snaps bitmask ground-truth
    for (int mr = 0; mr < wqkv_n_out; ++mr) {
        const float ws = w_u4_sc[mr] * cs.wqkv_os;
        float vr_row[8] = {};
        for (int r = 0; r < rows; ++r) {
            int64_t sdot = 0;
            for (int c = 0; c < 2048; ++c) {
                const int64_t wv = int64_t(w_u4[size_t(mr) * 2048u + size_t(c)]) - 8;
                const int64_t xv = int64_t(x_u8[size_t(r) * 2048u + size_t(c)]) - 128;
                sdot += wv * xv;
            }
            vr_row[r] = float(int32_t(sdot)) * (ws * x_sc[r]);
        }
        if (mr < conv_dim) {
            const float wc0 = conv_w[size_t(mr) * 4u + 0u];
            const float wc1 = conv_w[size_t(mr) * 4u + 1u];
            const float wc2 = conv_w[size_t(mr) * 4u + 2u];
            const float wc3 = conv_w[size_t(mr) * 4u + 3u];
            float s0 = exp_past[size_t(mr) * 3u + 0u];
            float s1 = exp_past[size_t(mr) * 3u + 1u];
            float s2 = exp_past[size_t(mr) * 3u + 2u];
            for (int r = 0; r < rows; ++r) {
                const float vr = vr_row[r];
                const float sum = std::fmaf(vr, wc3, std::fmaf(s2, wc2, std::fmaf(s1, wc1, __fmul_rn(s0, wc0))));
                s0 = s1;
                s1 = s2;
                s2 = vr;
                if (!cs.null_snap_ptr && ((cs.snaps >> r) & 1u)) {
                    const size_t slot = size_t(__builtin_popcount(cs.snaps & ((1u << r) - 1u)));
                    float* dst = exp_snap.data() + slot * snap_stride + size_t(mr) * 3u;
                    dst[0] = s0;
                    dst[1] = s1;
                    dst[2] = s2;
                }
                exp_qkv_out[size_t(r) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + std::expf(-sum)));
            }
            exp_past[size_t(mr) * 3u + 0u] = s0;
            exp_past[size_t(mr) * 3u + 1u] = s1;
            exp_past[size_t(mr) * 3u + 2u] = s2;
        } else {
            for (int r = 0; r < rows; ++r) {
                exp_qkv_gate[size_t(r) * size_t(wqkv_n_out) + size_t(mr)] = vr_row[r];
            }
        }
    }

    // 3. Allocate target buffers (tight mprotect PROT_NONE when requested)
    GuardedBuf<uint32_t> g_xu32;
    GuardedBuf<float> g_xsc;
    GuardedBuf<uint32_t> g_xsu;
    GuardedBuf<float> g_qkv_gate, g_qkv_out, g_past, g_snap, g_alpha, g_beta;

    std::vector<float> v_qkv_gate, v_qkv_out, v_past, v_snap, v_alpha, v_beta;

    const uint32_t* p_xu32 = nullptr;
    const float* p_xsc = nullptr;
    const uint32_t* p_xsu = nullptr;
    float *p_qkv_gate = nullptr, *p_qkv_out = nullptr, *p_past = nullptr;
    float *p_snap = nullptr, *p_alpha = nullptr, *p_beta = nullptr;

    if (cs.use_mprotect) {
        g_xu32.alloc(x_u32_vec.size());
        std::memcpy(g_xu32.ptr, x_u32_vec.data(), x_u32_vec.size() * sizeof(uint32_t));
        g_xsc.alloc(x_sc.size());
        std::memcpy(g_xsc.ptr, x_sc.data(), x_sc.size() * sizeof(float));
        g_xsu.alloc(x_sums_vec.size());
        std::memcpy(g_xsu.ptr, x_sums_vec.data(), x_sums_vec.size() * sizeof(uint32_t));

        g_qkv_gate.alloc(exp_qkv_gate.size());
        std::fill(g_qkv_gate.ptr, g_qkv_gate.ptr + g_qkv_gate.count, kCanary);
        g_qkv_out.alloc(exp_qkv_out.size());
        std::fill(g_qkv_out.ptr, g_qkv_out.ptr + g_qkv_out.count, kCanary);
        g_past.alloc(past_init.size());
        std::memcpy(g_past.ptr, past_init.data(), past_init.size() * sizeof(float));
        g_alpha.alloc(exp_alpha.size());
        std::fill(g_alpha.ptr, g_alpha.ptr + g_alpha.count, kCanary);
        g_beta.alloc(exp_beta.size());
        std::fill(g_beta.ptr, g_beta.ptr + g_beta.count, kCanary);

        p_xu32 = g_xu32.ptr;
        p_xsc = g_xsc.ptr;
        p_xsu = g_xsu.ptr;
        p_qkv_gate = g_qkv_gate.ptr;
        p_qkv_out = g_qkv_out.ptr;
        p_past = g_past.ptr;
        p_alpha = g_alpha.ptr;
        p_beta = g_beta.ptr;
        if (!cs.null_snap_ptr) {
            g_snap.alloc(exp_snap.size());
            std::fill(g_snap.ptr, g_snap.ptr + g_snap.count, kCanary);
            p_snap = g_snap.ptr;
        }
    } else {
        v_qkv_gate.assign(exp_qkv_gate.size(), kCanary);
        v_qkv_out.assign(exp_qkv_out.size(), kCanary);
        v_past = past_init;
        v_alpha.assign(exp_alpha.size(), kCanary);
        v_beta.assign(exp_beta.size(), kCanary);
        if (!cs.null_snap_ptr) v_snap.assign(exp_snap.size(), kCanary);

        p_xu32 = x_u32_vec.data();
        p_xsc = x_sc.data();
        p_xsu = x_sums_vec.data();
        p_qkv_gate = v_qkv_gate.data();
        p_qkv_out = v_qkv_out.data();
        p_past = v_past.data();
        p_alpha = v_alpha.data();
        p_beta = v_beta.data();
        p_snap = cs.null_snap_ptr ? nullptr : v_snap.data();
    }

    ImmaGrMatDesc d_wqkv{
        packed_u4.raw.data(), packed_u4.scales_off, packed_u4.wsums_off,
        2048, wqkv_n_out, wqkv_n_out, true, cs.wqkv_os, false
    };
    ImmaGrMatDesc d_ba{
        packed_u8.raw.data(), packed_u8.scales_off, packed_u8.wsums_off,
        2048, ba_n_out, 64, false, cs.ba_os, false
    };
    ImmaCompactX cx{p_xu32, p_xsc, p_xsu, rows, 2048};

    int fake_stream = 1;
    g_sched_mode = cs.sched_mode;
    g_poison_smem = true;
    g_launch_count = 0;

    const bool ok = imma_mixed2_u4u8_prequant_gdn_conv_r8(
        d_wqkv, d_ba, cx, p_qkv_gate, conv_w.data(), p_past, p_qkv_out,
        dt.data(), a.data(), p_alpha, p_beta,
        k_heads, v_heads, p_snap, snap_stride, cs.snaps, &fake_stream);
    if (!ok) return std::string(cs.name) + ": host launcher returned false";
    if (g_launch_count != 1 || g_last_grid != nb_wqkv || g_last_block != 256) {
        return std::string(cs.name) + ": bad launch config count=" + std::to_string(g_launch_count) +
               " grid=" + std::to_string(g_last_grid) + "(exp " + std::to_string(nb_wqkv) +
               ") block=" + std::to_string(g_last_block);
    }

    std::string e;
    if (!(e = cmp_f32_exact("qkv_out", exp_qkv_out.data(), p_qkv_out, exp_qkv_out.size())).empty())
        return std::string(cs.name) + ": " + e;
    if (!(e = cmp_f32_exact("past", exp_past.data(), p_past, exp_past.size())).empty())
        return std::string(cs.name) + ": " + e;
    if (!(e = cmp_f32_exact("qkv_gate_out", exp_qkv_gate.data(), p_qkv_gate, exp_qkv_gate.size())).empty())
        return std::string(cs.name) + ": " + e;
    if (!(e = cmp_f32_exact("beta_out", exp_beta.data(), p_beta, exp_beta.size())).empty())
        return std::string(cs.name) + ": " + e;
    if (!(e = cmp_f32_exact("alpha_out", exp_alpha.data(), p_alpha, exp_alpha.size())).empty())
        return std::string(cs.name) + ": " + e;
    if (!cs.null_snap_ptr && !exp_snap.empty()) {
        if (!(e = cmp_f32_exact("snap_past", exp_snap.data(), p_snap, exp_snap.size())).empty())
            return std::string(cs.name) + ": " + e;
    }
    return "";
}

static bool verify_mprotect_positive_witness() {
    pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
#ifdef __linux__
        prctl(PR_SET_DUMPABLE, 0);
#endif
        GuardedBuf<uint32_t> gb;
        gb.alloc(5);
        volatile uint32_t* p = gb.ptr;
        p[4] = 42u;
        volatile uint32_t boom = p[5]; // 1-word OOB into PROT_NONE guard page
        (void)boom;
        _exit(0);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFSIGNALED(status) && (WTERMSIG(status) == SIGSEGV || WTERMSIG(status) == SIGBUS);
}

int main(int argc, char** argv) {
    const std::string mode = (argc > 1) ? argv[1] : "all";

    if (mode == "witness") {
        if (!verify_mprotect_positive_witness()) {
            std::fprintf(stderr, "FAIL: mprotect 1-word OOB positive witness did not SIGSEGV\n");
            return 2;
        }
        std::printf("OK_WITNESS\n");
        return 0;
    }

    // Compact Constrained Combinatorial table covering Algorithm G axes:
    //   rows {5,6,7,8} x snaps {0, 0x1, 0x15, 0x55, 0xAA, 0xFF, 0x80, 0xF0, null+0xFF}
    //   x geom {(2,4), (4,8), (16,32) full 192-CTA} x profiles {rand,0/x80,15/xFF,0/x00,neg+dt>20,fma_cancel}
    //   x sched {fwd, rev, shuf} x mprotect
    const OracleCase cases[] = {
        // Guard-paged tight mprotect cases first (guarantees deterministic SIGSEGV on any 1-element OOB!)
        {"r5_highbits_F0_mprot_shuf",     5,  2,  4, 0xF0u, false, 0,  0, 0.9f,   1.1f,  2, true},
        {"r5_allbits_FF_mprot_rev",       5,  2,  4, 0xFFu, false, 0,  0, 1.0f,   1.0f,  1, true},
        {"r6_snapsAA_mprot_fwd",          6,  2,  4, 0xAAu, false, 0,  4, 0.8f,   1.2f,  0, true},
        {"r7_snaps15_mprot_shuf",         7,  2,  4, 0x15u, false, 0,  0, 1.1f,   0.9f,  2, true},
        {"r8_single_bit80_mprot_rev",     8,  2,  4, 0x80u, false, 0,  0, 1.0f,   1.0f,  1, true},
        {"r5_nullsnap_FF_mprot_fwd",      5,  2,  4, 0xFFu, true,  0,  0, 1.0f,   1.0f,  0, true},
        // Extreme value & FMA cancellation & dt>20 softplus saturation witnesses
        {"r6_fma_cancel_snaps55_rev",     6,  2,  4, 0x55u, false, 8,  5, 1.0f,   1.0f,  1, false},
        {"r7_neg_dt_sat_snapsFF_shuf",    7,  4,  8, 0xFFu, false, 0,  4, -1.5f, -0.75f, 2, false},
        {"r5_all0_x80_snaps01_fwd",       5,  2,  4, 0x01u, false, 0,  1, 1.0f,   1.0f,  0, false},
        {"r8_all15_xFF_snaps00_rev",      8,  2,  4, 0x00u, false, 0,  2, 0.25f,  0.5f,  1, false},
        {"r6_all0_x00_nullsnap_shuf",     6,  2,  4, 0xFFu, true,  0,  3, 1.25f,  0.75f, 2, false},
        // Real Qwen4 192-CTA full grid (covers blk=0, 63, 64, 127, 128, 191!)
        {"qwen4_192cta_r5_snaps15_rev",   5, 16, 32, 0x15u, false, 0,  0, 0.75f,  1.25f, 1, false},
        {"qwen4_192cta_r8_snapsAA_shuf",  8, 16, 32, 0xAAu, false, 16, 0, 1.0f,   0.5f,  2, false},
    };

    const bool quick = (mode == "quick");
    int ran = 0;
    uint32_t seed = 0x2026402Au;
    for (const auto& cs : cases) {
        if (quick && cs.k_heads == 16) continue;
        std::string err = run_oracle_case(cs, seed);
        seed += 0x9E3779B9u;
        if (!err.empty()) {
            std::fprintf(stderr, "FAIL %s\n", err.c_str());
            return 1;
        }
        ++ran;
    }
    std::printf("OK_ORACLE ran=%d\n", ran);
    return 0;
}
'''


# =============================================================================
# R3: Host Dispatch & Rejection CCT Harnesses (`imma_repack.hip` + `seams.cpp`)
# =============================================================================

HOST_DISPATCH_PRELUDE = r'''
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)

using std::size_t;
using cudaStream_t = void*;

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
};

struct ImmaCompactX {
    const uint32_t* x_u32 = nullptr;
    const float* x_scales = nullptr;
    const uint32_t* x_sums = nullptr;
    int rows = 0;
    int n_in = 0;
};

struct LaunchRec {
    int count = 0;
    unsigned grid = 0;
    unsigned block = 0;
    size_t smem = 0;
    void* stream = nullptr;
    int k_rows = -1;
    int k_conv_dim = -1;
    int k_v_heads = -1;
    int k_nb_wqkv = -1;
    const void* k_snap_past = nullptr;
    size_t k_snap_stride = 0;
    unsigned k_snaps = 0xDEADBEEFu;
};
static LaunchRec g_rec;

template <typename Fn>
static void record_r8_launch(unsigned grid, unsigned block, size_t smem, cudaStream_t stream, Fn&& fn) {
    ++g_rec.count;
    g_rec.grid = grid;
    g_rec.block = block;
    g_rec.smem = smem;
    g_rec.stream = stream;
    fn();
}
'''

HOST_DISPATCH_MAIN = r'''
int main() {
    alignas(16) uint8_t buf_w[256] = {};
    alignas(16) uint8_t buf_b[256] = {};
    alignas(16) uint32_t buf_xu[64] = {};
    alignas(16) float buf_f[64] = {};
    alignas(16) uint32_t buf_xs[16] = {};
    int fake_stream = 7;

    auto mk_valid = [&]() {
        ImmaGrMatDesc wqkv{buf_w, 64, 128, 2048, 12288, 12288, true, 1.0f, false};
        ImmaGrMatDesc ba{buf_b, 64, 128, 2048, 64, 64, false, 1.0f, false};
        ImmaCompactX cx{buf_xu, buf_f, buf_xs, 5, 2048};
        return std::make_tuple(wqkv, ba, cx);
    };

    int checked = 0;
    auto expect = [&](const char* tag, bool exp_ok, int exp_grid, unsigned exp_snaps, bool exp_null_snap,
                      ImmaGrMatDesc wqkv, ImmaGrMatDesc ba, ImmaCompactX cx,
                      float* qkv_gate, const float* conv_w, float* past, float* qkv_out,
                      const float* dt, const float* a, float* alpha_o, float* beta_o,
                      int kh, int vh, float* snap_p, size_t snap_st, unsigned snaps, void* st) {
        g_rec = LaunchRec{};
        const bool got = imma_mixed2_u4u8_prequant_gdn_conv_r8(
            wqkv, ba, cx, qkv_gate, conv_w, past, qkv_out, dt, a, alpha_o, beta_o,
            kh, vh, snap_p, snap_st, snaps, st);
        if (got != exp_ok) {
            std::fprintf(stderr, "FAIL %s: ret=%d exp=%d\n", tag, int(got), int(exp_ok));
            std::exit(1);
        }
        if (!exp_ok) {
            if (g_rec.count != 0) {
                std::fprintf(stderr, "FAIL %s: rejected call still launched %d times\n", tag, g_rec.count);
                std::exit(1);
            }
        } else {
            if (g_rec.count != 1 || int(g_rec.grid) != exp_grid || g_rec.block != 256u ||
                g_rec.smem != 0u || g_rec.stream != st) {
                std::fprintf(stderr, "FAIL %s: bad launch count=%d grid=%u(exp %d) block=%u smem=%zu\n",
                             tag, g_rec.count, g_rec.grid, exp_grid, g_rec.block, g_rec.smem);
                std::exit(1);
            }
            if (g_rec.k_rows != cx.rows || g_rec.k_v_heads != vh ||
                g_rec.k_conv_dim != (2 * kh + vh) * 128 ||
                g_rec.k_snaps != exp_snaps || (g_rec.k_snap_past == nullptr) != exp_null_snap) {
                std::fprintf(stderr, "FAIL %s: forwarded args mismatch rows=%d snaps=0x%x(exp 0x%x) null_snap=%d\n",
                             tag, g_rec.k_rows, g_rec.k_snaps, exp_snaps, int(g_rec.k_snap_past == nullptr));
                std::exit(1);
            }
        }
        ++checked;
    };

    // 1. Valid rows in {5, 6, 7, 8} + n_out_padded==0 fallback + snap_past==nullptr masking
    for (int r : {5, 6, 7, 8}) {
        auto [wqkv, ba, cx] = mk_valid();
        cx.rows = r;
        expect("valid_snap", true, 192, 0x5Au, false, wqkv, ba, cx,
               buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f,
               16, 32, buf_f, 24576u, 0x5Au, &fake_stream);
        expect("valid_null_snap_masks_bits", true, 192, 0u, true, wqkv, ba, cx,
               buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f,
               16, 32, nullptr, 24576u, 0xFFu, &fake_stream);
        wqkv.n_out_padded = 0;
        expect("valid_npad0_fallback", true, 192, 0x15u, false, wqkv, ba, cx,
               buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f,
               16, 32, buf_f, 24576u, 0x15u, &fake_stream);
    }

    // 2. Invalid rows must be rejected with 0 launches
    for (int bad_r : {-1, 0, 1, 2, 3, 4, 9, 12, 16}) {
        auto [wqkv, ba, cx] = mk_valid();
        cx.rows = bad_r;
        expect("bad_rows", false, 0, 0u, false, wqkv, ba, cx,
               buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f,
               16, 32, buf_f, 24576u, 0x1u, &fake_stream);
    }

    // 3. Invalid quantization flags (U4/U8/U3)
    {
        auto [wqkv, ba, cx] = mk_valid(); wqkv.is_u4 = false;
        expect("wqkv_not_u4", false, 0, 0u, false, wqkv, ba, cx, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, 16, 32, buf_f, 24576u, 1u, &fake_stream);
    }
    {
        auto [wqkv, ba, cx] = mk_valid(); wqkv.is_u3 = true;
        expect("wqkv_is_u3", false, 0, 0u, false, wqkv, ba, cx, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, 16, 32, buf_f, 24576u, 1u, &fake_stream);
    }
    {
        auto [wqkv, ba, cx] = mk_valid(); ba.is_u4 = true;
        expect("ba_is_u4", false, 0, 0u, false, wqkv, ba, cx, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, 16, 32, buf_f, 24576u, 1u, &fake_stream);
    }
    {
        auto [wqkv, ba, cx] = mk_valid(); ba.is_u3 = true;
        expect("ba_is_u3", false, 0, 0u, false, wqkv, ba, cx, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, 16, 32, buf_f, 24576u, 1u, &fake_stream);
    }

    // 4. Invalid dimensions
    {
        auto [wqkv, ba, cx] = mk_valid(); cx.n_in = 1024;
        expect("cx_nin", false, 0, 0u, false, wqkv, ba, cx, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, 16, 32, buf_f, 24576u, 1u, &fake_stream);
    }
    {
        auto [wqkv, ba, cx] = mk_valid(); wqkv.n_in = 4096;
        expect("wqkv_nin", false, 0, 0u, false, wqkv, ba, cx, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, 16, 32, buf_f, 24576u, 1u, &fake_stream);
    }
    {
        auto [wqkv, ba, cx] = mk_valid(); ba.n_in = 1024;
        expect("ba_nin", false, 0, 0u, false, wqkv, ba, cx, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, 16, 32, buf_f, 24576u, 1u, &fake_stream);
    }
    {
        auto [wqkv, ba, cx] = mk_valid();
        expect("bad_kh", false, 0, 0u, false, wqkv, ba, cx, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, 0, 32, buf_f, 24576u, 1u, &fake_stream);
        expect("bad_vh0", false, 0, 0u, false, wqkv, ba, cx, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, 16, 0, buf_f, 24576u, 1u, &fake_stream);
        expect("bad_vh33", false, 0, 0u, false, wqkv, ba, cx, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, 16, 33, buf_f, 24576u, 1u, &fake_stream);
    }
    {
        auto [wqkv, ba, cx] = mk_valid(); ba.n_out = 60;
        expect("bad_ba_nout", false, 0, 0u, false, wqkv, ba, cx, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, 16, 32, buf_f, 24576u, 1u, &fake_stream);
    }
    {
        auto [wqkv, ba, cx] = mk_valid(); wqkv.n_out = 12224;
        expect("bad_wqkv_nout", false, 0, 0u, false, wqkv, ba, cx, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, 16, 32, buf_f, 24576u, 1u, &fake_stream);
    }
    {
        auto [wqkv, ba, cx] = mk_valid(); ba.n_out_padded = 128;
        expect("bad_ba_npad", false, 0, 0u, false, wqkv, ba, cx, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, 16, 32, buf_f, 24576u, 1u, &fake_stream);
    }
    {
        auto [wqkv, ba, cx] = mk_valid(); wqkv.n_out_padded = 12290;
        expect("bad_wqkv_npad_mod64", false, 0, 0u, false, wqkv, ba, cx, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, buf_f, 16, 32, buf_f, 24576u, 1u, &fake_stream);
    }

    // 5. Every mandatory pointer null -> reject
    for (int null_idx = 0; null_idx < 14; ++null_idx) {
        auto [wqkv, ba, cx] = mk_valid();
        float *qg = buf_f, *pa = buf_f, *qo = buf_f, *ao = buf_f, *bo = buf_f;
        const float *cw = buf_f, *dp = buf_f, *ap = buf_f;
        void* st = &fake_stream;
        if (null_idx == 0) wqkv.base = nullptr;
        if (null_idx == 1) ba.base = nullptr;
        if (null_idx == 2) cx.x_u32 = nullptr;
        if (null_idx == 3) cx.x_scales = nullptr;
        if (null_idx == 4) cx.x_sums = nullptr;
        if (null_idx == 5) qg = nullptr;
        if (null_idx == 6) cw = nullptr;
        if (null_idx == 7) pa = nullptr;
        if (null_idx == 8) qo = nullptr;
        if (null_idx == 9) dp = nullptr;
        if (null_idx == 10) ap = nullptr;
        if (null_idx == 11) ao = nullptr;
        if (null_idx == 12) bo = nullptr;
        if (null_idx == 13) st = nullptr;
        expect("null_ptr", false, 0, 0u, false, wqkv, ba, cx, qg, cw, pa, qo, dp, ap, ao, bo,
               16, 32, buf_f, 24576u, 1u, st);
    }

    std::printf("OK_HOST_CCT checked=%d\n", checked);
    return 0;
}
'''

SEAMS_CABI_HARNESS_PRELUDE = r'''
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

namespace gm {
struct ImmaGrMatDesc {
    const void* base = nullptr;
    std::size_t scales_off = 0;
    std::size_t wsums_off = 0;
    int n_in = 0;
    int n_out = 0;
    int n_out_padded = 0;
    bool is_u4 = false;
    float out_scale = 1.0f;
    bool is_u3 = false;
};
struct ImmaCompactX {
    const uint32_t* x_u32 = nullptr;
    const float* x_scales = nullptr;
    const uint32_t* x_sums = nullptr;
    int rows = 0;
    int n_in = 0;
};
struct ImmaU4DenseMeta {
    const void* base = nullptr;
    std::size_t scales_off = 0;
    std::size_t wsums_off = 0;
    int n_in = 0;
    int n_out = 0;
    int n_out_padded = 0;
    bool is_u3 = false;
};
struct ImmaU8Meta {
    const void* base = nullptr;
    std::size_t scales_off = 0;
    std::size_t wsums_off = 0;
    int n_in = 0;
    int n_out = 0;
    int n_out_padded = 0;
};

struct MockState {
    bool tp2_hit = false;
    bool u4_present = true;
    bool u4_is_u3 = false;
    int u4_n_in = 2048;
    int u4_n_out = 12288;
    bool u8_present = true;
    int u8_n_in = 2048;
    int u8_n_out = 64;
    bool quant_ret = true;
    bool r8_ret = true;
    int quant_calls = 0;
    int r8_calls = 0;
    int last_rows = -1;
    unsigned last_snaps = 0;
    float* last_snap_past = nullptr;
};
static MockState g_st;
alignas(16) static uint32_t g_xu[16] = {};
alignas(16) static float g_xsc[16] = {};
alignas(16) static uint32_t g_xsu[16] = {};
alignas(16) static uint8_t g_wbase[64] = {};
alignas(16) static uint8_t g_bbase[64] = {};
static ImmaU4DenseMeta g_u4_meta;
static ImmaU8Meta g_u8_meta;

static inline bool tp2_lookup_dense(const void*) noexcept { return g_st.tp2_hit; }
static inline const ImmaU4DenseMeta* imma_lookup_u4_dense(const void*) noexcept {
    if (!g_st.u4_present) return nullptr;
    g_u4_meta = {g_wbase, 16, 32, g_st.u4_n_in, g_st.u4_n_out, g_st.u4_n_out, g_st.u4_is_u3};
    return &g_u4_meta;
}
static inline const ImmaU8Meta* imma_lookup_u8(const void*) noexcept {
    if (!g_st.u8_present) return nullptr;
    g_u8_meta = {g_bbase, 16, 32, g_st.u8_n_in, g_st.u8_n_out, 64};
    return &g_u8_meta;
}
static inline bool imma_quant_compact_u8_gdn_scratch(const float*, int n_in, int rows, void*, ImmaCompactX* out_cx) noexcept {
    ++g_st.quant_calls;
    if (!g_st.quant_ret) return false;
    *out_cx = {g_xu, g_xsc, g_xsu, rows, n_in};
    return true;
}
static inline bool imma_quant_compact_u8(const float*, int n_in, int rows, void*, std::size_t, void*, ImmaCompactX* out_cx) noexcept {
    ++g_st.quant_calls;
    if (!g_st.quant_ret) return false;
    *out_cx = {g_xu, g_xsc, g_xsu, rows, n_in};
    return true;
}
static inline bool imma_mixed2_u4u8_prequant_gdn_conv_r8(
    const ImmaGrMatDesc&, const ImmaGrMatDesc&, const ImmaCompactX& cx, float*,
    const float*, float*, float*, const float*, const float*, float*, float*,
    int, int, float* snap_past, std::size_t, unsigned snaps, void*) {
    ++g_st.r8_calls;
    g_st.last_rows = cx.rows;
    g_st.last_snaps = snaps;
    g_st.last_snap_past = snap_past;
    return g_st.r8_ret;
}
static inline bool imma_mixed2_gdn_conv_gates_r8(
    const ImmaGrMatDesc&, const ImmaGrMatDesc&, const float*, int rows, float*,
    const float*, float*, float*, const float*, const float*, float*, float*,
    int, int, float* snap_past, std::size_t, unsigned snaps, void*) {
    ++g_st.quant_calls;
    if (!g_st.quant_ret) return false;
    ++g_st.r8_calls;
    g_st.last_rows = rows;
    g_st.last_snaps = snaps;
    g_st.last_snap_past = snap_past;
    return g_st.r8_ret;
}
} // namespace gm
'''

SEAMS_CABI_HARNESS_MAIN = r'''
int main(int argc, char** argv) {
    const bool env_disabled = (argc > 1 && std::strcmp(argv[1], "disabled") == 0);
    int tok_w = 1, tok_b = 2, fake_st = 3;
    alignas(16) float fbuf[32] = {};

    auto call = [&](int rows, int w_nin = 2048, int w_nout = 12288, int b_nin = 2048, int b_nout = 64,
                    float* snap = nullptr, unsigned snaps = 0x55u) {
        return herd_imma_gdn_mixed2_conv_gates_r8(
            &tok_w, 1.0f, w_nin, w_nout, &tok_b, 1.0f, b_nin, b_nout,
            fbuf, rows, fbuf, fbuf, fbuf, fbuf, fbuf, fbuf, fbuf, fbuf,
            16, 32, snap, 24576u, snaps, &fake_st);
    };

    if (env_disabled) {
        gm::g_st = gm::MockState{};
        if (call(5, 2048, 12288, 2048, 64, fbuf, 0x15u) || gm::g_st.r8_calls != 0) {
            std::fprintf(stderr, "FAIL disabled env still dispatched r8\n");
            return 1;
        }
        std::printf("OK_CABI_DISABLED\n");
        return 0;
    }

    int checked = 0;
    // 1. Valid rows 5..8
    for (int r : {5, 6, 7, 8}) {
        gm::g_st = gm::MockState{};
        const bool ok = call(r, 2048, 12288, 2048, 64, fbuf, 0xAAu);
        if (!ok || gm::g_st.r8_calls != 1 || gm::g_st.last_rows != r ||
            gm::g_st.last_snaps != 0xAAu || gm::g_st.last_snap_past != fbuf) {
            std::fprintf(stderr, "FAIL valid r=%d ok=%d calls=%d\n", r, int(ok), gm::g_st.r8_calls);
            return 1;
        }
        ++checked;
    }
    // 2. Out-of-range rows strictly rejected without touching quant/r8
    for (int bad_r : {-1, 0, 1, 2, 3, 4, 9, 16}) {
        gm::g_st = gm::MockState{};
        if (call(bad_r) || gm::g_st.quant_calls != 0 || gm::g_st.r8_calls != 0) {
            std::fprintf(stderr, "FAIL bad_r=%d not rejected cleanly\n", bad_r);
            return 1;
        }
        ++checked;
    }
    // 3. Reject TP2, is_u3, missing meta, dim mismatches, quant fail, r8 fail
    struct NegCase { const char* name; void (*setup)(); int w_nin; int w_nout; int b_nin; int b_nout; };
    const NegCase negs[] = {
        {"tp2_hit",     []() { gm::g_st.tp2_hit = true; },     2048, 12288, 2048, 64},
        {"u4_missing",  []() { gm::g_st.u4_present = false; }, 2048, 12288, 2048, 64},
        {"u4_is_u3",    []() { gm::g_st.u4_is_u3 = true; },    2048, 12288, 2048, 64},
        {"u8_missing",  []() { gm::g_st.u8_present = false; }, 2048, 12288, 2048, 64},
        {"bad_w_nin",   []() {},                               1024, 12288, 2048, 64},
        {"bad_b_nin",   []() {},                               2048, 12288, 1024, 64},
        {"bad_w_nout",  []() {},                               2048, 12224, 2048, 64},
        {"bad_b_nout",  []() {},                               2048, 12288, 2048, 32},
        {"quant_fail",  []() { gm::g_st.quant_ret = false; },  2048, 12288, 2048, 64},
        {"r8_fail",     []() { gm::g_st.r8_ret = false; },     2048, 12288, 2048, 64},
    };
    for (const auto& nc : negs) {
        gm::g_st = gm::MockState{};
        nc.setup();
        const bool ok = call(6, nc.w_nin, nc.w_nout, nc.b_nin, nc.b_nout, fbuf, 0x15u);
        if (ok) {
            std::fprintf(stderr, "FAIL neg %s returned true\n", nc.name);
            return 1;
        }
        if (std::strcmp(nc.name, "r8_fail") != 0 && gm::g_st.r8_calls != 0) {
            std::fprintf(stderr, "FAIL neg %s dispatched r8 unexpectedly\n", nc.name);
            return 1;
        }
        ++checked;
    }
    std::printf("OK_CABI checked=%d\n", checked);
    return 0;
}
'''


def _compile_cpp20(code: str, tmpdir: pathlib.Path, stem: str, extra_flags: Sequence[str] = ()) -> pathlib.Path:
    compiler = shutil.which("g++") or shutil.which("c++")
    if not compiler:
        raise RuntimeError("no C++20 compiler (g++/c++) found in PATH")
    src_path = tmpdir / f"{stem}.cpp"
    bin_path = tmpdir / stem
    src_path.write_text(code, encoding="utf-8")
    cmd = [compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-Wall", "-Wno-unused-function",
           "-Wno-unused-variable", "-Wno-unused-parameter", *extra_flags,
           str(src_path), "-o", str(bin_path), "-lm"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(f"C++20 compile failed for {stem}:\n{proc.stderr}\n--- stdout ---\n{proc.stdout}")
    return bin_path


def _extract_helpers_for_kernel(hip_src: str, kernel_body: str) -> str:
    """Extract real reduction helpers from imma_repack.hip referenced by the kernel."""
    helper_names = [
        "imma_tree32_sum_u",
        "imma_reduce4_u32_smem",
        "imma_reduce4_u32_pair_smem",
    ]
    pieces: List[str] = []
    for hname in helper_names:
        if hname in kernel_body:
            hdef = extract_function_def(hip_src, hname)
            if not hdef:
                raise AssertionError(f"kernel references helper `{hname}` but definition was not found in imma_repack.hip")
            pieces.append(hdef[0])
    return "\n\n".join(pieces)


def _build_kernel_stub_from_sig(kparams: str, kfull: str) -> str:
    """Synthesize a stub kernel with the exact parameter signature of the real kernel
    to record forwarded host arguments in R3 Host Dispatch CCT."""
    pinfo = extract_param_names(kparams)
    assigns: List[str] = []
    for ntype, pname in pinfo:
        low = pname.lower()
        if ntype == "int" and low == "rows":
            assigns.append(f"g_rec.k_rows = {pname};")
        elif ntype == "int" and "conv_dim" in low:
            assigns.append(f"g_rec.k_conv_dim = {pname};")
        elif ntype == "int" and "v_heads" in low:
            assigns.append(f"g_rec.k_v_heads = {pname};")
        elif ntype == "int" and "nb_wqkv" in low:
            assigns.append(f"g_rec.k_nb_wqkv = {pname};")
        elif ntype == "float*" and "snap_past" in low:
            assigns.append(f"g_rec.k_snap_past = {pname};")
        elif ntype == "size_t" and "snap_stride" in low:
            assigns.append(f"g_rec.k_snap_stride = {pname};")
        elif ntype == "unsigned" and "snap" in low:
            assigns.append(f"g_rec.k_snaps = {pname};")
    sig_prefix = kfull[: kfull.find("{")]
    body = "\n    ".join(assigns)
    return f"{sig_prefix}{{\n    {body}\n}}"


def build_and_run_r2_oracle(hip_src: str, tmpdir: pathlib.Path, stem: str, mode: str = "all") -> Tuple[int, str, str]:
    kdef = extract_function_def(hip_src, KERNEL_NAME)
    hdef = extract_function_def(hip_src, HOST_NAME)
    if not kdef:
        raise AssertionError(f"cannot extract `{KERNEL_NAME}` from imma_repack.hip")
    if not hdef:
        raise AssertionError(f"cannot extract `{HOST_NAME}` from imma_repack.hip")
    helpers_cpp = _extract_helpers_for_kernel(hip_src, kdef[2])
    bound_kernel = bind_shared_union_to_pool(kdef[0], "g_smem_pool")
    rewritten_host, n_launches = rewrite_cuda_launches(hdef[0], KERNEL_NAME, "dispatch_256fiber_grid")
    if n_launches < 1:
        raise AssertionError(f"expected >= 1 launch of `{KERNEL_NAME}` inside `{HOST_NAME}`")
    cpp = "\n\n".join([FIBER_256_PRELUDE, helpers_cpp, bound_kernel, rewritten_host, FIBER_256_ORACLE_MAIN])
    bin_path = _compile_cpp20(cpp, tmpdir, stem)
    proc = subprocess.run([str(bin_path), mode], capture_output=True, text=True, timeout=90)
    return proc.returncode, proc.stdout, proc.stderr


def build_and_run_r3_host_cct(hip_src: str, tmpdir: pathlib.Path, stem: str) -> Tuple[int, str, str]:
    kdef = extract_function_def(hip_src, KERNEL_NAME)
    hdef = extract_function_def(hip_src, HOST_NAME)
    if not kdef or not hdef:
        raise AssertionError(f"missing `{KERNEL_NAME}` or `{HOST_NAME}` in imma_repack.hip")
    kstub = _build_kernel_stub_from_sig(kdef[1], kdef[0])
    rewritten_host, n_launches = rewrite_cuda_launches(hdef[0], KERNEL_NAME, "record_r8_launch")
    if n_launches < 1:
        raise AssertionError(f"expected >= 1 launch of `{KERNEL_NAME}` inside `{HOST_NAME}`")
    cpp = "\n\n".join([HOST_DISPATCH_PRELUDE, kstub, rewritten_host, HOST_DISPATCH_MAIN])
    bin_path = _compile_cpp20(cpp, tmpdir, stem)
    proc = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=30)
    return proc.returncode, proc.stdout, proc.stderr


def build_and_run_r3_cabi_cct(seams_src: str, tmpdir: pathlib.Path, stem: str) -> Tuple[int, str, str]:
    cdef = extract_function_def(seams_src, C_ABI_NAME)
    if not cdef:
        raise AssertionError(f"missing `{C_ABI_NAME}` in seams.cpp")
    cpp = "\n\n".join([SEAMS_CABI_HARNESS_PRELUDE, cdef[0], SEAMS_CABI_HARNESS_MAIN])
    bin_path = _compile_cpp20(cpp, tmpdir, stem)
    env_on = dict(os.environ)
    env_on.pop("HERD_MUSA_GDN_FUSE_CONV_EPILOGUE", None)
    p1 = subprocess.run([str(bin_path)], capture_output=True, text=True, env=env_on, timeout=30)
    if p1.returncode != 0:
        return p1.returncode, p1.stdout, p1.stderr
    # If seams.cpp checks HERD_MUSA_GDN_FUSE_CONV_EPILOGUE, also verify `=0` disables cleanly
    if "HERD_MUSA_GDN_FUSE_CONV_EPILOGUE" in cdef[0]:
        env_off = dict(os.environ)
        env_off["HERD_MUSA_GDN_FUSE_CONV_EPILOGUE"] = "0"
        p2 = subprocess.run([str(bin_path), "disabled"], capture_output=True, text=True, env=env_off, timeout=30)
        if p2.returncode != 0:
            return p2.returncode, p2.stdout, p2.stderr
        return 0, p1.stdout + p2.stdout, p1.stderr + p2.stderr
    return p1.returncode, p1.stdout, p1.stderr


# =============================================================================
# R4: Surgical Single-Fault Mutant Engine (Static + Dynamic + mprotect + Host)
# =============================================================================

def _sub_in_func(src: str, func_name: str, pattern: str, repl: str) -> Tuple[str, bool]:
    """Apply regex substitution strictly inside `func_name`'s definition body."""
    fdef = extract_function_def(src, func_name)
    if not fdef:
        return src, False
    full = fdef[0]
    idx = src.find(full)
    if idx < 0:
        return src, False
    mut_full, n = re.subn(pattern, repl, full, count=1)
    if n == 0:
        return src, False
    return src[:idx] + mut_full + src[idx + len(full) :], True


def run_mutant_suite(
    hpp_src: str,
    hip_src: str,
    seams_src: str,
    seams_qwen4_src: str,
    tmpdir: pathlib.Path,
) -> List[Tuple[str, str]]:
    """Run all 14 surgical single-fault mutants; return list of (mutant_id, failure_reason) for survivors."""
    survivors: List[Tuple[str, str]] = []

    def expect_static_kill(mid: str, m_hpp: str, m_hip: str, m_seams: str, rule_prefix: str) -> None:
        errs = audit_static_contract(m_hpp, m_hip, m_seams, seams_qwen4_src)
        if not any(r.startswith(rule_prefix) for r, _ in errs):
            survivors.append((mid, f"survived static audit (expected prefix {rule_prefix}, got {errs})"))

    def expect_oracle_kill(mid: str, m_hip: str) -> None:
        try:
            rc, out, err = build_and_run_r2_oracle(m_hip, tmpdir, mid.lower(), mode="quick")
            if rc == 0:
                survivors.append((mid, f"survived R2 256-fiber/mprotect oracle (stdout={out.strip()})"))
        except AssertionError:
            # Compile or extraction failure also kills the mutant cleanly
            pass

    def expect_host_kill(mid: str, m_hip: str) -> None:
        rc, out, err = build_and_run_r3_host_cct(m_hip, tmpdir, mid.lower())
        if rc == 0:
            survivors.append((mid, f"survived R3 host dispatch CCT (stdout={out.strip()})"))

    def _replace_balanced_call(full: str, call_pat: str, transform) -> Tuple[str, bool]:
        m = re.search(call_pat, full)
        if not m:
            return full, False
        op = full.find("(", m.start())
        if op < 0:
            return full, False
        cl = find_matching(full, op, "(", ")")
        if cl < 0:
            return full, False
        inner = full[op + 1 : cl]
        new_expr = transform(m.group(0), inner)
        return full[: m.start()] + new_expr + full[cl + 1 :], True

    def _expand_fma_to_nonfma(expr: str) -> str:
        cur = expr
        while True:
            cur2, ok_f = _replace_balanced_call(
                cur, r"\bfmaf\s*\(",
                lambda _fn, inner: (
                    lambda parts: f"(({parts[0]}) * ({parts[1]}) + ({parts[2]}))"
                )(split_top_level(inner)),
            )
            if not ok_f:
                break
            cur = cur2
        while True:
            cur2, ok_m = _replace_balanced_call(
                cur, r"\b__fmul_rn\s*\(",
                lambda _fn, inner: (
                    lambda parts: f"(({parts[0]}) * ({parts[1]}))"
                )(split_top_level(inner)),
            )
            if not ok_m:
                break
            cur = cur2
        return cur

    kdef = extract_function_def(hip_src, KERNEL_NAME)
    if not kdef:
        return [("MUTANTS_NO_KERNEL", f"`{KERNEL_NAME}` missing")]
    kfull = kdef[0]
    kpos = hip_src.find(kfull)

    def _swap_kernel(mut_kfull: str) -> str:
        return hip_src[:kpos] + mut_kfull + hip_src[kpos + len(kfull) :]

    # M01: snaps slot drops __popc -> syntactically valid sparse `unsigned(r)` (killed by R1 static + R2 mprotect/0-ULP)
    mut_k, ok = _replace_balanced_call(kfull, r"\b(?:__popc|__builtin_popcount)\s*\(", lambda _fn, _in: "unsigned(r)")
    if not ok:
        survivors.append(("M01_SNAP_SPARSE_NO_POPC", "mutation anchor not matched in kernel"))
    else:
        m_hip = _swap_kernel(mut_k)
        expect_static_kill("M01_SNAP_SPARSE_NO_POPC_STATIC", hpp_src, m_hip, seams_src, "R1-KERNEL-POPC")
        expect_oracle_kill("M01_SNAP_SPARSE_NO_POPC_DYN", m_hip)

    # M02: qkv_gate_out loop ignores `rows` (`< 8`) -> OOB write SIGSEGV under mprotect
    m_hip, ok = _sub_in_func(
        hip_src, KERNEL_NAME,
        r"for\s*\(\s*int\s+(\w+)\s*=\s*(\w+)\s*;\s*\1\s*<\s*rows\s*;\s*\1\s*\+=\s*4\s*\)",
        r"for (int \1 = \2; \1 < 8; \1 += 4)",
    )
    if not ok:
        survivors.append(("M02_GATE_WRITE_OOB_GE_ROWS", "mutation anchor not matched in kernel"))
    else:
        expect_oracle_kill("M02_GATE_WRITE_OOB_GE_ROWS", m_hip)

    # M03: final `past` write swaps s0 and s2 (target the last occurrence in kernel) -> killed by R2 0-ULP Oracle
    past_matches = list(re.finditer(
        r"(\w+)\[\s*0\s*\]\s*=\s*s0\s*;\s*\1\[\s*1\s*\]\s*=\s*s1\s*;\s*\1\[\s*2\s*\]\s*=\s*s2\s*;",
        kfull,
    ))
    if not past_matches:
        survivors.append(("M03_PAST_ORDER_SWAPPED", "mutation anchor not matched in kernel"))
    else:
        pm = past_matches[-1]
        vname = pm.group(1)
        mut_k = kfull[: pm.start()] + f"{vname}[0] = s2; {vname}[1] = s1; {vname}[2] = s0;" + kfull[pm.end() :]
        expect_oracle_kill("M03_PAST_ORDER_SWAPPED", _swap_kernel(mut_k))

    # M04: replace fmaf + __fmul_rn conv4 with syntactically valid non-FMA mul-add -> killed by R1 static + R2 fma_cancel
    mut_k = _expand_fma_to_nonfma(kfull)
    if mut_k == kfull:
        survivors.append(("M04_CONV_NON_FMA", "mutation anchor not matched in kernel"))
    else:
        m_hip = _swap_kernel(mut_k)
        expect_static_kill("M04_CONV_NON_FMA_STATIC", hpp_src, m_hip, seams_src, "R1-KERNEL-FMA")
        expect_oracle_kill("M04_CONV_NON_FMA_DYN", m_hip)

    # M05: alpha_out omits `* a_h` multiplier -> killed by R2 0-ULP Oracle
    m_hip, ok = _sub_in_func(
        hip_src, KERNEL_NAME,
        r"\(\s*(\w+)\s*>\s*20\.0*f\s*\?\s*\1\s*:\s*logf\s*\(\s*1\.0*f\s*\+\s*expf\s*\(\s*\1\s*\)\s*\)\s*\)\s*\*\s*[A-Za-z_]\w*(?:\s*\[[^\]]+\])?",
        r"(\1 > 20.0f ? \1 : logf(1.0f + expf(\1)))",
    )
    if not ok:
        survivors.append(("M05_ALPHA_MISSING_A_MUL", "mutation anchor not matched in kernel"))
    else:
        expect_oracle_kill("M05_ALPHA_MISSING_A_MUL", m_hip)

    # M06: softplus drops `> 20.0f` saturation guard -> overflow on dt=95.5 -> killed by R1 + R2
    m_hip, ok = _sub_in_func(
        hip_src, KERNEL_NAME,
        r"(\w+)\s*>\s*20\.0*f\s*\?\s*\1\s*:\s*logf\s*\(\s*1\.0*f\s*\+\s*expf\s*\(\s*\1\s*\)\s*\)",
        r"logf(1.0f + expf(\1))",
    )
    if not ok:
        survivors.append(("M06_SOFTPLUS_NO_SAT_GUARD", "mutation anchor not matched in kernel"))
    else:
        expect_static_kill("M06_SOFTPLUS_NO_SAT_GUARD_STATIC", hpp_src, m_hip, seams_src, "R1-KERNEL-SOFTPLUS-GUARD")
        expect_oracle_kill("M06_SOFTPLUS_NO_SAT_GUARD_DYN", m_hip)

    # M07: swap state-shift and `if (snap_past ...)` block so snap writes pre-shift state -> killed by R2
    m_shift = re.search(r"s0\s*=\s*s1\s*;\s*s1\s*=\s*s2\s*;\s*s2\s*=\s*\w+\s*;", kfull)
    if not m_shift:
        survivors.append(("M07_SNAP_BEFORE_SHIFT", "state shift anchor not matched in kernel"))
    else:
        m_if = re.search(r"if\s*\(\s*snap_past\b", kfull[m_shift.end() :])
        if not m_if:
            survivors.append(("M07_SNAP_BEFORE_SHIFT", "snap_past if-block not found after shift"))
        else:
            if_start = m_shift.end() + m_if.start()
            bo = kfull.find("{", if_start)
            bc = find_matching(kfull, bo, "{", "}") if bo >= 0 else -1
            if bc < 0:
                survivors.append(("M07_SNAP_BEFORE_SHIFT", "unmatched brace in snap_past block"))
            else:
                shift_stmt = kfull[m_shift.start() : m_shift.end()]
                gap = kfull[m_shift.end() : if_start]
                if_blk = kfull[if_start : bc + 1]
                mut_k = kfull[: m_shift.start()] + if_blk + gap + shift_stmt + kfull[bc + 1 :]
                expect_oracle_kill("M07_SNAP_BEFORE_SHIFT", _swap_kernel(mut_k))

    # M08: host allows rows=9 (`> 9`) -> killed by R3 Host CCT
    m_hip, ok = _sub_in_func(hip_src, HOST_NAME, r"((?:cx\.)?rows)\s*>\s*8\b", r"\1 > 9")
    if not ok:
        survivors.append(("M08_HOST_ALLOW_ROWS_9", "mutation anchor not matched in host"))
    else:
        expect_host_kill("M08_HOST_ALLOW_ROWS_9", m_hip)

    # M09: host allows rows=4 (`< 4`) -> killed by R3 Host CCT
    m_hip, ok = _sub_in_func(hip_src, HOST_NAME, r"((?:cx\.)?rows)\s*<\s*5\b", r"\1 < 4")
    if not ok:
        survivors.append(("M09_HOST_ALLOW_ROWS_4", "mutation anchor not matched in host"))
    else:
        expect_host_kill("M09_HOST_ALLOW_ROWS_4", m_hip)

    # M10: host leaks raw `snaps` even when `snap_past == nullptr` -> killed by R3 Host CCT
    m_hip, ok = _sub_in_func(hip_src, HOST_NAME, r"snap_past(?:\s*!=\s*nullptr)?\s*\?\s*snaps\s*:\s*0u?", "snaps")
    if not ok:
        survivors.append(("M10_HOST_LEAK_SNAPS_ON_NULL", "mutation anchor not matched in host"))
    else:
        expect_host_kill("M10_HOST_LEAK_SNAPS_ON_NULL", m_hip)

    # M11: sneaky __shfl_xor_sync introduced in kernel -> killed by R1 static audit
    m_hip, ok = _sub_in_func(
        hip_src, KERNEL_NAME,
        r"threadIdx\.x",
        "(threadIdx.x + 0 * __shfl_xor_sync(0xffffffffu, 0, 1))",
    )
    if not ok:
        survivors.append(("M11_KERNEL_INTRODUCE_SHFL", "mutation anchor not matched in kernel"))
    else:
        expect_static_kill("M11_KERNEL_INTRODUCE_SHFL", hpp_src, m_hip, seams_src, "R1-KERNEL-0SHFL")

    # M12: legacy herd_imma_gdn_mixed2_conv_gates_rN widened to rows > 8 -> killed by R1 legacy fence
    m_seams, ok = _sub_in_func(
        seams_src, "herd_imma_gdn_mixed2_conv_gates_rN",
        r"rows\s*<\s*1\s*\|\|\s*rows\s*>\s*4",
        "rows < 1 || rows > 8",
    )
    if not ok:
        survivors.append(("M12_LEGACY_RN_WIDENED_TO_8", "mutation anchor not matched in seams.cpp"))
    else:
        expect_static_kill("M12_LEGACY_RN_WIDENED_TO_8", hpp_src, hip_src, m_seams, "R1-LEGACY-CABI-WIDENED")

    # M13: drop final `__syncthreads()` between sv fill and conv4/gate epilogue -> killed by 256-fiber rev/shuf + 0xA5 poison
    last_sync = kfull.rfind("__syncthreads();")
    if last_sync < 0:
        survivors.append(("M13_MISSING_SV_BARRIER", "no __syncthreads() found in kernel"))
    else:
        mut_k = kfull[:last_sync] + "/* missing barrier */" + kfull[last_sync + len("__syncthreads();") :]
        expect_oracle_kill("M13_MISSING_SV_BARRIER", _swap_kernel(mut_k))

    # M14: remove `r < rows` guard in `load_x_bounded` -> OOB read into PROT_NONE guard page SIGSEGV
    m_hip, ok = _sub_in_func(
        hip_src, KERNEL_NAME,
        r"\(\s*\w+\s*<\s*rows\s*\)\s*\?\s*(x_u32\s*\[[^\]]+\])\s*:\s*0x80808080u",
        r"\1",
    )
    if not ok:
        survivors.append(("M14_X_LOAD_NO_ROWS_GUARD", "mutation anchor not matched in kernel"))
    else:
        expect_oracle_kill("M14_X_LOAD_NO_ROWS_GUARD", m_hip)

    return survivors


# =============================================================================
# Unittest Suite
# =============================================================================

class WaveX40GdnConvR8Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp_src = REPACK_HPP.read_text(encoding="utf-8")
        cls.hip_src = REPACK_HIP.read_text(encoding="utf-8")
        cls.seams_src = SEAMS_CPP.read_text(encoding="utf-8")
        cls.seams_qwen4_src = SEAMS_QWEN4_CPP.read_text(encoding="utf-8")
        cls._tmp = tempfile.TemporaryDirectory(prefix="wave_x40_gdn_conv_r8_")
        cls.tmpdir = pathlib.Path(cls._tmp.name)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_r1_static_contract_abi_and_legacy_fence(self) -> None:
        errs = audit_static_contract(self.hpp_src, self.hip_src, self.seams_src, self.seams_qwen4_src)
        if errs:
            formatted = "\n".join(f"  [{rid}] {msg}" for rid, msg in errs)
            self.fail(f"R1 static contract / ABI / legacy fence violations ({len(errs)}):\n{formatted}")

    def test_r2_kernel_256fiber_0ulp_and_mprotect_oracle(self) -> None:
        # 1. Verify positive witness: 1-word OOB into PROT_NONE guard page MUST SIGSEGV
        rc_w, out_w, err_w = build_and_run_r2_oracle(self.hip_src, self.tmpdir, "r2_oracle", mode="witness")
        self.assertEqual(rc_w, 0, f"mprotect positive witness failed (rc={rc_w}): {err_w}\n{out_w}")
        self.assertIn("OK_WITNESS", out_w)

        # 2. Run full 256-fiber 0-ULP + mprotect CCT table (reusing compiled binary)
        bin_path = self.tmpdir / "r2_oracle"
        proc = subprocess.run([str(bin_path), "all"], capture_output=True, text=True, timeout=120)
        self.assertEqual(
            proc.returncode,
            0,
            f"R2 256-fiber 0-ULP / mprotect oracle failed (rc={proc.returncode}):\n"
            f"stderr={proc.stderr}\nstdout={proc.stdout}",
        )
        self.assertIn("OK_ORACLE ran=13", proc.stdout)

    def test_r3_host_dispatch_and_c_abi_cct(self) -> None:
        rc_h, out_h, err_h = build_and_run_r3_host_cct(self.hip_src, self.tmpdir, "r3_host_cct")
        self.assertEqual(
            rc_h, 0, f"R3 host dispatch/reject CCT failed (rc={rc_h}):\nstderr={err_h}\nstdout={out_h}"
        )
        self.assertIn("OK_HOST_CCT", out_h)

        rc_c, out_c, err_c = build_and_run_r3_cabi_cct(self.seams_src, self.tmpdir, "r3_cabi_cct")
        self.assertEqual(
            rc_c, 0, f"R3 seams.cpp C ABI CCT failed (rc={rc_c}):\nstderr={err_c}\nstdout={out_c}"
        )
        self.assertIn("OK_CABI", out_c)

    def test_r4_adversarial_14_single_fault_mutants(self) -> None:
        # Must first have baseline symbols present so mutants attack real live code
        base_errs = audit_static_contract(self.hpp_src, self.hip_src, self.seams_src, self.seams_qwen4_src)
        self.assertEqual(
            base_errs,
            [],
            f"R4 cannot validate live mutants until R1 baseline contract is implemented: {base_errs}",
        )
        survivors = run_mutant_suite(
            self.hpp_src, self.hip_src, self.seams_src, self.seams_qwen4_src, self.tmpdir
        )
        if survivors:
            formatted = "\n".join(f"  [{mid}] {why}" for mid, why in survivors)
            self.fail(f"R4 single-fault mutant survivors ({len(survivors)}):\n{formatted}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
