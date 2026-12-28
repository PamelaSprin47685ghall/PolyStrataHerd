#!/usr/bin/env python3
"""Wave X30-A independent adversarial TDD suite (pure CPU, no source edits, no remote GPU).

Ordered requirements (N = 4):
  R1  Static contract audit on features/grouped-moe/src/imma_u4_experts.hip:
      - new 128T 0-shfl batch quant kernel `imma_u3_quant_h512_batch_kernel`:
        __launch_bounds__(128,8), float4 loads, sh_h_buf offset (b - rr),
        flat128 h_u32_out write, h_sc_out, two distinct half-row sums shs0/shs1,
        zero-row defaults 0x80808080 / 4*128, __float2int_rn rounding, SMEM budget;
      - U3 DOWN kernel `<int R, bool HAS_SHARED, bool PREQUANT_H = false>` with
        3 appended `= nullptr` prequant pointer defaults, legacy 2x u3_quant_h512_256t
        under `if constexpr (!PREQUANT_H)`, Routed pad65 mapping `(l128>>6)*65 + (l128&63)`,
        Shared row base `rr + tk_base + mi`, Shared sum of both h_shs_preq halves,
        `__syncthreads()` after each PREQUANT_H load, +0 B SMEM budget
        (R=2/4/8 raw <= 1176 B, R=16 raw <= 1184 B; no prequant pointers in SMEM);
      - Shared-only U4 DOWN `<bool PREQUANT_H = false>` with appended defaults
        (including `int sh_preq_row_base = 0`), legacy quant under `!PREQUANT_H`,
        prequant row base + both half-sums, raw SMEM <= 1104 B;
      - fail-closed `imma_musa_u3_down_prequant_enabled` (`HERD_MUSA_U3_DOWN_PREQUANT`);
      - launcher `imma_launch_u3_moe_dedup_rN`: quant launch `<<<tot_h,128>>>` before down,
        `tot_h = append_sh ? rr+n : rr`, scratch/enabled fallback to PREQUANT_H=false,
        `imma_moe_h_preq_scratch` capture guard, and split_sh_mode==2 no cross-stream race.
  R2  Subprocess fail-closed env matrix: unset/''/'1' -> true, '0' -> false,
      and invalid values ('2', 'true', 'yes', ' 1', '01', '1 ') -> abort.
  R3  C++20 256-fiber cooperative barrier oracle (ucontext fibers, 0-ULP bit-exact):
      extracted live batch kernel + U3 DOWN (R=2/4/8/16, merged/split/shared-only)
      + shared_down_only compared against an independent scalar quant reference and
      legacy PREQUANT_H=false outputs across zero/spike/tie-to-even/asymmetric/subnormal rows,
      m_sub=1/2, cnt up to 16, rr+sh boundaries.
  R4  >=25 independent single-fault mutants on a clean canonical fixture; every mutant
      must be killed by its exact expected static rule id (or R2 env behavior contract).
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
U4_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_wave_x30a_qa_cache"


# =============================================================================
# Source parsing helpers
# =============================================================================

def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    in_str: Optional[str] = None
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str is not None:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == in_str:
                in_str = None
            i += 1
            continue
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
            in_str = c
            out.append(c)
            i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def find_matching(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        c = src[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _skip_ws(src: str, i: int) -> int:
    n = len(src)
    while i < n and src[i].isspace():
        i += 1
    return i


def _parse_device_fn_after(src: str, i: int):
    n = len(src)
    while i < n:
        i = _skip_ws(src, i)
        if i >= n:
            return None
        if src.startswith("__launch_bounds__", i) or src.startswith("alignas", i):
            p = src.find("(", i)
            if p < 0:
                return None
            q = find_matching(src, p, "(", ")")
            if q < 0:
                return None
            i = q + 1
            continue
        m = re.match(r"[A-Za-z_]\w*", src[i:])
        if not m:
            i += 1
            continue
        tok = m.group(0)
        j = _skip_ws(src, i + m.end())
        if j < n and src[j] == "(":
            q = find_matching(src, j, "(", ")")
            if q < 0:
                return None
            j2 = q + 1
            while True:
                j2 = _skip_ws(src, j2)
                mm = re.match(r"(?:const|noexcept|override|final|volatile)\b", src[j2:])
                if mm and mm.end() > 0:
                    j2 += mm.end()
                    continue
                break
            if j2 < n and src[j2] == "{":
                b = find_matching(src, j2, "{", "}")
                if b > 0:
                    return tok, j2, b
            return None
        i = i + m.end()
    return None


def collect_device_functions(src: str) -> Dict[str, str]:
    funcs: Dict[str, str] = {}
    for m in re.finditer(r"\b(?:__device__|__global__)\b", src):
        res = _parse_device_fn_after(src, m.end())
        if not res:
            continue
        name, _bstart, bend = res
        start = m.start()
        while start > 0 and src[start - 1] not in ";}":
            start -= 1
        start = _skip_ws(src, start)
        text = src[start:bend + 1]
        if name not in funcs:
            funcs[name] = text
    return funcs


def extract_function_def(src: str, name: str, require_device: bool = False) -> Optional[str]:
    if require_device:
        funcs = collect_device_functions(src)
        if name in funcs:
            return funcs[name]
    pat = re.compile(r"\b" + re.escape(name) + r"\s*\(")
    for m in pat.finditer(src):
        p = m.end() - 1
        q = find_matching(src, p, "(", ")")
        if q < 0:
            continue
        j2 = q + 1
        while True:
            j2 = _skip_ws(src, j2)
            mm = re.match(r"(?:const|noexcept|override|final|volatile)\b", src[j2:])
            if mm and mm.end() > 0:
                j2 += mm.end()
                continue
            break
        if j2 < len(src) and src[j2] == "{":
            b = find_matching(src, j2, "{", "}")
            if b > 0:
                start = m.start()
                while start > 0 and src[start - 1] not in ";}":
                    start -= 1
                start = _skip_ws(src, start)
                text = src[start:b + 1]
                if require_device and "__device__" not in text and "__global__" not in text:
                    continue
                return text
    return None


def extract_union_def(src: str, name: str) -> Optional[str]:
    m = re.search(r"\bunion\s+" + re.escape(name) + r"\s*\{", src)
    if not m:
        return None
    b = find_matching(src, m.end() - 1, "{", "}")
    if b < 0:
        return None
    return src[m.start():b + 1] + ";"


def extract_shared_decls(body: str) -> List[str]:
    decls: List[str] = []
    pos = 0
    while True:
        idx = body.find("__shared__", pos)
        if idx < 0:
            break
        i = idx + len("__shared__")
        depth = 0
        while i < len(body):
            c = body[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c == ";" and depth == 0:
                break
            i += 1
        if i >= len(body):
            break
        decls.append(body[idx:i + 1])
        pos = i + 1
    return decls


def _decl_var_name(decl: str) -> Optional[str]:
    d = decl.strip().rstrip(";").strip()
    d = re.sub(r"^__shared__\s+", "", d).strip()
    m = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)*$", d)
    return m.group(1) if m else None


def _decl_without_shared(decl: str) -> str:
    return re.sub(r"^\s*__shared__\s+", "", decl)


def find_preq_blocks(body: str) -> List[Tuple[str, int, str]]:
    """Return list of (preq_block_text, stmt_end_pos, full_if_else_text) for `if constexpr (PREQUANT_H)`."""
    blocks: List[Tuple[str, int, str]] = []
    for m in re.finditer(r"if\s+constexpr\s*\(\s*PREQUANT_H\s*\)", body):
        brace = body.find("{", m.end())
        if brace < 0:
            continue
        bclose = find_matching(body, brace, "{", "}")
        if bclose < 0:
            continue
        preq_text = body[brace:bclose + 1]
        stmt_end = bclose + 1
        k = _skip_ws(body, stmt_end)
        if body[k:k + 4] == "else":
            k2 = _skip_ws(body, k + 4)
            if k2 < len(body) and body[k2] == "{":
                eclose = find_matching(body, k2, "{", "}")
                if eclose > 0:
                    stmt_end = eclose + 1
            elif body[k2:k + 3] == "if ":
                b2 = body.find("{", k2)
                if b2 >= 0:
                    eclose = find_matching(body, b2, "{", "}")
                    if eclose > 0:
                        stmt_end = eclose + 1
        blocks.append((preq_text, stmt_end, body[m.start():stmt_end]))
    return blocks


# =============================================================================
# C++ compile / run helpers (cached by content hash)
# =============================================================================

def _cache_key(code: str, flags: Sequence[str]) -> str:
    h = hashlib.sha256()
    h.update(code.encode("utf-8"))
    h.update(b"\0")
    h.update(" ".join(flags).encode("utf-8"))
    return h.hexdigest()[:20]


def compile_cpp(code: str, tag: str, flags: Optional[Sequence[str]] = None) -> pathlib.Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    base_flags = ["-std=c++20", "-O2", "-fno-strict-aliasing", "-Wno-unknown-pragmas"]
    use_flags = list(flags) if flags is not None else base_flags
    key = _cache_key(code, use_flags)
    exe = CACHE_DIR / f"{tag}_{key}"
    if exe.exists():
        return exe
    src = CACHE_DIR / f"{tag}_{key}.cpp"
    src.write_text(code)
    tmp_exe = CACHE_DIR / f"{tag}_{key}.tmp"
    r = subprocess.run(["g++"] + use_flags + [str(src), "-o", str(tmp_exe)],
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"g++ failed for {tag}:\n{r.stderr[:3000]}")
    tmp_exe.replace(exe)
    return exe


def run_cpp_exe(exe: pathlib.Path, env: Optional[Dict[str, str]] = None,
                args: Sequence[str] = (), timeout: int = 90) -> subprocess.CompletedProcess:
    return subprocess.run([str(exe), *args], capture_output=True, text=True,
                          timeout=timeout, env=env)


# =============================================================================
# R1: static contract audit + compile-based SMEM probe
# =============================================================================

def build_smem_probe_cpp(clean: str) -> Tuple[Optional[str], str]:
    unions = []
    for un in ("U4Red128Smem", "U4Red256Smem"):
        d = extract_union_def(clean, un)
        if d:
            unions.append(d)

    def shared_probe_body(fn: str) -> Optional[Tuple[str, str]]:
        sig_end = fn.find("{")
        body = fn[sig_end:]
        decls = extract_shared_decls(body)
        if not decls:
            return None
        var_names: List[str] = []
        lines: List[str] = []
        for d in decls:
            vn = _decl_var_name(d)
            if not vn:
                continue
            var_names.append(vn)
            lines.append("    " + _decl_without_shared(d).strip())
        return "\n".join(lines), " + ".join(f"sizeof({v})" for v in var_names)

    batch_fn = extract_function_def(clean, "imma_u3_quant_h512_batch_kernel", require_device=True)
    down_fn = extract_function_def(clean, "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel", require_device=True)
    shared_fn = extract_function_def(clean, "imma_u4_shared_down_only_r2_kernel", require_device=True)
    if not batch_fn or not down_fn or not shared_fn:
        return None, "missing one or more target kernels for SMEM probe"
    b = shared_probe_body(batch_fn)
    d = shared_probe_body(down_fn)
    s = shared_probe_body(shared_fn)
    if not b or not d or not s:
        return None, "missing __shared__ declarations in target kernels"

    cpp = ["#include <cstdint>", "#include <cstddef>", "#include <cstdio>"]
    cpp.extend(unions)
    cpp.append("static size_t smem_batch() {\n" + b[0] + "\n    return " + b[1] + ";\n}")
    cpp.append("template <int R, bool HAS_SHARED, bool PREQUANT_H>\nstatic size_t smem_down() {")
    cpp.append("    constexpr int kSubR = 2;")
    cpp.append("    constexpr int kMaxSlots = R * 8;")
    cpp.append(d[0])
    cpp.append("    return " + d[1] + ";\n}")
    cpp.append("static size_t smem_shared_down() {\n" + s[0] + "\n    return " + s[1] + ";\n}")
    cpp.append(
        "int main() {\n"
        "    std::printf(\"BATCH=%zu DOWN_R2=%zu DOWN_R4=%zu DOWN_R8=%zu DOWN_R16=%zu SHARED=%zu\\n\",\n"
        "        smem_batch(), smem_down<2,false,false>(), smem_down<4,false,false>(),\n"
        "        smem_down<8,false,false>(), smem_down<16,false,false>(), smem_shared_down());\n"
        "    return 0;\n"
        "}\n"
    )
    return "\n".join(cpp), ""


def measure_smem(clean: str) -> Tuple[Optional[Dict[str, int]], Optional[str]]:
    cpp, err = build_smem_probe_cpp(clean)
    if cpp is None:
        return None, err
    try:
        exe = compile_cpp(cpp, "x30a_smem", flags=["-std=c++20", "-O0"])
        r = run_cpp_exe(exe, timeout=30)
    except Exception as e:
        return None, str(e)
    if r.returncode != 0:
        return None, f"smem probe failed rc={r.returncode}: {r.stderr[:500]}"
    m = re.search(
        r"BATCH=(\d+)\s+DOWN_R2=(\d+)\s+DOWN_R4=(\d+)\s+DOWN_R8=(\d+)\s+DOWN_R16=(\d+)\s+SHARED=(\d+)",
        r.stdout,
    )
    if not m:
        return None, f"unexpected smem probe output: {r.stdout!r}"
    keys = ["BATCH", "DOWN_R2", "DOWN_R4", "DOWN_R8", "DOWN_R16", "SHARED"]
    return {k: int(v) for k, v in zip(keys, m.groups())}, None


def audit_static(src: str) -> List[Tuple[str, str]]:
    clean = strip_comments(src)
    errs: List[Tuple[str, str]] = []

    # ---------------- Batch quant kernel ----------------
    batch_fn = extract_function_def(clean, "imma_u3_quant_h512_batch_kernel", require_device=True)
    if batch_fn is None:
        errs.append(("R1_BATCH_MISSING", "imma_u3_quant_h512_batch_kernel not found"))
    else:
        sig_end = batch_fn.find("{")
        header = batch_fn[:sig_end]
        body = batch_fn[sig_end:]
        if not re.search(r"__launch_bounds__\s*\(\s*128\s*,\s*8\s*\)", header):
            errs.append(("R1_BATCH_LAUNCH_BOUNDS", "batch kernel must declare __launch_bounds__(128, 8)"))
        if not re.search(r"\bfloat4\b", body):
            errs.append(("R1_BATCH_FLOAT4", "batch kernel must load 512 floats via float4"))
        if re.search(r"\b__shfl", body):
            errs.append(("R1_BATCH_SHFL", "batch kernel must be strictly 0-shfl"))
        if re.search(r"\b__(?:ballot|all|any)_sync\b", body):
            errs.append(("R1_BATCH_BALLOT", "batch kernel must not use ballot/all/any"))
        if re.search(r"\batomic[A-Za-z_]*\s*\(", body):
            errs.append(("R1_BATCH_ATOMIC", "batch kernel must not use atomics"))
        if "sh_h_buf" not in body or not re.search(r"\bb\s*-\s*rr\b", body):
            errs.append(("R1_BATCH_SH_SHIFT", "batch kernel must select sh_h_buf rows with (b - rr) offset"))
        if not re.search(r"h_u32_out\s*\[[^\]]*\b128[^\]]*\]", body) or not re.search(r"h_u32_out\s*\[[^\]]*\btid\b[^\]]*\]", body):
            errs.append(("R1_BATCH_WRITE_FLAT128", "batch kernel must write flat128 h_u32_out[b*128 + tid]"))
        if not re.search(r"h_sc_out\s*\[", body):
            errs.append(("R1_BATCH_SC_WRITE", "batch kernel must write h_sc_out[b]"))
        writes = re.findall(r"h_shs_out\s*\[([^\]]+)\]\s*=\s*([^;]+);", body)
        if len(writes) < 2:
            errs.append(("R1_BATCH_HALF_SUM", f"expected two h_shs_out half-sum writes, found {len(writes)}"))
        else:
            rhss = [re.sub(r"\s+", "", rhs) for _, rhs in writes]
            if len(set(rhss)) < 2:
                errs.append(("R1_BATCH_HALF_SUM", "h_shs_out half sums must be distinct expressions (shs0 != shs1)"))
        if not re.search(r"0x80808080", body):
            errs.append(("R1_BATCH_ZERO_ROW", "batch kernel zero-row packed default must be 0x80808080"))
        if not re.search(r"32768|256u?\s*\*\s*128u?|4u?\s*\*\s*128u?|2u?\s*\*\s*16384u?", body):
            errs.append(("R1_BATCH_ZERO_ROW", "batch kernel zero-row lsum must use 4u*128u (or equivalent 32768 total)"))
        all_funcs = collect_device_functions(clean)
        texts = [body]
        for callee in set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", body)):
            if callee in all_funcs:
                texts.append(all_funcs[callee])
        if "__float2int_rn" not in "\n".join(texts):
            errs.append(("R1_BATCH_ROUNDING", "batch quant must use __float2int_rn round-to-nearest-even"))

    # ---------------- U3 DOWN kernel ----------------
    down_fn = extract_function_def(clean, "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel", require_device=True)
    if down_fn is None:
        errs.append(("R1_DOWN_MISSING", "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel not found"))
    else:
        sig_end = down_fn.find("{")
        header = down_fn[:sig_end]
        body = down_fn[sig_end:]
        if not re.search(r"template\s*<\s*int\s+R\s*,\s*bool\s+HAS_SHARED\s*,\s*bool\s+PREQUANT_H\s*=\s*false\s*>",
                         header, re.S):
            errs.append(("R1_DOWN_TEMPLATE", "down kernel must be template <int R, bool HAS_SHARED, bool PREQUANT_H = false>"))
        null_count = len(re.findall(r"=\s*nullptr", header))
        if null_count < 3:
            errs.append(("R1_DOWN_PREQUANT_PARAMS", f"down kernel must append 3 default = nullptr prequant params (found {null_count})"))
        else:
            if len(re.findall(r"const\s+uint32_t\s*\*\s*(?:__restrict__\s*)?\w+\s*=\s*nullptr", header)) < 2 or \
               len(re.findall(r"const\s+float\s*\*\s*(?:__restrict__\s*)?\w+\s*=\s*nullptr", header)) < 1:
                errs.append(("R1_DOWN_PREQUANT_PARAMS", "prequant defaults must be 2x const uint32_t* and 1x const float* = nullptr"))
        has_legacy_guard = bool(
            re.search(r"if\s+constexpr\s*\(\s*!\s*PREQUANT_H\s*\)", body)
            or (re.search(r"if\s+constexpr\s*\(\s*PREQUANT_H\s*\)", body)
                and re.search(r"\}\s*else\s*\{", body))
        )
        if not has_legacy_guard:
            errs.append(("R1_DOWN_LEGACY_CALLS", "down kernel must guard legacy quantization with if constexpr (!PREQUANT_H) or else after if constexpr (PREQUANT_H)"))
        if len(re.findall(r"u3_quant_h512_256t\s*\(", body)) < 2:
            errs.append(("R1_DOWN_LEGACY_CALLS", "down kernel must retain >=2 u3_quant_h512_256t calls (Shared+Routed)"))
        decl_text = "\n".join(extract_shared_decls(body))
        for bad in ("h_u32_preq", "h_sc_preq", "h_shs_preq"):
            if bad in decl_text:
                errs.append(("R1_DOWN_SMEM_BUDGET", f"prequant pointer {bad} must stay a kernel arg, not a __shared__ member"))
        preq_blocks = find_preq_blocks(body)
        if len(preq_blocks) < 2:
            errs.append(("R1_DOWN_PAD65", "expected separate Shared and Routed if constexpr (PREQUANT_H) blocks"))
        else:
            has_shared = False
            pad65_pat = re.compile(r"\(\s*l128\s*>>\s*6\s*\)\s*\*\s*65\s*\+\s*\(\s*l128\s*&\s*63\s*\)")
            pad64_pat = re.compile(r"\(\s*l128\s*/\s*64\s*\)\s*\*\s*65\s*\+\s*\(\s*l128\s*%\s*64\s*\)")
            has_pad = False
            for preq_text, stmt_end, _stmt_text in preq_blocks:
                if "h_u32_preq" not in preq_text:
                    errs.append(("R1_DOWN_LOAD_BARRIER", "PREQUANT_H block missing h_u32_preq load"))
                if "u3_quant_h512_256t" in preq_text:
                    errs.append(("R1_DOWN_LEGACY_CALLS", "PREQUANT_H block must not call u3_quant_h512_256t"))
                suffix = body[stmt_end:stmt_end + 500]
                bpos = suffix.find("__syncthreads")
                if bpos < 0:
                    errs.append(("R1_DOWN_LOAD_BARRIER", "PREQUANT_H load must be followed by __syncthreads() before dot"))
                else:
                    for use in ("__dp4a", "u3_stream128", "dot("):
                        up = suffix.find(use)
                        if 0 <= up < bpos:
                            errs.append(("R1_DOWN_LOAD_BARRIER", f"PREQUANT_H dot ({use}) appears before __syncthreads()"))
                if re.search(r"\brr\s*\+|\+\s*rr\b", preq_text) and "h_shs_preq" in preq_text:
                    has_shared = True
                    if len(re.findall(r"h_shs_preq\s*\[", preq_text)) < 2:
                        errs.append(("R1_DOWN_SHARED_HSH", "Shared PREQUANT_H must sum both h_shs_preq half-sums"))
                    if "h_sc_preq" not in preq_text:
                        errs.append(("R1_DOWN_SHARED_ROW_BASE", "Shared PREQUANT_H must load h_sc_preq"))
                    if not re.search(r"h_u32_preq\s*\[[^\]]*\b128", preq_text):
                        errs.append(("R1_DOWN_SHARED_ROW_BASE", "Shared PREQUANT_H must use flat128 row stride"))
                if pad65_pat.search(preq_text) or pad64_pat.search(preq_text):
                    has_pad = True
            if not has_shared:
                errs.append(("R1_DOWN_SHARED_HSH", "missing Shared PREQUANT_H block with rr row offset and h_shs_preq"))
            if not has_pad:
                errs.append(("R1_DOWN_PAD65", "Routed PREQUANT_H must map flat128 to pad65: (l128>>6)*65 + (l128&63)"))

    # ---------------- Shared-only U4 DOWN kernel ----------------
    shared_fn = extract_function_def(clean, "imma_u4_shared_down_only_r2_kernel", require_device=True)
    if shared_fn is None:
        errs.append(("R1_SHARED_DOWN_MISSING", "imma_u4_shared_down_only_r2_kernel not found"))
    else:
        sig_end = shared_fn.find("{")
        header = shared_fn[:sig_end]
        body = shared_fn[sig_end:]
        if not re.search(r"template\s*<\s*bool\s+PREQUANT_H\s*=\s*false\s*>", header, re.S):
            errs.append(("R1_SHARED_DOWN_TEMPLATE", "shared_down kernel must be template <bool PREQUANT_H = false>"))
        if len(re.findall(r"=\s*nullptr", header)) < 3:
            errs.append(("R1_SHARED_DOWN_PARAMS", "shared_down kernel must append 3 default = nullptr prequant params"))
        if not re.search(r"int\s+sh_preq_row_base\s*=\s*0", header):
            errs.append(("R1_SHARED_DOWN_ROW_BASE", "shared_down kernel must append int sh_preq_row_base = 0"))
        has_sp_guard = bool(
            re.search(r"if\s+constexpr\s*\(\s*!\s*PREQUANT_H\s*\)", body)
            or (re.search(r"if\s+constexpr\s*\(\s*PREQUANT_H\s*\)", body)
                and re.search(r"\}\s*else\s*\{", body))
        )
        if not has_sp_guard or "u3_quant_h512_256t" not in body:
            errs.append(("R1_SHARED_DOWN_CALLS", "shared_down kernel must retain legacy u3_quant_h512_256t under !PREQUANT_H or else branch"))
        sp_blocks = find_preq_blocks(body)
        if not sp_blocks:
            errs.append(("R1_SHARED_DOWN_CALLS", "shared_down kernel missing if constexpr (PREQUANT_H) block"))
        else:
            ok_preq = False
            for preq_text, stmt_end, _st in sp_blocks:
                if "u3_quant_h512_256t" in preq_text:
                    errs.append(("R1_SHARED_DOWN_CALLS", "shared_down PREQUANT_H block must not call u3_quant_h512_256t"))
                if "h_u32_preq" not in preq_text:
                    errs.append(("R1_SHARED_DOWN_CALLS", "shared_down PREQUANT_H block missing h_u32_preq load"))
                if "h_sc_preq" not in preq_text or "sh_preq_row_base" not in preq_text:
                    errs.append(("R1_SHARED_DOWN_ROW_BASE", "shared_down PREQUANT_H must index rows via sh_preq_row_base + tk_base + mi"))
                if len(re.findall(r"h_shs_preq\s*\[", preq_text)) < 2:
                    errs.append(("R1_SHARED_DOWN_HSH", "shared_down PREQUANT_H must sum both h_shs_preq half-sums"))
                suffix = body[stmt_end:stmt_end + 400]
                bpos = suffix.find("__syncthreads")
                if bpos < 0 or any(0 <= suffix.find(u) < bpos for u in ("__dp4a", "dot(")):
                    errs.append(("R1_SHARED_DOWN_LOAD_BARRIER", "shared_down PREQUANT_H load must precede dot with __syncthreads()"))
                ok_preq = True
            if not ok_preq:
                errs.append(("R1_SHARED_DOWN_CALLS", "shared_down PREQUANT_H block invalid"))

    # ---------------- Env fail-closed ----------------
    env_fn = extract_function_def(clean, "imma_musa_u3_down_prequant_enabled")
    if env_fn is None:
        errs.append(("R1_ENV_MISSING", "imma_musa_u3_down_prequant_enabled not found"))
    else:
        if "HERD_MUSA_U3_DOWN_PREQUANT" not in env_fn or not re.search(r"\bgetenv\b", env_fn):
            errs.append(("R1_ENV_READS_VAR", "env fn must read HERD_MUSA_U3_DOWN_PREQUANT"))
        if not re.search(r"\b(?:std::)?abort\s*\(", env_fn):
            errs.append(("R1_ENV_FAILCLOSED", "env fn must abort on invalid value (fail-closed)"))
        if "return true" not in env_fn or "return false" not in env_fn:
            errs.append(("R1_ENV_DEFAULT_TRUE", "env fn must return true by default and false for '0'"))

    # ---------------- Launcher ----------------
    launcher = extract_function_def(clean, "imma_launch_u3_moe_dedup_rN")
    if launcher is None:
        errs.append(("R1_LAUNCHER_MISSING", "imma_launch_u3_moe_dedup_rN not found"))
    else:
        if "imma_u3_quant_h512_batch_kernel" not in launcher:
            errs.append(("R1_LAUNCHER_QUANT_KERNEL", "launcher must call imma_u3_quant_h512_batch_kernel"))
        else:
            q_positions = [m.start() for m in re.finditer(r"imma_u3_quant_h512_batch_kernel\s*<<<", launcher)]
            true_down_positions = [
                m.start() for m in re.finditer(
                    r"(?:imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel|imma_u4_shared_down_only_r2_kernel)\s*<[^>]*\btrue\b",
                    launcher)
            ]
            if not q_positions or not true_down_positions:
                errs.append(("R1_LAUNCHER_QUANT_BEFORE_DOWN", "launcher missing batch quant launch or PREQUANT_H=true DOWN launch"))
            elif not any(qp < min(true_down_positions) for qp in q_positions):
                errs.append(("R1_LAUNCHER_QUANT_BEFORE_DOWN", "batch quant launch must precede PREQUANT_H=true DOWN kernel launches"))
            if not re.search(r"imma_u3_quant_h512_batch_kernel\s*<<<[^>]*,\s*128\b", launcher):
                errs.append(("R1_LAUNCHER_QUANT_KERNEL", "batch quant launch must use 128 threads"))
        if "imma_musa_u3_down_prequant_enabled" not in launcher or "imma_moe_h_preq_scratch" not in launcher:
            errs.append(("R1_LAUNCHER_FALLBACK", "launcher must gate on enabled() and scratch and fall back to legacy"))
        if "nullptr" not in launcher:
            errs.append(("R1_LAUNCHER_FALLBACK", "launcher must handle null scratch fallback"))
        if not re.search(r"\brr\s*\+\s*n\b", launcher) or "append_sh" not in launcher:
            errs.append(("R1_LAUNCHER_TOT_H", "launcher must compute tot_h = append_sh ? (rr + n) : rr"))
        t_true = len(re.findall(
            r"(?:imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel|imma_u4_shared_down_only_r2_kernel)\s*<[^>]*\btrue\b",
            launcher))
        t_false = len(re.findall(
            r"(?:imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel|imma_u4_shared_down_only_r2_kernel)\s*<[^>]*\bfalse\b",
            launcher))
        if t_true < 1 or t_false < 1:
            errs.append(("R1_LAUNCHER_FALLBACK", "launcher must dispatch both PREQUANT_H=true and false paths"))
        m2 = re.search(r"if\s*\(\s*split_sh_mode\s*==\s*2\b", launcher)
        if m2:
            brace = launcher.find("{", m2.end())
            if brace >= 0:
                bclose = find_matching(launcher, brace, "{", "}")
                if bclose > 0:
                    split2 = launcher[m2.start():bclose + 1]
                    for cm in re.finditer(r"imma_u4_shared_down_only_r2_kernel\s*<\s*([^>]*)\s*>", split2):
                        cargs = cm.group(1)
                        if "true" in cargs:
                            pos_fork = split2.find("cudaEventRecord(ev_fork")
                            pos_q_split = split2.find("imma_u3_quant_h512_batch_kernel")
                            pos_split2_lf = launcher.find(split2)
                            pos_q_lf = launcher.find("imma_u3_quant_h512_batch_kernel")
                            safe = (
                                (pos_fork >= 0 and 0 <= pos_q_split < pos_fork)
                                or (0 <= pos_q_lf < pos_split2_lf)
                            )
                            if not safe:
                                errs.append(("R1_LAUNCHER_SPLIT2_RACE",
                                             "split_sh_mode==2 shared prequant must be ordered before fork/sync"))
    scratch_fn = extract_function_def(clean, "imma_moe_h_preq_scratch")
    if scratch_fn is not None and ("cudaStreamIsCapturing" not in scratch_fn or "nullptr" not in scratch_fn):
        errs.append(("R1_SCRATCH_CAPTURE_GUARD", "imma_moe_h_preq_scratch must return nullptr during capture"))

    # ---------------- SMEM budget probe ----------------
    smem, serr = measure_smem(clean)
    if smem is None:
        errs.append(("R1_SMEM_PROBE_FAILED", serr or "smem probe failed"))
    else:
        if smem["BATCH"] > 1280:
            errs.append(("R1_BATCH_SMEM_BUDGET", f"batch kernel raw SMEM {smem['BATCH']} B > 1280 B"))
        for rkey, cap in (("DOWN_R2", 1176), ("DOWN_R4", 1176), ("DOWN_R8", 1176), ("DOWN_R16", 1184)):
            if smem[rkey] > cap:
                errs.append(("R1_DOWN_SMEM_BUDGET", f"down kernel {rkey} raw SMEM {smem[rkey]} B > {cap} B (+0 B budget)"))
        if smem["SHARED"] > 1104:
            errs.append(("R1_SHARED_DOWN_SMEM_BUDGET", f"shared_down raw SMEM {smem['SHARED']} B > 1104 B"))
    return errs


# =============================================================================
# R2: fail-closed env matrix
# =============================================================================

ENV_MATRIX: List[Tuple[Optional[str], str]] = [
    (None, "TRUE"),
    ("", "TRUE"),
    ("1", "TRUE"),
    ("0", "FALSE"),
    ("2", "ABORT"),
    ("true", "ABORT"),
    ("yes", "ABORT"),
    (" 1", "ABORT"),
    ("01", "ABORT"),
    ("1 ", "ABORT"),
]


def build_env_cpp(src: str) -> Tuple[Optional[str], Optional[str]]:
    clean = strip_comments(src)
    env_fn = extract_function_def(clean, "imma_musa_u3_down_prequant_enabled")
    if env_fn is None:
        return None, "imma_musa_u3_down_prequant_enabled not found"
    cpp = (
        "#include <cstdlib>\n#include <cstdio>\n#include <cstdint>\n"
        + env_fn + "\n"
        "int main() {\n"
        "    bool r = imma_musa_u3_down_prequant_enabled();\n"
        "    std::printf(\"%s\\n\", r ? \"TRUE\" : \"FALSE\");\n"
        "    return 0;\n"
        "}\n"
    )
    return cpp, None


def run_env_matrix(src: str) -> Tuple[bool, str, Dict[str, str]]:
    cpp, err = build_env_cpp(src)
    if cpp is None:
        return False, err or "env fn missing", {}
    try:
        exe = compile_cpp(cpp, "x30a_env", flags=["-std=c++20", "-O0"])
    except Exception as e:
        return False, str(e), {}
    base_env = os.environ.copy()
    base_env.pop("HERD_MUSA_U3_DOWN_PREQUANT", None)
    observed: Dict[str, str] = {}
    problems: List[str] = []
    for val, expected in ENV_MATRIX:
        env = dict(base_env)
        key = "UNSET" if val is None else val
        if val is not None:
            env["HERD_MUSA_U3_DOWN_PREQUANT"] = val
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10, env=env)
        out = r.stdout.strip()
        if expected == "ABORT":
            got = "ABORT" if r.returncode != 0 else f"RC0:{out}"
        else:
            got = out if r.returncode == 0 else f"RC{r.returncode}"
        observed[key] = got
        if got != expected:
            problems.append(f"HERD_MUSA_U3_DOWN_PREQUANT={key!r}: expected {expected}, got {got} (rc={r.returncode}, stderr={r.stderr.strip()[:120]!r})")
    if problems:
        return False, "; ".join(problems), observed
    return True, "", observed


# =============================================================================
# R3: C++20 256-fiber cooperative oracle
# =============================================================================

def hostify_device_code(code: str) -> str:
    code = re.sub(r"asm\s+volatile\s*\([^;]*?\);", "", code, flags=re.S)
    code = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", code)
    for kw in ("__device__", "__forceinline__", "__restrict__", "__global__", "__host__", "__noinline__"):
        code = re.sub(r"\b" + kw + r"\b", "", code)
    code = re.sub(r"\b__shared__\b", "static", code)
    code = re.sub(r"\bthreadIdx\.x\b", "sim_tid_x", code)
    code = re.sub(r"\bblockIdx\.x\b", "sim_bid_x", code)
    code = re.sub(r"\bblockIdx\.y\b", "sim_bid_y", code)
    code = re.sub(r"\b__syncthreads\s*\(\s*\)", "sim_sync()", code)
    code = re.sub(r"\b__dp4a\s*\(", "sim_dp4a(", code)
    code = re.sub(r"\b__float2int_rn\s*\(", "sim_float2int_rn(", code)
    code = re.sub(r"\b__half2float\s*\(", "sim_half2float(", code)
    code = re.sub(r"\b__half\b", "sim_half", code)
    code = re.sub(r"\b__expf\s*\(", "sim_expf(", code)
    code = re.sub(r"\bmin\s*\(", "sim_min(", code)
    code = re.sub(r"\bmax\s*\(", "sim_max(", code)
    return code


HOST_SHIM_TOP = r'''
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <math.h>
#include <type_traits>
#include <algorithm>
#include <functional>
#include <memory>
#include <utility>
#include <vector>
#include <ucontext.h>

struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) uint2 { uint32_t x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };

using sim_half = uint16_t;
static inline float sim_half2float(sim_half h) {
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
static inline int sim_float2int_rn(float x) { return static_cast<int>(std::nearbyintf(x)); }
static inline float sim_expf(float x) { return std::exp(x); }
static inline uint32_t sim_dp4a(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t s = c;
    for (int i = 0; i < 4; ++i)
        s += uint32_t((a >> (8 * i)) & 0xFFu) * uint32_t((b >> (8 * i)) & 0xFFu);
    return s;
}
template <typename A, typename B> static inline auto sim_min(A a, B b) {
    using T = std::common_type_t<A, B>;
    const T aa = static_cast<T>(a), bb = static_cast<T>(b);
    return (aa < bb) ? aa : bb;
}
template <typename A, typename B> static inline auto sim_max(A a, B b) {
    using T = std::common_type_t<A, B>;
    const T aa = static_cast<T>(a), bb = static_cast<T>(b);
    return (aa > bb) ? aa : bb;
}

static int sim_tid_x = 0;
static int sim_bid_x = 0;
static int sim_bid_y = 0;

struct SimFiber {
    ucontext_t ctx;
    std::unique_ptr<char[]> stack;
    int tid, bx, by;
    bool finished;
    bool waiting;
    std::function<void()>* fn;
};
static std::vector<SimFiber*> g_fibers;
static SimFiber* g_current = nullptr;
static ucontext_t g_sched_ctx;
static int g_barrier_waiters = 0;
static int g_alive = 0;

static void sim_fiber_entry() {
    (*g_current->fn)();
    g_current->finished = true;
    swapcontext(&g_current->ctx, &g_sched_ctx);
}
static void sim_sync() {
    SimFiber* f = g_current;
    f->waiting = true;
    ++g_barrier_waiters;
    swapcontext(&f->ctx, &g_sched_ctx);
}
static void sim_run_block(int nthreads, int bx, int by, std::function<void()>& fn) {
    std::vector<std::unique_ptr<SimFiber>> storage;
    storage.reserve(size_t(nthreads));
    g_fibers.clear();
    const size_t kStackBytes = 32768;
    for (int i = 0; i < nthreads; ++i) {
        auto f = std::make_unique<SimFiber>();
        f->tid = i; f->bx = bx; f->by = by;
        f->finished = false; f->waiting = false; f->fn = &fn;
        f->stack.reset(new char[kStackBytes]);
        getcontext(&f->ctx);
        f->ctx.uc_stack.ss_sp = f->stack.get();
        f->ctx.uc_stack.ss_size = kStackBytes;
        f->ctx.uc_link = &g_sched_ctx;
        makecontext(&f->ctx, (void(*)())sim_fiber_entry, 0);
        g_fibers.push_back(f.get());
        storage.push_back(std::move(f));
    }
    g_alive = nthreads;
    g_barrier_waiters = 0;
    while (g_alive > 0) {
        bool progressed = false;
        for (auto* f : g_fibers) {
            if (f->finished || f->waiting) continue;
            g_current = f;
            sim_tid_x = f->tid; sim_bid_x = f->bx; sim_bid_y = f->by;
            swapcontext(&g_sched_ctx, &f->ctx);
            progressed = true;
            if (f->finished) --g_alive;
        }
        if (g_alive > 0 && g_barrier_waiters == g_alive) {
            for (auto* f : g_fibers) {
                if (!f->finished && f->waiting) f->waiting = false;
            }
            g_barrier_waiters = 0;
        } else if (g_alive > 0 && !progressed) {
            std::fprintf(stderr, "SIM DEADLOCK: alive=%d waiters=%d\n", g_alive, g_barrier_waiters);
            std::abort();
        } else if (g_alive > 0 && g_barrier_waiters > 0 && g_barrier_waiters != g_alive) {
            std::fprintf(stderr, "SIM BARRIER DIVERGENCE: alive=%d waiters=%d\n", g_alive, g_barrier_waiters);
            std::abort();
        }
    }
}
'''


ORACLE_HARNESS_MAIN = r'''
static uint32_t g_rng = 0x9E3779B9u;
static uint32_t rng_next() {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return x;
}
static float rng_signed(float scale) {
    return (float(int32_t(rng_next() % 2001u)) - 1000.0f) * (scale / 1000.0f);
}
static inline uint32_t f32bits(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    return u;
}

static void fill_row_kind(float* row, int kind, uint32_t seed) {
    g_rng = seed * 2654435761u + 0x12345u;
    if (kind == 0) {
        for (int i = 0; i < 512; ++i) row[i] = 0.0f;
        return;
    }
    if (kind == 1) {
        for (int i = 0; i < 512; ++i) row[i] = rng_signed(5.0f);
        return;
    }
    if (kind == 2) {
        for (int i = 0; i < 512; ++i) row[i] = rng_signed(0.25f);
        row[37] = -1024.0f;
        return;
    }
    if (kind == 3) {
        static const float ties[16] = {
            0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 126.5f, -0.5f, -1.5f,
            -2.5f, -3.5f, 125.5f, 127.0f, -127.0f, 63.5f, 64.5f, 0.25f
        };
        row[0] = 127.0f;
        for (int i = 1; i < 512; ++i) row[i] = ties[i % 16];
        return;
    }
    if (kind == 4) {
        for (int i = 0; i < 512; ++i) row[i] = -3.25f;
        return;
    }
    if (kind == 5) {
        for (int i = 0; i < 256; ++i) row[i] = rng_signed(0.001f);
        for (int i = 256; i < 512; ++i) row[i] = rng_signed(127.0f);
        row[511] = 127.0f;
        return;
    }
    for (int i = 0; i < 512; ++i) {
        switch (i % 5) {
            case 0: row[i] = -0.0f; break;
            case 1: row[i] = 0.0f; break;
            case 2: row[i] = 1e-7f; break;
            case 3: row[i] = -1e-7f; break;
            default: row[i] = 1e-30f; break;
        }
    }
}

static void ref_quant_row(const float* row, uint32_t out_u32[128], float& out_sc,
                          uint32_t& out_s0, uint32_t& out_s1) {
    float amax = 0.0f;
    for (int i = 0; i < 512; ++i) {
        const float a = fabsf(row[i]);
        if (a > amax) amax = a;
    }
    out_sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t s0 = 0u, s1 = 0u;
    for (int w = 0; w < 128; ++w) {
        uint32_t packed = 0u;
        for (int j = 0; j < 4; ++j) {
            const int idx = w * 4 + j;
            uint32_t u = 128u;
            if (amax > 0.0f) {
                int q = sim_float2int_rn(row[idx] * hinv);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                u = uint32_t(q + 128);
            }
            if (idx < 256) s0 += u; else s1 += u;
            packed |= (u << (j * 8));
        }
        out_u32[w] = packed;
    }
    out_s0 = s0;
    out_s1 = s1;
}

template <int R, bool HS, bool PREQ>
static void run_u3_down_blocks(const std::vector<const void*>& d_slots,
                               const std::vector<int32_t>& d_ids,
                               const float* h_buf, float* d_buf,
                               const uint8_t* sh_down_base, uint32_t sh_d_sc_off, uint32_t sh_d_su_off,
                               const float* sh_h_buf, float* sh_out, float sh_d_scale,
                               int n, int rr,
                               const uint32_t* h_u32, const float* h_sc, const uint32_t* h_shs,
                               const std::vector<int>& bx_list, const std::vector<int>& by_list,
                               uint32_t down_off, uint32_t d_meta_off) {
    std::function<void()> fn = [&]() {
        if constexpr (PREQ) {
            imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, HS, true>(
                reinterpret_cast<const void* const*>(d_slots.data()),
                d_ids.data(), h_buf, d_buf, down_off, d_meta_off,
                2048, n, rr, sh_down_base, sh_d_sc_off, sh_d_su_off,
                sh_h_buf, sh_out, sh_d_scale, h_u32, h_sc, h_shs);
        } else {
            imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, HS, false>(
                reinterpret_cast<const void* const*>(d_slots.data()),
                d_ids.data(), h_buf, d_buf, down_off, d_meta_off,
                2048, n, rr, sh_down_base, sh_d_sc_off, sh_d_su_off,
                sh_h_buf, sh_out, sh_d_scale, nullptr, nullptr, nullptr);
        }
    };
    for (int by : by_list) for (int bx : bx_list) sim_run_block(256, bx, by, fn);
}

template <bool PREQ>
static void run_shared_only_blocks(const uint8_t* sh_down_base, uint32_t sh_d_sc_off,
                                   uint32_t sh_d_su_off, const float* sh_h_buf, float* sh_out,
                                   float sh_d_scale, int n,
                                   const uint32_t* h_u32, const float* h_sc, const uint32_t* h_shs,
                                   int row_base, const std::vector<int>& bx_list,
                                   const std::vector<int>& by_list) {
    std::function<void()> fn = [&]() {
        if constexpr (PREQ) {
            imma_u4_shared_down_only_r2_kernel<true>(
                2048, n, sh_down_base, sh_d_sc_off, sh_d_su_off, sh_h_buf, sh_out, sh_d_scale,
                h_u32, h_sc, h_shs, row_base);
        } else {
            imma_u4_shared_down_only_r2_kernel<false>(
                2048, n, sh_down_base, sh_d_sc_off, sh_d_su_off, sh_h_buf, sh_out, sh_d_scale,
                nullptr, nullptr, nullptr, 0);
        }
    };
    for (int by : by_list) for (int bx : bx_list) sim_run_block(256, bx, by, fn);
}

template <int R>
static int run_case(int n, int mode, const char* name) {
    const int rr = n * 8;
    const int sh_slots = (n + 1) >> 1;
    const bool append_sh = (mode != 2);
    const int tot_h = append_sh ? (rr + n) : rr;
    const int n_embd = 2048;
    int errs = 0;
    auto fail = [&](const char* what) {
        std::printf("FAIL %s: %s\n", name, what);
        ++errs;
    };

    std::vector<int32_t> d_ids(size_t(rr), 0);
    for (int tok = 0; tok < n; ++tok) {
        for (int s = 0; s < 8; ++s) {
            int eid;
            if (tok == 0) eid = s;
            else if (s == 0) eid = 0;
            else if (s == 1) eid = 1;
            else if (s == 2 && tok == n - 1) eid = -1;
            else eid = 8 + ((tok * 5 + s) % 56);
            d_ids[size_t(tok * 8 + s)] = int32_t(eid);
        }
    }

    std::vector<float> h_buf(size_t(rr) * 512u, 0.0f);
    for (int b = 0; b < rr; ++b)
        fill_row_kind(h_buf.data() + size_t(b) * 512u, b % 7, uint32_t(1000 * R + 17 * b + 3));
    std::vector<float> sh_h_buf(size_t(n) * 512u, 0.0f);
    for (int s = 0; s < n; ++s)
        fill_row_kind(sh_h_buf.data() + size_t(s) * 512u, (rr + s) % 7, uint32_t(7000 + 29 * s + 5 * R));

    std::vector<uint32_t> h_u32(size_t(tot_h) * 128u, 0xDEADBEEFu);
    std::vector<float> h_sc(size_t(tot_h), -999.0f);
    std::vector<uint32_t> h_shs(size_t(tot_h) * 2u, 0xDEADBEEFu);
    std::vector<int> row_list;
    for (int b = 0; b < tot_h; ++b) row_list.push_back(b);
    std::function<void()> qfn = [&]() {
        imma_u3_quant_h512_batch_kernel(h_buf.data(), append_sh ? sh_h_buf.data() : nullptr,
                                        rr, append_sh ? n : 0, h_u32.data(), h_sc.data(), h_shs.data());
    };
    for (int b : row_list) sim_run_block(128, b, 0, qfn);
    for (int b : row_list) {
        const float* row = (b < rr) ? (h_buf.data() + size_t(b) * 512u)
                                    : (sh_h_buf.data() + size_t(b - rr) * 512u);
        uint32_t ref_u32[128];
        float ref_sc = 0.0f;
        uint32_t ref_s0 = 0u, ref_s1 = 0u;
        ref_quant_row(row, ref_u32, ref_sc, ref_s0, ref_s1);
        for (int w = 0; w < 128; ++w) {
            if (h_u32[size_t(b) * 128u + size_t(w)] != ref_u32[w]) {
                fail("batch quant h_u32 mismatch vs scalar reference");
                break;
            }
        }
        if (f32bits(h_sc[size_t(b)]) != f32bits(ref_sc))
            fail("batch quant h_sc mismatch vs scalar reference");
        if (h_shs[size_t(b) * 2u + 0u] != ref_s0 || h_shs[size_t(b) * 2u + 1u] != ref_s1)
            fail("batch quant half-sum shs0/shs1 mismatch vs scalar reference");
    }

    const size_t down_w_u4 = size_t(32) * 6u * 128u;
    const uint32_t down_off = 0u;
    const uint32_t d_meta_off = uint32_t(down_w_u4 * 16u);
    const size_t expert_meta_bytes = size_t(32) * 128u * 4u;
    const size_t expert_bytes = size_t(d_meta_off) + expert_meta_bytes;
    const size_t expert_uint4 = (expert_bytes + 15u) / 16u;
    const int n_experts = 64;
    std::vector<uint4> expert_store(expert_uint4 * size_t(n_experts));
    {
        uint32_t s = 0xA5110000u + uint32_t(R * 97 + n * 13 + mode * 7);
        auto nxt = [&]() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; };
        uint32_t* w32 = reinterpret_cast<uint32_t*>(expert_store.data());
        for (size_t i = 0; i < expert_store.size() * 4u; ++i) w32[i] = nxt();
        uint8_t* base = reinterpret_cast<uint8_t*>(expert_store.data());
        for (int e = 0; e < n_experts; ++e) {
            uint32_t* meta = reinterpret_cast<uint32_t*>(
                base + size_t(e) * expert_uint4 * 16u + size_t(d_meta_off));
            for (int k = 0; k < 32 * 128; ++k) {
                const uint32_t hi = (nxt() & 31u);
                const uint32_t hbits = (k & 1) ? 0x3C00u : 0x3800u;
                meta[k] = hbits | (hi << 16);
            }
        }
    }
    std::vector<const void*> d_slots(256, nullptr);
    {
        const uint8_t* base = reinterpret_cast<const uint8_t*>(expert_store.data());
        for (int e = 0; e < 256; ++e)
            d_slots[size_t(e)] = base + size_t(e % n_experts) * expert_uint4 * 16u;
    }

    const size_t sh_w_bytes = size_t(32) * 4u * 256u * 16u;
    const uint32_t sh_d_sc_off = uint32_t(sh_w_bytes);
    const uint32_t sh_d_su_off = uint32_t(sh_w_bytes + size_t(2048) * 4u);
    const size_t sh_total_bytes = size_t(sh_d_su_off) + size_t(2048) * 4u;
    std::vector<uint4> sh_store((sh_total_bytes + 15u) / 16u);
    {
        uint32_t s = 0xB6000000u + uint32_t(R * 31 + n * 7 + mode * 3);
        auto nxt = [&]() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; };
        uint32_t* w32 = reinterpret_cast<uint32_t*>(sh_store.data());
        const size_t w_words = sh_w_bytes / 4u;
        for (size_t i = 0; i < sh_store.size() * 4u; ++i) w32[i] = (i < w_words) ? nxt() : 0u;
        uint8_t* sb = reinterpret_cast<uint8_t*>(sh_store.data());
        float* sc = reinterpret_cast<float*>(sb + sh_d_sc_off);
        uint32_t* su = reinterpret_cast<uint32_t*>(sb + sh_d_su_off);
        for (int c = 0; c < 2048; ++c) {
            sc[c] = 0.001f * float(1 + (c % 7));
            su[c] = (nxt() & 31u);
        }
    }
    const uint8_t* sh_down_base = reinterpret_cast<const uint8_t*>(sh_store.data());
    const float sh_d_scale = 0.5f;

    std::vector<int> bx_list = {0, 15};
    std::vector<int> a_list = {0, 1, rr - 1};
    std::sort(a_list.begin(), a_list.end());
    a_list.erase(std::unique(a_list.begin(), a_list.end()), a_list.end());
    std::vector<int> shared_by_list = {0, sh_slots - 1};
    std::sort(shared_by_list.begin(), shared_by_list.end());
    shared_by_list.erase(std::unique(shared_by_list.begin(), shared_by_list.end()), shared_by_list.end());

    std::vector<float> d_base(size_t(rr) * size_t(n_embd), 0.0f);
    std::vector<float> d_preq(size_t(rr) * size_t(n_embd), 0.0f);
    std::vector<float> sh_base(size_t(n) * size_t(n_embd), 0.0f);
    std::vector<float> sh_preq(size_t(n) * size_t(n_embd), 0.0f);

    auto run_mode = [&](bool preq, std::vector<float>& d_out, std::vector<float>& sh_out) {
        if (mode == 0) {
            std::vector<int> by_list;
            for (int a : a_list) by_list.push_back(sh_slots + a);
            for (int b : shared_by_list) by_list.push_back(b);
            std::sort(by_list.begin(), by_list.end());
            by_list.erase(std::unique(by_list.begin(), by_list.end()), by_list.end());
            if (preq)
                run_u3_down_blocks<R, true, true>(
                    d_slots, d_ids, h_buf.data(), d_out.data(),
                    sh_down_base, sh_d_sc_off, sh_d_su_off, sh_h_buf.data(), sh_out.data(), sh_d_scale,
                    n, rr, h_u32.data(), h_sc.data(), h_shs.data(), bx_list, by_list, down_off, d_meta_off);
            else
                run_u3_down_blocks<R, true, false>(
                    d_slots, d_ids, h_buf.data(), d_out.data(),
                    sh_down_base, sh_d_sc_off, sh_d_su_off, sh_h_buf.data(), sh_out.data(), sh_d_scale,
                    n, rr, nullptr, nullptr, nullptr, bx_list, by_list, down_off, d_meta_off);
        } else if (mode == 1) {
            if (preq) {
                run_u3_down_blocks<R, false, true>(
                    d_slots, d_ids, h_buf.data(), d_out.data(),
                    nullptr, 0, 0, nullptr, nullptr, 1.0f, n, rr,
                    h_u32.data(), h_sc.data(), h_shs.data(), bx_list, a_list, down_off, d_meta_off);
                run_shared_only_blocks<true>(
                    sh_down_base, sh_d_sc_off, sh_d_su_off, sh_h_buf.data(), sh_out.data(), sh_d_scale,
                    n, h_u32.data(), h_sc.data(), h_shs.data(), rr, bx_list, shared_by_list);
            } else {
                run_u3_down_blocks<R, false, false>(
                    d_slots, d_ids, h_buf.data(), d_out.data(),
                    nullptr, 0, 0, nullptr, nullptr, 1.0f, n, rr,
                    nullptr, nullptr, nullptr, bx_list, a_list, down_off, d_meta_off);
                run_shared_only_blocks<false>(
                    sh_down_base, sh_d_sc_off, sh_d_su_off, sh_h_buf.data(), sh_out.data(), sh_d_scale,
                    n, nullptr, nullptr, nullptr, 0, bx_list, shared_by_list);
            }
        } else {
            if (preq)
                run_u3_down_blocks<R, false, true>(
                    d_slots, d_ids, h_buf.data(), d_out.data(),
                    nullptr, 0, 0, nullptr, nullptr, 1.0f, n, rr,
                    h_u32.data(), h_sc.data(), h_shs.data(), bx_list, a_list, down_off, d_meta_off);
            else
                run_u3_down_blocks<R, false, false>(
                    d_slots, d_ids, h_buf.data(), d_out.data(),
                    nullptr, 0, 0, nullptr, nullptr, 1.0f, n, rr,
                    nullptr, nullptr, nullptr, bx_list, a_list, down_off, d_meta_off);
        }
    };
    run_mode(false, d_base, sh_base);
    run_mode(true, d_preq, sh_preq);

    {
        size_t bad = SIZE_MAX;
        for (size_t i = 0; i < d_base.size(); ++i) {
            if (f32bits(d_base[i]) != f32bits(d_preq[i])) { bad = i; break; }
        }
        if (bad != SIZE_MAX) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                "routed mismatch row=%zu col=%zu base=%g (%08x) preq=%g (%08x)",
                bad / size_t(n_embd), bad % size_t(n_embd),
                d_base[bad], f32bits(d_base[bad]), d_preq[bad], f32bits(d_preq[bad]));
            fail(buf);
        }
    }
    if (append_sh) {
        size_t bad = SIZE_MAX;
        for (size_t i = 0; i < sh_base.size(); ++i) {
            if (f32bits(sh_base[i]) != f32bits(sh_preq[i])) { bad = i; break; }
        }
        if (bad != SIZE_MAX) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                "shared mismatch row=%zu col=%zu base=%g (%08x) preq=%g (%08x)",
                bad / size_t(n_embd), bad % size_t(n_embd),
                sh_base[bad], f32bits(sh_base[bad]), sh_preq[bad], f32bits(sh_preq[bad]));
            fail(buf);
        }
    }
    int nz_d = 0, nz_sh = 0;
    for (float v : d_base) if (v != 0.0f && std::isfinite(v)) ++nz_d;
    for (float v : sh_base) if (v != 0.0f && std::isfinite(v)) ++nz_sh;
    if (nz_d == 0) fail("routed outputs all zero (harness did not exercise dot)");
    if (append_sh && nz_sh == 0) fail("shared outputs all zero (harness did not exercise dot)");
    if (errs == 0) std::printf("CASE %s: PASS (nz_d=%d nz_sh=%d)\n", name, nz_d, nz_sh);
    return errs;
}

int main() {
    int failures = 0;
    failures += run_case<2>(2, 0, "R2_n2_merged");
    failures += run_case<4>(3, 0, "R4_n3_merged_m1");
    failures += run_case<8>(5, 0, "R8_n5_merged_m1");
    failures += run_case<16>(16, 0, "R16_n16_merged");
    failures += run_case<4>(4, 1, "R4_n4_split_dn");
    failures += run_case<8>(3, 1, "R8_n3_split_dn_m1");
    failures += run_case<4>(2, 2, "R4_n2_noshared");
    if (failures == 0) std::printf("ALL CASES PASS\n");
    return failures ? 1 : 0;
}
'''


def build_oracle_cpp(src: str) -> Tuple[Optional[str], List[str]]:
    clean = strip_comments(src)
    roots = [
        "imma_u3_quant_h512_batch_kernel",
        "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel",
        "imma_u4_shared_down_only_r2_kernel",
    ]
    all_funcs = collect_device_functions(clean)
    missing = [r for r in roots if r not in all_funcs]
    if missing:
        return None, missing

    deps: Dict[str, List[str]] = {}
    for name, text in all_funcs.items():
        idents = set(re.findall(r"\b([A-Za-z_]\w*)\b", text))
        deps[name] = [i for i in sorted(idents) if i in all_funcs and i != name]

    ordered: List[str] = []
    seen = set()

    def dfs(n: str) -> None:
        if n in seen:
            return
        seen.add(n)
        for d in deps.get(n, []):
            dfs(d)
        ordered.append(n)

    for r in roots:
        dfs(r)

    parts: List[str] = [HOST_SHIM_TOP]
    for un in ("U4Red128Smem", "U4Red256Smem"):
        d = extract_union_def(clean, un)
        if d:
            parts.append(d)
    for name in ordered:
        parts.append(hostify_device_code(all_funcs[name]))
    parts.append(ORACLE_HARNESS_MAIN)
    return "\n\n".join(parts) + "\n", []


# =============================================================================
# R4: canonical fixture + adversarial single-fault mutants
# =============================================================================

CANONICAL_FIXTURE = r'''
namespace herd { namespace grouped_moe {

union U4Red128Smem {
    float f[128];
    uint32_t u[128];
    uint16_t u16[256];
};
union U4Red256Smem {
    float f[256];
    uint32_t u[256];
};

__device__ __forceinline__ uint32_t u4_pack4_u8(float4 v, float inv, uint32_t& lsum) {
    int q0 = __float2int_rn(v.x * inv); q0 = max(-127, min(127, q0));
    int q1 = __float2int_rn(v.y * inv); q1 = max(-127, min(127, q1));
    int q2 = __float2int_rn(v.z * inv); q2 = max(-127, min(127, q2));
    int q3 = __float2int_rn(v.w * inv); q3 = max(-127, min(127, q3));
    const uint32_t u0 = uint32_t(q0 + 128);
    const uint32_t u1 = uint32_t(q1 + 128);
    const uint32_t u2 = uint32_t(q2 + 128);
    const uint32_t u3 = uint32_t(q3 + 128);
    lsum += u0 + u1 + u2 + u3;
    return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
}

__device__ __forceinline__ float u4_block_max_128_smem(float v, U4Red128Smem& red, float* sw4) {
    const int tid = int(threadIdx.x);
    red.f[tid] = v;
    __syncthreads();
    if (tid < 4) sw4[tid] = red.f[tid];
    __syncthreads();
    return fmaxf(fmaxf(sw4[0], sw4[1]), fmaxf(sw4[2], sw4[3]));
}

__device__ __forceinline__ void u3_quant_h512_256t(const float* h, uint32_t* sh, float* wmax,
                                                   uint32_t* wsum, int tid, bool pad65,
                                                   float& hsc, uint32_t& shs0, uint32_t& shs1) {
    __syncthreads();
    (void)h; (void)sh; (void)wmax; (void)wsum; (void)tid; (void)pad65;
    hsc = 0.0f; shs0 = 0u; shs1 = 0u;
}

__global__ void __launch_bounds__(128, 8)
imma_u3_quant_h512_batch_kernel(const float* __restrict__ h_buf,
                                const float* __restrict__ sh_h_buf,
                                int rr, int n_sh,
                                uint32_t* __restrict__ h_u32_out,
                                float* __restrict__ h_sc_out,
                                uint32_t* __restrict__ h_shs_out) {
    (void)n_sh;
    __shared__ float s_wmax[4];
    __shared__ uint32_t s_wsum[4];
    __shared__ U4Red128Smem s_red;
    const int b = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const bool is_sh = (b >= rr);
    const float* src = is_sh ? (sh_h_buf + size_t(b - rr) * 512u) : (h_buf + size_t(b) * 512u);
    const float4 v = reinterpret_cast<const float4*>(src)[tid];
    const float am = fmaxf(fabsf(v.x), fabsf(v.y));
    const float row_amax = u4_block_max_128_smem(am, s_red, s_wmax);
    uint32_t lsum = 0u;
    uint32_t packed = 0x80808080u;
    if (row_amax > 0.0f) {
        const float hinv = 127.0f / row_amax;
        packed = u4_pack4_u8(v, hinv, lsum);
    } else {
        lsum = 4u * 128u;
    }
    h_u32_out[size_t(b) * 128u + size_t(tid)] = packed;
    s_red.u[tid] = lsum;
    __syncthreads();
    if (tid < 4) {
        const uint32_t* p = s_red.u + tid * 32;
        uint32_t s = 0u;
        for (int j = 0; j < 32; ++j) s += p[j];
        s_wsum[tid] = s;
    }
    __syncthreads();
    if (tid == 0) {
        h_sc_out[b] = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        h_shs_out[size_t(b) * 2u + 0u] = s_wsum[0] + s_wsum[1];
        h_shs_out[size_t(b) * 2u + 1u] = s_wsum[2] + s_wsum[3];
    }
}

template <int R, bool HAS_SHARED, bool PREQUANT_H = false>
__global__ void __launch_bounds__(256, 4)
imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                          const int32_t* __restrict__ d_ids,
                                                          const float* __restrict__ h_buf,
                                                          float* __restrict__ d_buf,
                                                          uint32_t down_off, uint32_t d_meta_off,
                                                          int n_embd, int n, int rr,
                                                          const uint8_t* __restrict__ sh_down_base,
                                                          uint32_t sh_d_sc_off, uint32_t sh_d_su_off,
                                                          const float* __restrict__ sh_h_buf,
                                                          float* __restrict__ sh_out, float sh_d_scale,
                                                          const uint32_t* __restrict__ h_u32_preq = nullptr,
                                                          const float* __restrict__ h_sc_preq = nullptr,
                                                          const uint32_t* __restrict__ h_shs_preq = nullptr) {
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    const int tid = int(threadIdx.x);
    const int by = int(blockIdx.y);
    __shared__ union {
        int32_t s_ti[kMaxSlots];
        struct {
            uint32_t sh[kSubR * 130];
            float s_wmax[8];
            uint32_t s_wsum[8];
            float hsc[kSubR];
            uint32_t shs[kSubR * 2];
        } w;
    } sm;
    __shared__ union {
        struct {
            uint64_t d_ptr_addr;
            uint64_t h_buf_addr;
            uint64_t d_buf_addr;
            uint32_t d_meta_off;
            int n_embd;
            uint32_t cnt;
            uint32_t dst[(R <= 8) ? 2 : 4];
            int bx;
        } rt;
        struct {
            uint64_t sh_down_addr;
            uint64_t sh_out_addr;
            uint32_t sh_d_sc_off;
            uint32_t sh_d_su_off;
            float sh_d_scale;
            int n_embd;
            int bx;
            int tk_base;
        } sh;
    } s_park;
    (void)d_slots_layer; (void)d_ids; (void)h_buf; (void)d_buf; (void)down_off; (void)d_meta_off;
    (void)n_embd; (void)rr; (void)sh_down_base; (void)sh_d_sc_off; (void)sh_d_su_off;
    (void)sh_h_buf; (void)sh_out; (void)sh_d_scale;
    if constexpr (HAS_SHARED) {
        const int tk_base = by * 2;
        const int m_sub = min(2, n - tk_base);
        if constexpr (PREQUANT_H) {
            const int mi = tid >> 7;
            const int l128 = tid & 127;
            if (mi < m_sub) {
                const int row = rr + tk_base + mi;
                sm.w.sh[mi * 128 + l128] = h_u32_preq[size_t(row) * 128u + size_t(l128)];
                if (l128 == 0) {
                    sm.w.hsc[mi] = h_sc_preq[row];
                    sm.w.shs[mi] = h_shs_preq[size_t(row) * 2u + 0u] + h_shs_preq[size_t(row) * 2u + 1u];
                }
            }
        } else {
            float hsc = 0.0f; uint32_t shs0 = 0u, shs1 = 0u;
            u3_quant_h512_256t(sh_h_buf, sm.w.sh, sm.w.s_wmax, sm.w.s_wsum, tid, false, hsc, shs0, shs1);
            if (tid == 0) { sm.w.hsc[0] = hsc; sm.w.shs[0] = shs0 + shs1; }
        }
        __syncthreads();
        return;
    }
    const int sub = tid >> 7;
    const int l128 = tid & 127;
    if constexpr (PREQUANT_H) {
        if (sub < 2) {
            const int dst_mi = sub;
            const int dst_off = sub * 130 + (l128 >> 6) * 65 + (l128 & 63);
            sm.w.sh[dst_off] = h_u32_preq[size_t(dst_mi) * 128u + size_t(l128)];
            if (l128 == 0) {
                sm.w.hsc[sub] = h_sc_preq[dst_mi];
                sm.w.shs[sub * 2 + 0] = h_shs_preq[size_t(dst_mi) * 2u + 0u];
                sm.w.shs[sub * 2 + 1] = h_shs_preq[size_t(dst_mi) * 2u + 1u];
            }
        }
    } else {
        float hsc = 0.0f; uint32_t shs0 = 0u, shs1 = 0u;
        u3_quant_h512_256t(h_buf, sm.w.sh, sm.w.s_wmax, sm.w.s_wsum, tid, true, hsc, shs0, shs1);
        if (tid == 0) { sm.w.hsc[0] = hsc; sm.w.shs[0] = shs0; sm.w.shs[1] = shs1; }
    }
    __syncthreads();
    (void)sub; (void)l128;
}

template <bool PREQUANT_H = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_shared_down_only_r2_kernel(int n_embd, int n,
                                   const uint8_t* __restrict__ sh_down_base,
                                   uint32_t sh_d_sc_off, uint32_t sh_d_su_off,
                                   const float* __restrict__ sh_h_buf,
                                   float* __restrict__ sh_out, float sh_d_scale,
                                   const uint32_t* __restrict__ h_u32_preq = nullptr,
                                   const float* __restrict__ h_sc_preq = nullptr,
                                   const uint32_t* __restrict__ h_shs_preq = nullptr,
                                   int sh_preq_row_base = 0) {
    const int tid = int(threadIdx.x);
    __shared__ struct {
        uint32_t sh[256];
        float s_wmax[8];
        uint32_t s_wsum[8];
        float hsc[2];
        uint32_t shs[2];
    } sm;
    (void)n_embd; (void)n; (void)sh_down_base; (void)sh_d_sc_off; (void)sh_d_su_off;
    (void)sh_h_buf; (void)sh_out; (void)sh_d_scale;
    if constexpr (PREQUANT_H) {
        const int mi = tid >> 7;
        const int l128 = tid & 127;
        const int row = sh_preq_row_base + mi + mi;
        sm.sh[mi * 128 + l128] = h_u32_preq[size_t(row) * 128u + size_t(l128)];
        if (l128 == 0) {
            sm.hsc[mi] = h_sc_preq[row];
            sm.shs[mi] = h_shs_preq[size_t(row) * 2u + 0u] + h_shs_preq[size_t(row) * 2u + 1u];
        }
    } else {
        float hsc = 0.0f; uint32_t shs0 = 0u, shs1 = 0u;
        u3_quant_h512_256t(sh_h_buf, sm.sh, sm.s_wmax, sm.s_wsum, tid, false, hsc, shs0, shs1);
        if (tid == 0) { sm.hsc[0] = hsc; sm.shs[0] = shs0 + shs1; }
    }
    __syncthreads();
}

static uint8_t* imma_moe_h_preq_scratch(int dev, cudaStream_t st) noexcept {
    (void)dev;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone)
        return nullptr;
    return nullptr;
}

static inline bool imma_musa_u3_down_prequant_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_U3_DOWN_PREQUANT");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "grouped-moe: invalid HERD_MUSA_U3_DOWN_PREQUANT='%s'\n", v);
        std::abort();
    }();
    return on;
}

template <int R>
static inline void imma_launch_u3_moe_dedup_rN(const void* const* d_slots_layer, const int32_t* d_ids,
                                               const float* h_buf, float* d_buf,
                                               const float* sh_h_buf, int n, int rr, bool append_sh,
                                               cudaStream_t st) {
    const int tot_h = append_sh ? (rr + n) : rr;
    int dev = 0;
    uint8_t* h_preq_sb = (imma_musa_u3_down_prequant_enabled() && cudaGetDevice(&dev) == cudaSuccess)
        ? imma_moe_h_preq_scratch(dev, st) : nullptr;
    uint32_t* h_u32_preq = nullptr;
    float* h_sc_preq = nullptr;
    uint32_t* h_shs_preq = nullptr;
    if (h_preq_sb) {
        imma_u3_quant_h512_batch_kernel<<<unsigned(tot_h), 128, 0, st>>>(
            h_buf, sh_h_buf, rr, n, h_u32_preq, h_sc_preq, h_shs_preq);
    }
    if (h_u32_preq) {
        imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false, true><<<1, 256, 0, st>>>(
            d_slots_layer, d_ids, h_buf, d_buf, 0, 0, 2048, n, rr, nullptr, 0, 0, nullptr, nullptr, 1.0f,
            h_u32_preq, h_sc_preq, h_shs_preq);
    } else {
        imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false><<<1, 256, 0, st>>>(
            d_slots_layer, d_ids, h_buf, d_buf, 0, 0, 2048, n, rr, nullptr, 0, 0, nullptr, nullptr, 1.0f);
    }
    if (split_sh_mode == 2 && run_sh_gu && append_sh) {
        cudaStream_t st_sh = nullptr;
        (void)cudaEventRecord(ev_fork, st);
        (void)cudaStreamWaitEvent(st_sh, ev_fork, 0);
        imma_u4_shared_down_only_r2_kernel<false><<<1, 256, 0, st_sh>>>(
            2048, n, nullptr, 0, 0, sh_h_buf, d_buf, 1.0f);
    }
}

}}
'''


def _replace_in_fn(src: str, fn_name: str, pattern: str, repl: str, count: int = 1,
                   flags: int = re.S, require_device: bool = True) -> str:
    clean = strip_comments(src)
    fn = extract_function_def(clean, fn_name, require_device=require_device)
    if fn is None:
        raise RuntimeError(f"fixture missing function {fn_name}")
    m = re.search(pattern, fn, flags)
    if not m:
        raise RuntimeError(f"mutant pattern not found in {fn_name}: {pattern!r}")
    new_fn = re.sub(pattern, repl, fn, count=count, flags=flags)
    if new_fn == fn:
        raise RuntimeError(f"mutant replacement had no effect in {fn_name}: {pattern!r}")
    # Replace exact occurrence in the *uncleaned* src by locating the same substring if possible;
    # fixture has no comments, so src == clean.
    idx = src.find(fn)
    if idx < 0:
        raise RuntimeError(f"could not splice mutated function {fn_name}")
    return src[:idx] + new_fn + src[idx + len(fn):]


def build_static_mutants() -> List[Tuple[str, str, str]]:
    f = CANONICAL_FIXTURE
    mutants: List[Tuple[str, str, str]] = []

    def add(name: str, mutated: str, rule: str) -> None:
        mutants.append((name, mutated, rule))

    add("M01_BATCH_LAUNCH_BOUNDS",
        _replace_in_fn(f, "imma_u3_quant_h512_batch_kernel",
                       r"__launch_bounds__\s*\(\s*128\s*,\s*8\s*\)", "__launch_bounds__(256, 4)"),
        "R1_BATCH_LAUNCH_BOUNDS")
    add("M02_BATCH_SHFL",
        _replace_in_fn(f, "imma_u3_quant_h512_batch_kernel",
                       r"const float am = [^;]+;",
                       "const float am = fmaxf(fabsf(v.x), fabsf(v.y)); { float _s = am; _s += __shfl_xor_sync(0xffffffffu, _s, 1); (void)_s; }"),
        "R1_BATCH_SHFL")
    add("M03_BATCH_BALLOT",
        _replace_in_fn(f, "imma_u3_quant_h512_batch_kernel",
                       r"const float am = [^;]+;",
                       "const float am = fmaxf(fabsf(v.x), fabsf(v.y)); (void)__ballot_sync(0xffffffffu, am > 0.0f);"),
        "R1_BATCH_BALLOT")
    add("M04_BATCH_ATOMIC",
        _replace_in_fn(f, "imma_u3_quant_h512_batch_kernel",
                       r"uint32_t lsum = 0u;",
                       "uint32_t lsum = 0u; atomicAdd(&lsum, 1u);"),
        "R1_BATCH_ATOMIC")
    add("M05_BATCH_SH_SHIFT",
        _replace_in_fn(f, "imma_u3_quant_h512_batch_kernel",
                       r"sh_h_buf \+ size_t\(b - rr\) \* 512u",
                       "h_buf + size_t(b - rr) * 512u"),
        "R1_BATCH_SH_SHIFT")
    add("M06_BATCH_FLAT128_STRIDE",
        _replace_in_fn(f, "imma_u3_quant_h512_batch_kernel",
                       r"h_u32_out\[size_t\(b\) \* 128u \+ size_t\(tid\)\]",
                       "h_u32_out[size_t(b) * 130u + size_t(tid)]"),
        "R1_BATCH_WRITE_FLAT128")
    add("M07_BATCH_HALF_SUM_DUP",
        _replace_in_fn(f, "imma_u3_quant_h512_batch_kernel",
                       r"h_shs_out\[size_t\(b\) \* 2u \+ 1u\] = s_wsum\[2\] \+ s_wsum\[3\];",
                       "h_shs_out[size_t(b) * 2u + 1u] = s_wsum[0] + s_wsum[1];"),
        "R1_BATCH_HALF_SUM")
    add("M08_BATCH_ZERO_PACKED",
        _replace_in_fn(f, "imma_u3_quant_h512_batch_kernel",
                       r"0x80808080u", "0x8080u"),
        "R1_BATCH_ZERO_ROW")
    add("M09_BATCH_ZERO_LSUM",
        _replace_in_fn(f, "imma_u3_quant_h512_batch_kernel",
                       r"lsum = 4u \* 128u;", "lsum = 4u * 127u;"),
        "R1_BATCH_ZERO_ROW")
    add("M10_BATCH_ROUNDING",
        _replace_in_fn(f, "u4_pack4_u8", r"__float2int_rn", "static_cast<int>", count=4),
        "R1_BATCH_ROUNDING")
    add("M11_DOWN_TEMPLATE",
        _replace_in_fn(f, "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel",
                       r"bool PREQUANT_H = false", "bool OTHER_FLAG = false", count=1),
        "R1_DOWN_TEMPLATE")
    add("M12_DOWN_DEFAULT_ARGS",
        _replace_in_fn(f, "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel",
                       r"=\s*nullptr", "", count=1),
        "R1_DOWN_PREQUANT_PARAMS")
    add("M13_DOWN_PAD65_FLAT",
        _replace_in_fn(f, "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel",
                       r"\(l128 >> 6\) \* 65 \+ \(l128 & 63\)", "l128"),
        "R1_DOWN_PAD65")
    add("M14_DOWN_SHARED_HSH_SINGLE",
        _replace_in_fn(f, "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel",
                       r"h_shs_preq\[size_t\(row\) \* 2u \+ 0u\] \+ h_shs_preq\[size_t\(row\) \* 2u \+ 1u\]",
                       "h_shs_preq[size_t(row) * 2u + 0u]"),
        "R1_DOWN_SHARED_HSH")
    add("M15_DOWN_LOAD_BARRIER",
        _replace_in_fn(f, "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel",
                       r"        __syncthreads\(\);\n        return;", "        return;", count=1),
        "R1_DOWN_LOAD_BARRIER")
    add("M16_DOWN_LEGACY_CALL_DELETE",
        _replace_in_fn(f, "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel",
                       r"u3_quant_h512_256t\(sh_h_buf, sm\.w\.sh, sm\.w\.s_wmax, sm\.w\.s_wsum, tid, false, hsc, shs0, shs1\);",
                       "(void)sh_h_buf; (void)hsc; (void)shs0; (void)shs1;"),
        "R1_DOWN_LEGACY_CALLS")
    add("M17_DOWN_SMEM_BLOAT",
        _replace_in_fn(f, "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel",
                       r"(int bx;\s*\n\s*\} rt;)",
                       "int bx;\n            uint32_t bloat[64];\n        } rt;"),
        "R1_DOWN_SMEM_BUDGET")
    add("M18_SHARED_DOWN_TEMPLATE",
        _replace_in_fn(f, "imma_u4_shared_down_only_r2_kernel",
                       r"template <bool PREQUANT_H = false>", "template <bool PREQUANT_H = true>"),
        "R1_SHARED_DOWN_TEMPLATE")
    add("M19_SHARED_DOWN_ROW_BASE",
        _replace_in_fn(f, "imma_u4_shared_down_only_r2_kernel",
                       r"sh_preq_row_base \+ mi \+ mi", "mi + mi"),
        "R1_SHARED_DOWN_ROW_BASE")
    add("M20_SHARED_DOWN_HSH_SINGLE",
        _replace_in_fn(f, "imma_u4_shared_down_only_r2_kernel",
                       r"h_shs_preq\[size_t\(row\) \* 2u \+ 0u\] \+ h_shs_preq\[size_t\(row\) \* 2u \+ 1u\]",
                       "h_shs_preq[size_t(row) * 2u + 0u]"),
        "R1_SHARED_DOWN_HSH")
    add("M21_SHARED_DOWN_LEGACY_DELETE",
        _replace_in_fn(f, "imma_u4_shared_down_only_r2_kernel",
                       r"u3_quant_h512_256t\(sh_h_buf, sm\.sh, sm\.s_wmax, sm\.s_wsum, tid, false, hsc, shs0, shs1\);",
                       "(void)sh_h_buf; (void)hsc; (void)shs0; (void)shs1;"),
        "R1_SHARED_DOWN_CALLS")
    add("M22_LAUNCHER_QUANT_THREADS",
        _replace_in_fn(f, "imma_launch_u3_moe_dedup_rN",
                       r"imma_u3_quant_h512_batch_kernel<<<unsigned\(tot_h\), 128, 0, st>>>",
                       "imma_u3_quant_h512_batch_kernel<<<unsigned(tot_h), 256, 0, st>>>",
                       require_device=False),
        "R1_LAUNCHER_QUANT_KERNEL")
    add("M23_LAUNCHER_FALLBACK_SCRATCH",
        _replace_in_fn(f, "imma_launch_u3_moe_dedup_rN",
                       r"imma_musa_u3_down_prequant_enabled\(\)", "true",
                       require_device=False),
        "R1_LAUNCHER_FALLBACK")
    add("M24_LAUNCHER_TOT_H",
        _replace_in_fn(f, "imma_launch_u3_moe_dedup_rN",
                       r"append_sh \? \(rr \+ n\) : rr", "rr",
                       require_device=False),
        "R1_LAUNCHER_TOT_H")
    add("M25_ENV_ABORT_REMOVE",
        _replace_in_fn(f, "imma_musa_u3_down_prequant_enabled",
                       r"std::abort\(\);", "return false;",
                       require_device=False),
        "R1_ENV_FAILCLOSED")

    # split_sh_mode==2 cross-stream race: change Shared DOWN to <true> and move quant launch after fork
    fn = extract_function_def(strip_comments(f), "imma_launch_u3_moe_dedup_rN", require_device=False)
    if fn is None:
        raise RuntimeError("fixture missing launcher")
    quant_line = re.search(r"imma_u3_quant_h512_batch_kernel<<<[^>]+>>>\([^;]+\);", fn)
    if not quant_line:
        raise RuntimeError("fixture quant launch line not found")
    mfn = fn[:quant_line.start()] + fn[quant_line.end():]
    mfn2 = re.sub(r"imma_u4_shared_down_only_r2_kernel<false>", "imma_u4_shared_down_only_r2_kernel<true>", mfn, count=1)
    if mfn2 == mfn:
        raise RuntimeError("split2 race mutant replacement failed")
    anchor = "(void)cudaStreamWaitEvent(st_sh, ev_fork, 0);"
    if anchor not in mfn2:
        raise RuntimeError("split2 anchor missing")
    mfn2 = mfn2.replace(anchor, anchor + "\n        " + quant_line.group(0), 1)
    idx = f.find(fn)
    add("M26_LAUNCHER_SPLIT2_RACE", f[:idx] + mfn2 + f[idx + len(fn):],
        "R1_LAUNCHER_SPLIT2_RACE")

    return mutants


ENV_MUTANT_PATTERNS: List[Tuple[str, str, str]] = [
    ("E01_ENV_DEFAULT_FALSE",
     r"if \(!v \|\| v\[0\] == '\\0' \|\| \(v\[0\] == '1' && v\[1\] == '\\0'\)\) return true;",
     "if (!v || v[0] == '\\0' || (v[0] == '1' && v[1] == '\\0')) return false;"),
    ("E02_ENV_ZERO_TRUE",
     r"if \(v\[0\] == '0' && v\[1\] == '\\0'\) return false;",
     "if (v[0] == '0' && v[1] == '\\0') return true;"),
    ("E03_ENV_NO_ABORT",
     r"std::abort\(\);",
     "return false;"),
    ("E04_ENV_ONE_FALSE",
     r"\(v\[0\] == '1' && v\[1\] == '\\0'\)",
     "false"),
]


# =============================================================================
# Tests
# =============================================================================

class TestWaveX30AU3DownPrequant(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = U4_HIP.read_text()

    # ---------------- R1 ----------------
    def test_r1_static_contract_audit(self):
        errs = audit_static(self.src)
        if errs:
            msg = "\n".join(f"[{rid}] {m}" for rid, m in errs)
            self.fail(f"Wave X30-A static contract audit failed ({len(errs)} violation(s)):\n{msg}")

    # ---------------- R2 ----------------
    def test_r2_failclosed_env_matrix(self):
        ok, detail, observed = run_env_matrix(self.src)
        self.assertTrue(ok, f"Wave X30-A env matrix failed: {detail}\nobserved={observed}")

    # ---------------- R3 ----------------
    def test_r3_cpp20_256fiber_0ulp_oracle_and_edge_cases(self):
        cpp, missing = build_oracle_cpp(self.src)
        if cpp is None:
            self.fail(f"missing required kernels for oracle: {missing}")
        try:
            exe = compile_cpp(cpp, "x30a_oracle")
        except RuntimeError as e:
            self.fail(str(e))
        r = run_cpp_exe(exe, timeout=120)
        self.assertEqual(
            r.returncode, 0,
            f"Wave X30-A 256-fiber oracle failed rc={r.returncode}\nstdout:\n{r.stdout}\nstderr:\n{r.stderr}",
        )
        expected_cases = [
            "R2_n2_merged", "R4_n3_merged_m1", "R8_n5_merged_m1",
            "R16_n16_merged", "R4_n4_split_dn", "R8_n3_split_dn_m1", "R4_n2_noshared",
        ]
        for c in expected_cases:
            self.assertIn(f"CASE {c}: PASS", r.stdout, f"missing PASS for {c}:\n{r.stdout}")
        self.assertIn("ALL CASES PASS", r.stdout)
        self.assertNotIn("FAIL ", r.stdout)

    # ---------------- R4 ----------------
    def test_r4_adversarial_single_fault_mutants(self):
        # Canonical fixture itself must pass every static rule before mutations are meaningful.
        base_errs = audit_static(CANONICAL_FIXTURE)
        self.assertEqual(
            base_errs, [],
            "canonical fixture unexpectedly fails static audit:\n"
            + "\n".join(f"[{rid}] {m}" for rid, m in base_errs),
        )

        mutants = build_static_mutants()
        self.assertGreaterEqual(len(mutants), 25)
        failures = []
        for name, mutated, expected_rule in mutants:
            ids = [rid for rid, _ in audit_static(mutated)]
            if expected_rule not in ids:
                failures.append(f"{name}: expected rule {expected_rule} not fired (got {ids})")
        self.assertEqual(failures, [], "undetected static mutants:\n" + "\n".join(failures))

        # Env mutants must be killed by R2 subprocess behavior contract.
        env_fn = extract_function_def(strip_comments(CANONICAL_FIXTURE),
                                      "imma_musa_u3_down_prequant_enabled")
        self.assertIsNotNone(env_fn)
        self.assertTrue(run_env_matrix(CANONICAL_FIXTURE)[0], "canonical fixture env fn must pass matrix")
        env_failures = []
        for name, pattern, repl in ENV_MUTANT_PATTERNS:
            mfn = re.sub(pattern, repl, env_fn, count=1)
            if mfn == env_fn:
                env_failures.append(f"{name}: mutation pattern did not apply")
                continue
            idx = CANONICAL_FIXTURE.find(env_fn)
            mutated = CANONICAL_FIXTURE[:idx] + mfn + CANONICAL_FIXTURE[idx + len(env_fn):]
            ok, _detail, _obs = run_env_matrix(mutated)
            if ok:
                env_failures.append(f"{name}: env mutant survived R2 matrix")
        self.assertEqual(env_failures, [], "undetected env mutants:\n" + "\n".join(env_failures))


if __name__ == "__main__":
    unittest.main(verbosity=2)
