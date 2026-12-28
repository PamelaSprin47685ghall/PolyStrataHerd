#!/usr/bin/env python3
"""
Adversarial TDD Acceptance & Verification Suite for Wave R13-C:
  `imma_gr_u4_asym.hip` — 128-CTA Single-Pass w_up with Inline `finish_lo_quant_s8`
  (eliminates 80 standalone `imma_gr_finish_lo_quant_s8_kernel` launches/step with 0x w_up reread).

Ordered Requirements (N = 5, preserving precedence):
  1. R1_ENV_FAILCLOSED_AND_4MODE_ISOLATION
     - Clean 4-mode preprocessing ({HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, MUSA_CXX_HOST});
       MUSA paths retain original `imma_gr_finish_lo_quant_s8_kernel` and
       `imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel` with zero HIP leak.
     - Live `g++ -std=c++20 -O2` subprocess probe of `HERD_ROCM_GR_FUSE_FINISH_128CTA`
       across 9 coordinates: unset/""/"1" -> true, "0" -> false,
       {"2", "-1", "abc", "01", "1 "} -> SIGABRT + stderr diagnostic.
  2. R2_FUSED_128CTA_KERNEL_AND_3LAUNCH_DISPATCH_CONTRACT
     - HIP-only 128-CTA fused kernel (`imma_gr_finish_up_gate_mean_u4_asym_128cta_rN_kernel`
       or matching `imma_gr_.*finish.*up.*128cta.*_kernel`, `grid = 128u`, `block = 256u`,
       `__launch_bounds__(256, ...)` supporting `G in {64, 128}`, `R in {8, 16}`,
       `UPDATE_R in {false, true}`):
       * Reads L2-hot `partials` inline in CTA, scales `finish_dot` & `lo_gsum` by `0.25f`,
         uses Wave32 `__shfl_xor_sync` (or `gr_asym_block_max_256_smem`) to populate SMEM
         `buf.s_lo` (unsigned `q + 128`, neutral `0x80808080u` for OOB rows `r >= rows`),
         `s_lo_sc`, and `s_lo_gsum` with zero global `lo_u32` round-trip.
       * Strictly guards `out_inj` and optional `gr_lo` writes with `b16 == 0` / `blockIdx.x == 0`
         so the other 127 CTAs NEVER race-write `out_inj`/`gr_lo`.
       * Preserves convergent WAR `__syncthreads()` between `buf.s_lo` reads and `buf.s_mix`/`buf.s_red` reuse.
       * Supports `UPDATE_R in {false, true}` deferred `r_io` update.
     - Host dispatch (`dispatch_gr_fused_g`): emits strictly 3 launches (Prep -> Down -> Fused 128-CTA)
       with `grid == 128u` (1x `w_up` read, never multi-yblock reread), returns immediately
       (never falling through to standalone `imma_gr_finish_lo_quant_s8_kernel`), and respects
       both explicit `HERD_ROCM_GR_FINISH_UP_R` override and `HERD_ROCM_GR_FUSE_FINISH_128CTA=0` fallback.
  3. R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY_AND_RACE_GUARD
     - Extracts unmodified 2-launch reference (`imma_gr_finish_lo_quant_s8_kernel` +
       `imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel`) and the new 1-launch fused 128-CTA
       kernel straight from `imma_gr_u4_asym.hip`, compiles with
       `g++ -std=c++20 -O2 -ffp-contract=off -pthread -fsanitize=address,undefined`,
       and runs a 14-row Algorithm G CCT matrix on a real 256-thread `std::barrier` + 32-lane
       shuffle simulator with exact-sized buffers, 64B canaries, 0xA5-poisoned SMEM, and
       poisoned `out_inj`/`gr_lo` traps on `b16 > 0` (`out_mixed`, `r_io`, `out_inj`, `gr_lo`
       <= 1 ULP vs 2-launch reference, 0 race writes, 0 OOB accesses).
  4. R4_LIVE_GFX1030_ISA_HARD_GATES
     - Live `/opt/rocm/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1030 -DSTRATA_USE_HIP -D__HIP_PLATFORM_AMD__ -S --cuda-device-only`
       on `imma_gr_u4_asym.hip`: fused 128-CTA instances `<128, 16, false>`, `<128, 16, true>`,
       `<128, 8, false>` MUST all satisfy `vgpr <= 64`, `spill == 0`, `priv == 0`, `flat == 0`,
       `lds <= 6144`, `ds_swizzle_b32 >= 8`, `v_dot4_u32_u8 >= 16`.
  5. R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX
     - 0 false positives on clean contract-compliant fixture (passes static + 9-coord live `g++`
       env probe + live 256T ASan+UBSan parity harness), and 14/14 kills across 10 static
       and 4 live 256T runtime single-fault mutants.

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r13c_gr_fuse_finish_128cta_test.py -v
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
HIP_COMPAT = REPO_ROOT / "third_party" / "upstream" / "engine" / "include" / "strata" / "hip_compat"
SRC_GR_ASYM = GM_SRC / "imma_gr_u4_asym.hip"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_ENV_FAILCLOSED_AND_4MODE_ISOLATION",
    "R2_FUSED_128CTA_KERNEL_AND_3LAUNCH_DISPATCH_CONTRACT",
    "R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY_AND_RACE_GUARD",
    "R4_LIVE_GFX1030_ISA_HARD_GATES",
    "R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX",
)

MODES: Dict[str, Dict[str, int]] = {
    "HIP_DEVICE": {
        "STRATA_USE_HIP": 1,
        "__HIPCC__": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
        "__AMDGCN__": 1,
    },
    "HIP_CXX_HOST": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
    },
    "MUSA_DEVICE": {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 210,
        "STRATA_ENABLE_MUSA": 1,
    },
    "MUSA_CXX_HOST": {
        "__MUSA_BUILD__": 1,
        "STRATA_ENABLE_MUSA": 1,
    },
}

ENV_VAR = "HERD_ROCM_GR_FUSE_FINISH_128CTA"
K_FINISH_ORIG = "imma_gr_finish_lo_quant_s8_kernel"
K_UP_128_ORIG = "imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel"
K_FUSED_128_RE = re.compile(r"\b(imma_gr_[A-Za-z0-9_]*finish[A-Za-z0-9_]*up[A-Za-z0-9_]*128cta[A-Za-z0-9_]*_kernel)\b")
FN_DISPATCH = "dispatch_gr_fused_g"


@dataclass(frozen=True)
class Finding:
    rule: str
    detail: str


# ---------------------------------------------------------------------------
# Lightweight C/C++ preprocessor & extractor (4-mode exact balance audit)
# ---------------------------------------------------------------------------

def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    in_str = ""
    while i < n:
        c = src[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == in_str:
                in_str = ""
            i += 1
            continue
        if c in ('"', "'"):
            in_str = c
            out.append(c)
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
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    s = strip_comments(expr).strip()

    def repl_defined(m: re.Match) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in macros else "0"

    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_defined, s)
    s = re.sub(
        r"\b([A-Za-z_]\w*)\b",
        lambda m: str(macros.get(m.group(1), 0)),
        s,
    )
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_mode(src: str, macros: Dict[str, int]) -> Tuple[str, List[str]]:
    # Fold backslash continuations first.
    text = src.replace("\\\n", " ")
    lines = text.splitlines()
    out: List[str] = []
    # Stack items: [parent_active, any_branch_taken, cur_active, seen_else]
    stack: List[List[bool]] = []
    errors: List[str] = []
    for lineno, line in enumerate(lines, 1):
        st = line.lstrip()
        if st.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$", st)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent_active = all(fr[2] for fr in stack)
                if kw == "ifdef":
                    name = rest.split()[0] if rest else ""
                    cond = name in macros
                    cur = parent_active and cond
                    stack.append([parent_active, cur, cur, False])
                elif kw == "ifndef":
                    name = rest.split()[0] if rest else ""
                    cond = name not in macros
                    cur = parent_active and cond
                    stack.append([parent_active, cur, cur, False])
                elif kw == "if":
                    cond = _eval_pp_expr(rest, macros) if parent_active else False
                    cur = parent_active and cond
                    stack.append([parent_active, cur, cur, False])
                elif kw == "elif":
                    if not stack or stack[-1][3]:
                        errors.append(f"L{lineno}: unexpected #elif")
                    else:
                        pa, taken, _, _ = stack[-1]
                        cond = (not taken) and pa and _eval_pp_expr(rest, macros)
                        stack[-1][2] = cond
                        if cond:
                            stack[-1][1] = True
                elif kw == "else":
                    if not stack or stack[-1][3]:
                        errors.append(f"L{lineno}: unexpected #else")
                    else:
                        pa, taken, _, _ = stack[-1]
                        stack[-1][2] = pa and (not taken)
                        stack[-1][1] = True
                        stack[-1][3] = True
                elif kw == "endif":
                    if not stack:
                        errors.append(f"L{lineno}: unmatched #endif")
                    else:
                        stack.pop()
                out.append("")
                continue
        if all(fr[2] for fr in stack):
            out.append(line)
        else:
            out.append("")
    if stack:
        errors.append(f"EOF: {len(stack)} unclosed #if/#ifdef block(s)")
    return "\n".join(out), errors


def find_matching_brace(src: str, open_idx: int) -> int:
    assert src[open_idx] == "{"
    depth = 0
    i = open_idx
    n = len(src)
    in_str = ""
    while i < n:
        c = src[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == in_str:
                in_str = ""
            i += 1
            continue
        if c in ('"', "'"):
            in_str = c
            i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            nl = src.find("\n", i + 2)
            i = n if nl < 0 else nl + 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            end = src.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function(src: str, name: str, include_header: bool = False) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        # Walk backwards to verify this is a definition, not a call.
        # Find matching ')'
        i = m.end() - 1
        pdepth = 0
        n = len(src)
        while i < n:
            if src[i] == "(":
                pdepth += 1
            elif src[i] == ")":
                pdepth -= 1
                if pdepth == 0:
                    break
            i += 1
        if pdepth != 0:
            continue
        j = i + 1
        while j < n and src[j] in " \t\r\n":
            j += 1
        # Allow noexcept / const / override / attribute qualifiers before '{'
        qual = src[j : min(n, j + 120)]
        qm = re.match(r"^(?:(?:const|noexcept|constexpr|override|final)\s*)*\{", qual)
        if not qm:
            continue
        open_idx = j + qm.end() - 1
        close_idx = find_matching_brace(src, open_idx)
        if close_idx < 0:
            continue
        if not include_header:
            return src[open_idx : close_idx + 1]
        # Walk backwards to line start of template / qualifiers
        line_start = src.rfind("\n", 0, m.start()) + 1
        prev_start = line_start
        for _ in range(6):
            cand = src.rfind("\n", 0, max(0, prev_start - 1)) + 1
            seg = src[cand:prev_start].strip()
            if not seg or seg.startswith(("template", "__global__", "__device__", "__host__", "static", "inline", "bool", "int", "void", "//")):
                prev_start = cand
                if seg.startswith("template"):
                    break
            else:
                break
        return src[prev_start : close_idx + 1]
    return None


def find_fused_128cta_kernel_name(src: str) -> Optional[str]:
    clean = strip_comments(src)
    for m in K_FUSED_128_RE.finditer(clean):
        cand = m.group(1)
        if extract_function(clean, cand, include_header=False) is not None:
            return cand
    return None


def extract_env_function(src: str, env_name: str) -> Optional[Tuple[str, str]]:
    """Find the enclosing C++ function containing `std::getenv("<env_name>")`."""
    clean = strip_comments(src)
    needle = f'"{env_name}"'
    pos = clean.find(needle)
    if pos < 0:
        return None
    # Scan backwards for function signature pattern ending in '{' whose matching '}' encloses pos.
    for m in re.finditer(r"\b(?:static\s+)?(?:inline\s+)?(bool|int)\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*(?:noexcept\s*)?\{", clean):
        open_idx = m.end() - 1
        if open_idx > pos:
            break
        close_idx = find_matching_brace(clean, open_idx)
        if open_idx < pos < close_idx:
            fn_name = m.group(2)
            fn_text = clean[m.start() : close_idx + 1]
            # If this is a parser helper taking `const char*`, check if there is also a wrapper or return it.
            return fn_name, fn_text
    return None


# ---------------------------------------------------------------------------
# Requirement Auditors (R1, R2) — clean, compositional, mutant-sensitive
# ---------------------------------------------------------------------------

def audit_r1_preprocess_and_isolation(raw_src: str) -> Tuple[Dict[str, str], List[Finding]]:
    findings: List[Finding] = []
    pp: Dict[str, str] = {}
    for mode, macros in MODES.items():
        text, errs = preprocess_mode(raw_src, macros)
        pp[mode] = text
        for e in errs:
            findings.append(Finding("R1_PP_UNBALANCED", f"{mode}: {e}"))

    # MUSA isolation: legacy kernels must exist; new HIP-only fused kernel & env var must NOT leak.
    for musa_mode in ("MUSA_DEVICE", "MUSA_CXX_HOST"):
        mclean = strip_comments(pp[musa_mode])
        if extract_function(mclean, K_FINISH_ORIG) is None:
            findings.append(Finding("R1_MUSA_ORIG_FINISH_MISSING", f"{musa_mode}: missing {K_FINISH_ORIG}"))
        if extract_function(mclean, K_UP_128_ORIG) is None:
            findings.append(Finding("R1_MUSA_ORIG_UP128_MISSING", f"{musa_mode}: missing {K_UP_128_ORIG}"))
        if ENV_VAR in mclean:
            findings.append(Finding("R1_MUSA_ENV_LEAK", f"{musa_mode}: {ENV_VAR} leaked into MUSA build"))
        # Note: imma_gr_finish_up_gate_mean_u4_asym_128cta_rN_kernel intentionally supports
        # MUSA opt-in HERD_MUSA_GR_U4_ASYM_3LAUNCH=1 (verified by musa_wave_x64_*).
        # Keep checking that the ROCm env toggle (HERD_ROCM_GR_FUSE_FINISH_128CTA) never leaks.

    # HIP must keep original kernels for fallback=0 / R10b zero regression.
    hdev = strip_comments(pp["HIP_DEVICE"])
    if extract_function(hdev, K_FINISH_ORIG) is None:
        findings.append(Finding("R1_HIP_ORIG_FINISH_MISSING", f"HIP_DEVICE: missing fallback {K_FINISH_ORIG}"))
    if extract_function(hdev, K_UP_128_ORIG) is None:
        findings.append(Finding("R1_HIP_ORIG_UP128_MISSING", f"HIP_DEVICE: missing fallback {K_UP_128_ORIG}"))

    # Env toggle must exist in HIP host & device modes.
    hhost = strip_comments(pp["HIP_CXX_HOST"])
    if ENV_VAR not in hhost:
        findings.append(Finding("R1_ENV_MISSING", f"HIP_CXX_HOST: missing fail-closed env {ENV_VAR}"))
    else:
        ef = extract_env_function(hhost, ENV_VAR)
        if ef is None:
            findings.append(Finding("R1_ENV_FN_MISSING", f"HIP_CXX_HOST: cannot locate enclosing function for {ENV_VAR}"))
        else:
            _, ftxt = ef
            if "abort()" not in ftxt:
                findings.append(Finding("R1_ENV_NO_ABORT", f"{ENV_VAR}: missing fail-closed std::abort()"))
            if "stderr" not in ftxt:
                findings.append(Finding("R1_ENV_NO_STDERR", f"{ENV_VAR}: missing stderr diagnostic on invalid value"))
    return pp, findings


def audit_r1_live_env_probe(hip_host_src: str) -> List[Finding]:
    """Compile and run the ACTUAL extracted env toggle helper with g++ across 9 Algorithm G coords."""
    findings: List[Finding] = []
    ef = extract_env_function(hip_host_src, ENV_VAR)
    if ef is None:
        return [Finding("R1_ENV_PROBE_MISSING", f"cannot extract {ENV_VAR} helper for live g++ probe")]

    fn_name, fn_text = ef
    # Also grab any helper parser function it delegates to (e.g., parse_*_env_value)
    extra_defs = ""
    clean = strip_comments(hip_host_src)
    for m in re.finditer(r"\b([A-Za-z_]\w*parse[A-Za-z0-9_]*)\s*\(", fn_text):
        helper = m.group(1)
        if helper != fn_name:
            hdef = extract_function(clean, helper, include_header=True)
            if hdef:
                extra_defs += hdef + "\n"

    # Strip `static const bool` caching if present so every subprocess evaluates fresh (though each coord is its own subprocess!).
    cpp = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>

{extra_defs}
{fn_text}

int main() {{
    int v = {fn_name}() ? 1 : 0;
    std::printf("RESULT=%d\\n", v);
    return 0;
}}
"""
    coords: Sequence[Tuple[Optional[str], str]] = (
        (None, "1"),
        ("", "1"),
        ("1", "1"),
        ("0", "0"),
        ("2", "ABORT"),
        ("-1", "ABORT"),
        ("abc", "ABORT"),
        ("01", "ABORT"),
        ("1 ", "ABORT"),
    )
    with tempfile.TemporaryDirectory(prefix="r13c_env_") as td:
        src_p = Path(td) / "probe.cpp"
        bin_p = Path(td) / "probe"
        src_p.write_text(cpp, encoding="utf-8")
        c = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", str(src_p), "-o", str(bin_p)],
            capture_output=True, text=True, timeout=30,
        )
        if c.returncode != 0:
            return [Finding("R1_ENV_PROBE_COMPILE_FAIL", f"g++ compile failed: {c.stderr[:400]}")]

        for val, expected in coords:
            env = dict(os.environ)
            if val is None:
                env.pop(ENV_VAR, None)
            else:
                env[ENV_VAR] = val
            p = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True, timeout=10)
            if expected == "ABORT":
                aborted = (p.returncode == -signal.SIGABRT) or (p.returncode == 128 + signal.SIGABRT)
                if not aborted:
                    findings.append(Finding(
                        "R1_ENV_INVALID_NOT_ABORT",
                        f"{ENV_VAR}={val!r}: expected SIGABRT, got rc={p.returncode}, stdout={p.stdout!r}",
                    ))
                elif not p.stderr.strip():
                    findings.append(Finding(
                        "R1_ENV_INVALID_NO_STDERR",
                        f"{ENV_VAR}={val!r}: aborted without stderr diagnostic",
                    ))
            else:
                if p.returncode != 0 or f"RESULT={expected}" not in p.stdout:
                    findings.append(Finding(
                        "R1_ENV_WRONG_VALUE",
                        f"{ENV_VAR}={val!r}: expected RESULT={expected}, got rc={p.returncode}, out={p.stdout!r}, err={p.stderr!r}",
                    ))
    return findings


def _check_guarded_write(body: str, target_ident: str) -> bool:
    """Verify every global store `target_ident[...] =` lies inside a block guarded by `b16 == 0` or `blockIdx.x == 0`."""
    store_pat = re.compile(rf"\b{re.escape(target_ident)}\s*\[[^\]]+\]\s*=")
    matches = list(store_pat.finditer(body))
    if not matches:
        return False
    guard_pat = re.compile(r"\b(?:b16|int\s*\(\s*blockIdx\.x\s*\)|blockIdx\.x)\s*==\s*0u?\b")
    for m in matches:
        pos = m.start()
        # Walk enclosing braces/if-statements backwards to find a guard controlling pos.
        guarded = False
        # Check single-line `if (... b16 == 0 ...) target[...] =`
        line_start = body.rfind("\n", 0, pos) + 1
        same_line_prefix = body[line_start:pos]
        if guard_pat.search(same_line_prefix):
            guarded = True
        else:
            # Walk up enclosing `{ ... }` blocks and inspect the header before each `{`
            cur = pos
            while cur > 0:
                # Find nearest unmatched '{' before cur
                depth = 0
                j = cur - 1
                found_open = -1
                while j >= 0:
                    if body[j] == "}":
                        depth += 1
                    elif body[j] == "{":
                        if depth == 0:
                            found_open = j
                            break
                        depth -= 1
                    j -= 1
                if found_open < 0:
                    break
                hdr = body[max(0, found_open - 180) : found_open]
                # Take text after last ';' or '}' or '{'
                cut = max(hdr.rfind(";"), hdr.rfind("}"), hdr.rfind("{"))
                if cut >= 0:
                    hdr = hdr[cut + 1 :]
                if guard_pat.search(hdr):
                    guarded = True
                    break
                cur = found_open
        if not guarded:
            return False
    return True


def audit_r2_fused_128cta_and_dispatch(hip_dev_src: str, hip_host_src: str) -> List[Finding]:
    findings: List[Finding] = []
    hdev = strip_comments(hip_dev_src)
    hhost = strip_comments(hip_host_src)

    kname = find_fused_128cta_kernel_name(hdev)
    if kname is None:
        return [Finding("R2_FUSED_128CTA_KERNEL_MISSING",
                        "HIP_DEVICE: missing fused 128-CTA finish+up kernel (expected imma_gr_*finish*up*128cta*_kernel)")]

    full_k = extract_function(hdev, kname, include_header=True) or ""
    body_k = extract_function(hdev, kname, include_header=False) or ""

    # 1) Launch bounds & template contract
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*(?:4|8|16)\s*\)", full_k):
        findings.append(Finding("R2_LAUNCH_BOUNDS", f"{kname}: missing __launch_bounds__(256, 4|8|16)"))
    if not re.search(r"template\s*<\s*int\s+G\s*,\s*int\s+R\s*,\s*bool\s+UPDATE_R\s*>", full_k):
        findings.append(Finding("R2_TEMPLATE_SIG", f"{kname}: must be templated on <int G, int R, bool UPDATE_R>"))

    # 2) Inline partials read + 0.25f scaling (both finish_dot*0.25f and lo_gsum*0.25f) + silu + q+128
    if "partials" not in full_k or "part_stride" not in full_k:
        findings.append(Finding("R2_NO_INLINE_PARTIALS", f"{kname}: missing inline `partials`/`part_stride` parameters"))
    if "gr_asym_siluf" not in body_k:
        findings.append(Finding("R2_NO_SILU", f"{kname}: missing `gr_asym_siluf` activation in inline finish phase"))
    if len(re.findall(r"\*\s*0\.25f\b", body_k)) < 2:
        findings.append(Finding("R2_MISSING_QUARTER_SCALE",
                                f"{kname}: expected >=2 `* 0.25f` scalings (finish_dot*0.25f and lo_gsum*0.25f; plus epilogue)"))
    if "0x80808080u" not in body_k:
        findings.append(Finding("R2_NO_OOB_NEUTRAL_FILL",
                                f"{kname}: missing neutral `0x80808080u` fill for OOB rows (r >= rows)"))
    if not ("__shfl_xor_sync" in body_k or "gr_asym_block_max_256_smem" in body_k):
        findings.append(Finding("R2_NO_WAVE32_REDUCE",
                                f"{kname}: missing Wave32 __shfl_xor_sync / gr_asym_block_max_256_smem reduction"))

    # 3) Strictly b16==0 / blockIdx.x==0 guarded writes to out_inj & gr_lo (prevent 128-CTA race!)
    if not _check_guarded_write(body_k, "out_inj"):
        findings.append(Finding("R2_OUT_INJ_RACE_UNGUARDED",
                                f"{kname}: `out_inj[...]` write missing or not strictly guarded by `b16 == 0` / `blockIdx.x == 0`"))
    if not _check_guarded_write(body_k, "gr_lo"):
        findings.append(Finding("R2_GR_LO_RACE_UNGUARDED",
                                f"{kname}: `gr_lo[...]` write missing or not strictly guarded by `b16 == 0` / `blockIdx.x == 0`"))

    # 4) Convergent WAR barrier between buf.s_lo consumption and buf.s_mix / buf.s_red reuse
    idx_dp = max(body_k.find("accum_group128"), body_k.find("accum_group64"), body_k.find("gr_asym_dp4a_u8"))
    idx_red = body_k.find("gr_asym_reduce4_f", max(0, idx_dp))
    idx_mix = body_k.find("buf.s_mix", max(0, idx_dp))
    target_after = min([x for x in (idx_red, idx_mix) if x >= 0], default=-1)
    if idx_dp < 0 or target_after < 0 or "__syncthreads()" not in body_k[idx_dp:target_after]:
        findings.append(Finding("R2_MISSING_WAR_BARRIER",
                                f"{kname}: missing convergent `__syncthreads()` WAR barrier between s_lo reads and s_red/s_mix writes"))

    # 5) UPDATE_R support (deferred r_io writeback)
    if "if constexpr (UPDATE_R)" not in body_k or "r_io[" not in body_k:
        findings.append(Finding("R2_UPDATE_R_MISSING",
                                f"{kname}: missing `if constexpr (UPDATE_R)` deferred `r_io[...]` update"))

    # 6) Host launcher & dispatch_gr_fused_g 3-launch single-pass 128-CTA contract
    disp = extract_function(hhost, FN_DISPATCH) or ""
    if not disp:
        findings.append(Finding("R2_DISPATCH_MISSING", f"HIP_CXX_HOST: missing {FN_DISPATCH}"))
        return findings

    # Locate all launch statements of kname across HIP host code (either directly in dispatch or in helper launcher)
    launch_pat = re.compile(rf"{re.escape(kname)}\s*<([^>]+)>\s*<<<\s*([^,>]+)\s*,\s*([^,>]+)")
    launches = list(launch_pat.finditer(hhost))
    if not launches:
        findings.append(Finding("R2_FUSED_128CTA_NEVER_LAUNCHED",
                                f"HIP_CXX_HOST: {kname} is never launched"))
    else:
        for lm in launches:
            grid_expr = lm.group(2).strip()
            blk_expr = lm.group(3).strip()
            if grid_expr not in ("128", "128u", "128U"):
                findings.append(Finding("R2_WRONG_GRID_REREAD_WUP",
                                        f"{kname} launched with grid={grid_expr!r} (MUST be strictly `128u` for 1x w_up read!)"))
            if blk_expr not in ("256", "256u", "256U"):
                findings.append(Finding("R2_WRONG_BLOCK_DIM",
                                        f"{kname} launched with block={blk_expr!r} (expected 256)"))

    # Verify dispatch calls the fused 128-CTA path BEFORE standalone finish_lo_quant_s8, and returns true!
    pos_finish_standalone = disp.find(K_FINISH_ORIG)
    if pos_finish_standalone < 0:
        findings.append(Finding("R2_FALLBACK_FINISH_REMOVED",
                                f"{FN_DISPATCH}: standalone fallback {K_FINISH_ORIG} must remain for env=0"))
    else:
        before_finish = disp[:pos_finish_standalone]
        # Either directly invokes kname or a helper launcher that invokes kname
        helper_names = []
        for lm in launches:
            # Find enclosing function of this launch
            lpos = lm.start()
            for fm in re.finditer(r"\b(?:void|bool)\s+([A-Za-z_]\w*)\s*\(", hhost):
                if fm.start() > lpos:
                    break
                fbody = extract_function(hhost, fm.group(1))
                if fbody and kname in fbody:
                    helper_names.append(fm.group(1))
        invoked_syms = [s for s in set([kname] + helper_names) if s != FN_DISPATCH and s in before_finish]
        if not invoked_syms:
            findings.append(Finding("R2_DISPATCH_NOT_WIRED_BEFORE_FINISH",
                                    f"{FN_DISPATCH}: fused 128-CTA path not wired before standalone {K_FINISH_ORIG}"))
        else:
            # Check that every branch invoking the fused 128-CTA path returns true before reaching K_FINISH_ORIG
            sym = invoked_syms[0]
            spos = before_finish.find(sym)
            # Also check that `use_fused_up_r4` (explicit HERD_ROCM_GR_FINISH_UP_R) appears before or takes precedence
            pos_fu_r4 = before_finish.find("use_fused_up_r4")
            if pos_fu_r4 < 0:
                findings.append(Finding("R2_FINISH_UP_R_OVERRIDE_BROKEN",
                                        f"{FN_DISPATCH}: lost `use_fused_up_r4` (HERD_ROCM_GR_FINISH_UP_R) path"))
            # Check return true after fused 128-CTA invocation
            tail_chunk = before_finish[spos:]
            if "return true;" not in tail_chunk:
                findings.append(Finding("R2_DISPATCH_MISSING_RETURN_TRUE",
                                        f"{FN_DISPATCH}: fused 128-CTA branch missing `return true;` (would double-launch {K_FINISH_ORIG}!)"))
            # Check env toggle gates the fused 128-CTA dispatch
            ef = extract_env_function(hhost, ENV_VAR)
            env_fn = ef[0] if ef else ""
            if env_fn and env_fn not in before_finish and ENV_VAR not in before_finish:
                findings.append(Finding("R2_DISPATCH_ENV_NOT_CHECKED",
                                        f"{FN_DISPATCH}: fused 128-CTA dispatch does not check `{env_fn}` / `{ENV_VAR}`"))
            # Check both R=16 and R=8 instantiations exist (for rows>=9 and rows in [5..8])
            search_tail = hhost[hhost.find(sym):] if sym != kname else hhost
            if not re.search(r"<\s*(?:G|G_UP)\s*,\s*16\b", search_tail):
                findings.append(Finding("R2_R16_INST_MISSING", "missing R=16 fused 128-CTA dispatch instantiation"))
            if not re.search(r"<\s*(?:G|G_UP)\s*,\s*8\b", search_tail):
                findings.append(Finding("R2_R8_INST_MISSING", "missing R=8 fused 128-CTA dispatch instantiation"))

    return findings


# ---------------------------------------------------------------------------
# R3: LIVE C++20 256-Thread ASan+UBSan Parity & Race-Guard Harness
# ---------------------------------------------------------------------------

LIVE_CPP_HEADER = r"""
#include <algorithm>
#include <atomic>
#include <barrier>
#include <functional>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

// Mock CUDA/HIP primitives with real 256-thread barrier & exact 32-lane warp shuffle.
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(a, b)
#define __restrict__
#define __HIP_DEVICE_COMPILE__ 1
#define STRATA_USE_HIP 1
#define __HIP_PLATFORM_AMD__ 1

struct float4 { float x, y, z, w; };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }

// Exact IEEE-754 half -> float decoder
static inline float half_bits_to_float(uint16_t h) {
    uint32_t s = (uint32_t(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

static inline uint16_t float_to_half_bits(float v) {
    uint32_t x;
    std::memcpy(&x, &v, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    uint32_t half_m = (mant + 0x00001000u) >> 13;
    if (half_m >= 0x0400u) { half_m = 0; exp += 1; }
    return uint16_t(sign | (uint32_t(exp) << 10) | half_m);
}

struct __half2 { uint16_t lo, hi; };
static inline float __low2float(__half2 h) { return half_bits_to_float(h.lo); }
static inline float __high2float(__half2 h) { return half_bits_to_float(h.hi); }

#undef __expf
static inline float sim_expf(float x) { return std::exp(x); }
#define __expf sim_expf

static inline int __float2int_rn(float x) { return int(std::nearbyintf(x)); }
static inline float rsqrtf_sim(float x) { return 1.0f / std::sqrt(x); }
#define rsqrtf rsqrtf_sim

using std::max;
using std::min;
using std::fabsf;
using std::fmaf;

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t s = c;
    for (int i = 0; i < 4; ++i) {
        s += ((a >> (i * 8)) & 0xFFu) * ((b >> (i * 8)) & 0xFFu);
    }
    return s;
}

struct Dim3 { int x, y, z; };
static thread_local Dim3 threadIdx{0, 0, 0};
static thread_local Dim3 blockIdx{0, 0, 0};
static thread_local Dim3 gridDim{1, 1, 1};
static thread_local Dim3 blockDim{256, 1, 1};

struct CtaSync {
    std::barrier<> bar{256};
    uint32_t shfl_u32[256];
    float shfl_f32[256];
    int shfl_i32[256];
    std::barrier<> wbar[8] = {
        std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32),
        std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32)
    };
};
static CtaSync* g_cta = nullptr;

static inline void __syncthreads() { g_cta->bar.arrive_and_wait(); }

static inline float __shfl_xor_sync(uint32_t, float v, int mask) {
    int t = threadIdx.x;
    int w = t >> 5;
    int lane = t & 31;
    g_cta->shfl_f32[t] = v;
    g_cta->wbar[w].arrive_and_wait();
    float r = g_cta->shfl_f32[(w << 5) | (lane ^ mask)];
    g_cta->wbar[w].arrive_and_wait();
    return r;
}
static inline uint32_t __shfl_xor_sync(uint32_t, uint32_t v, int mask) {
    int t = threadIdx.x;
    int w = t >> 5;
    int lane = t & 31;
    g_cta->shfl_u32[t] = v;
    g_cta->wbar[w].arrive_and_wait();
    uint32_t r = g_cta->shfl_u32[(w << 5) | (lane ^ mask)];
    g_cta->wbar[w].arrive_and_wait();
    return r;
}
static inline int __shfl_xor_sync(uint32_t, int v, int mask) {
    int t = threadIdx.x;
    int w = t >> 5;
    int lane = t & 31;
    g_cta->shfl_i32[t] = v;
    g_cta->wbar[w].arrive_and_wait();
    int r = g_cta->shfl_i32[(w << 5) | (lane ^ mask)];
    g_cta->wbar[w].arrive_and_wait();
    return r;
}

// Per-CTA static shared memory reset hook (poisoned with 0xA5 between launches to catch uninit/WAR bugs!)
static std::vector<std::pair<void*, size_t>> g_smem_registry;
template <typename T>
struct SimSharedBox {
    T val;
    SimSharedBox() { g_smem_registry.push_back({&val, sizeof(T)}); }
};
static inline void poison_all_smem() {
    for (auto& kv : g_smem_registry) std::memset(kv.first, 0xA5, kv.second);
}

#define __shared__ static

// Helpers extracted verbatim or matching imma_gr_u4_asym.hip:
static inline void gr_asym_pin_f2(float&, float&) {}
static inline void gr_asym_pin_u4(uint32_t&, uint32_t&, uint32_t&, uint32_t&) {}
static inline void gr_asym_pin_f4(float&, float&, float&, float&) {}
static inline uint32_t gr_asym_dp4a_u8(uint32_t a, uint32_t b, uint32_t acc) { return __dp4a(a, b, acc); }
static inline void gr_asym_unpack_h2(uint32_t h2_bits, float& s_out, float& m_out) {
    union { uint32_t u; __half2 h2; } cvt;
    cvt.u = h2_bits;
    s_out = __low2float(cvt.h2);
    m_out = __high2float(cvt.h2);
}
static inline float gr_asym_sigmoidf(float x) { return 1.0f / (1.0f + __expf(-x)); }
static inline float gr_asym_siluf(float v) { return v * gr_asym_sigmoidf(v); }
static inline int gr_asym_tree16_sum_i(const int* p) {
    const int s0 = (p[0] + p[8])  + (p[4] + p[12]);
    const int s1 = (p[1] + p[9])  + (p[5] + p[13]);
    const int s2 = (p[2] + p[10]) + (p[6] + p[14]);
    const int s3 = (p[3] + p[11]) + (p[7] + p[15]);
    return (s0 + s2) + (s1 + s3);
}
static inline int gr_asym_tree32_sum_i(const int* p) {
    return gr_asym_tree16_sum_i(p) + gr_asym_tree16_sum_i(p + 16);
}
static inline float gr_asym_block_max_256_smem(float v, float*, float* s_wmax) {
    const int tid = int(threadIdx.x);
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    if ((tid & 31) == 0) s_wmax[tid >> 5] = v;
    __syncthreads();
    float m = s_wmax[0];
    for (int i = 1; i < 8; ++i) m = fmaxf(m, s_wmax[i]);
    return m;
}
static inline void gr_asym_reduce4_f_smem(float& v, float*) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
}
static inline void gr_asym_reduce4_f_pair_smem(float& a, float& b, float*) {
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    b += __shfl_xor_sync(0xffffffffu, b, 1);
    b += __shfl_xor_sync(0xffffffffu, b, 2);
}
"""

LIVE_CPP_DRIVER = r"""
struct PersistentCtaPool {
    CtaSync sync;
    std::barrier<> start_bar{257};
    std::barrier<> done_bar{257};
    std::function<void()> job;
    int cur_bx = 0;
    int cur_gx = 1;
    bool stop = false;
    std::vector<std::thread> workers;

    PersistentCtaPool() {
        g_cta = &sync;
        workers.reserve(256);
        for (int t = 0; t < 256; ++t) {
            workers.emplace_back([this, t]() {
                for (;;) {
                    start_bar.arrive_and_wait();
                    if (stop) break;
                    threadIdx = {t, 0, 0};
                    blockIdx = {cur_bx, 0, 0};
                    gridDim = {cur_gx, 1, 1};
                    blockDim = {256, 1, 1};
                    job();
                    done_bar.arrive_and_wait();
                }
            });
        }
    }
    ~PersistentCtaPool() {
        stop = true;
        start_bar.arrive_and_wait();
        for (auto& th : workers) th.join();
        g_cta = nullptr;
    }
    template <typename Fn>
    void run(int bx, int gx, Fn&& fn) {
        cur_bx = bx;
        cur_gx = gx;
        job = std::forward<Fn>(fn);
        start_bar.arrive_and_wait();
        done_bar.arrive_and_wait();
    }
};

static PersistentCtaPool& cta_pool() {
    static PersistentCtaPool pool;
    return pool;
}

template <typename Fn>
static void run_cta_256(int bx, int gx, Fn&& fn) {
    cta_pool().run(bx, gx, std::forward<Fn>(fn));
}

static uint32_t flt_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static int ulp_diff(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return 999999;
    if (a == 0.0f && b == 0.0f) return 0;
    uint32_t ua = flt_bits(a), ub = flt_bits(b);
    int32_t sa = (ua & 0x80000000u) ? int32_t(0x80000000u - ua) : int32_t(ua);
    int32_t sb = (ub & 0x80000000u) ? int32_t(0x80000000u - ub) : int32_t(ub);
    int64_t d = int64_t(sa) - int64_t(sb);
    return int(d < 0 ? -d : d);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next_u32() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return uint32_t((s * 0x2545F4914F6CDD1DULL) >> 32);
    }
    float next_f(float lo, float hi) {
        return lo + (hi - lo) * (float(next_u32() & 0xFFFFFFu) / float(0x1000000u));
    }
};

constexpr uint32_t kCanaryU32 = 0xCAFEBABEu;
constexpr float kPoisonF = -123456.25f;

template <typename T>
struct GuardedBuf {
    static constexpr size_t kPad = 16;
    std::vector<uint8_t> raw;
    size_t n_elems;
    explicit GuardedBuf(size_t n) : raw((n * sizeof(T)) + 2 * kPad * sizeof(uint32_t)), n_elems(n) {
        auto* p = reinterpret_cast<uint32_t*>(raw.data());
        for (size_t i = 0; i < kPad; ++i) p[i] = kCanaryU32;
        auto* tail = reinterpret_cast<uint32_t*>(raw.data() + kPad * sizeof(uint32_t) + n * sizeof(T));
        for (size_t i = 0; i < kPad; ++i) tail[i] = kCanaryU32;
    }
    T* data() { return reinterpret_cast<T*>(raw.data() + kPad * sizeof(uint32_t)); }
    bool check_canaries(const char* name) const {
        const auto* p = reinterpret_cast<const uint32_t*>(raw.data());
        for (size_t i = 0; i < kPad; ++i) {
            if (p[i] != kCanaryU32) { std::fprintf(stderr, "CANARY_HEAD_FAIL(%s)\n", name); return false; }
        }
        const auto* tail = reinterpret_cast<const uint32_t*>(raw.data() + kPad * sizeof(uint32_t) + n_elems * sizeof(T));
        for (size_t i = 0; i < kPad; ++i) {
            if (tail[i] != kCanaryU32) { std::fprintf(stderr, "CANARY_TAIL_FAIL(%s)\n", name); return false; }
        }
        return true;
    }
};

template <int G, int R, bool UPDATE_R>
static bool run_case(int cid, int rows, int hc_lr, bool fused_inj, bool want_gr_lo,
                     int b16, int regime) {
    Rng rng(uint64_t(cid) * 0x9E3779B97F4A7C15ULL + 17ULL);
    const int part_stride = hc_lr + (fused_inj ? 4 : 0);
    const int k128 = hc_lr >> 7;
    const int kUpGroups = 256 / G;
    const float down_out_scale = (regime == 2) ? -0.173f : 0.3125f;
    const float up_out_scale = (regime == 2) ? -0.225f : 0.4375f;

    // Exact-sized ASan heap allocations (any OOB read of partials/gr_xn/prev_ao/prev_inj crashes immediately!)
    std::vector<float> partials(size_t(rows) * 4u * size_t(part_stride), 0.0f);
    for (int r = 0; r < rows; ++r) {
        bool zero_row = (regime == 1) || (regime == 3 && (r % 3 == 0));
        for (int s = 0; s < 4; ++s) {
            for (int mr = 0; mr < part_stride; ++mr) {
                if (zero_row) {
                    partials[(size_t(r) * 4u + size_t(s)) * size_t(part_stride) + size_t(mr)] = 0.0f;
                } else if (regime == 2 || (regime == 3 && (r % 3 == 2))) {
                    partials[(size_t(r) * 4u + size_t(s)) * size_t(part_stride) + size_t(mr)] = rng.next_f(-45.0f, 45.0f);
                } else {
                    partials[(size_t(r) * 4u + size_t(s)) * size_t(part_stride) + size_t(mr)] = rng.next_f(-2.0f, 5.0f);
                }
            }
        }
    }

    // Weight & meta buffers for full 8192 rows x k128 tiles
    const size_t w_up_cnt = 128u * size_t(k128) * 256u;
    std::vector<uint4> w_up(w_up_cnt);
    for (auto& w : w_up) w = make_uint4(rng.next_u32(), rng.next_u32(), rng.next_u32(), rng.next_u32());

    // Calibrate sg/mg so gate=(acc-b_u4)*s_lo_sc stays in sigmoid's high-sensitivity linear zone [-3, +3]
    // (preventing saturation from masking lo_gsum or finish_dot scaling bugs!).
    const size_t meta_u32_cnt = (G == 64) ? (8192u * 4u) : (8192u * 2u);
    std::vector<uint32_t> w_up_meta(meta_u32_cnt);
    for (auto& m : w_up_meta) {
        uint16_t s_h = float_to_half_bits(rng.next_f(-0.0025f, 0.0025f));
        uint16_t m_h = float_to_half_bits(rng.next_f(-0.04f, 0.04f));
        m = uint32_t(s_h) | (uint32_t(m_h) << 16);
    }

    std::vector<float> w_up_bias(8192u);
    for (auto& b : w_up_bias) b = rng.next_f(-10.0f, 10.0f);

    std::vector<float> gr_xn(size_t(rows) * 8192u);
    for (auto& x : gr_xn) x = rng.next_f(-2.5f, 2.5f);

    std::vector<float> prev_ao(size_t(rows) * 2048u);
    for (auto& v : prev_ao) v = rng.next_f(-3.0f, 3.0f);
    std::vector<float> prev_inj(size_t(rows) * 4u);
    for (auto& v : prev_inj) v = rng.next_f(-5.0f, 5.0f);

    std::vector<float> r_io_init(size_t(rows) * 8192u);
    for (auto& v : r_io_init) v = rng.next_f(-4.0f, 4.0f);

    // ---- 1) Run 2-launch Golden Reference (imma_gr_finish_lo_quant_s8 + imma_gr_up_gate_mean_128cta) ----
    std::vector<uint32_t> ref_lo_u32(size_t(rows) * 64u, 0u);
    std::vector<float> ref_lo_sc(size_t(rows), 0.0f);
    std::vector<float> ref_lo_gsum(size_t(rows) * size_t(kUpGroups), 0.0f);
    std::vector<float> ref_gr_lo(size_t(rows) * size_t(hc_lr), kPoisonF);
    std::vector<float> ref_out_inj(size_t(rows) * 4u, kPoisonF);
    std::vector<float> ref_out_mixed(size_t(rows) * 2048u, kPoisonF);
    std::vector<float> ref_r_io = r_io_init;

    for (int r = 0; r < rows; ++r) {
        run_cta_256(r, rows, [&]() {
            imma_gr_finish_lo_quant_s8_kernel<G>(
                partials.data(), down_out_scale, part_stride,
                want_gr_lo ? ref_gr_lo.data() : nullptr,
                fused_inj ? ref_out_inj.data() : nullptr,
                fused_inj, ref_lo_u32.data(), ref_lo_sc.data(), ref_lo_gsum.data(),
                up_out_scale, hc_lr);
        });
    }
    run_cta_256(b16, 128, [&]() {
        imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel<G, R, UPDATE_R>(
            ref_lo_u32.data(), ref_lo_sc.data(), ref_lo_gsum.data(),
            w_up.data(), w_up_meta.data(), w_up_bias.data(), gr_xn.data(),
            ref_out_mixed.data(), ref_r_io.data(),
            UPDATE_R ? prev_ao.data() : nullptr,
            UPDATE_R ? prev_inj.data() : nullptr,
            hc_lr, rows);
    });

    // ---- 2) Run New 1-Launch Fused 128-CTA Kernel ----
    GuardedBuf<float> got_gr_lo(size_t(rows) * size_t(hc_lr));
    GuardedBuf<float> got_out_inj(size_t(rows) * 4u);
    GuardedBuf<float> got_out_mixed(size_t(rows) * 2048u);
    GuardedBuf<float> got_r_io(size_t(rows) * 8192u);
    std::fill_n(got_gr_lo.data(), size_t(rows) * size_t(hc_lr), kPoisonF);
    std::fill_n(got_out_inj.data(), size_t(rows) * 4u, kPoisonF);
    std::fill_n(got_out_mixed.data(), size_t(rows) * 2048u, kPoisonF);
    std::copy(r_io_init.begin(), r_io_init.end(), got_r_io.data());

    run_cta_256(b16, 128, [&]() {
        FUSED_128CTA_KERNEL_NAME<G, R, UPDATE_R>(
            partials.data(), down_out_scale, part_stride,
            want_gr_lo ? got_gr_lo.data() : nullptr,
            fused_inj ? got_out_inj.data() : nullptr,
            fused_inj,
            w_up.data(), w_up_meta.data(), w_up_bias.data(), gr_xn.data(),
            got_out_mixed.data(), got_r_io.data(),
            UPDATE_R ? prev_ao.data() : nullptr,
            UPDATE_R ? prev_inj.data() : nullptr,
            up_out_scale, hc_lr, rows);
    });

    if (!got_gr_lo.check_canaries("gr_lo") || !got_out_inj.check_canaries("out_inj") ||
        !got_out_mixed.check_canaries("out_mixed") || !got_r_io.check_canaries("r_io")) {
        return false;
    }

    // Verify out_mixed (columns owned by b16: [b16*16 .. b16*16+15]; other cols MUST stay untouched poison!)
    for (int r = 0; r < rows; ++r) {
        for (int d = 0; d < 2048; ++d) {
            float ref_v = ref_out_mixed[size_t(r) * 2048u + size_t(d)];
            float got_v = got_out_mixed.data()[size_t(r) * 2048u + size_t(d)];
            if (d >= b16 * 16 && d < b16 * 16 + 16) {
                int u = ulp_diff(ref_v, got_v);
                if (u > 1) {
                    std::fprintf(stderr, "CASE %d FAIL out_mixed[r=%d,d=%d]: ref=%.8g got=%.8g ulp=%d\n",
                                 cid, r, d, ref_v, got_v, u);
                    return false;
                }
            } else if (flt_bits(got_v) != flt_bits(kPoisonF)) {
                std::fprintf(stderr, "CASE %d FAIL out_mixed OOB col write[r=%d,d=%d] by b16=%d\n",
                             cid, r, d, b16);
                return false;
            }
        }
    }

    // Verify r_io (exact parity for both UPDATE_R=true and false)
    for (size_t i = 0; i < r_io_init.size(); ++i) {
        int u = ulp_diff(ref_r_io[i], got_r_io.data()[i]);
        if (u > 1) {
            std::fprintf(stderr, "CASE %d FAIL r_io[%zu]: ref=%.8g got=%.8g ulp=%d\n",
                         cid, i, ref_r_io[i], got_r_io.data()[i], u);
            return false;
        }
    }

    // Verify out_inj & gr_lo:
    //   - On b16 == 0: MUST match ref <= 1 ULP when enabled, untouched poison when disabled!
    //   - On b16 >  0: MUST remain 100% untouched poison (catches 128-CTA race writes red-handed!)
    for (size_t i = 0; i < size_t(rows) * 4u; ++i) {
        float exp_v = (b16 == 0 && fused_inj) ? ref_out_inj[i] : kPoisonF;
        if (b16 > 0) {
            if (flt_bits(got_out_inj.data()[i]) != flt_bits(kPoisonF)) {
                std::fprintf(stderr, "CASE %d RACE_FAIL out_inj[%zu] written by b16=%d!\n", cid, i, b16);
                return false;
            }
        } else if (ulp_diff(exp_v, got_out_inj.data()[i]) > 1) {
            std::fprintf(stderr, "CASE %d FAIL out_inj[%zu]: ref=%.8g got=%.8g\n",
                         cid, i, exp_v, got_out_inj.data()[i]);
            return false;
        }
    }
    for (size_t i = 0; i < size_t(rows) * size_t(hc_lr); ++i) {
        float exp_v = (b16 == 0 && want_gr_lo) ? ref_gr_lo[i] : kPoisonF;
        if (b16 > 0) {
            if (flt_bits(got_gr_lo.data()[i]) != flt_bits(kPoisonF)) {
                std::fprintf(stderr, "CASE %d RACE_FAIL gr_lo[%zu] written by b16=%d!\n", cid, i, b16);
                return false;
            }
        } else if (ulp_diff(exp_v, got_gr_lo.data()[i]) > 1) {
            std::fprintf(stderr, "CASE %d FAIL gr_lo[%zu]: ref=%.8g got=%.8g\n",
                         cid, i, exp_v, got_gr_lo.data()[i]);
            return false;
        }
    }
    return true;
}

int main() {
    bool ok = true;
    // 14-row Algorithm G CCT Matrix covering G x R x rows x hc_lr x UPDATE_R x fused_inj x gr_lo x b16 x regime
    ok = ok && run_case<128, 16, false>( 1, 16, 256, true,  true,    0, 0);
    ok = ok && run_case<128, 16, true >( 2, 16, 256, true,  false,   0, 0);
    ok = ok && run_case<128, 16, false>( 3, 15, 256, true,  true,    1, 0); // OOB tail + b16=1 race trap
    ok = ok && run_case<128, 16, true >( 4, 13, 256, true,  true,  127, 2); // OOB tail + b16=127 race trap + neg scale
    ok = ok && run_case<128, 16, false>( 5,  9, 256, false, false,   0, 3); // rows=9 boundary + mixed zeros/extremes
    ok = ok && run_case<128, 16, true >( 6, 16, 128, true,  true,    0, 1); // hc_lr=128 + all-zero rows
    ok = ok && run_case< 64, 16, false>( 7, 16, 256, true,  true,    0, 0); // G=64 full 16 rows
    ok = ok && run_case< 64, 16, true >( 8, 11, 128, true,  true,    1, 2); // G=64 + hc_lr=128 + OOB + b16=1 race trap
    ok = ok && run_case<128,  8, false>( 9,  8, 256, true,  true,    0, 0); // R=8 full
    ok = ok && run_case<128,  8, true >(10,  7, 256, true,  true,    1, 3); // R=8 OOB tail + b16=1 race trap
    ok = ok && run_case<128,  8, false>(11,  5, 256, false, true,    0, 2); // R=8 rows=5 boundary
    ok = ok && run_case< 64,  8, false>(12,  8, 256, true,  false,   0, 0); // G=64 R=8
    ok = ok && run_case< 64,  8, true >(13,  6, 128, true,  true,  127, 1); // G=64 R=8 all-zero + b16=127 race trap
    ok = ok && run_case<128, 16, false>(14, 16, 256, false, false, 127, 3); // b16=127 extreme dynamics
    if (!ok) return 1;
    std::printf("LIVE_256T_CCT_PASS=14/14\n");
    return 0;
}
"""


def run_live_cpp20_256t_parity(hip_dev_src: str) -> List[Finding]:
    hdev = strip_comments(hip_dev_src)
    kname = find_fused_128cta_kernel_name(hdev)
    if kname is None:
        return [Finding("R3_LIVE_NO_FUSED_KERNEL", "cannot extract fused 128-CTA kernel for live 256T parity")]

    k_fin = extract_function(hdev, K_FINISH_ORIG, include_header=True)
    k_up = extract_function(hdev, K_UP_128_ORIG, include_header=True)
    k_fused = extract_function(hdev, kname, include_header=True)
    if not k_fin or not k_up or not k_fused:
        return [Finding("R3_LIVE_EXTRACT_FAIL", "failed to extract reference or fused kernel bodies")]

    cpp = (
        LIVE_CPP_HEADER
        + f"\n#define FUSED_128CTA_KERNEL_NAME {kname}\n"
        + k_fin + "\n"
        + k_up + "\n"
        + k_fused + "\n"
        + LIVE_CPP_DRIVER
    )
    with tempfile.TemporaryDirectory(prefix="r13c_live_") as td:
        src_p = Path(td) / "live_256t.cpp"
        bin_p = Path(td) / "live_256t"
        src_p.write_text(cpp, encoding="utf-8")
        c = subprocess.run(
            [
                "g++", "-std=c++20", "-O2", "-ffp-contract=off", "-pthread",
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                str(src_p), "-o", str(bin_p),
            ],
            capture_output=True, text=True, timeout=60,
        )
        if c.returncode != 0:
            return [Finding("R3_LIVE_COMPILE_FAIL", f"g++ ASan+UBSan compile failed:\n{c.stderr[:1200]}")]

        env = dict(os.environ)
        env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
        env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
        r = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True, timeout=90)
        if r.returncode != 0 or "LIVE_256T_CCT_PASS=14/14" not in r.stdout:
            return [Finding(
                "R3_LIVE_EXEC_FAIL",
                f"rc={r.returncode}\nstdout={r.stdout[:600]}\nstderr={r.stderr[:900]}",
            )]
    return []


# ---------------------------------------------------------------------------
# R4: Live gfx1030 ISA Hard Gates
# ---------------------------------------------------------------------------

def audit_r4_live_gfx1030_isa(src_path: Path) -> List[Finding]:
    hipcc = Path("/opt/rocm/bin/hipcc")
    if not hipcc.exists():
        found = shutil.which("hipcc")
        if not found:
            return [Finding("R4_HIPCC_MISSING", "/opt/rocm/bin/hipcc not found")]
        hipcc = Path(found)

    with tempfile.TemporaryDirectory(prefix="r13c_isa_") as td:
        asm_p = Path(td) / "imma_gr_u4_asym.s"
        cmd = [
            str(hipcc), "-O3", "-std=c++20", "--offload-arch=gfx1030",
            "-DSTRATA_USE_HIP", "-D__HIP_PLATFORM_AMD__",
            f"-I{HIP_COMPAT}",
            f"-I{GM_SRC}",
            f"-I{REPO_ROOT / 'features' / 'grouped-moe' / 'include'}",
            f"-I{REPO_ROOT / 'third_party' / 'upstream' / 'engine' / 'include'}",
            "-S", "--cuda-device-only", str(src_path), "-o", str(asm_p),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if p.returncode != 0:
            return [Finding("R4_HIPCC_COMPILE_FAIL", f"hipcc failed: {p.stderr[:1000]}")]
        txt = asm_p.read_text(encoding="utf-8", errors="replace")

    meta: Dict[str, Dict[str, int]] = {}
    ym = re.search(r"amdhsa\.kernels:\s*\n(.*?)\namdhsa\.target:", txt, re.S)
    if ym:
        for blk in re.split(r"\n\s*-\s+\.", "\n" + ym.group(1))[1:]:
            blk = "." + blk
            nm = re.search(r"\.name:\s+(\S+)", blk)
            if not nm:
                continue
            def _g(k: str) -> int:
                mm = re.search(rf"\.{k}:\s+(\d+)", blk)
                return int(mm.group(1)) if mm else -1
            meta[nm.group(1)] = {
                "vgpr": _g("vgpr_count"),
                "sgpr": _g("sgpr_count"),
                "sp_v": _g("vgpr_spill_count"),
                "sp_s": _g("sgpr_spill_count"),
                "priv": _g("private_segment_fixed_size"),
                "lds": _g("group_segment_fixed_size"),
            }
    bodies: Dict[str, str] = {}
    for m in re.finditer(r"^(_Z\S+):\s*; @\1\n(.*?)(?=\n\.Lfunc_end\d+:)", txt, re.M | re.S):
        bodies[m.group(1)] = m.group(2)

    required_insts = [
        ("128_16_false", re.compile(r"finish[A-Za-z0-9_]*up[A-Za-z0-9_]*128cta[A-Za-z0-9_]*_kernelILi128ELi16ELb0E")),
        ("128_16_true",  re.compile(r"finish[A-Za-z0-9_]*up[A-Za-z0-9_]*128cta[A-Za-z0-9_]*_kernelILi128ELi16ELb1E")),
        ("128_8_false",  re.compile(r"finish[A-Za-z0-9_]*up[A-Za-z0-9_]*128cta[A-Za-z0-9_]*_kernelILi128ELi8ELb0E")),
    ]
    findings: List[Finding] = []
    for label, pat in required_insts:
        matched = [nm for nm in meta if pat.search(nm)]
        if not matched:
            findings.append(Finding("R4_ISA_INST_MISSING", f"missing gfx1030 ISA instantiation for fused 128-CTA <{label}>"))
            continue
        nm = matched[0]
        md = meta[nm]
        body = bodies.get(nm, "")
        flat_n = len(re.findall(r"\bflat_(?:load|store)", body))
        swz_n = len(re.findall(r"\bds_swizzle_b32\b", body))
        dot4_n = len(re.findall(r"\bv_dot4_u32_u8\b", body))
        if md["vgpr"] > 64:
            findings.append(Finding("R4_ISA_VGPR", f"<{label}> vgpr={md['vgpr']} > 64"))
        if md["sp_v"] != 0 or md["sp_s"] != 0:
            findings.append(Finding("R4_ISA_SPILL", f"<{label}> spill={md['sp_v']}/{md['sp_s']} != 0"))
        if md["priv"] != 0:
            findings.append(Finding("R4_ISA_PRIV", f"<{label}> priv={md['priv']} != 0"))
        if flat_n != 0:
            findings.append(Finding("R4_ISA_FLAT", f"<{label}> flat_ops={flat_n} != 0"))
        if md["lds"] > 6144:
            findings.append(Finding("R4_ISA_LDS", f"<{label}> lds={md['lds']} > 6144"))
        if swz_n < 8:
            findings.append(Finding("R4_ISA_SWIZZLE", f"<{label}> ds_swizzle_b32={swz_n} < 8"))
        if dot4_n < 16:
            findings.append(Finding("R4_ISA_DOT4", f"<{label}> v_dot4_u32_u8={dot4_n} < 16"))
    return findings


# ---------------------------------------------------------------------------
# Algorithm G Routing CCT Table (12 coordinates verifying dispatch precedence)
# ---------------------------------------------------------------------------

def sim_r13c_dispatch_route(
    mode: str, rows: int, fuse_128cta: bool, finish_up_r: int, fused2: bool
) -> Tuple[int, str]:
    """Contract oracle for (launch_count, stage34_kernel_kind)."""
    if mode != "HIP":
        if fused2 and rows in (3, 4):
            return (3, "finish_up_32x256_r4")
        return (4, "finish_then_up128")
    use_fused_up_r4 = (fused2 and rows in (3, 4)) or (rows >= 3 and finish_up_r > 0)
    if use_fused_up_r4:
        if rows >= 5 and finish_up_r == 8:
            return (3, "finish_up_32x256_r8")
        return (3, "finish_up_32x256_r4")
    if fuse_128cta and rows >= 5:
        return (3, "fused_finish_up_128cta_r16" if rows >= 9 else "fused_finish_up_128cta_r8")
    return (4, "finish_then_up128")


# ---------------------------------------------------------------------------
# Clean Contract-Compliant Reference Fixture for R5 Mutant Kill Matrix
# ---------------------------------------------------------------------------

def build_clean_fixture() -> str:
    """Build a self-contained, contract-compliant R13-C fixture using the real repo file's
    original 2-launch kernels + a faithful 128-CTA fused kernel so R5 tests both static
    auditors AND the live 256T ASan+UBSan harness against 14 single-fault mutants!"""
    orig = SRC_GR_ASYM.read_text(encoding="utf-8")
    hdev, _ = preprocess_mode(orig, MODES["HIP_DEVICE"])
    k_fin = extract_function(strip_comments(hdev), K_FINISH_ORIG, include_header=True) or ""
    k_up = extract_function(strip_comments(hdev), K_UP_128_ORIG, include_header=True) or ""

    fused_kernel_and_dispatch = r"""
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
inline bool imma_gr_rocm_fuse_finish_128cta_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_ROCM_GR_FUSE_FINISH_128CTA");
        if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FUSE_FINISH_128CTA='%s'\n", v);
        std::abort();
    }();
    return on;
}

template <int G, int R, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_gate_mean_u4_asym_128cta_rN_kernel(
    const float* __restrict__ partials,
    float down_out_scale, int part_stride,
    float* __restrict__ gr_lo,
    float* __restrict__ out_inj, bool fused_inj,
    const uint4* __restrict__ w_up,
    const void* __restrict__ w_up_meta,
    const float* __restrict__ w_up_bias,
    const float* __restrict__ gr_xn,
    float* __restrict__ out_mixed,
    float* __restrict__ r_io,
    const float* __restrict__ prev_ao,
    const float* __restrict__ prev_inj,
    float up_out_scale, int hc_lr, int rows) {
    static_assert(G == 64 || G == 128);
    static_assert(R == 8 || R == 16);
    constexpr int kUpGroups = 256 / G;
    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;

    const int b16 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;
    const int l64 = tid & 63;
    const int row16 = l64 >> 2;
    const int k4 = l64 & 3;
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;
    const int mr = c * 2048 + d;

    __shared__ union {
        uint32_t s_lo[R * 64];
        float s_mix[R * 64];
        float s_red[512];
    } buf;
    __shared__ float s_lo_sc[R];
    __shared__ float s_lo_gsum[R * kUpGroups];
    __shared__ float s_gw[R * 4];
    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];
    __shared__ uint8_t s_qb[256];

    for (int r = 0; r < R; ++r) {
        if (r < rows) {
            const float* pbase = partials + size_t(r) * 4u * size_t(part_stride);
            auto finish_dot = [&](int col) -> float {
                const float sum4 = pbase[0u * size_t(part_stride) + size_t(col)]
                                 + pbase[1u * size_t(part_stride) + size_t(col)]
                                 + pbase[2u * size_t(part_stride) + size_t(col)]
                                 + pbase[3u * size_t(part_stride) + size_t(col)];
                return sum4 * down_out_scale;
            };
            if (b16 == 0 && fused_inj && out_inj && tid < 4) {
                out_inj[size_t(r) * 4u + size_t(tid)] = finish_dot(hc_lr + tid);
            }
            float y = 0.0f;
            if (tid < hc_lr) {
                const float v = finish_dot(tid) * 0.25f;
                y = gr_asym_siluf(v);
                if (b16 == 0 && gr_lo) {
                    gr_lo[size_t(r) * size_t(hc_lr) + size_t(tid)] = y;
                }
            }
            const float row_amax = gr_asym_block_max_256_smem(fabsf(y), nullptr, s_wmax);
            const float lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
            const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            int q = 0;
            if (tid < hc_lr && row_amax > 0.0f) {
                q = max(-127, min(127, __float2int_rn(y * lo_inv)));
            }
            s_qb[tid] = static_cast<uint8_t>(q + 128);
            int qs = q;
            qs += __shfl_xor_sync(0xffffffffu, qs, 16);
            qs += __shfl_xor_sync(0xffffffffu, qs, 8);
            qs += __shfl_xor_sync(0xffffffffu, qs, 4);
            qs += __shfl_xor_sync(0xffffffffu, qs, 2);
            qs += __shfl_xor_sync(0xffffffffu, qs, 1);
            if ((tid & 31) == 0) s_wsum[tid >> 5] = qs;
            __syncthreads();
            if (tid < 64) {
                if (tid * 4 < hc_lr) {
                    buf.s_lo[r * 64 + tid] =
                        uint32_t(s_qb[tid * 4 + 0])
                        | (uint32_t(s_qb[tid * 4 + 1]) << 8)
                        | (uint32_t(s_qb[tid * 4 + 2]) << 16)
                        | (uint32_t(s_qb[tid * 4 + 3]) << 24);
                } else {
                    buf.s_lo[r * 64 + tid] = 0x80808080u;
                }
            }
            if constexpr (G == 64) {
                if (tid < 4) {
                    s_lo_gsum[r * kUpGroups + tid] = float(s_wsum[tid * 2] + s_wsum[tid * 2 + 1]) * 0.25f;
                }
            } else {
                if (tid < 2) {
                    s_lo_gsum[r * kUpGroups + tid] = float(
                        s_wsum[tid * 4 + 0] + s_wsum[tid * 4 + 1] +
                        s_wsum[tid * 4 + 2] + s_wsum[tid * 4 + 3]) * 0.25f;
                }
            }
            if (tid == 0) s_lo_sc[r] = lo_sc;
            __syncthreads();
        } else {
            if (tid < 64) buf.s_lo[r * 64 + tid] = 0x80808080u;
            if (tid < kUpGroups) s_lo_gsum[r * kUpGroups + tid] = 0.0f;
            if (tid == 0) s_lo_sc[r] = 0.0f;
        }
    }

    if constexpr (UPDATE_R) {
        if (tid < R * 4) {
            const int r = tid >> 2;
            s_gw[tid] = (r < rows) ? (2.0f * (1.0f / (1.0f + __expf(-prev_inj[tid] * 0.25f)))) : 0.0f;
        }
    }
    __syncthreads();

    if constexpr (UPDATE_R) {
        const int u_col = tid & 15;
        const int u_c = (tid >> 4) & 3;
        const int u_r = tid >> 6;
        const int u_d = b16 * 16 + u_col;
        for (int base = 0; base < R; base += 4) {
            const int rr = base + u_r;
            if (rr < rows) {
                const float gw = s_gw[rr * 4 + u_c];
                const float ao = prev_ao[size_t(rr) * 2048u + size_t(u_d)];
                const size_t r_off = (size_t(rr) * 4u + size_t(u_c)) * 2048u + size_t(u_d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a_hi[(R == 16) ? 8 : 1] = {};

    auto accum_word_quad = [&](uint32_t ww, const uint32_t* xp_base,
                               uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(lo, xp_base[0 * 64], d0);
        d1 = gr_asym_dp4a_u8(lo, xp_base[1 * 64], d1);
        d2 = gr_asym_dp4a_u8(lo, xp_base[2 * 64], d2);
        d3 = gr_asym_dp4a_u8(lo, xp_base[3 * 64], d3);
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(hi, xp_base[0 * 64 + 4], d0);
        d1 = gr_asym_dp4a_u8(hi, xp_base[1 * 64 + 4], d1);
        d2 = gr_asym_dp4a_u8(hi, xp_base[2 * 64 + 4], d2);
        d3 = gr_asym_dp4a_u8(hi, xp_base[3 * 64 + 4], d3);
    };

    auto accum_group64 = [&](uint32_t w0, uint32_t w1, uint32_t h2_bits, int off, int g) {
        float sg, mg;
        gr_asym_unpack_h2(h2_bits, sg, mg);
        {
            uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
            accum_word_quad(w0, buf.s_lo + off, d0, d1, d2, d3);
            accum_word_quad(w1, buf.s_lo + off + 8, d0, d1, d2, d3);
            a0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[0 * kUpGroups + g], a0));
            a1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[1 * kUpGroups + g], a1));
            a2 = fmaf(sg, float(int32_t(d2) - kCenter), fmaf(mg, s_lo_gsum[2 * kUpGroups + g], a2));
            a3 = fmaf(sg, float(int32_t(d3) - kCenter), fmaf(mg, s_lo_gsum[3 * kUpGroups + g], a3));
        }
        {
            uint32_t d4 = 0u, d5 = 0u, d6 = 0u, d7 = 0u;
            accum_word_quad(w0, buf.s_lo + 4 * 64 + off, d4, d5, d6, d7);
            accum_word_quad(w1, buf.s_lo + 4 * 64 + off + 8, d4, d5, d6, d7);
            a4 = fmaf(sg, float(int32_t(d4) - kCenter), fmaf(mg, s_lo_gsum[4 * kUpGroups + g], a4));
            a5 = fmaf(sg, float(int32_t(d5) - kCenter), fmaf(mg, s_lo_gsum[5 * kUpGroups + g], a5));
            a6 = fmaf(sg, float(int32_t(d6) - kCenter), fmaf(mg, s_lo_gsum[6 * kUpGroups + g], a6));
            a7 = fmaf(sg, float(int32_t(d7) - kCenter), fmaf(mg, s_lo_gsum[7 * kUpGroups + g], a7));
        }
        if constexpr (R == 16) {
            uint32_t d8 = 0u, d9 = 0u, d10 = 0u, d11 = 0u;
            accum_word_quad(w0, buf.s_lo + 8 * 64 + off, d8, d9, d10, d11);
            accum_word_quad(w1, buf.s_lo + 8 * 64 + off + 8, d8, d9, d10, d11);
            a_hi[0] = fmaf(sg, float(int32_t(d8)  - kCenter), fmaf(mg, s_lo_gsum[8  * kUpGroups + g], a_hi[0]));
            a_hi[1] = fmaf(sg, float(int32_t(d9)  - kCenter), fmaf(mg, s_lo_gsum[9  * kUpGroups + g], a_hi[1]));
            a_hi[2] = fmaf(sg, float(int32_t(d10) - kCenter), fmaf(mg, s_lo_gsum[10 * kUpGroups + g], a_hi[2]));
            a_hi[3] = fmaf(sg, float(int32_t(d11) - kCenter), fmaf(mg, s_lo_gsum[11 * kUpGroups + g], a_hi[3]));
            uint32_t d12 = 0u, d13 = 0u, d14 = 0u, d15 = 0u;
            accum_word_quad(w0, buf.s_lo + 12 * 64 + off, d12, d13, d14, d15);
            accum_word_quad(w1, buf.s_lo + 12 * 64 + off + 8, d12, d13, d14, d15);
            a_hi[4] = fmaf(sg, float(int32_t(d12) - kCenter), fmaf(mg, s_lo_gsum[12 * kUpGroups + g], a_hi[4]));
            a_hi[5] = fmaf(sg, float(int32_t(d13) - kCenter), fmaf(mg, s_lo_gsum[13 * kUpGroups + g], a_hi[5]));
            a_hi[6] = fmaf(sg, float(int32_t(d14) - kCenter), fmaf(mg, s_lo_gsum[14 * kUpGroups + g], a_hi[6]));
            a_hi[7] = fmaf(sg, float(int32_t(d15) - kCenter), fmaf(mg, s_lo_gsum[15 * kUpGroups + g], a_hi[7]));
        }
    };

    auto accum_group128 = [&](uint4 wv, uint32_t h2_bits, int off, int g) {
        float sg, mg;
        gr_asym_unpack_h2(h2_bits, sg, mg);
        {
            uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
            accum_word_quad(wv.x, buf.s_lo + off + 0,  d0, d1, d2, d3);
            accum_word_quad(wv.y, buf.s_lo + off + 8,  d0, d1, d2, d3);
            accum_word_quad(wv.z, buf.s_lo + off + 16, d0, d1, d2, d3);
            accum_word_quad(wv.w, buf.s_lo + off + 24, d0, d1, d2, d3);
            a0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[0 * kUpGroups + g], a0));
            a1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[1 * kUpGroups + g], a1));
            a2 = fmaf(sg, float(int32_t(d2) - kCenter), fmaf(mg, s_lo_gsum[2 * kUpGroups + g], a2));
            a3 = fmaf(sg, float(int32_t(d3) - kCenter), fmaf(mg, s_lo_gsum[3 * kUpGroups + g], a3));
        }
        {
            uint32_t d4 = 0u, d5 = 0u, d6 = 0u, d7 = 0u;
            accum_word_quad(wv.x, buf.s_lo + 4 * 64 + off + 0,  d4, d5, d6, d7);
            accum_word_quad(wv.y, buf.s_lo + 4 * 64 + off + 8,  d4, d5, d6, d7);
            accum_word_quad(wv.z, buf.s_lo + 4 * 64 + off + 16, d4, d5, d6, d7);
            accum_word_quad(wv.w, buf.s_lo + 4 * 64 + off + 24, d4, d5, d6, d7);
            a4 = fmaf(sg, float(int32_t(d4) - kCenter), fmaf(mg, s_lo_gsum[4 * kUpGroups + g], a4));
            a5 = fmaf(sg, float(int32_t(d5) - kCenter), fmaf(mg, s_lo_gsum[5 * kUpGroups + g], a5));
            a6 = fmaf(sg, float(int32_t(d6) - kCenter), fmaf(mg, s_lo_gsum[6 * kUpGroups + g], a6));
            a7 = fmaf(sg, float(int32_t(d7) - kCenter), fmaf(mg, s_lo_gsum[7 * kUpGroups + g], a7));
        }
        if constexpr (R == 16) {
            uint32_t d8 = 0u, d9 = 0u, d10 = 0u, d11 = 0u;
            accum_word_quad(wv.x, buf.s_lo + 8 * 64 + off + 0,  d8, d9, d10, d11);
            accum_word_quad(wv.y, buf.s_lo + 8 * 64 + off + 8,  d8, d9, d10, d11);
            accum_word_quad(wv.z, buf.s_lo + 8 * 64 + off + 16, d8, d9, d10, d11);
            accum_word_quad(wv.w, buf.s_lo + 8 * 64 + off + 24, d8, d9, d10, d11);
            a_hi[0] = fmaf(sg, float(int32_t(d8)  - kCenter), fmaf(mg, s_lo_gsum[8  * kUpGroups + g], a_hi[0]));
            a_hi[1] = fmaf(sg, float(int32_t(d9)  - kCenter), fmaf(mg, s_lo_gsum[9  * kUpGroups + g], a_hi[1]));
            a_hi[2] = fmaf(sg, float(int32_t(d10) - kCenter), fmaf(mg, s_lo_gsum[10 * kUpGroups + g], a_hi[2]));
            a_hi[3] = fmaf(sg, float(int32_t(d11) - kCenter), fmaf(mg, s_lo_gsum[11 * kUpGroups + g], a_hi[3]));
            uint32_t d12 = 0u, d13 = 0u, d14 = 0u, d15 = 0u;
            accum_word_quad(wv.x, buf.s_lo + 12 * 64 + off + 0,  d12, d13, d14, d15);
            accum_word_quad(wv.y, buf.s_lo + 12 * 64 + off + 8,  d12, d13, d14, d15);
            accum_word_quad(wv.z, buf.s_lo + 12 * 64 + off + 16, d12, d13, d14, d15);
            accum_word_quad(wv.w, buf.s_lo + 12 * 64 + off + 24, d12, d13, d14, d15);
            a_hi[4] = fmaf(sg, float(int32_t(d12) - kCenter), fmaf(mg, s_lo_gsum[12 * kUpGroups + g], a_hi[4]));
            a_hi[5] = fmaf(sg, float(int32_t(d13) - kCenter), fmaf(mg, s_lo_gsum[13 * kUpGroups + g], a_hi[5]));
            a_hi[6] = fmaf(sg, float(int32_t(d14) - kCenter), fmaf(mg, s_lo_gsum[14 * kUpGroups + g], a_hi[6]));
            a_hi[7] = fmaf(sg, float(int32_t(d15) - kCenter), fmaf(mg, s_lo_gsum[15 * kUpGroups + g], a_hi[7]));
        }
    };

    const int k128 = hc_lr >> 7;
    const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
    const size_t m_idx1 = (size_t(c * 32 + b64) * 4u + size_t(sub16)) * 16u + size_t(row16);
    for (int t = 0; t < k128; ++t) {
        const uint4 wt = wp[size_t(t) * 256u];
        if constexpr (G == 64) {
            const uint2 mt = (k128 == 2)
                ? reinterpret_cast<const uint2*>(w_up_meta)[size_t(mr) * 2u + size_t(t)]
                : reinterpret_cast<const uint2*>(w_up_meta)[m_idx1];
            accum_group64(wt.x, wt.y, mt.x, t * 32 + 0 + k4, t * 2 + 0);
            accum_group64(wt.z, wt.w, mt.y, t * 32 + 16 + k4, t * 2 + 1);
        } else {
            const uint32_t mt = (k128 == 2)
                ? reinterpret_cast<const uint32_t*>(w_up_meta)[size_t(mr) * 2u + size_t(t)]
                : reinterpret_cast<const uint32_t*>(w_up_meta)[m_idx1];
            accum_group128(wt, mt, t * 32 + k4, t);
        }
    }

    __syncthreads();
    gr_asym_reduce4_f_pair_smem(a0, a1, buf.s_red);
    gr_asym_reduce4_f_pair_smem(a2, a3, buf.s_red);
    gr_asym_reduce4_f_pair_smem(a4, a5, buf.s_red);
    gr_asym_reduce4_f_pair_smem(a6, a7, buf.s_red);
    if constexpr (R == 16) {
        gr_asym_reduce4_f_pair_smem(a_hi[0], a_hi[1], buf.s_red);
        gr_asym_reduce4_f_pair_smem(a_hi[2], a_hi[3], buf.s_red);
        gr_asym_reduce4_f_pair_smem(a_hi[4], a_hi[5], buf.s_red);
        gr_asym_reduce4_f_pair_smem(a_hi[6], a_hi[7], buf.s_red);
    }
    if (k4 == 0) {
        const float b_u4 = w_up_bias[mr];
        auto store_sig = [&](int r, float acc) {
            if (r >= rows) return;
            const float gate = (acc - b_u4) * s_lo_sc[r];
            buf.s_mix[(r * 4 + c) * 16 + row16] = gr_asym_sigmoidf(gate);
        };
        store_sig(0, a0); store_sig(1, a1); store_sig(2, a2); store_sig(3, a3);
        store_sig(4, a4); store_sig(5, a5); store_sig(6, a6); store_sig(7, a7);
        if constexpr (R == 16) {
            store_sig(8,  a_hi[0]); store_sig(9,  a_hi[1]);
            store_sig(10, a_hi[2]); store_sig(11, a_hi[3]);
            store_sig(12, a_hi[4]); store_sig(13, a_hi[5]);
            store_sig(14, a_hi[6]); store_sig(15, a_hi[7]);
        }
    }
    __syncthreads();
    if (tid < R * 16) {
        const int r = tid >> 4;
        const int col16 = tid & 15;
        if (r < rows) {
            const int dd = b16 * 16 + col16;
            const float* gx_r = gr_xn + size_t(r) * 8192u + size_t(dd);
            const float* sm_r = &buf.s_mix[r * 64 + col16];
            const float mh01 = fmaf(gx_r[2048u], sm_r[16], fmaf(gx_r[0u],    sm_r[0],  0.0f));
            const float mh23 = fmaf(gx_r[6144u], sm_r[48], fmaf(gx_r[4096u], sm_r[32], 0.0f));
            out_mixed[size_t(r) * 2048u + size_t(dd)] = (mh01 + mh23) * 0.25f;
        }
    }
}

template <int G, int R>
void launch_gr_finish_up_128cta_kernel(const float* partials, float down_out_scale, int part_stride,
                                       float* gr_lo, float* out_inj, bool fused_inj,
                                       const uint4* wu_u4, const void* wu_meta, const float* wu_bias,
                                       const float* gr_xn, float* out_mixed, float* r_io,
                                       const float* upd_ao, const float* upd_inj,
                                       float up_out_scale, int hc_lr, int rows, bool update_r,
                                       cudaStream_t s) noexcept {
    if (update_r) {
        imma_gr_finish_up_gate_mean_u4_asym_128cta_rN_kernel<G, R, true><<<128u, 256, 0, s>>>(
            partials, down_out_scale, part_stride, gr_lo, out_inj, fused_inj,
            wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj, up_out_scale, hc_lr, rows);
    } else {
        imma_gr_finish_up_gate_mean_u4_asym_128cta_rN_kernel<G, R, false><<<128u, 256, 0, s>>>(
            partials, down_out_scale, part_stride, gr_lo, out_inj, fused_inj,
            wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, nullptr, nullptr, up_out_scale, hc_lr, rows);
    }
}
#endif

template <int G>
bool dispatch_gr_fused_g(int rows) {
    bool use_fused_up_r4 = false;
    if (use_fused_up_r4) {
        return true;
    }
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (imma_gr_rocm_fuse_finish_128cta_enabled() && rows >= 5) {
        if (rows >= 9) {
            launch_gr_finish_up_128cta_kernel<G, 16>(nullptr, 1.0f, 256, nullptr, nullptr, false, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1.0f, 256, rows, false, nullptr);
        } else {
            launch_gr_finish_up_128cta_kernel<G, 8>(nullptr, 1.0f, 256, nullptr, nullptr, false, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1.0f, 256, rows, false, nullptr);
        }
        return true;
    }
#endif
    imma_gr_finish_lo_quant_s8_kernel<G><<<unsigned(rows), 256, 0, nullptr>>>();
    return true;
}
"""
    return k_fin + "\n" + k_up + "\n" + fused_kernel_and_dispatch


def run_all_static_and_env_audits(src: str, run_env_probe: bool = True) -> List[Finding]:
    pp, f = audit_r1_preprocess_and_isolation(src)
    if run_env_probe and not any(x.rule.startswith("R1_ENV_") for x in f):
        f.extend(audit_r1_live_env_probe(pp["HIP_CXX_HOST"]))
    f.extend(audit_r2_fused_128cta_and_dispatch(pp["HIP_DEVICE"], pp["HIP_CXX_HOST"]))
    return f


# ---------------------------------------------------------------------------
# Unit Tests (Ordered Requirement Subsets + Algorithm G CCT + 14 Mutants)
# ---------------------------------------------------------------------------

class WaveR13CGrFuseFinish128CtaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = SRC_GR_ASYM.read_text(encoding="utf-8")
        cls.pp: Dict[str, str] = {}
        cls.pp_errs: Dict[str, List[str]] = {}
        for mode, macros in MODES.items():
            t, e = preprocess_mode(cls.raw_src, macros)
            cls.pp[mode] = t
            cls.pp_errs[mode] = e

    def test_01_r1_env_failclosed_and_4mode_isolation(self) -> None:
        """{R1}: 4-mode preprocessing, MUSA isolation, and live 9-coord g++ fail-closed env probe."""
        pp, findings = audit_r1_preprocess_and_isolation(self.raw_src)
        if not findings:
            findings.extend(audit_r1_live_env_probe(pp["HIP_CXX_HOST"]))
        self.assertEqual(findings, [], f"R1 violations: {findings}")

    def test_02_r1_r2_fused_128cta_kernel_and_3launch_dispatch(self) -> None:
        """{R1, R2}: Fused 128-CTA kernel contract, b16==0 race guard, 3-launch 128u dispatch, and 12-row routing CCT."""
        # Verify 12-row Algorithm G routing CCT signatures
        routing_cct = [
            ("MUSA", 16, True,  0, True,  (4, "finish_then_up128")),
            ("MUSA",  4, True,  0, True,  (3, "finish_up_32x256_r4")),
            ("HIP",  16, True,  0, True,  (3, "fused_finish_up_128cta_r16")),
            ("HIP",  13, True,  0, True,  (3, "fused_finish_up_128cta_r16")),
            ("HIP",   9, True,  0, False, (3, "fused_finish_up_128cta_r16")),
            ("HIP",   8, True,  0, True,  (3, "fused_finish_up_128cta_r8")),
            ("HIP",   5, True,  0, False, (3, "fused_finish_up_128cta_r8")),
            ("HIP",   4, True,  0, True,  (3, "finish_up_32x256_r4")),
            ("HIP",   2, True,  0, True,  (4, "finish_then_up128")),
            ("HIP",  16, False, 0, True,  (4, "finish_then_up128")),
            ("HIP",  16, True,  8, True,  (3, "finish_up_32x256_r8")),
            ("HIP",  16, True,  4, True,  (3, "finish_up_32x256_r4")),
        ]
        for mode, rows, f128, fur, f2, expected in routing_cct:
            self.assertEqual(sim_r13c_dispatch_route(mode, rows, f128, fur, f2), expected)

        findings = audit_r2_fused_128cta_and_dispatch(self.pp["HIP_DEVICE"], self.pp["HIP_CXX_HOST"])
        self.assertEqual(findings, [], f"R2 violations: {findings}")

    def test_03_r1_r2_r3_live_cpp20_256t_asan_ubsan_parity(self) -> None:
        """{R1, R2, R3}: Live 256-thread C++20 ASan+UBSan parity vs 2-launch reference across 14 adversarial CCT rows."""
        findings = run_live_cpp20_256t_parity(self.pp["HIP_DEVICE"])
        self.assertEqual(findings, [], f"R3 live 256T parity violations: {findings}")

    def test_04_r1_r2_r4_live_gfx1030_isa_hard_gates(self) -> None:
        """{R1, R2, R4}: Live gfx1030 ISA gates (vgpr<=64, spill==0, priv==0, flat==0, lds<=6144, swz>=8, dot4>=16)."""
        findings = audit_r4_live_gfx1030_isa(SRC_GR_ASYM)
        self.assertEqual(findings, [], f"R4 gfx1030 ISA violations: {findings}")

    def test_05_r5_adversarial_14_mutant_kill_matrix(self) -> None:
        """{R1..R5}: Clean fixture 0 false positives + 14/14 single-fault static & live-256T mutant kills."""
        clean = build_clean_fixture()
        clean_static = run_all_static_and_env_audits(clean, run_env_probe=True)
        self.assertEqual(clean_static, [], f"Clean fixture failed static/env audit: {clean_static}")
        clean_hdev, _ = preprocess_mode(clean, MODES["HIP_DEVICE"])
        clean_live = run_live_cpp20_256t_parity(clean_hdev)
        self.assertEqual(clean_live, [], f"Clean fixture failed live 256T parity: {clean_live}")

        # 10 static single-fault mutants + 4 live 256T runtime single-fault mutants
        static_mutants: List[Tuple[str, Callable[[str], str], str]] = [
            ("M01_ENV_NO_ABORT",
             lambda s: s.replace("std::abort();", "return true;"),
             "R1_ENV"),
            ("M02_MUSA_LEAK",
             lambda s: s.replace("#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)",
                                 "#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)", 1),
             "R1_MUSA"),
            ("M03_OUT_INJ_RACE_128CTA",
             lambda s: s.replace("if (b16 == 0 && fused_inj && out_inj && tid < 4)",
                                 "if (fused_inj && out_inj && tid < 4)"),
             "R2_OUT_INJ_RACE_UNGUARDED"),
            ("M04_DROP_OOB_NEUTRAL_FILL",
             lambda s: s.replace("buf.s_lo[r * 64 + tid] = 0x80808080u;",
                                 "buf.s_lo[r * 64 + tid] = 0u;"),
             "R2_NO_OOB_NEUTRAL_FILL"),
            ("M05_DROP_QUARTER_SCALE",
             lambda s: s.replace("finish_dot(tid) * 0.25f", "finish_dot(tid)")
                        .replace(") * 0.25f;", ");"),
             "R2_MISSING_QUARTER_SCALE"),
            ("M06_DROP_WAR_BARRIER",
             lambda s: s.replace("    __syncthreads();\n    gr_asym_reduce4_f_pair_smem(a0, a1",
                                 "    /* war dropped */\n    gr_asym_reduce4_f_pair_smem(a0, a1"),
             "R2_MISSING_WAR_BARRIER"),
            ("M07_DROP_UPDATE_R",
             lambda s: s.replace("if constexpr (UPDATE_R)", "if constexpr (false)"),
             "R2_UPDATE_R_MISSING"),
            ("M08_WRONG_GRID_REREAD_WUP",
             lambda s: s.replace("<<<128u, 256", "<<<dim3(64u, 2u), 256"),
             "R2_WRONG_GRID_REREAD_WUP"),
            ("M09_MISSING_RETURN_TRUE_DOUBLE_LAUNCH",
             lambda s: s.replace("        return true;\n    }\n#endif\n    imma_gr_finish_lo_quant_s8_kernel",
                                 "        /* fell through */\n    }\n#endif\n    imma_gr_finish_lo_quant_s8_kernel"),
             "R2_DISPATCH_MISSING_RETURN_TRUE"),
            ("M10_ENV_NOT_CHECKED_IN_DISPATCH",
             lambda s: s.replace("if (imma_gr_rocm_fuse_finish_128cta_enabled() && rows >= 5)",
                                 "if (rows >= 5)"),
             "R2_DISPATCH_ENV_NOT_CHECKED"),
        ]

        for name, mutate, exp_prefix in static_mutants:
            mutated = mutate(clean)
            self.assertNotEqual(mutated, clean, f"Mutant {name} was a no-op!")
            res = run_all_static_and_env_audits(mutated, run_env_probe=(name == "M01_ENV_NO_ABORT"))
            rules = [x.rule for x in res]
            self.assertTrue(
                any(r.startswith(exp_prefix) for r in rules),
                f"Static mutant {name} ESCAPED! expected prefix {exp_prefix!r}, got {rules}",
            )

        def _mutate_fused_only(src: str, old: str, new: str) -> str:
            anchor = src.find("imma_gr_finish_up_gate_mean_u4_asym_128cta_rN_kernel(")
            self.assertGreater(anchor, 0)
            head, tail = src[:anchor], src[anchor:]
            self.assertIn(old, tail)
            return head + tail.replace(old, new, 1)

        live_mutants: List[Tuple[str, Callable[[str], str], str]] = [
            ("M11_LIVE_256T_B16_RACE_OUT_INJ",
             lambda s: _mutate_fused_only(s, "if (b16 == 0 && fused_inj && out_inj && tid < 4)",
                                             "if (fused_inj && out_inj && tid < 4)"),
             "RACE_FAIL"),
            ("M12_LIVE_256T_LO_GSUM_NO_QUARTER",
             lambda s: _mutate_fused_only(s, "s_wsum[tid * 4 + 2] + s_wsum[tid * 4 + 3]) * 0.25f;",
                                             "s_wsum[tid * 4 + 2] + s_wsum[tid * 4 + 3]);"),
             "FAIL out_mixed"),
            ("M13_LIVE_256T_FINISH_DOT_NO_QUARTER",
             lambda s: _mutate_fused_only(s, "const float v = finish_dot(tid) * 0.25f;",
                                             "const float v = finish_dot(tid);"),
             "FAIL out_mixed"),
            ("M14_LIVE_256T_OOB_PARTIALS_READ",
             lambda s: _mutate_fused_only(s, "if (r < rows) {", "if (r < R) {"),
             "AddressSanitizer"),
        ]

        for name, mutate, exp_substr in live_mutants:
            mutated = mutate(clean)
            self.assertNotEqual(mutated, clean, f"Live mutant {name} was a no-op!")
            mhdev, _ = preprocess_mode(mutated, MODES["HIP_DEVICE"])
            res = run_live_cpp20_256t_parity(mhdev)
            self.assertTrue(res, f"Live mutant {name} ESCAPED 256T ASan+UBSan oracle!")
            joined = "\n".join(f"{x.rule}: {x.detail}" for x in res)
            self.assertIn(exp_substr, joined, f"Live mutant {name} failed for wrong reason:\n{joined}")


if __name__ == "__main__":
    unittest.main()
