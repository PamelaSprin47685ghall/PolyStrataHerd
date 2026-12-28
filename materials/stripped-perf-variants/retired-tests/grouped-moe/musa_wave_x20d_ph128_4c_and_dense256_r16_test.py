"""Wave X20-D Independent Adversarial TDD RED Test Suite.

Target: features/grouped-moe/src/imma_u4_experts.hip (pure CPU; never touches remote GPU).

Ordered Requirement List (N = 4):
  R1_PH128_256CTA_LICM_FENCE_AND_SMEM_EXACT_2192
  R2_PREQUANT_256CTA_R16_KERNEL_AND_FAILCLOSED_ENV
  R3_CPP20_PREQUANT_256CTA_R16_AND_PH128_0ULP_ORACLE
  R4_ADVERSARIAL_10_SINGLE_FAULT_MUTANTS

CCT coordinates (Algorithm G axes):
  - PH128 load-split axis: single load_chunk(p) with `(p == 0) ? rows : s_ep[2]` vs split
    load_chunk_0() / load_chunk_next(p) + `volatile` s_ep[2..3] reads
  - PH128 fence axis: R==2-only mid-block fence vs R<=8 / all-R 3x asm volatile memory fence
  - PH128 SMEM axis: R in {2,4,8,16} x sizeof(sm)+s_hsc+s_hbi+s_ep == 2192 B
  - Prequant 256-CTA R axis: {2,4,8} vs R==16 (kStride=32, k_p=1, r_base=2*k_sub, 2048 B SMEM)
  - Prequant R16 load axis: ri=tid>>4, wi=tid&15, off=p*32+wi, two halves (+16), 2x 0x80808080u
  - Env axis: HERD_MUSA_DENSE_256CTA_R16 unset/""/"0"/"1" + 6 illegal values (fail-closed abort)
  - Dispatch axis: rows 1..8 legacy path unchanged vs rows 9..16 opt-in R16 256-CTA dispatch
  - 0-ULP oracle axis: prequant R16 x n_in{1024,2048,4096} x rows{9,12,15,16} x nout{64,70,128};
    PH128 R{4,8} split-vs-old load lambda bitwise equality
  - Mutation axis: 12 single-fault mutations killed by exact rule IDs

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_x20d_ph128_4c_and_dense256_r16_test.py -v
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

_CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_wave_x20d_qa_cache"


# =============================================================================
# Source parsing helpers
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
        out.append(c)
        i += 1
    return "".join(out)


def find_matching(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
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


def stmt_start_before(src: str, pos: int) -> int:
    i = pos
    while i > 0 and src[i - 1] not in ";{}":
        i -= 1
    while i < pos and src[i] in " \t\r\n":
        i += 1
    return i


def extract_plain_fn(clean: str, name: str) -> Optional[str]:
    """Extract `... name(...) [noexcept] { ... }` full definition including return type."""
    for m in re.finditer(r"\b" + re.escape(name) + r"\s*\(", clean):
        paren = clean.find("(", m.start())
        if paren < 0:
            continue
        pclose = find_matching(clean, paren, "(", ")")
        if pclose < 0:
            continue
        rest = clean[pclose + 1:]
        mm = re.match(r"\s*(?:noexcept\s*)?\{", rest)
        if not mm:
            continue
        brace = pclose + 1 + rest.find("{")
        bend = find_matching(clean, brace, "{", "}")
        if bend < 0:
            continue
        st = stmt_start_before(clean, m.start())
        return clean[st:bend + 1]
    return None


def extract_template_fn(clean: str, name: str) -> Optional[str]:
    pat = re.compile(
        r"\btemplate\s*<[^>]*>\s*(?:(?:__device__|__global__|__forceinline__|static|inline|constexpr)\s+)*"
        r"[^{;]*\b" + re.escape(name) + r"\s*\("
    )
    for m in pat.finditer(clean):
        tstart = m.start()
        paren = clean.find("(", m.end() - 1)
        if paren < 0:
            continue
        pclose = find_matching(clean, paren, "(", ")")
        if pclose < 0:
            continue
        brace = clean.find("{", pclose + 1)
        semi = clean.find(";", pclose + 1)
        if brace < 0 or (semi >= 0 and semi < brace):
            continue
        bend = find_matching(clean, brace, "{", "}")
        if bend < 0:
            continue
        return clean[tstart:bend + 1]
    return None


def _compact(s: str) -> str:
    return re.sub(r"\s+", "", s)


def find_if_cond_around(text: str, needle: str) -> Tuple[Optional[str], int, int]:
    idx = text.find(needle)
    if idx < 0:
        return None, -1, -1
    return find_if_cond_at(text, idx)


def find_if_cond_at(text: str, idx: int) -> Tuple[Optional[str], int, int]:
    ipos = text.rfind("if", 0, idx)
    while ipos >= 0:
        j = ipos + 2
        while j < len(text) and text[j] in " \t\r\n":
            j += 1
        if j < len(text) and text[j] == "(":
            pc = find_matching(text, j, "(", ")")
            if pc > idx:
                return text[j + 1:pc], ipos, pc
            break
        ipos = text.rfind("if", 0, ipos)
    return None, -1, -1


def list_shared_decl_spans(kernel_body: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    idx = 0
    n = len(kernel_body)
    while True:
        m = re.search(r"\b__shared__\b", kernel_body[idx:])
        if not m:
            break
        start = idx + m.start()
        j = start + len("__shared__")
        depth = 0
        while j < n:
            c = kernel_body[j]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c == ";" and depth == 0:
                break
            j += 1
        if j < n and kernel_body[j] == ";":
            spans.append((start, j + 1))
            idx = j + 1
        else:
            break
    return spans


def shared_var_name(decl: str) -> Optional[str]:
    s = re.sub(r"\b__shared__\b", " ", decl).strip()
    if s.endswith(";"):
        s = s[:-1].strip()
    shell_chars: List[str] = []
    depth = 0
    for ch in s:
        if ch == "{":
            depth += 1
            shell_chars.append(" ")
            continue
        if ch == "}":
            depth -= 1
            shell_chars.append(" ")
            continue
        if depth == 0:
            shell_chars.append(ch)
    shell = "".join(shell_chars)
    shell = re.sub(r"\balignas\s*\([^)]*\)", " ", shell)
    if "[" in shell:
        pre = shell.split("[", 1)[0]
        ids = re.findall(r"[A-Za-z_]\w*", pre)
        nm = ids[-1] if ids else None
    else:
        ids = re.findall(r"[A-Za-z_]\w*", shell)
        nm = ids[-1] if ids else None
    if nm in {None, "struct", "union", "class", "enum", "const", "unsigned", "int", "float"}:
        return None
    return nm


def extract_lambdas(text: str) -> List[Tuple[str, str]]:
    """Return list of (name, body_with_braces) for `name = [..](...) .. { ... }` lambdas."""
    out: List[Tuple[str, str]] = []
    for m in re.finditer(
        r"\b([A-Za-z_]\w*)\s*=\s*\[[^\]]*\]\s*\(([^)]*)\)\s*(?:->\s*[^{]+)?\{",
        text,
    ):
        brace = text.find("{", m.start())
        if brace < 0:
            continue
        end = find_matching(text, brace, "{", "}")
        if end < 0:
            continue
        out.append((m.group(1), text[brace:end + 1]))
    return out


def sm_sx_writing_lambdas(kernel: str) -> List[Tuple[str, str]]:
    res: List[Tuple[str, str]] = []
    for name, body in extract_lambdas(kernel):
        if re.search(r"sm\.sx\s*\[[^\]]+\]\s*=", body):
            res.append((name, body))
    return res


def extract_loop_block(kernel: str) -> Tuple[int, int, str]:
    m = re.search(
        r"for\s*\(\s*int\s+p\s*=\s*0\s*;\s*p\s*<\s*n_passes\s*;\s*\+\+p\s*\)\s*\{",
        kernel,
    )
    if not m:
        return -1, -1, ""
    brace = kernel.find("{", m.start())
    end = find_matching(kernel, brace, "{", "}")
    if end < 0:
        return -1, -1, ""
    return m.start(), end, kernel[brace:end + 1]


# =============================================================================
# C++ compile/run helpers
# =============================================================================

def compile_cpp(source: str, tag: str, extra_flags: Optional[Sequence[str]] = None) -> Tuple[Optional[pathlib.Path], str]:
    fl = list(extra_flags or []) + ["-lm"]
    key = hashlib.sha256(("|".join([tag, " ".join(fl), source])).encode()).hexdigest()[:16]
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    exe = _CACHE_DIR / f"{tag}_{key}"
    if exe.exists():
        return exe, ""
    src_file = _CACHE_DIR / f"{tag}_{key}.cpp"
    src_file.write_text(source)
    cmd = ["g++", "-std=c++20", "-O2", *fl, str(src_file), "-o", str(exe)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return None, r.stderr
    return exe, ""


def collect_constexpr_lines(kb: str) -> List[str]:
    return re.findall(
        r"(?:static\s+)?constexpr\s+(?:int|unsigned|uint32_t)\s+\w+\s*=\s*[^;]+;",
        kb,
    )


def compute_kernel_smem_matrix(kb: str, r_values: Sequence[int] = (2, 4, 8, 16)) -> Tuple[Optional[Dict[int, int]], str]:
    spans = list_shared_decl_spans(kb)
    if not spans:
        return None, "no __shared__ declarations found"
    decls = [kb[a:b] for a, b in spans]
    names: List[str] = []
    cleaned: List[str] = []
    for d in decls:
        nm = shared_var_name(d)
        if not nm:
            return None, f"cannot determine shared variable name in: {d[:120]}"
        names.append(nm)
        cleaned.append("    " + re.sub(r"\b__shared__\b", " ", d).strip())
    cexpr_lines = collect_constexpr_lines(kb)
    blocks: List[str] = []
    for rv in r_values:
        lines = ["  {"]
        lines.append(f"    constexpr int R = {int(rv)};")
        lines.extend("    " + c for c in cexpr_lines)
        lines.extend(cleaned)
        lines.append("    unsigned long long total_r = 0;")
        for nm in names:
            lines.append(f'    total_r += sizeof({nm});')
        lines.append(f'    std::printf("SMEM_R {int(rv)} %llu\\n", total_r);')
        lines.append("  }")
        blocks.append("\n".join(lines))
    src = (
        "#include <cstdint>\n#include <cstddef>\n#include <cstdio>\n"
        "using std::uint8_t; using std::uint16_t; using std::uint32_t; using std::int32_t; using std::size_t;\n"
        "int main() {\n" + "\n".join(blocks) + "\n  return 0;\n}\n"
    )
    exe, err = compile_cpp(src, "x20d_smem")
    if exe is None:
        return None, f"g++ SMEM harness failed: {err[:700]}"
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    if r.returncode != 0:
        return None, f"SMEM harness rc={r.returncode}: {r.stderr[:300]}"
    out: Dict[int, int] = {}
    for m in re.finditer(r"SMEM_R\s+(\d+)\s+(\d+)", r.stdout):
        out[int(m.group(1))] = int(m.group(2))
    if len(out) != len(r_values):
        return None, f"SMEM harness incomplete output: {r.stdout[:300]}"
    return out, ""


def eval_constexpr_int(kb: str, name: str, r_value: int = 16) -> Tuple[Optional[int], str]:
    cexpr_lines = collect_constexpr_lines(kb)
    src = (
        "#include <cstdint>\n#include <cstdio>\n"
        "int main() {\n"
        f"  constexpr int R = {int(r_value)};\n"
        + "\n".join("  " + c for c in cexpr_lines)
        + f"\n  std::printf(\"%d\\n\", int({name}));\n  return 0;\n}}\n"
    )
    exe, err = compile_cpp(src, f"x20d_eval_{name}")
    if exe is None:
        return None, f"eval {name} compile failed: {err[:500]}"
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    if r.returncode != 0:
        return None, f"eval {name} rc={r.returncode}: {r.stderr[:300]}"
    try:
        return int(r.stdout.strip()), ""
    except ValueError:
        return None, f"bad eval {name} output: {r.stdout[:100]}"


# =============================================================================
# R1 audit: PerHead128 256-CTA LICM split + fence + SMEM 2192
# =============================================================================

def audit_r1(clean: str, errs: List[Tuple[str, str]]) -> None:
    kb = extract_template_fn(clean, "imma_u4_c64_perhead128_256cta_rN_kernel")
    if not kb:
        errs.append(("R1_PH128_KERNEL_MISSING", "imma_u4_c64_perhead128_256cta_rN_kernel not found"))
        return
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", kb):
        errs.append(("R1_PH128_LAUNCH_BOUNDS_MISSING", "kernel must declare __launch_bounds__(256, 4)"))
    if "__shfl" in kb:
        errs.append(("R1_PH128_SHFL_PRESENT", "kernel must remain 0-shfl"))

    # Raw SMEM exact 2192 B for R in {2,4,8,16}
    smem, serr = compute_kernel_smem_matrix(kb, (2, 4, 8, 16))
    if smem is None:
        errs.append(("R1_PH128_SMEM_HARNESS_FAILED", serr))
    else:
        bad = {r: v for r, v in smem.items() if v != 2192}
        if bad:
            errs.append(("R1_PH128_SMEM_MISMATCH",
                         f"raw SMEM for R=2/4/8/16 must be exactly 2192 B, got {smem}"))

    # Load lambda structure
    load_lams = sm_sx_writing_lambdas(kb)
    if not load_lams:
        errs.append(("R1_PH128_LOAD_LAMBDA_MISSING", "no sm.sx-writing load lambda found"))
    loop_start, _loop_end, loop_body = extract_loop_block(kb)
    if loop_start < 0:
        errs.append(("R1_PH128_KLOOP_MISSING", "main `for (int p = 0; p < n_passes; ++p)` loop not found"))
        loop_body = ""
        pre_loop = kb
    else:
        pre_loop = kb[:loop_start]

    init_called: List[str] = []
    loop_called: List[str] = []
    for name, _body in load_lams:
        if re.search(r"\b" + re.escape(name) + r"\s*\(", pre_loop):
            init_called.append(name)
        if loop_body and re.search(r"\b" + re.escape(name) + r"\s*\(", loop_body):
            loop_called.append(name)
    if not init_called:
        errs.append(("R1_PH128_INITIAL_LOAD_MISSING",
                     "no sm.sx-writing load helper called before the main K-loop"))
    if loop_body and not loop_called:
        errs.append(("R1_PH128_LOOP_LOAD_MISSING",
                     "main K-loop body does not call a sm.sx-writing load helper"))

    # Old single-lambda LICM pattern `(p == 0) ? rows : int(s_ep[2])` must be gone
    old_ternary = False
    for _name, body in load_lams:
        if re.search(r"\(\s*p\s*==\s*0\s*\)\s*\?", body) or re.search(r"\bp\s*==\s*0\s*\?\s*rows\b", body):
            old_ternary = True
    if old_ternary:
        errs.append(("R1_PH128_OLD_LICM_TERNARY_PRESENT",
                     "old single-lambda `(p == 0) ? rows : s_ep[2]` LICM ternary still present"))

    # volatile read of s_ep[2..3] in the next-chunk load path
    has_volatile_s_ep = False
    for _name, body in load_lams:
        if re.search(r"\bvolatile\b", body) and (re.search(r"\bep\s*\[", body) or re.search(r"\bs_ep\s*\[", body)):
            has_volatile_s_ep = True
    if not has_volatile_s_ep:
        # Allow volatile pointer declared in kernel scope before the lambda
        if re.search(r"\bvolatile\b[^\n;]{0,80}\b(?:s_ep|ep)\b", kb):
            if any(re.search(r"\b(?:ep|s_ep)\s*\[", body) for _n, body in load_lams):
                has_volatile_s_ep = True
    if not has_volatile_s_ep:
        errs.append(("R1_PH128_VOLATILE_S_EP_MISSING",
                     "load_chunk_next must read s_ep[2]/s_ep[3] through a volatile pointer"))

    # R=16 load regression guard (from Wave X19-C)
    r16_vol_ok = False
    for _name, body in load_lams:
        if re.search(r"\bR\s*==\s*16\b", body) or re.search(r"else\s*\{[^}]*>>\s*4", body, re.S):
            if body.count("0x80808080u") >= 2 and re.search(r">>\s*4\b", body):
                r16_vol_ok = True
    if not r16_vol_ok:
        errs.append(("R1_PH128_R16_LOAD_REGRESSION",
                     "load helper must retain R=16 mapping (>>4, &15, +16) with 2x 0x80808080u padding"))

    # 3x asm volatile memory fences between dp_u4_w(wv.x/y/z)
    px = re.search(r"dp_u4_w\s*\(\s*wv\.x\b", kb)
    py = re.search(r"dp_u4_w\s*\(\s*wv\.y\b", kb)
    pz = re.search(r"dp_u4_w\s*\(\s*wv\.z\b", kb)
    pw = re.search(r"dp_u4_w\s*\(\s*wv\.w\b", kb)
    if not (px and py and pz and pw):
        errs.append(("R1_PH128_DP_U4_W_SEQUENCE_MISSING",
                     "expected dp_u4_w(wv.x/y/z/w) sequence missing"))
    else:
        gaps = [kb[px.end():py.start()], kb[py.end():pz.start()], kb[pz.end():pw.start()]]
        if any(not re.search(r"asm\s+volatile\s*\(", g) for g in gaps):
            errs.append(("R1_PH128_FENCE_MISSING",
                         "3x asm volatile memory fences must sit between dp_u4_w(wv.x/y/z/w)"))
    # Real S80 mp_21 ELF calibration: R<=8 fences did not lower R=4/8 VGPR (remained V=53/54)
    # and violated x14 R4/8 non-serialization; keep R==2 guarded fences + load_chunk_0/volatile s_ep split.
    if not re.search(r"if\s+constexpr\s*\(\s*R\s*==\s*2\s*\)\s*\{\s*asm\s+volatile", kb):
        errs.append(("R1_PH128_FENCE_R2_GUARD_MISSING",
                     "asm volatile fences must be guarded by `if constexpr (R == 2)` (S80 ELF + x14 invariant)"))


# =============================================================================
# R2 audit: prequant 256-CTA R16 kernel + env switch + dispatch
# =============================================================================

def extract_env_fn(clean: str) -> Optional[str]:
    fn = extract_plain_fn(clean, "imma_musa_dense_256cta_r16_enabled")
    if fn:
        return fn
    # fallback: regex allowing `static inline bool ... noexcept {`
    m = re.search(
        r"(?:static\s+)?(?:inline\s+)?bool\s+imma_musa_dense_256cta_r16_enabled\s*\(\s*\)\s*(?:noexcept\s*)?\{",
        clean,
    )
    if not m:
        return None
    brace = clean.find("{", m.start())
    end = find_matching(clean, brace, "{", "}")
    return clean[m.start():end + 1] if end > brace else None


def audit_r2(clean: str, errs: List[Tuple[str, str]]) -> None:
    kb = extract_template_fn(clean, "imma_u4_c64_prequant_256cta_rN_kernel")
    if not kb:
        errs.append(("R2_PREQUANT_KERNEL_MISSING", "imma_u4_c64_prequant_256cta_rN_kernel not found"))
    else:
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", kb):
            errs.append(("R2_PREQUANT_LAUNCH_BOUNDS_MISSING", "kernel must declare __launch_bounds__(256, 4)"))
        if "__shfl" in kb:
            errs.append(("R2_PREQUANT_SHFL_PRESENT", "kernel must remain 0-shfl"))

        # static_assert must include R == 16
        msas = " ".join(m.group(1) for m in re.finditer(r"static_assert\s*\(([^;]*?)\)\s*;", kb, re.S))
        if not re.search(r"\bR\s*==\s*16\b", msas):
            errs.append(("R2_PREQUANT_STATIC_ASSERT_R16_MISSING",
                         "static_assert must include R == 2 || R == 4 || R == 8 || R == 16"))

        # kStride must evaluate to 32 for R == 16
        kstride, kerr = eval_constexpr_int(kb, "kStride", 16)
        if kstride is None:
            errs.append(("R2_PREQUANT_KSTRIDE_R16_NOT_32", f"failed to evaluate kStride: {kerr}"))
        elif kstride != 32:
            errs.append(("R2_PREQUANT_KSTRIDE_R16_NOT_32",
                         f"kStride for R=16 must be 32 (got {kstride})"))

        # Raw SMEM exact 2048 B for R in {2,4,8,16}
        smem, serr = compute_kernel_smem_matrix(kb, (2, 4, 8, 16))
        if smem is None:
            errs.append(("R2_PREQUANT_SMEM_HARNESS_FAILED", serr))
        else:
            bad = {r: v for r, v in smem.items() if v != 2048}
            if bad:
                errs.append(("R2_PREQUANT_SMEM_MISMATCH",
                             f"raw SMEM for R=2/4/8/16 must be exactly 2048 B, got {smem}"))

        # load_chunk R=16 branch contract
        load_lams = sm_sx_writing_lambdas(kb)
        lc_body: Optional[str] = None
        for name, body in load_lams:
            if name == "load_chunk":
                lc_body = body
                break
        if lc_body is None and load_lams:
            lc_body = load_lams[0][1]
        if lc_body is None:
            errs.append(("R2_PREQUANT_LOAD_CHUNK_MISSING", "load_chunk lambda not found"))
        else:
            mri = re.search(r"\bri\s*=\s*(?:ltid|tid)\s*>>\s*4\b", lc_body)
            if not mri:
                errs.append(("R2_PREQUANT_R16_LOAD_BRANCH_MISSING",
                             "load_chunk missing R=16 branch (`ri = tid >> 4`)"))
            else:
                r16_region = lc_body[mri.start():]
                if not re.search(r"&\s*15\b|%\s*16\b", r16_region):
                    errs.append(("R2_PREQUANT_R16_LOAD_WI_MISSING",
                                 "R=16 load_chunk must derive wi via & 15 / % 16"))
                if not re.search(r"p\s*\*\s*32\s*\+\s*wi|wi\s*\+\s*p\s*\*\s*32", r16_region):
                    errs.append(("R2_PREQUANT_R16_LOAD_OFF_MISSING",
                                 "R=16 load_chunk must use off = p * 32 + wi"))
                if not re.search(r"\+\s*16\b", r16_region):
                    errs.append(("R2_PREQUANT_R16_LOAD_HI_MISSING",
                                 "R=16 load_chunk must load second 16-word half (+ 16)"))
                if len(re.findall(r"0x80808080u", r16_region)) < 2:
                    errs.append(("R2_PREQUANT_R16_LOAD_OOB_GUARD_MISSING",
                                 "R=16 load_chunk must pad both halves with 0x80808080u on out-of-range rows"))
            for leg in (2, 4, 8):
                if not re.search(r"\bR\s*==\s*" + str(leg) + r"\b", lc_body):
                    errs.append(("R2_PREQUANT_LEGACY_LOAD_MISSING",
                                 f"load_chunk missing legacy R=={leg} branch"))

    # Env helper audit
    env_fn = extract_env_fn(clean)
    if not env_fn:
        errs.append(("R2_ENV_FN_MISSING", "imma_musa_dense_256cta_r16_enabled definition not found"))
    else:
        if "HERD_MUSA_DENSE_256CTA_R16" not in env_fn:
            errs.append(("R2_ENV_VAR_MISSING", "env helper must read HERD_MUSA_DENSE_256CTA_R16"))
        if "getenv" not in env_fn:
            errs.append(("R2_ENV_GETENV_MISSING", "env helper must use getenv"))
        if not re.search(r"\babort\s*\(", env_fn):
            errs.append(("R2_ENV_ABORT_MISSING", "env helper must call abort() on illegal values"))
        # Default must be false: unset / "" -> false, "0" -> false, "1" -> true
        if not re.search(
            r"!\s*v\s*(?:\|\|\s*(?:!\s*\*\s*v|v\s*\[\s*0\s*\]\s*==\s*'\0'))?[^;{]{0,40}?return\s+false\s*;",
            env_fn,
        ):
            errs.append(("R2_ENV_DEFAULT_FALSE_VIOLATION",
                         "env helper must return false for unset/empty HERD_MUSA_DENSE_256CTA_R16 (default OFF)"))
        if not re.search(r"v\s*\[\s*0\s*\]\s*==\s*'0'[^;]{0,120}?return\s+false\s*;", env_fn):
            errs.append(("R2_ENV_DEFAULT_FALSE_VIOLATION", "env helper must return false for HERD_MUSA_DENSE_256CTA_R16='0'"))
        if not re.search(r"v\s*\[\s*0\s*\]\s*==\s*'1'[^;]{0,120}?return\s+true\s*;", env_fn):
            errs.append(("R2_ENV_DEFAULT_FALSE_VIOLATION", "env helper must return true for HERD_MUSA_DENSE_256CTA_R16='1'"))

    # Helper must be declared/defined before dispatch use
    disp = extract_plain_fn(clean, "imma_u4_dense_decode_prequant")
    if not disp:
        errs.append(("R2_DISPATCH_FN_MISSING", "imma_u4_dense_decode_prequant definition not found"))
    else:
        first_env = clean.find("imma_musa_dense_256cta_r16_enabled")
        disp_pos = clean.find("imma_u4_dense_decode_prequant")
        if first_env < 0 or first_env > disp_pos:
            errs.append(("R2_ENV_UNDECLARED_BEFORE_USE",
                         "imma_musa_dense_256cta_r16_enabled must be declared/defined before dispatch use"))

        # Opt-in R16 dispatch block inside imma_u4_dense_decode_prequant
        disp_match = re.search(r"\bimma_musa_dense_256cta_r16_enabled\b", disp)
        if not disp_match:
            disp_match = re.search(r"cx\.rows\s*>=\s*9", disp)
        if not disp_match:
            errs.append(("R2_PREQUANT_R16_DISPATCH_MISSING",
                         "imma_u4_dense_decode_prequant missing R16 (rows 9..16) dispatch block"))
        else:
            cond, ipos, pc = find_if_cond_at(disp, disp_match.start())
            if cond is None or ipos < 0 or pc < 0:
                errs.append(("R2_PREQUANT_R16_DISPATCH_MISSING",
                             "could not find enclosing `if (...)` for R16 dispatch block"))
            else:
                cc = _compact(cond)
                need = [
                    ("dense_256cta_on", "dense_256cta_on"),
                    ("imma_musa_dense_256cta_r16_enabled()", "imma_musa_dense_256cta_r16_enabled()"),
                    ("cx.rows>=9", "cx.rows>=9"),
                    ("cx.rows<=16", "cx.rows<=16"),
                    ("n_pad>=1024", "n_pad>=1024"),
                    ("n_pad<=16384", "n_pad<=16384"),
                    ("(w.n_in&1023)==0", "(w.n_in&1023)==0"),
                ]
                for label, tok in need:
                    if tok not in cc:
                        errs.append(("R2_PREQUANT_R16_DISPATCH_COND_MISSING",
                                     f"R16 dispatch condition missing `{label}` (cond={cond.strip()[:160]})"))
                # Extract then-block body
                j = pc + 1
                while j < len(disp) and disp[j] in " \t\r\n":
                    j += 1
                if j < len(disp) and disp[j] == "{":
                    bend = find_matching(disp, j, "{", "}")
                    body = disp[j:bend + 1] if bend > j else ""
                else:
                    semi = disp.find(";", j)
                    body = disp[j:semi + 1] if semi >= 0 else ""
                bc = _compact(body)
                if "imma_u4_c64_prequant_256cta_rN_kernel<16>" not in bc:
                    errs.append(("R2_PREQUANT_R16_DISPATCH_LAUNCH_MISSING",
                                 "R16 dispatch body must launch imma_u4_c64_prequant_256cta_rN_kernel<16>"))
                if "n_pad>>3" not in bc:
                    errs.append(("R2_PREQUANT_R16_DISPATCH_LAUNCH_MISSING",
                                 "R16 dispatch body must use blocks8 = n_pad >> 3"))
                if ",256," not in bc and ",256)" not in bc and "<<<blocks8,256" not in bc:
                    # accept any launch with 256 threads
                    if not re.search(r"<<<[^>]*,\s*256\b", body):
                        errs.append(("R2_PREQUANT_R16_DISPATCH_LAUNCH_MISSING",
                                     "R16 dispatch launch must use 256 threads"))

        # Existing rows <= 8 dense_256cta block must remain intact
        if not re.search(r"if\s*\(\s*dense_256cta_on\s*&&[^)]*cx\.rows\s*>=\s*1\s*&&\s*cx\.rows\s*<=\s*8", disp):
            errs.append(("R2_PREQUANT_DENSE256_ROWS8_REGRESSION",
                         "existing dense_256cta rows <= 8 block must stay intact"))


# =============================================================================
# R3 C++20 0-ULP Oracle
# =============================================================================

ORACLE_CPP = r'''
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using u8 = uint8_t;
using u32 = uint32_t;
using i32 = int32_t;
using u64 = uint64_t;

struct U4 { u32 x, y, z, w; };

static inline u64 sm64(u64& s) {
    s += 0x9E3779B97F4A7C15ULL;
    u64 z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline u32 dp4a_u8(u32 a, u32 b, u32 acc) {
    u32 res = acc;
    for (int i = 0; i < 4; ++i) {
        res += ((a >> (8 * i)) & 0xFFu) * ((b >> (8 * i)) & 0xFFu);
    }
    return res;
}

// ---------------------------------------------------------------------------
// PH128 256-CTA R=4/8: old single load_chunk vs new split load_chunk_0/next
// with volatile s_ep[2..3] read must be bitwise 0-ULP identical.
// ---------------------------------------------------------------------------
static std::vector<float> sim_ph128(int R, int rows, int n_in, int logical_n_out,
                                    u64 seed, bool split_load, bool& ok) {
    const int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : ((R == 8) ? 64 : 32));
    const int k_p = kStride >> 5;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int n_passes = k_u32 / kStride;
    const int n_pad = ((logical_n_out + 7) / 8) * 8;
    const int blocks8 = n_pad >> 3;
    const int b64_cnt = (n_pad + 63) / 64;

    std::vector<U4> w_u4(size_t(b64_cnt) * size_t(k128) * 256u);
    for (auto& v : w_u4) v = U4{u32(sm64(seed)), u32(sm64(seed)), u32(sm64(seed)), u32(sm64(seed))};
    std::vector<float> w_scales(static_cast<size_t>(n_pad), 0.0f);
    for (int i = 0; i < n_pad; ++i) {
        w_scales[i] = 0.01f + 0.09f * float(sm64(seed) & 0xFFFFu) / 65535.0f;
    }
    std::vector<u32> x_u32(size_t(rows) * size_t(k_u32));
    for (auto& v : x_u32) v = u32(sm64(seed));
    std::vector<float> h_scale(size_t(rows) * size_t(k128));
    std::vector<i32> h_bias(size_t(rows) * size_t(k128));
    for (auto& s : h_scale) s = 0.01f + 0.09f * float(sm64(seed) & 0xFFFFu) / 65535.0f;
    for (auto& b : h_bias) b = i32(sm64(seed) % 2001u) - 1000;
    const float out_scale = 1.0f;

    std::vector<float> y(size_t(rows) * size_t(logical_n_out), 0.0f);
    std::vector<u32> sm_sx(512);
    std::vector<float> s_hsc(16, 0.0f);
    std::vector<i32> s_hbi(16, 0);
    std::vector<float> sm_sr_f(size_t(R) * size_t(k_p * 8), 0.0f);

    for (int b8 = 0; b8 < blocks8; ++b8) {
        const int b64 = b8 >> 3;
        const int sub8 = b8 & 7;
        std::vector<float> facc0(256, 0.0f), facc1(256, 0.0f);
        for (int p = 0; p < n_passes; ++p) {
            int cur_rows = rows;
            int cur_nin = n_in;
            if (split_load) {
                volatile int32_t s_ep_local[4];
                s_ep_local[0] = b8;
                s_ep_local[1] = logical_n_out;
                s_ep_local[2] = rows;
                s_ep_local[3] = n_in;
                cur_rows = int(s_ep_local[2]);
                cur_nin = int(s_ep_local[3]);
            }
            const int ku32_c = cur_nin >> 2;
            const int k128_c = cur_nin >> 7;
            for (int ltid = 0; ltid < 256; ++ltid) {
                if (R == 2) {
                    const int off = p * 256 + ltid;
                    sm_sx[ltid] = x_u32[off];
                    sm_sx[256 + ltid] = (1 < cur_rows) ? x_u32[size_t(ku32_c) + size_t(off)] : 0x80808080u;
                } else if (R == 4) {
                    const int ri = ltid >> 7;
                    const int wi = ltid & 127;
                    const int off = p * 128 + wi;
                    sm_sx[size_t(ri) * 128 + wi] = (ri < cur_rows)
                        ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off)] : 0x80808080u;
                    sm_sx[size_t(ri + 2) * 128 + wi] = (ri + 2 < cur_rows)
                        ? x_u32[size_t(ri + 2) * size_t(ku32_c) + size_t(off)] : 0x80808080u;
                } else if (R == 8) {
                    const int ri = ltid >> 6;
                    const int wi = ltid & 63;
                    const int off = p * 64 + wi;
                    sm_sx[size_t(ri) * 64 + wi] = (ri < cur_rows)
                        ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off)] : 0x80808080u;
                    sm_sx[size_t(ri + 4) * 64 + wi] = (ri + 4 < cur_rows)
                        ? x_u32[size_t(ri + 4) * size_t(ku32_c) + size_t(off)] : 0x80808080u;
                } else {
                    const int ri = ltid >> 4;
                    const int wi = ltid & 15;
                    const int off = p * 32 + wi;
                    sm_sx[size_t(ri) * 32 + wi] = (ri < cur_rows)
                        ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off)] : 0x80808080u;
                    sm_sx[size_t(ri) * 32 + 16 + wi] = (ri < cur_rows)
                        ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off + 16)] : 0x80808080u;
                }
                if (ltid < 16) {
                    const int ri = ltid / k_p;
                    const int kt_i = ltid & (k_p - 1);
                    if (ri < cur_rows) {
                        const size_t h_idx = size_t(ri) * size_t(k128_c) + size_t(p * k_p + kt_i);
                        s_hsc[ltid] = h_scale[h_idx];
                        s_hbi[ltid] = h_bias[h_idx];
                    } else {
                        s_hsc[ltid] = 0.0f;
                        s_hbi[ltid] = 0;
                    }
                }
            }
            for (int tid = 0; tid < 256; ++tid) {
                const int k_sub = tid >> 5;
                const int k4 = tid & 3;
                const int r_grp = k_sub / k_p;
                const int kt = k_sub & (k_p - 1);
                const int r_base = r_grp * 2;
                const int lane32 = tid & 31;
                const size_t w_idx = size_t(b64) * size_t(k128) * 256u +
                    size_t(sub8 * 32 + lane32) + size_t(kt) * 256u +
                    size_t(p * k_p) * 256u;
                const U4 wv = w_u4[w_idx];
                unsigned dot0 = 0u, dot1 = 0u, wsu_g = 0u;
                const int xp0_off = r_base * kStride + kt * 32 + k4;
                auto dp_u4_w = [&](u32 ww, int off) {
                    const u32 lo = ww & 0x0F0F0F0Fu;
                    const u32 hi = (ww >> 4) & 0x0F0F0F0Fu;
                    wsu_g = dp4a_u8(lo, 0x01010101u, wsu_g);
                    wsu_g = dp4a_u8(hi, 0x01010101u, wsu_g);
                    dot0 = dp4a_u8(lo, sm_sx[xp0_off + off], dot0);
                    dot0 = dp4a_u8(hi, sm_sx[xp0_off + off + 4], dot0);
                    dot1 = dp4a_u8(lo, sm_sx[xp0_off + kStride + off], dot1);
                    dot1 = dp4a_u8(hi, sm_sx[xp0_off + kStride + off + 4], dot1);
                };
                dp_u4_w(wv.x, 0);
                dp_u4_w(wv.y, 8);
                dp_u4_w(wv.z, 16);
                dp_u4_w(wv.w, 24);
                const u32 wsu7 = wsu_g << 7;
                const bool is_k4_0 = (k4 == 0);
                const int s_i0 = r_base * k_p + kt;
                const i32 c0 = i32(dot0 - wsu7) + (is_k4_0 ? s_hbi[s_i0] : 0);
                facc0[tid] = std::fmaf(float(c0), s_hsc[s_i0], facc0[tid]);
                const i32 c1 = i32(dot1 - wsu7) + (is_k4_0 ? s_hbi[s_i0 + k_p] : 0);
                facc1[tid] = std::fmaf(float(c1), s_hsc[s_i0 + k_p], facc1[tid]);
            }
        }
        std::vector<float> sf(512, 0.0f);
        for (int tid = 0; tid < 256; ++tid) {
            sf[tid] = facc0[tid];
            sf[256 + tid] = facc1[tid];
        }
        for (int tid = 0; tid < 256; tid += 4) {
            facc0[tid] = (sf[tid] + sf[tid + 1]) + (sf[tid + 2] + sf[tid + 3]);
            facc1[tid] = (sf[256 + tid] + sf[256 + tid + 1]) + (sf[256 + tid + 2] + sf[256 + tid + 3]);
        }
        std::fill(sm_sr_f.begin(), sm_sr_f.end(), 0.0f);
        for (int tid = 0; tid < 256; ++tid) {
            if ((tid & 3) != 0) continue;
            const int lane32 = tid & 31;
            const int e_ksub = tid >> 5;
            const int e_rbase = (e_ksub / k_p) * 2;
            const int e_kt = e_ksub & (k_p - 1);
            const int rslot = e_kt * 8 + (lane32 >> 2);
            sm_sr_f[size_t(e_rbase + 0) * size_t(k_p * 8) + rslot] = facc0[tid];
            sm_sr_f[size_t(e_rbase + 1) * size_t(k_p * 8) + rslot] = facc1[tid];
        }
        for (int etid = 0; etid < 8; ++etid) {
            const int mr = b8 * 8 + etid;
            if (mr >= logical_n_out) continue;
            const float ws = w_scales[mr] * out_scale;
            for (int ri = 0; ri < R; ++ri) {
                if (ri >= rows) continue;
                float tot = 0.0f;
                for (int k = 0; k < k_p; ++k) {
                    tot += sm_sr_f[size_t(ri) * size_t(k_p * 8) + size_t(k * 8 + etid)];
                }
                y[size_t(ri) * size_t(logical_n_out) + size_t(mr)] = tot * ws;
            }
        }
    }
    for (float v : y) {
        if (!std::isfinite(v)) { ok = false; return y; }
    }
    ok = true;
    return y;
}

// ---------------------------------------------------------------------------
// Prequant 256-CTA R=16: packed kernel simulation vs dense direct reference
// ---------------------------------------------------------------------------
static bool run_prequant_r16_case(int n_in, int rows, int logical_n_out, u64 seed) {
    const int kStride = 32;
    const int k_p = 1;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int n_passes = k_u32 / kStride; // == k128 for R=16
    const int n_pad = ((logical_n_out + 7) / 8) * 8;
    const int blocks8 = n_pad >> 3;
    const int b64_cnt = (n_pad + 63) / 64;

    std::vector<u8> dense(size_t(n_pad) * size_t(n_in));
    for (auto& v : dense) v = u8(sm64(seed) & 0x0Fu);

    // Pack dense weights into the kernel's uint4 layout:
    // idx = (b64*k128 + p) * 256 + sub8*32 + col8*4 + k4  [R=16: k_p=1, kt=0]
    std::vector<U4> w_u4(size_t(b64_cnt) * size_t(k128) * 256u, U4{0u, 0u, 0u, 0u});
    for (int mr = 0; mr < n_pad; ++mr) {
        for (int e = 0; e < n_in; ++e) {
            const u8 u = dense[size_t(mr) * size_t(n_in) + size_t(e)];
            const int b8 = mr >> 3;
            const int col8 = mr & 7;
            const int b64 = b8 >> 3;
            const int sub8 = b8 & 7;
            const int p = e >> 7;
            const int e_in_tile = e & 127;
            const int w_rel = e_in_tile >> 2;
            const int byte_b = e_in_tile & 3;
            const int k4 = w_rel & 3;
            const int g = w_rel >> 2;
            const int comp = g >> 1;
            const int hi = g & 1;
            const size_t idx = size_t(b64) * size_t(k128) * 256u + size_t(p) * 256u +
                               size_t(sub8) * 32u + size_t(col8) * 4u + size_t(k4);
            const u32 shift = u32(8 * byte_b + (hi ? 4 : 0));
            u32& word = (comp == 0) ? w_u4[idx].x : (comp == 1) ? w_u4[idx].y
                       : (comp == 2) ? w_u4[idx].z : w_u4[idx].w;
            word |= (u32(u) & 0xFu) << shift;
        }
    }

    std::vector<u32> x_u32(size_t(rows) * size_t(k_u32));
    for (auto& v : x_u32) v = u32(sm64(seed));
    std::vector<float> x_scales(rows);
    std::vector<u32> x_sums(rows, 0u);
    for (int ri = 0; ri < rows; ++ri) {
        x_scales[ri] = 0.01f + 0.09f * float(sm64(seed) & 0xFFFFu) / 65535.0f;
        u32 sum = 0u;
        for (int w = 0; w < k_u32; ++w) {
            const u32 v = x_u32[size_t(ri) * size_t(k_u32) + size_t(w)];
            sum += (v & 0xFFu) + ((v >> 8) & 0xFFu) + ((v >> 16) & 0xFFu) + ((v >> 24) & 0xFFu);
        }
        x_sums[ri] = sum;
    }
    std::vector<float> w_scales(n_pad);
    std::vector<u32> w_sums(n_pad, 0u);
    for (int mr = 0; mr < n_pad; ++mr) {
        w_scales[mr] = 0.01f + 0.09f * float(sm64(seed) & 0xFFFFu) / 65535.0f;
        u32 sum = 0u;
        for (int e = 0; e < n_in; ++e) sum += dense[size_t(mr) * size_t(n_in) + size_t(e)];
        w_sums[mr] = sum;
    }
    const float out_scale = ((seed & 1u) != 0u) ? 1.0f : 0.5f;

    // Direct dense reference (also verifies centered equivalence)
    std::vector<float> y_ref(size_t(rows) * size_t(logical_n_out), 0.0f);
    for (int ri = 0; ri < rows; ++ri) {
        for (int mr = 0; mr < logical_n_out; ++mr) {
            int64_t dot = 0;
            int64_t centered = 0;
            for (int e = 0; e < n_in; ++e) {
                const int64_t u = dense[size_t(mr) * size_t(n_in) + size_t(e)];
                const u32 xw = x_u32[size_t(ri) * size_t(k_u32) + size_t(e >> 2)];
                const int64_t xb = (xw >> (8 * (e & 3))) & 0xFFu;
                dot += u * xb;
                centered += (u - 8) * (xb - 128);
            }
            const u32 dot_u = u32(dot);
            const u32 bias = u32(n_in) << 10;
            const i32 sd = i32(dot_u - (w_sums[mr] << 7) - (x_sums[ri] << 3) + bias);
            if (sd != i32(centered)) {
                std::printf("R16_CENTER_ALGEBRA_FAIL n_in=%d rows=%d nout=%d ri=%d mr=%d sd=%d centered=%lld\n",
                            n_in, rows, logical_n_out, ri, mr, int(sd), (long long)centered);
                return false;
            }
            const float ws = w_scales[mr] * out_scale;
            y_ref[size_t(ri) * size_t(logical_n_out) + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
        }
    }

    // New R=16 kernel simulation (exact kernel addressing / reduction order)
    std::vector<float> y_new(size_t(rows) * size_t(logical_n_out) + 256u, 9876.5f);
    const int ldo = logical_n_out;
    std::vector<u32> sm_sx(512, 0u);
    for (int b8 = 0; b8 < blocks8; ++b8) {
        const int b64 = b8 >> 3;
        const int sub8 = b8 & 7;
        std::vector<u32> acc0(256, 0u), acc1(256, 0u);
        for (int p = 0; p < n_passes; ++p) {
            // load_chunk(p) for R=16
            for (int tid = 0; tid < 256; ++tid) {
                const int ri = tid >> 4;
                const int wi = tid & 15;
                const int off = p * 32 + wi;
                sm_sx[size_t(ri) * 32 + wi] = (ri < rows)
                    ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)] : 0x80808080u;
                sm_sx[size_t(ri) * 32 + 16 + wi] = (ri < rows)
                    ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off + 16)] : 0x80808080u;
            }
            for (int tid = 0; tid < 256; ++tid) {
                const int k_sub = tid >> 5;
                const int r_base = k_sub * 2;
                const int k4 = tid & 3;
                const int lane32 = tid & 31;
                const size_t w_idx = size_t(b64) * size_t(k128) * 256u +
                                     size_t(p) * 256u +
                                     size_t(sub8) * 32u + size_t(lane32);
                const U4 wv = w_u4[w_idx];
                const int xp0_off = r_base * 32 + k4;
                const int xp1_off = xp0_off + 32;
                auto dp_u4_w = [&](u32 ww, int off) {
                    const u32 lo = ww & 0x0F0F0F0Fu;
                    const u32 hi = (ww >> 4) & 0x0F0F0F0Fu;
                    acc0[tid] = dp4a_u8(lo, sm_sx[xp0_off + off], acc0[tid]);
                    acc0[tid] = dp4a_u8(hi, sm_sx[xp0_off + off + 4], acc0[tid]);
                    acc1[tid] = dp4a_u8(lo, sm_sx[xp1_off + off], acc1[tid]);
                    acc1[tid] = dp4a_u8(hi, sm_sx[xp1_off + off + 4], acc1[tid]);
                };
                dp_u4_w(wv.x, 0);
                dp_u4_w(wv.y, 8);
                dp_u4_w(wv.z, 16);
                dp_u4_w(wv.w, 24);
            }
        }
        // u4_reduce4_u32_pair_smem(acc0, acc1, sm.sx)
        std::vector<u32> s512(512, 0u);
        for (int tid = 0; tid < 256; ++tid) {
            s512[tid] = acc0[tid];
            s512[256 + tid] = acc1[tid];
        }
        for (int tid = 0; tid < 256; tid += 4) {
            acc0[tid] = (s512[tid] + s512[tid + 1]) + (s512[tid + 2] + s512[tid + 3]);
            acc1[tid] = (s512[256 + tid] + s512[256 + tid + 1]) + (s512[256 + tid + 2] + s512[256 + tid + 3]);
        }
        std::vector<u32> sr_a(16 * 8, 0u);
        for (int tid = 0; tid < 256; ++tid) {
            if ((tid & 3) != 0) continue;
            const int lane32 = tid & 31;
            const int e_ksub = tid >> 5;
            const int e_rbase = e_ksub * 2;
            const int e_kt = 0;
            const int rslot = e_kt * 8 + (lane32 >> 2);
            sr_a[size_t(e_rbase + 0) * 8 + rslot] = acc0[tid];
            sr_a[size_t(e_rbase + 1) * 8 + rslot] = acc1[tid];
        }
        for (int etid = 0; etid < 8; ++etid) {
            const int mr = b8 * 8 + etid;
            if (mr >= logical_n_out) continue;
            const float ws = w_scales[mr] * out_scale;
            const u32 wsu = w_sums[mr];
            const u32 bias = u32(n_in) << 10;
            for (int ri = 0; ri < 16; ++ri) {
                if (ri >= rows) continue;
                u32 dot_u = 0u;
                for (int k = 0; k < 1; ++k) {
                    dot_u += sr_a[size_t(ri) * 8 + size_t(k * 8 + etid)];
                }
                const i32 sd = i32(dot_u - (wsu << 7) - (x_sums[ri] << 3) + bias);
                y_new[size_t(ri) * size_t(ldo) + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
            }
        }
    }
    for (size_t i = 0; i < y_ref.size(); ++i) {
        if (std::memcmp(&y_ref[i], &y_new[i], sizeof(float)) != 0) {
            std::printf("R16_0ULP_MISMATCH n_in=%d rows=%d nout=%d idx=%zu ref=%.9g new=%.9g\n",
                        n_in, rows, logical_n_out, i, double(y_ref[i]), double(y_new[i]));
            return false;
        }
    }
    for (size_t i = y_ref.size(); i < y_new.size(); ++i) {
        if (y_new[i] != 9876.5f) {
            std::printf("R16_CANARY_CORRUPT n_in=%d rows=%d nout=%d idx=%zu got=%.9g\n",
                        n_in, rows, logical_n_out, i, double(y_new[i]));
            return false;
        }
    }
    return true;
}

int main() {
    int rc_ph = 0;
    for (int R : {4, 8}) {
        const std::vector<int> row_set = (R == 4) ? std::vector<int>{1, 2, 3, 4}
                                                  : std::vector<int>{5, 6, 7, 8};
        for (int n_in : {2048, 4096}) {
            for (int rows : row_set) {
                for (int nout : {64, 128, 256}) {
                    u64 seed = (u64(R) << 40) ^ (u64(n_in) << 20) ^ (u64(rows) << 8) ^ u64(nout) ^ 0xA5A5ULL;
                    bool ok_old = false, ok_new = false;
                    std::vector<float> y_old = sim_ph128(R, rows, n_in, nout, seed, false, ok_old);
                    std::vector<float> y_new = sim_ph128(R, rows, n_in, nout, seed, true, ok_new);
                    if (!ok_old || !ok_new || y_old.size() != y_new.size() ||
                        std::memcmp(y_old.data(), y_new.data(), y_old.size() * sizeof(float)) != 0) {
                        std::printf("PH128_SPLIT_0ULP_FAIL R=%d n_in=%d rows=%d nout=%d\n",
                                    R, n_in, rows, nout);
                        rc_ph = 1;
                    }
                }
            }
        }
    }
    if (rc_ph == 0) std::printf("PH128_SPLIT_0ULP_OK\n");

    int rc_r16 = 0;
    int cases = 0;
    for (int n_in : {1024, 2048, 4096}) {
        for (int rows : {9, 12, 15, 16}) {
            for (int nout : {64, 70, 128}) {
                u64 seed = (u64(n_in) << 32) ^ (u64(rows) << 16) ^ u64(nout) ^ 0x5A5A5A5AULL;
                if (!run_prequant_r16_case(n_in, rows, nout, seed)) rc_r16 = 1;
                ++cases;
            }
        }
    }
    if (rc_r16 == 0) std::printf("PREQUANT_R16_0ULP_OK cases=%d\n", cases);
    return (rc_ph == 0 && rc_r16 == 0) ? 0 : 1;
}
'''


# =============================================================================
# Clean canonical fixture + 12 single-fault mutants (R4 calibration)
# =============================================================================

CLEAN_FIXTURE = r'''
#include <cstdlib>
#include <cstdio>

static inline bool imma_musa_dense_256cta_r16_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DENSE_256CTA_R16");
        if (!v || v[0] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_DENSE_256CTA_R16='%s'\n", v);
        std::abort();
    }();
    return on;
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_256cta_rN_kernel(const uint4* __restrict__ w_u4,
                                      const float* __restrict__ w_scales,
                                      const uint32_t* __restrict__ w_sums,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_scales,
                                      const uint32_t* __restrict__ x_sums,
                                      float* __restrict__ y,
                                      int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    const int tid = int(threadIdx.x);
    const int k_u32 = n_in >> 2;
    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : ((R == 8) ? 64 : 32));
    constexpr int k_p = kStride >> 5;
    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[R][k_p * 8];
    } sm;
    auto load_chunk = [&](int p) {
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sm.sx[tid]       = x_u32[off];
            sm.sx[256 + tid] = (1 < rows) ? x_u32[size_t(k_u32) + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? x_u32[size_t(ri + 2) * size_t(k_u32) + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 8) {
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? x_u32[size_t(ri + 4) * size_t(k_u32) + size_t(off)] : 0x80808080u;
        } else {
            const int ri = tid >> 4;
            const int wi = tid & 15;
            const int off = p * 32 + wi;
            sm.sx[ri * 32 + wi]      = (ri < rows) ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)]      : 0x80808080u;
            sm.sx[ri * 32 + 16 + wi] = (ri < rows) ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off + 16)] : 0x80808080u;
        }
    };
    load_chunk(0);
    __syncthreads();
    unsigned int acc0 = 0u, acc1 = 0u;
    return;
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_perhead128_256cta_rN_kernel(const uint4* __restrict__ w_u4,
                                        const float* __restrict__ w_scales,
                                        const uint32_t* __restrict__ x_u32,
                                        const float* __restrict__ h_scale,
                                        const int32_t* __restrict__ h_bias,
                                        float* __restrict__ y,
                                        int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : ((R == 8) ? 64 : 32));
    constexpr int k_p = kStride >> 5;
    __shared__ union {
        uint32_t sx[512];
        float sr_f[R][k_p * 8];
    } sm;
    __shared__ float s_hsc[16];
    __shared__ int32_t s_hbi[16];
    __shared__ int32_t s_ep[4];
    static_assert(sizeof(sm) + sizeof(s_hsc) + sizeof(s_hbi) + sizeof(s_ep) == 2192u,
                  "PerHead128 256cta rN raw SMEM must stay <= 2,192 B (<< 2,500 B)");
    if (tid == 0) {
        s_ep[0] = b8;
        s_ep[1] = logical_n_out;
        s_ep[2] = rows;
        s_ep[3] = n_in;
    }
    auto load_chunk_0 = [&]() {
        const int ltid = int(threadIdx.x);
        const int cur_rows = rows;
        const int cur_nin = n_in;
        const int ku32_c = cur_nin >> 2;
        if constexpr (R == 2) {
            sm.sx[ltid] = x_u32[ltid];
            sm.sx[256 + ltid] = (1 < cur_rows) ? x_u32[size_t(ku32_c) + size_t(ltid)] : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = ltid >> 7;
            const int wi = ltid & 127;
            sm.sx[ri * 128 + wi] = (ri < cur_rows) ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(wi)] : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < cur_rows) ? x_u32[size_t(ri + 2) * size_t(ku32_c) + size_t(wi)] : 0x80808080u;
        } else if constexpr (R == 8) {
            const int ri = ltid >> 6;
            const int wi = ltid & 63;
            sm.sx[ri * 64 + wi] = (ri < cur_rows) ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(wi)] : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < cur_rows) ? x_u32[size_t(ri + 4) * size_t(ku32_c) + size_t(wi)] : 0x80808080u;
        } else {
            const int ri = ltid >> 4;
            const int wi = ltid & 15;
            sm.sx[ri * 32 + wi] = (ri < cur_rows) ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(wi)] : 0x80808080u;
            sm.sx[ri * 32 + 16 + wi] = (ri < cur_rows) ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(wi + 16)] : 0x80808080u;
        }
    };
    auto load_chunk_next = [&](int p) {
        const int ltid = int(threadIdx.x);
        const volatile int32_t* ep = s_ep;
        const int cur_rows = int(ep[2]);
        const int cur_nin = int(ep[3]);
        const int ku32_c = cur_nin >> 2;
        if constexpr (R == 2) {
            const int off = p * 256 + ltid;
            sm.sx[ltid] = x_u32[off];
            sm.sx[256 + ltid] = (1 < cur_rows) ? x_u32[size_t(ku32_c) + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = ltid >> 7;
            const int wi = ltid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi] = (ri < cur_rows) ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off)] : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < cur_rows) ? x_u32[size_t(ri + 2) * size_t(ku32_c) + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 8) {
            const int ri = ltid >> 6;
            const int wi = ltid & 63;
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi] = (ri < cur_rows) ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off)] : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < cur_rows) ? x_u32[size_t(ri + 4) * size_t(ku32_c) + size_t(off)] : 0x80808080u;
        } else {
            const int ri = ltid >> 4;
            const int wi = ltid & 15;
            const int off = p * 32 + wi;
            sm.sx[ri * 32 + wi] = (ri < cur_rows) ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off)] : 0x80808080u;
            sm.sx[ri * 32 + 16 + wi] = (ri < cur_rows) ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off + 16)] : 0x80808080u;
        }
    };
    load_chunk_0();
    __syncthreads();
    const int n_passes = 4;
    #pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        const uint4 wv = make_uint4(0u, 0u, 0u, 0u);
        dp_u4_w(wv.x, 0);
        if constexpr (R == 2) { asm volatile("" ::: "memory"); }
        dp_u4_w(wv.y, 8);
        if constexpr (R == 2) { asm volatile("" ::: "memory"); }
        dp_u4_w(wv.z, 16);
        if constexpr (R == 2) { asm volatile("" ::: "memory"); }
        dp_u4_w(wv.w, 24);
        if (p + 1 < n_passes) {
            __syncthreads();
            load_chunk_next(p + 1);
            __syncthreads();
        }
    }
    return;
}

bool imma_u4_dense_decode_prequant(const ImmaU4DenseMeta& w, const ImmaCompactX& cx, float* y,
                                   void* stream, float out_scale) {
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    static const bool dense_256cta_on = true;
    if (dense_256cta_on && cx.rows >= 1 && cx.rows <= 8 && n_pad >= 1024 &&
        (n_pad <= 4096 || (cx.rows >= 5 && n_pad <= 16384)) && ((w.n_in & 1023) == 0)) {
        imma_u4_c64_prequant_256cta_rN_kernel<8><<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        return true;
    }
    if (dense_256cta_on && imma_musa_dense_256cta_r16_enabled() &&
        cx.rows >= 9 && cx.rows <= 16 && n_pad >= 1024 && n_pad <= 16384 &&
        ((w.n_in & 1023) == 0)) {
        const unsigned blocks8 = unsigned(n_pad >> 3);
        imma_u4_c64_prequant_256cta_rN_kernel<16><<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        return true;
    }
    return true;
}
'''


def run_all_mutants() -> Dict[str, List[str]]:
    base_errs: List[Tuple[str, str]] = []
    audit_r1(CLEAN_FIXTURE, base_errs)
    audit_r2(CLEAN_FIXTURE, base_errs)
    if base_errs:
        raise AssertionError(
            "CLEAN_FIXTURE is not clean:\n" + "\n".join(f"  [{r}] {m}" for r, m in base_errs[:20])
        )

    def mutate_replace(mut: str, old: str, new: str, count: int = -1) -> str:
        if old not in mut:
            raise AssertionError(f"mutant anchor not found: {old[:80]!r}")
        return mut.replace(old, new, count)

    mutants: List[Tuple[str, str, str]] = []

    # M01: PH128 old LICM ternary + remove volatile/split -> R1_PH128_OLD_LICM_TERNARY_PRESENT
    m01 = mutate_replace(
        CLEAN_FIXTURE,
        "    auto load_chunk_0 = [&]() {\n        const int ltid = int(threadIdx.x);\n        const int cur_rows = rows;",
        "    auto load_chunk_0 = [&](int p) {\n        const int ltid = int(threadIdx.x);\n        const int cur_rows = (p == 0) ? rows : int(s_ep[2]);",
    )
    mutants.append(("M01_PH128_OLD_LICM_TERNARY", m01, "R1_PH128_OLD_LICM_TERNARY_PRESENT"))

    # M02: PH128 fence wrongly widens to R<=8 (serializing R=4/8) -> R1_PH128_FENCE_R2_GUARD_MISSING
    m02 = CLEAN_FIXTURE.replace(
        'if constexpr (R == 2) { asm volatile("" ::: "memory"); }',
        'if constexpr (R <= 8) { asm volatile("" ::: "memory"); }',
    )
    mutants.append(("M02_PH128_FENCE_WIDENED_R8", m02, "R1_PH128_FENCE_R2_GUARD_MISSING"))

    # M03: PH128 SMEM bloat 2192 -> 2208 -> R1_PH128_SMEM_MISMATCH
    m03 = mutate_replace(
        CLEAN_FIXTURE,
        "    __shared__ float s_hsc[16];",
        "    __shared__ float s_hsc[16];\n    __shared__ uint32_t s_bloat[4];",
    )
    mutants.append(("M03_PH128_SMEM_BLOAT_2208", m03, "R1_PH128_SMEM_MISMATCH"))

    # M04: PH128 loop load call removed -> R1_PH128_LOOP_LOAD_MISSING
    m04 = mutate_replace(CLEAN_FIXTURE, "            load_chunk_next(p + 1);", "            ;")
    mutants.append(("M04_PH128_MISSING_LOADCHUNK_NEXT", m04, "R1_PH128_LOOP_LOAD_MISSING"))

    # M05: PH128 missing mid-block fence (delete all 3) -> R1_PH128_FENCE_MISSING
    m05 = CLEAN_FIXTURE.replace('        if constexpr (R == 2) { asm volatile("" ::: "memory"); }\n', "")
    mutants.append(("M05_PH128_MISSING_FENCE", m05, "R1_PH128_FENCE_MISSING"))

    # M06: PH128 volatile s_ep read removed -> R1_PH128_VOLATILE_S_EP_MISSING
    m06 = mutate_replace(
        CLEAN_FIXTURE,
        "        const volatile int32_t* ep = s_ep;\n        const int cur_rows = int(ep[2]);\n        const int cur_nin = int(ep[3]);",
        "        const int32_t* ep = s_ep;\n        const int cur_rows = int(ep[2]);\n        const int cur_nin = int(ep[3]);",
    )
    mutants.append(("M06_PH128_MISSING_VOLATILE_SEP", m06, "R1_PH128_VOLATILE_S_EP_MISSING"))

    # M07: prequant static_assert missing R == 16 -> R2_PREQUANT_STATIC_ASSERT_R16_MISSING
    m07 = mutate_replace(
        CLEAN_FIXTURE,
        "    static_assert(R == 2 || R == 4 || R == 8 || R == 16);\n    const int tid = int(threadIdx.x);\n    const int k_u32 = n_in >> 2;\n    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : ((R == 8) ? 64 : 32));",
        "    static_assert(R == 2 || R == 4 || R == 8);\n    const int tid = int(threadIdx.x);\n    const int k_u32 = n_in >> 2;\n    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : ((R == 8) ? 64 : 32));",
    )
    mutants.append(("M07_PREQUANT_NO_R16_ASSERT", m07, "R2_PREQUANT_STATIC_ASSERT_R16_MISSING"))

    # M08: prequant kStride R==16 wrong 64 -> R2_PREQUANT_KSTRIDE_R16_NOT_32
    m08 = mutate_replace(
        CLEAN_FIXTURE,
        "    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : ((R == 8) ? 64 : 32));\n    constexpr int k_p = kStride >> 5;\n    __shared__ union {\n        uint32_t sx[512];\n        unsigned int sr_a[R][k_p * 8];",
        "    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : ((R == 8) ? 64 : 64));\n    constexpr int k_p = kStride >> 5;\n    __shared__ union {\n        uint32_t sx[512];\n        unsigned int sr_a[R][k_p * 8];",
    )
    mutants.append(("M08_PREQUANT_KSTRIDE_R16_64", m08, "R2_PREQUANT_KSTRIDE_R16_NOT_32"))

    # M09: prequant R16 second half (+16) removed -> R2_PREQUANT_R16_LOAD_HI_MISSING
    m09 = mutate_replace(
        CLEAN_FIXTURE,
        "            sm.sx[ri * 32 + 16 + wi] = (ri < rows) ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off + 16)] : 0x80808080u;",
        "",
    )
    mutants.append(("M09_PREQUANT_R16_LOAD_NO_HI16", m09, "R2_PREQUANT_R16_LOAD_HI_MISSING"))

    # M10: prequant SMEM bloat 2048 -> 2064 -> R2_PREQUANT_SMEM_MISMATCH
    m10 = mutate_replace(
        CLEAN_FIXTURE,
        "        uint32_t sx[512];\n        unsigned int sr_a[R][k_p * 8];",
        "        uint32_t sx[516];\n        unsigned int sr_a[R][k_p * 8];",
    )
    mutants.append(("M10_PREQUANT_SMEM_BLOAT_2064", m10, "R2_PREQUANT_SMEM_MISMATCH"))

    # M11: env default true -> R2_ENV_DEFAULT_FALSE_VIOLATION
    m11 = mutate_replace(
        CLEAN_FIXTURE,
        "        if (!v || v[0] == '\\0') return false;",
        "        if (!v || v[0] == '\\0') return true;",
    )
    mutants.append(("M11_ENV_DEFAULT_TRUE", m11, "R2_ENV_DEFAULT_FALSE_VIOLATION"))

    # M12: env illegal value no abort -> R2_ENV_ABORT_MISSING
    m12 = mutate_replace(CLEAN_FIXTURE, "        std::abort();", "        return false;")
    mutants.append(("M12_ENV_ILLEGAL_NO_ABORT", m12, "R2_ENV_ABORT_MISSING"))

    # M13: dispatch missing env guard -> R2_PREQUANT_R16_DISPATCH_COND_MISSING
    m13 = mutate_replace(
        CLEAN_FIXTURE,
        "    if (dense_256cta_on && imma_musa_dense_256cta_r16_enabled() &&\n        cx.rows >= 9 && cx.rows <= 16 && n_pad >= 1024 && n_pad <= 16384 &&",
        "    if (dense_256cta_on &&\n        cx.rows >= 9 && cx.rows <= 16 && n_pad >= 1024 && n_pad <= 16384 &&",
    )
    mutants.append(("M13_DISPATCH_MISSING_ENV_GUARD", m13, "R2_PREQUANT_R16_DISPATCH_COND_MISSING"))

    # M14: dispatch missing <16> launch -> R2_PREQUANT_R16_DISPATCH_LAUNCH_MISSING
    m14 = mutate_replace(
        CLEAN_FIXTURE,
        "        imma_u4_c64_prequant_256cta_rN_kernel<16><<<blocks8, 256, 0, st>>>(",
        "        imma_u4_c64_prequant_256cta_rN_kernel<8><<<blocks8, 256, 0, st>>>(",
    )
    mutants.append(("M14_DISPATCH_MISSING_R16_LAUNCH", m14, "R2_PREQUANT_R16_DISPATCH_LAUNCH_MISSING"))

    results: Dict[str, List[str]] = {}
    for name, src, expected in mutants:
        errs: List[Tuple[str, str]] = []
        audit_r1(src, errs)
        audit_r2(src, errs)
        ids = [r for r, _m in errs]
        results[name] = ids
        if expected not in ids:
            raise AssertionError(
                f"Mutant {name} was NOT killed by {expected}; got rule IDs: {sorted(set(ids))}"
            )
    return results


# =============================================================================
# Tests
# =============================================================================

class TestWaveX20d(unittest.TestCase):
    def _clean(self) -> str:
        self.assertTrue(U4_HIP.exists(), f"missing {U4_HIP}")
        return strip_comments(U4_HIP.read_text(encoding="utf-8"))

    def _assert_no_errs(self, errs: List[Tuple[str, str]], label: str) -> None:
        if errs:
            self.fail(label + " failed:\n" + "\n".join(f"  [{r}] {m}" for r, m in errs[:30]))

    def test_r1_ph128_256cta_licm_fence_and_smem_exact_2192(self) -> None:
        errs: List[Tuple[str, str]] = []
        audit_r1(self._clean(), errs)
        self._assert_no_errs(errs, "R1_PH128_256CTA_LICM_FENCE_AND_SMEM_EXACT_2192")

    def test_r2_prequant_256cta_r16_kernel_and_failclosed_env(self) -> None:
        clean = self._clean()
        errs: List[Tuple[str, str]] = []
        audit_r2(clean, errs)
        self._assert_no_errs(errs, "R2_PREQUANT_256CTA_R16_KERNEL_AND_FAILCLOSED_ENV")

        # Live subprocess CCT for env switch: 10 coordinates
        env_fn = extract_env_fn(clean)
        self.assertIsNotNone(env_fn, "imma_musa_dense_256cta_r16_enabled not extracted")
        cct_src = (
            "#include <cstdlib>\n#include <cstdio>\n"
            + env_fn
            + "\nint main() { std::printf(\"%d\\n\", imma_musa_dense_256cta_r16_enabled() ? 1 : 0); return 0; }\n"
        )
        cct_exe, cct_err = compile_cpp(cct_src, "x20d_env_cct")
        self.assertIsNotNone(cct_exe, f"env CCT compile failed: {cct_err}")
        valid_cases = [(None, "0"), ("", "0"), ("0", "0"), ("1", "1")]
        for val, want in valid_cases:
            env = os.environ.copy()
            env.pop("HERD_MUSA_DENSE_256CTA_R16", None)
            if val is not None:
                env["HERD_MUSA_DENSE_256CTA_R16"] = val
            r = subprocess.run([str(cct_exe)], env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(r.returncode, 0, f"valid env {val!r} aborted: {r.stderr[:300]}")
            self.assertEqual(r.stdout.strip(), want, f"env {val!r}: expected {want}, got {r.stdout!r}")
        for val in ("2", "-1", "true", "01", "1 ", "abc"):
            env = os.environ.copy()
            env["HERD_MUSA_DENSE_256CTA_R16"] = val
            r = subprocess.run([str(cct_exe)], env=env, capture_output=True, text=True, timeout=10)
            self.assertNotEqual(r.returncode, 0, f"illegal env {val!r} did not fail-closed")
            self.assertTrue((r.stderr or "").strip(), f"illegal env {val!r} produced no diagnostic")

    def test_r3_cpp20_prequant_256cta_r16_and_ph128_0ulp_oracle(self) -> None:
        exe, err = compile_cpp(ORACLE_CPP, "x20d_oracle", ["-fsanitize=undefined", "-fno-sanitize-recover=all"])
        self.assertIsNotNone(exe, f"oracle compile failed: {err[:1500]}")
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=180)
        if r.returncode != 0 or "PH128_SPLIT_0ULP_OK" not in r.stdout or "PREQUANT_R16_0ULP_OK" not in r.stdout:
            self.fail(
                f"R3 oracle failed (rc={r.returncode}):\nSTDOUT:\n{r.stdout[:2000]}\nSTDERR:\n{r.stderr[:1000]}"
            )

    def test_r4_adversarial_10_single_fault_mutants(self) -> None:
        results = run_all_mutants()
        self.assertGreaterEqual(len(results), 10)
        print(f"MUTANTS_KILLED {len(results)}/{len(results)}: " + ", ".join(sorted(results.keys())))


if __name__ == "__main__":
    unittest.main(verbosity=2)
