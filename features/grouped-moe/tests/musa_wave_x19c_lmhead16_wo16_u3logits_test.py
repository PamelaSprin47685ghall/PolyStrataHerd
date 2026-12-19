"""Wave X19-C Independent Adversarial TDD RED Test Suite.

Target: features/grouped-moe/src/imma_u4_experts.hip (pure CPU; never touches remote GPU).

Ordered Requirement List (N = 4):
  R1_LMHEAD16_SPLIT4_DISPATCH_AND_DENSE_256CTA_NPAD16384
  R2_PERHEAD128_WO_R16_SMEM_AND_SLC_KERNELS_CONTRACT
  R3_U3_R8_16ROW_LOGITS_KERNEL_ENV_AND_CPP20_0ULP_ORACLE
  R4_ADVERSARIAL_12_SINGLE_FAULT_MUTANTS

CCT coordinates (Algorithm G axes):
  - LM-head rows axis: 1..4 / 5..8 / 9..16 / split4 on vs off (V=129 r8_argmax cliff vs V=62/64 rN<4>)
  - Dense 256-CTA n_pad axis: 1024..4096 vs 12288 (rows>=5 && n_pad<=16384)
  - PerHead128 wo R axis: R in {2,4,8,16} x {SMEM staging, SLC direct} x rows {9,12,15,16}
  - U3 r8_16row_logits axis: rows {5,7,8,12} x logical_n_out {64,70,128} x n_pad 64/128, 0-ULP check
  - Env axis: unset / "" / "1" / "0" / 6 illegal values (fail-closed abort)
  - Mutation axis: 12 single-fault mutations (including SMEM bloat & missing bounds guard)

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_x19c_lmhead16_wo16_u3logits_test.py -v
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

_CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_wave_x19c_qa_cache"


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
    """Extract `template <...> ... name(...) { ... }` full definition."""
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


def extract_global_fn(clean: str, name: str) -> Optional[str]:
    """Extract non-template `__global__ ... name(...) { ... }` full definition."""
    for m in re.finditer(r"\b__global__\b", clean):
        brace = clean.find("{", m.start())
        if brace < 0:
            break
        header = clean[m.start():brace]
        if ";" in header:
            continue
        if not re.search(r"\b" + re.escape(name) + r"\s*\(", header):
            continue
        bend = find_matching(clean, brace, "{", "}")
        if bend < 0:
            continue
        return clean[m.start():bend + 1]
    return None


def extract_kernel_any(clean: str, name: str) -> Optional[str]:
    return extract_template_fn(clean, name) or extract_global_fn(clean, name)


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


def extract_shared_decls_from_kernel(kernel_body: str) -> List[str]:
    return [kernel_body[a:b] for a, b in list_shared_decl_spans(kernel_body)]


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


def enclosing_brace_block(text: str, pos: int) -> str:
    depth = 0
    i = pos
    while i >= 0:
        c = text[i]
        if c == "}":
            depth += 1
        elif c == "{":
            if depth == 0:
                end = find_matching(text, i)
                if end < 0:
                    return ""
                return text[i:end + 1]
            depth -= 1
        i -= 1
    return ""


def extract_lambda_body(text: str, name: str) -> Optional[str]:
    m = re.search(
        r"\b" + re.escape(name) + r"\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*(?:->\s*[^{]+)?\{",
        text,
    )
    if not m:
        return None
    brace = text.find("{", m.start())
    end = find_matching(text, brace)
    return text[brace:end + 1] if end > 0 else None


def find_if_cond_around(text: str, needle: str) -> Tuple[Optional[str], int, int]:
    """Return (condition_inside_parens, if_pos, paren_close) for `if (...needle...)`."""
    idx = text.find(needle)
    if idx < 0:
        return None, -1, -1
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


def _compact(s: str) -> str:
    return re.sub(r"\s+", "", s)


def collect_constexprs(kb: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for m in re.finditer(
        r"(?:static\s+)?constexpr\s+(?:int|unsigned|uint32_t)\s+(\w+)\s*=\s*([^;]+);", kb
    ):
        nm = m.group(1)
        if nm != "R" and nm not in out:
            out[nm] = m.group(0)
    return out


def pick_constexpr_lines(kb: str, needed_text: str) -> List[str]:
    m_map = collect_constexprs(kb)
    need = {nm for nm in m_map if re.search(r"\b" + re.escape(nm) + r"\b", needed_text)}
    inc = set(need)
    changed = True
    while changed:
        changed = False
        for nm, line in m_map.items():
            if nm in inc:
                continue
            if any(re.search(r"\b" + re.escape(nm) + r"\b", m_map[o]) for o in inc):
                inc.add(nm)
                changed = True
    return [m_map[nm] for nm in m_map if nm in inc]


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


def compute_kernel_smem(kb: str) -> Tuple[Optional[int], str]:
    decls = extract_shared_decls_from_kernel(kb)
    if not decls:
        return None, "no __shared__ declarations found"
    decl_text = " ".join(decls)
    cexpr_lines = pick_constexpr_lines(kb, decl_text)
    names: List[str] = []
    cleaned: List[str] = []
    for d in decls:
        nm = shared_var_name(d)
        if not nm:
            return None, f"cannot determine shared variable name in: {d[:120]}"
        names.append(nm)
        cleaned.append("    " + re.sub(r"\b__shared__\b", " ", d).strip())
    pre = [
        "#include <cstdint>",
        "#include <cstddef>",
        "#include <cstdio>",
        "using std::uint8_t; using std::uint16_t; using std::uint32_t; using std::int32_t; using std::uint64_t; using std::size_t;",
        "constexpr int R = 16;",
    ]
    defs = "\n".join(cexpr_lines)
    if re.search(r"\bk_p\b", decl_text) and not re.search(r"\bconstexpr\s+int\s+k_p\s*=", defs):
        pre.append("constexpr int k_p = 1;")
    if re.search(r"\bkRowStride\b", decl_text) and not re.search(r"\bconstexpr\s+int\s+kRowStride\s*=", defs):
        pre.append("constexpr int kRowStride = 36;")
    pre.append(defs)
    body = "\n".join(cleaned)
    sums = "\n".join(
        f'    total += sizeof({nm}); std::printf("SMEM_VAR {nm} %zu\\n", sizeof({nm}));'
        for nm in names
    )
    src = "\n".join(pre) + "\nint main() {\n" + body + "\n    unsigned long long total = 0;\n" + sums + \
        '\n    std::printf("SMEM_TOTAL %llu\\n", total);\n    return 0;\n}\n'
    exe, err = compile_cpp(src, "x19c_smem")
    if exe is None:
        return None, f"g++ SMEM harness failed: {err[:700]}"
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    if r.returncode != 0:
        return None, f"SMEM harness rc={r.returncode}: {r.stderr[:300]}"
    m = re.search(r"SMEM_TOTAL\s+(\d+)", r.stdout)
    if not m:
        return None, f"missing SMEM_TOTAL in harness stdout: {r.stdout[:200]}"
    return int(m.group(1)), ""


def eval_constexpr_int(kb: str, name: str) -> Tuple[Optional[int], str]:
    cexpr = collect_constexprs(kb)
    if name not in cexpr:
        return None, f"constexpr {name} definition not found"
    lines = pick_constexpr_lines(kb, name)
    src = (
        "#include <cstdint>\n#include <cstdio>\nconstexpr int R = 16;\n"
        + "\n".join(lines)
        + f'\nint main(){{ std::printf("%d\\n", int({name})); return 0; }}\n'
    )
    exe, err = compile_cpp(src, f"x19c_eval_{name}")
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
# R1 audit: lm_head rows<=16 split4 dispatch + dense_256cta n_pad<=16384
# =============================================================================

def audit_r1(clean: str, errs: List[Tuple[str, str]]) -> None:
    fn = extract_plain_fn(clean, "imma_u3_lmhead_argmax")
    if not fn:
        errs.append(("R1_LMHEAD_FN_MISSING", "imma_u3_lmhead_argmax definition not found"))
    else:
        if not re.search(r"rows\s*>\s*16", fn):
            errs.append(("R1_LMHEAD_ROWS16_GUARD_MISSING", "imma_u3_lmhead_argmax must reject rows > 16 (keep rows 1..16)"))
        m = re.search(r"if\s*\(\s*!\s*launched_r8_fast\s*\)\s*\{", fn)
        if not m:
            errs.append(("R1_SPLIT4_BLOCK_MISSING", "if (!launched_r8_fast) block missing in imma_u3_lmhead_argmax"))
        else:
            b0 = fn.find("{", m.start())
            b1 = find_matching(fn, b0)
            block = fn[b0:b1 + 1] if b1 > b0 else ""
            cond, _ip, pc = find_if_cond_around(block, "imma_musa_u3_lmhead_r8_split4_enabled")
            if cond is None:
                errs.append(("R1_SPLIT4_DISPATCH_MISSING", "split4 dispatch condition missing in fallback block"))
            else:
                cc = _compact(cond)
                if "rows<=8" in cc or re.search(r"rows<9\b", cc):
                    errs.append(("R1_SPLIT4_ROWS8_RESTRICTION",
                                 f"split4 dispatch must allow rows 9..16 (got condition: {cond.strip()})"))
                if "rows<=4" not in cc:
                    errs.append(("R1_SPLIT4_ROWS4_MISSING", f"split4 dispatch must keep rows<=4 unconditional (got: {cond.strip()})"))
                # find then-block and verify <4> kernel launch + grid.y
                k = block.find("{", pc)
                semi = block.find(";", pc)
                if k >= 0 and (semi < 0 or k < semi):
                    kend = find_matching(block, k)
                    then_body = block[k:kend + 1] if kend > k else ""
                else:
                    then_body = block[pc + 1:semi + 1]
                if not re.search(r"imma_u3_g256_dense_rN_argmax_kernel\s*<\s*4\s*>", then_body):
                    errs.append(("R1_SPLIT4_RN4_LAUNCH_MISSING", "split4 branch must launch imma_u3_g256_dense_rN_argmax_kernel<4>"))
                if "(rows+3)/4" not in _compact(then_body):
                    errs.append(("R1_SPLIT4_GRIDY_MISSING", "split4 launch must use grid.y = (rows + 3) / 4"))
            if not re.search(r"imma_u3_g256_dense_r8_argmax_kernel", block):
                errs.append(("R1_R8_FALLBACK_MISSING", "fallback to imma_u3_g256_dense_r8_argmax_kernel missing"))
            if "(rows+7)/8" not in _compact(block):
                errs.append(("R1_R8_FALLBACK_GRIDY_MISSING", "fallback r8_argmax must use grid.y = (rows + 7) / 8"))
        if len(re.findall(r"rows\s*>=\s*5\s*&&\s*rows\s*<=\s*8", fn)) < 2:
            errs.append(("R1_R8_ARGMX_GUARDS_MISSING", "r8_32row and r8_16row branches must stay guarded rows >= 5 && rows <= 8"))
        for nm, guard in (
            ("r8_32row_argmax_kernel", r"rows\s*>=\s*5\s*&&\s*rows\s*<=\s*8\s*&&\s*imma_musa_u3_lmhead_r8_32row_enabled"),
            ("r8_16row_argmax_kernel", r"rows\s*>=\s*5\s*&&\s*rows\s*<=\s*8\s*&&\s*imma_musa_u3_lmhead_r8_16row_enabled"),
        ):
            if nm in fn and not re.search(guard, fn):
                errs.append(("R1_ARGMAX32_16_GUARD_WIDENED", f"{nm} must stay gated to rows >= 5 && rows <= 8"))

    fnd = extract_plain_fn(clean, "imma_u4_dense_decode_prequant")
    if not fnd:
        errs.append(("R1_PREQUANT_FN_MISSING", "imma_u4_dense_decode_prequant definition not found"))
    else:
        m = re.search(r"if\s*\(\s*dense_256cta_on\b", fnd)
        if not m:
            errs.append(("R1_DENSE256_BLOCK_MISSING", "dense_256cta_on dispatch block missing"))
        else:
            paren = fnd.find("(", m.start())
            pc = find_matching(fnd, paren, "(", ")")
            cond = _compact(fnd[paren + 1:pc]) if pc > paren else ""
            if "16384" not in cond or "n_pad<=4096" not in cond or "cx.rows>=5" not in cond:
                errs.append(("R1_DENSE256_NPAD16384_MISSING",
                             f"dense_256cta must allow n_pad<=4096 || (cx.rows>=5 && n_pad<=16384), got: {cond}"))
            if "cx.rows<=8" not in cond:
                errs.append(("R1_DENSE256_ROWS8_GUARD_MISSING", "dense_256cta must keep cx.rows <= 8 bound"))
            if "(w.n_in&1023)==0" not in cond:
                errs.append(("R1_DENSE256_NIN_GUARD_MISSING", "dense_256cta must keep (w.n_in & 1023) == 0 guard"))


# =============================================================================
# R2 audit: PerHead128 R=16 SMEM & SLC kernels + dense_decode_perhead128
# =============================================================================

def audit_r2(clean: str, errs: List[Tuple[str, str]]) -> None:
    specs = [
        ("imma_u4_c64_perhead128_256cta_rN_kernel", "PH128_RN", 2192),
        ("imma_u4_c64_perhead128_256cta_slc_rN_kernel", "PH128_SLC", 2064),
    ]
    for kname, tag, smem_expected in specs:
        kb = extract_template_fn(clean, kname)
        if not kb:
            errs.append((f"{tag}_KERNEL_MISSING", f"{kname} definition not found"))
            continue
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", kb):
            errs.append((f"{tag}_LAUNCH_BOUNDS_MISSING", f"{kname} must declare __launch_bounds__(256, 4)"))
        if "__shfl" in kb:
            errs.append((f"{tag}_SHFL_PRESENT", f"{kname} must remain 0-shfl"))
        msa_all = " ".join(
            m.group(1) for m in re.finditer(r"static_assert\s*\(([^;]*?)\)\s*;", kb, re.S)
        )
        if not re.search(r"\bR\s*==\s*16\b", msa_all):
            errs.append((f"{tag}_STATIC_ASSERT_R16_MISSING",
                         f"{kname} static_assert must include R == 16 (R in {{2,4,8,16}})"))
        kstride, kerr = eval_constexpr_int(kb, "kStride")
        if kstride is None:
            # fallback regex check: R=16 must map to 32
            ce = collect_constexprs(kb).get("kStride", "")
            cc = _compact(ce)
            if not (cc and "32" in cc and ("R==16" in cc or cc.rstrip(";").endswith(":32"))):
                errs.append((f"{tag}_KSTRIDE_R16_NOT_32", f"kStride for R=16 must be 32 ({kerr})"))
        elif kstride != 32:
            errs.append((f"{tag}_KSTRIDE_R16_NOT_32", f"kStride evaluated to {kstride} for R=16 (expected 32)"))
        total, derr = compute_kernel_smem(kb)
        if total is None:
            errs.append((f"{tag}_SMEM_HARNESS_FAILED", derr))
        elif total != smem_expected:
            errs.append((f"{tag}_SMEM_MISMATCH",
                         f"raw SMEM must be exactly {smem_expected} B (got {total} B)"))
        if tag == "PH128_RN":
            lc = extract_lambda_body(kb, "load_chunk")
            if not lc:
                errs.append((f"{tag}_LOAD_CHUNK_MISSING", "load_chunk lambda missing in rN kernel"))
            else:
                m = re.search(r"\b(?:ltid|tid|threadIdx\.x)\s*>>\s*4\b", lc)
                if not m:
                    errs.append((f"{tag}_R16_LOAD_RI_MISSING", "R=16 load_chunk must derive ri via >> 4 (16 rows)"))
                else:
                    blk = enclosing_brace_block(lc, m.start())
                    if not re.search(r"&\s*15\b|%\s*16\b", blk):
                        errs.append((f"{tag}_R16_LOAD_WI_MISSING", "R=16 load_chunk must derive wi via & 15"))
                    if "+16" not in _compact(blk):
                        errs.append((f"{tag}_R16_LOAD_HI_MISSING", "R=16 load_chunk must load the second 16-word half (+ 16)"))
                    if len(re.findall(r"0x80808080u", blk)) < 2:
                        errs.append((f"{tag}_R16_LOAD_OOB_GUARD_MISSING",
                                     "R=16 load_chunk must pad out-of-range rows with 0x80808080u on both halves"))
                if "R == 8" not in lc or "R == 4" not in lc or "R == 2" not in lc:
                    errs.append((f"{tag}_LEGACY_LOAD_BRANCHES_MISSING", "load_chunk must keep legacy R=2/4/8 branches"))

    fnp = extract_plain_fn(clean, "imma_u4_dense_decode_perhead128")
    if not fnp:
        errs.append(("PH128_DISPATCH_FN_MISSING", "imma_u4_dense_decode_perhead128 definition not found"))
    else:
        if not re.search(r"px\.rows\s*>\s*16", fnp):
            errs.append(("PH128_DISPATCH_ROWS16_GUARD_MISSING", "imma_u4_dense_decode_perhead128 must allow px.rows <= 16"))
        if re.search(r"px\.rows\s*>\s*8\b", fnp):
            errs.append(("PH128_DISPATCH_ROWS8_RESTRICTION", "imma_u4_dense_decode_perhead128 must remove px.rows > 8 bound"))
        comp = fnp.replace(" ", "")
        for launch in (
            "imma_u4_c64_perhead128_256cta_slc_rN_kernel<16>",
            "imma_u4_c64_perhead128_256cta_rN_kernel<16>",
        ):
            if launch not in comp:
                errs.append((f"PH128_DISPATCH_R16_MISSING_{'SLC' if 'slc' in launch else 'SMEM'}",
                             f"missing dispatch launch {launch}"))
        # Wave X44 修4: PerHead128 默认回退统一 <4> 模板 (取消 rows<=2 -> <2>)。
        for legacy in ("<4>", "<8>"):
            if ("_slc_rN_kernel" + legacy) not in comp or ("_256cta_rN_kernel" + legacy) not in comp:
                errs.append(("PH128_DISPATCH_LEGACY_MISSING", f"missing legacy dispatch {legacy} on slc or smem path"))


# =============================================================================
# R3 static audit: env switch + r8_16row_logits kernel + prequant dispatch
# =============================================================================

def audit_r3_static(clean: str, errs: List[Tuple[str, str]]) -> None:
    env_fn = extract_plain_fn(clean, "imma_musa_u3_dense_r8_logits_enabled")
    if not env_fn:
        errs.append(("R3_ENV_FN_MISSING", "imma_musa_u3_dense_r8_logits_enabled definition not found"))
    else:
        if "HERD_MUSA_U3_DENSE_R8_LOGITS" not in env_fn:
            errs.append(("R3_ENV_VAR_MISSING", "env switch must read HERD_MUSA_U3_DENSE_R8_LOGITS"))
        if "getenv" not in env_fn:
            errs.append(("R3_ENV_GETENV_MISSING", "env switch must use std::getenv"))
        if "std::abort" not in env_fn and not re.search(r"\babort\s*\(", env_fn):
            errs.append(("R3_ENV_ABORT_MISSING", "env switch must fail-closed with abort() on illegal values"))

    kb = extract_global_fn(clean, "imma_u3_g256_dense_r8_16row_logits_kernel")
    if not kb:
        kb = extract_template_fn(clean, "imma_u3_g256_dense_r8_16row_logits_kernel")
    if not kb:
        errs.append(("R3_LOGITS_KERNEL_MISSING", "imma_u3_g256_dense_r8_16row_logits_kernel definition not found"))
    else:
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*2\s*\)", kb):
            errs.append(("R3_LOGITS_LAUNCH_BOUNDS_MISSING", "logits kernel must declare __launch_bounds__(256, 2)"))
        for bad in ("__expf", "bmax", "bidx", "bsum"):
            if bad in kb:
                errs.append(("R3_LOGITS_SOFTMAX_RESIDUE", f"logits kernel must not contain argmax/softmax residue '{bad}'"))
        yw = list(re.finditer(r"\by\s*\[", kb))
        if not yw:
            errs.append(("R3_LOGITS_Y_WRITE_MISSING", "logits kernel must write directly to y[...]"))
        else:
            prefix = kb[:yw[0].start()]
            if not re.search(r"row_out\s*(?:<|>=)\s*logical_n_out", prefix):
                errs.append(("R3_LOGITS_BOUNDS_GUARD_MISSING",
                             "logits kernel must guard row_out < logical_n_out before y[...] writes"))
        if "x_scales" not in kb or "out_scale" not in kb:
            errs.append(("R3_LOGITS_SCALE_MISSING", "logits kernel must apply x_scales[...] * out_scale"))
        comp_kb = _compact(kb)
        if not ("<<1" in comp_kb and "wsu8" in comp_kb and "896" in comp_kb and "fmaf" in comp_kb):
            errs.append(("R3_LOGITS_FORMULA_MISSING", "logits kernel must keep U3_g256 formula & fmaf accumulation"))
        total, derr = compute_kernel_smem(kb)
        if total is None:
            errs.append(("R3_LOGITS_SMEM_HARNESS_FAILED", derr))
        elif total > 2048:
            errs.append(("R3_LOGITS_SMEM_EXCEED_2048", f"raw SMEM {total} B exceeds 2048 B budget"))

    fnd = extract_plain_fn(clean, "imma_u4_dense_decode_prequant")
    if not fnd:
        errs.append(("R3_PREQUANT_FN_MISSING", "imma_u4_dense_decode_prequant missing"))
    else:
        m = re.search(r"if\s*\(\s*w\.is_u3\s*\)\s*\{", fnd)
        if not m:
            errs.append(("R3_U3_BLOCK_MISSING", "if (w.is_u3) block missing in imma_u4_dense_decode_prequant"))
        else:
            b0 = fnd.find("{", m.start())
            b1 = find_matching(fnd, b0)
            blk = fnd[b0:b1 + 1] if b1 > b0 else ""
            comp_blk = _compact(blk)
            if "imma_musa_u3_dense_r8_logits_enabled" not in blk:
                errs.append(("R3_LOGITS_DISPATCH_GUARD_MISSING", "U3 decode block must consult imma_musa_u3_dense_r8_logits_enabled()"))
            if "cx.rows>=5" not in comp_blk or "cx.rows<=8" not in comp_blk:
                errs.append(("R3_LOGITS_ROWS5_8_GUARD_MISSING", "logits dispatch must be gated to cx.rows in [5..8]"))
            if "imma_u3_g256_dense_r8_16row_logits_kernel" not in blk:
                errs.append(("R3_LOGITS_KERNEL_LAUNCH_MISSING", "imma_u3_g256_dense_r8_16row_logits_kernel launch missing in U3 block"))
            else:
                pos_log = blk.find("imma_u3_g256_dense_r8_16row_logits_kernel")
                pos_r4 = blk.find("imma_u3_g256_dense_rN_prequant_kernel<4>")
                if pos_r4 >= 0 and pos_log > pos_r4:
                    errs.append(("R3_LOGITS_DISPATCH_AFTER_FALLBACK",
                                 "logits dispatch must precede rN_prequant<4> fallback"))
                seg = blk[pos_log:pos_log + 420]
                cseg = _compact(seg)
                gx_ok = ("n_pad+15)/16" in cseg or "n_pad>>4" in cseg)
                gy_ok = ("cx.rows+7)/8" in cseg or "cx.rows+7)>>3" in cseg)
                if not (gx_ok and gy_ok):
                    errs.append(("R3_LOGITS_GRID_SHAPE_MISSING",
                                 "logits launch grid must be ((n_pad+15)/16, (cx.rows+7)/8)"))


def audit_source(src: str, errs: List[Tuple[str, str]]) -> None:
    clean = strip_comments(src)
    audit_r1(clean, errs)
    audit_r2(clean, errs)
    audit_r3_static(clean, errs)


# =============================================================================
# C++20 behavioral oracle (PH128 R=16 SMEM/SLC + U3 r8_16row_logits 0-ULP)
# =============================================================================

ORACLE_CPP = r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <initializer_list>
#include <algorithm>
using u32 = uint32_t;
using i32 = int32_t;

struct U4 { u32 x, y, z, w; };
struct U2 { u32 x, y; };

static inline uint64_t sm64(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline float half_to_float(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    if (exp == 0) {
        if (mant == 0) {
            uint32_t b = sign;
            float z;
            std::memcpy(&z, &b, 4);
            return z;
        }
        float v = float(std::ldexp(double(mant), -24));
        return (h & 0x8000u) ? -v : v;
    }
    if (exp == 31) {
        uint32_t b = sign | 0x7F800000u | (mant << 13);
        float z;
        std::memcpy(&z, &b, 4);
        return z;
    }
    uint32_t b = sign | ((exp + 112u) << 23) | (mant << 13);
    float z;
    std::memcpy(&z, &b, 4);
    return z;
}

static inline u32 dp4a_u(u32 a, u32 b, u32 acc) {
    acc += ((a >> 0) & 0xFFu) * ((b >> 0) & 0xFFu);
    acc += ((a >> 8) & 0xFFu) * ((b >> 8) & 0xFFu);
    acc += ((a >> 16) & 0xFFu) * ((b >> 16) & 0xFFu);
    acc += ((a >> 24) & 0xFFu) * ((b >> 24) & 0xFFu);
    return acc;
}

struct Triplet { u32 w0, w1, w2; };

// Faithful model of u3_dp12_u4_rN: 32 3-bit weights x 8 words (32 bytes) via unsigned dp4a.
static inline void u3_dp12_single(const Triplet& t, const u32* xw, u32& acc) {
    auto dp2 = [&](u32 ka, u32 kb, int off) {
        acc = dp4a_u(ka, xw[off + 0], acc);
        acc = dp4a_u(kb, xw[off + 1], acc);
    };
    dp2(t.w0 & 0x07070707u, (t.w0 >> 3) & 0x07070707u, 0);
    dp2(((t.w0 >> 6) & 0x03030303u) | ((t.w1 << 2) & 0x04040404u), (t.w1 >> 1) & 0x07070707u, 2);
    dp2((t.w1 >> 4) & 0x07070707u, ((t.w1 >> 7) & 0x01010101u) | ((t.w2 << 1) & 0x06060606u), 4);
    dp2((t.w2 >> 2) & 0x07070707u, (t.w2 >> 5) & 0x07070707u, 6);
}

// Simulates imma_u4_c64_perhead128_256cta_{slc_,}rN_kernel<16>.
static bool run_ph128(int n_in, int n_out, int rows, bool slc, bool impulse,
                      int imp_row, int imp_col, int imp_e, uint64_t seed) {
    const int k_u32 = n_in >> 2;
    const int k128 = n_in >> 7;
    const int n_blocks8 = n_out >> 3;
    const int b64_cnt = n_out >> 6;
    std::vector<U4> w_u4(size_t(b64_cnt) * size_t(k128) * 256u);
    std::vector<float> w_scales(n_out);
    std::vector<u32> x_u32(size_t(rows) * size_t(k_u32));
    std::vector<float> h_scale(size_t(rows) * size_t(k128));
    std::vector<i32> h_bias(size_t(rows) * size_t(k128));
    uint64_t st = seed;
    if (impulse) {
        for (auto& v : w_u4) v = U4{0u, 0u, 0u, 0u};
        for (auto& v : w_scales) v = 1.0f;
        for (auto& v : x_u32) v = 0x80808080u;
        for (auto& v : h_scale) v = 1.0f;
        for (auto& v : h_bias) v = 0;
        const int bj = imp_e & 3;
        u32& xw = x_u32[size_t(imp_row) * size_t(k_u32) + size_t(imp_e >> 2)];
        xw &= ~(0xFFu << (8 * bj));
        xw |= (129u << (8 * bj));
        const int b64 = imp_col >> 6;
        const int sub8 = (imp_col >> 3) & 7;
        const int col_in_8 = imp_col & 7;
        const int p = imp_e >> 7;
        const int ein = imp_e & 127;
        const int word = ein >> 2;
        const int wbj = ein & 3;
        const int k4 = word & 3;
        const int q = word >> 2;
        const int u = q >> 1;
        const int hi = q & 1;
        const size_t idx = (size_t(b64) * size_t(k128) + size_t(p)) * 256u +
                           size_t(sub8) * 32u + size_t(col_in_8) * 4u + size_t(k4);
        u32* wwords = &w_u4[idx].x;
        const unsigned nib_shift = unsigned(8 * wbj + (hi ? 4 : 0));
        wwords[u] |= (1u << nib_shift);
    } else {
        for (auto& v : w_u4) v = U4{u32(sm64(st)), u32(sm64(st)), u32(sm64(st)), u32(sm64(st))};
        for (auto& v : w_scales) v = 0.01f + 0.09f * float(sm64(st) & 0xFFFFFFu) / float(0xFFFFFFu);
        for (auto& v : x_u32) v = u32(sm64(st));
        for (auto& v : h_scale) v = 0.001f + 0.01f * float(sm64(st) & 0xFFFFFFu) / float(0xFFFFFFu);
        for (auto& v : h_bias) v = i32(int64_t(sm64(st) % 2001u) - 1000);
    }
    const float out_scale = 1.0f;
    std::vector<float> y(size_t(rows) * size_t(n_out), 0.0f);
    std::vector<uint8_t> written(size_t(rows) * size_t(n_out), 0u);

    for (int b8 = 0; b8 < n_blocks8; ++b8) {
        const int b64 = b8 >> 3;
        const int sub8 = b8 & 7;
        u32 sx[16][32];
        float s_hsc[16];
        i32 s_hbi[16];
        float facc0[256];
        float facc1[256];
        for (int t = 0; t < 256; ++t) { facc0[t] = 0.0f; facc1[t] = 0.0f; }
        const int n_passes = k128;
        for (int p = 0; p < n_passes; ++p) {
            if (!slc) {
                for (int ltid = 0; ltid < 256; ++ltid) {
                    const int ri = ltid >> 4;
                    const int wi = ltid & 15;
                    const int off = p * 32 + wi;
                    sx[ri][wi] = (ri < rows) ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)] : 0x80808080u;
                    sx[ri][16 + wi] = (ri < rows) ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off + 16)] : 0x80808080u;
                }
                for (int ltid = 0; ltid < 16; ++ltid) {
                    const int ri = ltid;
                    if (ri < rows) {
                        s_hsc[ltid] = h_scale[size_t(ri) * size_t(k128) + size_t(p)];
                        s_hbi[ltid] = h_bias[size_t(ri) * size_t(k128) + size_t(p)];
                    } else {
                        s_hsc[ltid] = 0.0f;
                        s_hbi[ltid] = 0;
                    }
                }
            }
            for (int tid = 0; tid < 256; ++tid) {
                const int k_sub = tid >> 5;
                const int lane32 = tid & 31;
                const int k4 = tid & 3;
                const int r_base = 2 * k_sub;
                const size_t w_idx = (size_t(b64) * size_t(k128) + size_t(p)) * 256u +
                                     size_t(sub8) * 32u + size_t(lane32);
                const U4 wv = w_u4[w_idx];
                u32 dot0 = 0u, dot1 = 0u, wsu_g = 0u;
                auto getx = [&](int ri, int word) -> u32 {
                    if (!slc) return sx[ri][word];
                    if (ri >= rows) return 0x80808080u;
                    return x_u32[size_t(ri) * size_t(k_u32) + size_t(p * 32 + word)];
                };
                auto dp_u4_w = [&](u32 ww, int off) {
                    const u32 lo = ww & 0x0F0F0F0Fu;
                    const u32 hi = (ww >> 4) & 0x0F0F0F0Fu;
                    wsu_g = dp4a_u(lo, 0x01010101u, wsu_g);
                    wsu_g = dp4a_u(hi, 0x01010101u, wsu_g);
                    const u32 x0l = getx(r_base, k4 + off);
                    const u32 x0h = getx(r_base, k4 + off + 4);
                    dot0 = dp4a_u(lo, x0l, dot0);
                    dot0 = dp4a_u(hi, x0h, dot0);
                    const u32 x1l = getx(r_base + 1, k4 + off);
                    const u32 x1h = getx(r_base + 1, k4 + off + 4);
                    dot1 = dp4a_u(lo, x1l, dot1);
                    dot1 = dp4a_u(hi, x1h, dot1);
                };
                dp_u4_w(wv.x, 0);
                dp_u4_w(wv.y, 8);
                dp_u4_w(wv.z, 16);
                dp_u4_w(wv.w, 24);
                const u32 wsu7 = wsu_g << 7;
                float hs0, hs1;
                i32 hb0, hb1;
                if (!slc) {
                    hs0 = s_hsc[r_base];
                    hs1 = s_hsc[r_base + 1];
                    hb0 = s_hbi[r_base];
                    hb1 = s_hbi[r_base + 1];
                } else {
                    const bool v0 = r_base < rows;
                    const bool v1 = (r_base + 1) < rows;
                    hb0 = v0 ? h_bias[size_t(r_base) * size_t(k128) + size_t(p)] : 0;
                    hs0 = v0 ? h_scale[size_t(r_base) * size_t(k128) + size_t(p)] : 0.0f;
                    hb1 = v1 ? h_bias[size_t(r_base + 1) * size_t(k128) + size_t(p)] : 0;
                    hs1 = v1 ? h_scale[size_t(r_base + 1) * size_t(k128) + size_t(p)] : 0.0f;
                }
                const bool is_k4_0 = (k4 == 0);
                const i32 c0 = i32(dot0 - wsu7) + (is_k4_0 ? hb0 : 0);
                facc0[tid] = std::fmaf(float(c0), hs0, facc0[tid]);
                const i32 c1 = i32(dot1 - wsu7) + (is_k4_0 ? hb1 : 0);
                facc1[tid] = std::fmaf(float(c1), hs1, facc1[tid]);
            }
        }
        float sr_f[16][8];
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 8; ++j) sr_f[i][j] = 0.0f;
        for (int k_sub = 0; k_sub < 8; ++k_sub) {
            const int r_base = 2 * k_sub;
            for (int col_in_8 = 0; col_in_8 < 8; ++col_in_8) {
                const int bt = k_sub * 32 + col_in_8 * 4;
                sr_f[r_base][col_in_8] =
                    (facc0[bt] + facc0[bt + 1]) + (facc0[bt + 2] + facc0[bt + 3]);
                sr_f[r_base + 1][col_in_8] =
                    (facc1[bt] + facc1[bt + 1]) + (facc1[bt + 2] + facc1[bt + 3]);
            }
        }
        for (int etid = 0; etid < 8; ++etid) {
            const int mr = b8 * 8 + etid;
            if (mr < n_out) {
                const float ws = w_scales[mr] * out_scale;
                for (int ri = 0; ri < rows; ++ri) {
                    const float tot = sr_f[ri][etid];
                    y[size_t(ri) * size_t(n_out) + size_t(mr)] = tot * ws;
                    written[size_t(ri) * size_t(n_out) + size_t(mr)] = 1u;
                }
            }
        }
    }
    for (size_t i = 0; i < written.size(); ++i) {
        if (!written[i]) {
            std::printf("PH128_FAIL_UNWRITTEN slc=%d n_in=%d rows=%d idx=%zu\n",
                        slc ? 1 : 0, n_in, rows, i);
            return false;
        }
    }
    if (impulse) {
        for (int ri = 0; ri < rows; ++ri) {
            for (int mr = 0; mr < n_out; ++mr) {
                const float expv = (ri == imp_row && mr == imp_col) ? 1.0f : 0.0f;
                const float got = y[size_t(ri) * size_t(n_out) + size_t(mr)];
                if (std::memcmp(&got, &expv, sizeof(float)) != 0) {
                    std::printf("PH128_FAIL_IMPULSE slc=%d n_in=%d rows=%d ri=%d mr=%d got=%.9g exp=%.9g\n",
                                slc ? 1 : 0, n_in, rows, ri, mr, double(got), double(expv));
                    return false;
                }
            }
        }
        std::printf("PH128_OK slc=%d n_in=%d rows=%d impulse=1\n", slc ? 1 : 0, n_in, rows);
        return true;
    }
    double max_rel = 0.0;
    for (int mr = 0; mr < n_out; ++mr) {
        const int b64 = mr >> 6;
        const int sub8 = (mr >> 3) & 7;
        const int col_in_8 = mr & 7;
        const float ws = w_scales[mr] * out_scale;
        for (int ri = 0; ri < rows; ++ri) {
            double acc = 0.0;
            for (int p = 0; p < k128; ++p) {
                double pass_sum = 0.0;
                for (int ein = 0; ein < 128; ++ein) {
                    const int word = ein >> 2;
                    const int bj = ein & 3;
                    const int k4 = word & 3;
                    const int q = word >> 2;
                    const int u = q >> 1;
                    const int hi = q & 1;
                    const size_t idx = (size_t(b64) * size_t(k128) + size_t(p)) * 256u +
                                       size_t(sub8) * 32u + size_t(col_in_8) * 4u + size_t(k4);
                    u32 ww;
                    if (u == 0) ww = w_u4[idx].x;
                    else if (u == 1) ww = w_u4[idx].y;
                    else if (u == 2) ww = w_u4[idx].z;
                    else ww = w_u4[idx].w;
                    const int nib = int((ww >> (8 * bj + (hi ? 4 : 0))) & 0xFu);
                    const u32 xword = x_u32[size_t(ri) * size_t(k_u32) + size_t((p * 128 + ein) >> 2)];
                    const int xb = int((xword >> (8 * (ein & 3))) & 0xFFu);
                    pass_sum += double(nib) * double(xb - 128);
                }
                acc += (pass_sum + double(h_bias[size_t(ri) * size_t(k128) + size_t(p)])) *
                       double(h_scale[size_t(ri) * size_t(k128) + size_t(p)]);
            }
            const double ref = acc * double(ws);
            const double got = double(y[size_t(ri) * size_t(n_out) + size_t(mr)]);
            const double rel = std::fabs(got - ref) / (1.0 + std::fabs(ref));
            if (rel > max_rel) max_rel = rel;
            if (rel > 1e-4) {
                std::printf("PH128_FAIL_NUM slc=%d n_in=%d rows=%d ri=%d mr=%d got=%.9g ref=%.9g rel=%.3g\n",
                            slc ? 1 : 0, n_in, rows, ri, mr, got, ref, rel);
                return false;
            }
        }
    }
    std::printf("PH128_OK slc=%d n_in=%d rows=%d max_rel=%.3g\n", slc ? 1 : 0, n_in, rows, max_rel);
    return true;
}

// Simulates imma_u3_g256_dense_rN_prequant_kernel<4> and the contracted
// imma_u3_g256_dense_r8_16row_logits_kernel and requires strict 0-ULP bit-equality.
static bool run_u3_case(int rows, int logical_n_out, uint64_t seed) {
    const int n_pad = ((logical_n_out + 63) / 64) * 64;
    const int b64_cnt = n_pad / 64;
    const int blocks = (logical_n_out + 63) / 64;
    std::vector<U4> w_u4(size_t(b64_cnt) * 12u * 256u);
    std::vector<U2> w_meta(size_t(b64_cnt) * 256u);
    std::vector<u32> x_u32(size_t(rows) * 512u);
    std::vector<float> x_scales(rows);
    uint64_t st = seed;
    for (auto& v : w_u4) v = U4{u32(sm64(st)), u32(sm64(st)), u32(sm64(st)), u32(sm64(st))};
    auto gen_meta = [&]() -> u32 {
        const uint32_t exp = 9u + uint32_t(sm64(st) % 5u);
        const uint32_t mant = uint32_t(sm64(st) & 0x3FFu);
        const uint32_t h = (exp << 10) | mant;
        const uint32_t usum = uint32_t(sm64(st) % 1793u);
        return (usum << 16) | h;
    };
    for (auto& m : w_meta) { m.x = gen_meta(); m.y = gen_meta(); }
    for (auto& v : x_u32) v = u32(sm64(st));
    for (auto& s : x_scales) s = 0.01f + 0.09f * float(sm64(st) & 0xFFFFFFu) / float(0xFFFFFFu);
    const float out_scale = ((seed & 1u) != 0u) ? 1.0f : 0.5f;
    std::vector<u32> sxs(size_t(rows) * 8u, 0u);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < 8; ++g) {
            u32 s = 0u;
            for (int w = 0; w < 64; ++w) {
                const u32 xv = x_u32[size_t(r) * 512u + size_t(g) * 64u + size_t(w)];
                s += (xv & 0xFFu) + ((xv >> 8) & 0xFFu) + ((xv >> 16) & 0xFFu) + ((xv >> 24) & 0xFFu);
            }
            sxs[size_t(r) * 8u + size_t(g)] = s;
        }
    }
    std::vector<float> y_ref(size_t(rows) * size_t(logical_n_out), 0.0f);
    std::vector<uint8_t> wr_ref(size_t(rows) * size_t(logical_n_out), 0u);

    // ---- reference: imma_u3_g256_dense_rN_prequant_kernel<4> ----
    for (int b64 = 0; b64 < blocks; ++b64) {
        for (int by = 0; by < (rows + 3) / 4; ++by) {
            const int row_base = by * 4;
            const int rem = std::min(4, rows - row_base);
            if (rem <= 0) continue;
            std::vector<float> acc(size_t(64) * 4u * size_t(rem), 0.0f);
            for (int r = 0; r < 64; ++r) {
                const int col = b64 * 64 + r;
                if (col >= n_pad) break;
                for (int k4 = 0; k4 < 4; ++k4) {
                    const int tid = r * 4 + k4;
                    u32 a[4] = {0u, 0u, 0u, 0u};
                    float ac[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    const size_t wb = size_t(b64) * 12u * 256u + size_t(tid);
                    for (int step = 0; step < 4; ++step) {
                        const int g = step >> 1;
                        const int c = step & 1;
                        const int gidx = g * 4 + k4;
                        const U4 wa = w_u4[wb + size_t(step * 3 + 0) * 256u];
                        const U4 wv = w_u4[wb + size_t(step * 3 + 1) * 256u];
                        const U4 wc = w_u4[wb + size_t(step * 3 + 2) * 256u];
                        const Triplet tr[4] = {
                            {wa.x, wa.y, wa.z},
                            {wa.w, wv.x, wv.y},
                            {wv.z, wv.w, wc.x},
                            {wc.y, wc.z, wc.w}
                        };
                        for (int t = 0; t < 4; ++t) {
                            const size_t xw_off = size_t(gidx) * 64u + size_t(c) * 32u + size_t(t) * 8u;
                            for (int ri = 0; ri < rem; ++ri) {
                                u3_dp12_single(tr[t], &x_u32[size_t(row_base + ri) * 512u + xw_off], a[ri]);
                            }
                        }
                        if (c == 1) {
                            const U2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
                            const u32 m = (g == 0) ? wm.x : wm.y;
                            const float sc = half_to_float(uint16_t(m & 0xFFFFu));
                            const u32 wsu8 = (m >> 16) << 8;
                            for (int ri = 0; ri < rem; ++ri) {
                                const u32 expr = (a[ri] << 1) - wsu8 -
                                    sxs[size_t(row_base + ri) * 8u + size_t(gidx)] * 7u + 256u * 896u;
                                ac[ri] = std::fmaf(float(i32(expr)), sc, ac[ri]);
                                a[ri] = 0u;
                            }
                        }
                    }
                    for (int ri = 0; ri < rem; ++ri) {
                        acc[(size_t(r) * 4u + size_t(k4)) * size_t(rem) + size_t(ri)] = ac[ri];
                    }
                }
            }
            for (int r = 0; r < 64; ++r) {
                const int col = b64 * 64 + r;
                if (col >= logical_n_out) continue;
                for (int ri = 0; ri < rem; ++ri) {
                    const float v0 = acc[(size_t(r) * 4u + 0u) * size_t(rem) + size_t(ri)];
                    const float v1 = acc[(size_t(r) * 4u + 1u) * size_t(rem) + size_t(ri)];
                    const float v2 = acc[(size_t(r) * 4u + 2u) * size_t(rem) + size_t(ri)];
                    const float v3 = acc[(size_t(r) * 4u + 3u) * size_t(rem) + size_t(ri)];
                    const float red = (v0 + v1) + (v2 + v3);
                    const size_t oi = size_t(row_base + ri) * size_t(logical_n_out) + size_t(col);
                    y_ref[oi] = red * (x_scales[row_base + ri] * out_scale);
                    wr_ref[oi] = 1u;
                }
            }
        }
    }

    // ---- contracted kernel: imma_u3_g256_dense_r8_16row_logits_kernel ----
    const size_t nout_tot = size_t(rows) * size_t(logical_n_out);
    std::vector<float> y_new(nout_tot + 256u, 9876.5f);
    std::vector<uint8_t> wr_new(nout_tot, 0u);
    const int gridx = n_pad / 16;
    const int gridy = (rows + 7) / 8;
    for (int b16 = 0; b16 < gridx; ++b16) {
        const int b64 = b16 >> 2;
        const int sub4 = b16 & 3;
        if (b64 >= blocks) continue;
        for (int by = 0; by < gridy; ++by) {
            const int row_base = by * 8;
            const int rem = std::min(8, rows - row_base);
            if (rem <= 0) continue;
            float acc0[4][16][4] = {};
            float acc1[4][16][4] = {};
            for (int g = 0; g < 2; ++g) {
                u32 alane[4][16][4][2] = {};
                for (int seg = 0; seg < 2; ++seg) {
                    const int step = g * 2 + seg;
                    for (int r16 = 0; r16 < 16; ++r16) {
                        for (int k4 = 0; k4 < 4; ++k4) {
                            const int lt64 = r16 * 4 + k4;
                            const size_t wb = size_t(b64) * 12u * 256u +
                                              size_t(sub4) * 64u + size_t(lt64);
                            const U4 wa = w_u4[wb + size_t(step * 3 + 0) * 256u];
                            const U4 wv = w_u4[wb + size_t(step * 3 + 1) * 256u];
                            const U4 wc = w_u4[wb + size_t(step * 3 + 2) * 256u];
                            const Triplet tr[4] = {
                                {wa.x, wa.y, wa.z},
                                {wa.w, wv.x, wv.y},
                                {wv.z, wv.w, wc.x},
                                {wc.y, wc.z, wc.w}
                            };
                            for (int grp = 0; grp < 4; ++grp) {
                                const int my_r0 = grp * 2;
                                const int rem_g = (my_r0 < rem) ? std::min(2, rem - my_r0) : 0;
                                if (rem_g <= 0) continue;
                                const int gidx = g * 4 + k4;
                                for (int c_idx = 0; c_idx < 4; ++c_idx) {
                                    const size_t xw_off = size_t(gidx) * 64u +
                                                          size_t(seg) * 32u + size_t(c_idx) * 8u;
                                    for (int rr = 0; rr < rem_g; ++rr) {
                                        const int row = row_base + my_r0 + rr;
                                        u3_dp12_single(tr[c_idx],
                                            &x_u32[size_t(row) * 512u + xw_off],
                                            alane[grp][r16][k4][rr]);
                                    }
                                }
                                if (seg == 1) {
                                    const U2 wm = w_meta[size_t(b64) * 256u +
                                                         size_t(sub4) * 64u + size_t(lt64)];
                                    const u32 m = (g == 0) ? wm.x : wm.y;
                                    const float sc = half_to_float(uint16_t(m & 0xFFFFu));
                                    const u32 wsu8 = (m >> 16) << 8;
                                    for (int rr = 0; rr < rem_g; ++rr) {
                                        const int row = row_base + my_r0 + rr;
                                        const u32 expr = (alane[grp][r16][k4][rr] << 1) - wsu8 -
                                            sxs[size_t(row) * 8u + size_t(gidx)] * 7u + 256u * 896u;
                                        if (rr == 0) {
                                            acc0[grp][r16][k4] = std::fmaf(float(i32(expr)), sc, acc0[grp][r16][k4]);
                                        } else {
                                            acc1[grp][r16][k4] = std::fmaf(float(i32(expr)), sc, acc1[grp][r16][k4]);
                                        }
                                        alane[grp][r16][k4][rr] = 0u;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for (int grp = 0; grp < 4; ++grp) {
                const int my_r0 = grp * 2;
                const int rem_g = (my_r0 < rem) ? std::min(2, rem - my_r0) : 0;
                if (rem_g <= 0) continue;
                for (int r16 = 0; r16 < 16; ++r16) {
                    const int row_out = b16 * 16 + r16;
                    if (row_out >= logical_n_out) continue;
                    const float red0 = (acc0[grp][r16][0] + acc0[grp][r16][1]) +
                                       (acc0[grp][r16][2] + acc0[grp][r16][3]);
                    const float red1 = (acc1[grp][r16][0] + acc1[grp][r16][1]) +
                                       (acc1[grp][r16][2] + acc1[grp][r16][3]);
                    const int row0 = row_base + my_r0;
                    if (rem_g >= 1) {
                        const size_t oi = size_t(row0) * size_t(logical_n_out) + size_t(row_out);
                        y_new[oi] = red0 * (x_scales[row0] * out_scale);
                        wr_new[oi] = 1u;
                    }
                    if (rem_g >= 2) {
                        const int row1 = row0 + 1;
                        const size_t oi = size_t(row1) * size_t(logical_n_out) + size_t(row_out);
                        y_new[oi] = red1 * (x_scales[row1] * out_scale);
                        wr_new[oi] = 1u;
                    }
                }
            }
        }
    }
    for (size_t i = 0; i < nout_tot; ++i) {
        if (!wr_new[i] || !wr_ref[i]) {
            std::printf("U3_FAIL_UNWRITTEN rows=%d n_out=%d idx=%zu\n", rows, logical_n_out, i);
            return false;
        }
    }
    for (size_t i = nout_tot; i < y_new.size(); ++i) {
        if (y_new[i] != 9876.5f) {
            std::printf("U3_FAIL_CANARY rows=%d n_out=%d idx=%zu val=%.9g\n",
                        rows, logical_n_out, i - nout_tot, double(y_new[i]));
            return false;
        }
    }
    for (size_t i = 0; i < nout_tot; ++i) {
        if (std::memcmp(&y_ref[i], &y_new[i], sizeof(float)) != 0) {
            const int ri = int(i / size_t(logical_n_out));
            const int col = int(i % size_t(logical_n_out));
            u32 br = 0, bn = 0;
            std::memcpy(&br, &y_ref[i], 4);
            std::memcpy(&bn, &y_new[i], 4);
            std::printf("U3_FAIL_MISMATCH rows=%d n_out=%d ri=%d col=%d ref=%.9g(%08x) new=%.9g(%08x)\n",
                        rows, logical_n_out, ri, col, double(y_ref[i]), br, double(y_new[i]), bn);
            return false;
        }
    }
    std::printf("U3_OK rows=%d n_out=%d n_pad=%d\n", rows, logical_n_out, n_pad);
    return true;
}

int main() {
    int rc_ph = 0;
    for (int n_in : {2048, 4096}) {
        for (int rows : {9, 12, 15, 16}) {
            for (int slc = 0; slc < 2; ++slc) {
                uint64_t seed = 0x123456789ABCDEF0ULL ^ (uint64_t(n_in) << 32) ^
                                (uint64_t(rows) << 16) ^ uint64_t(slc);
                if (!run_ph128(n_in, 128, rows, slc != 0, false, 0, 0, 0, seed)) rc_ph = 1;
            }
        }
    }
    for (int slc = 0; slc < 2; ++slc) {
        if (!run_ph128(4096, 128, 16, slc != 0, true, 15, 127, 4095, 0x1111ULL)) rc_ph = 1;
        if (!run_ph128(4096, 128, 16, slc != 0, true, 9, 8, 128, 0x2222ULL)) rc_ph = 1;
    }
    if (rc_ph == 0) std::printf("PH128_ALL_OK\n");
    int rc_u3 = 0;
    uint64_t seed0 = 0xA5A5A5A5A5A5A5A5ULL;
    for (int rows : {5, 7, 8, 12}) {
        for (int nout : {64, 70, 128}) {
            seed0 = sm64(seed0);
            if (!run_u3_case(rows, nout, seed0)) rc_u3 = 1;
        }
    }
    if (rc_u3 == 0) std::printf("U3_ALL_OK\n");
    return (rc_ph == 0 && rc_u3 == 0) ? 0 : 1;
}
"""


# =============================================================================
# Clean contract fixture + 12 single-fault mutants (R4 calibration)
# =============================================================================

CLEAN_FIXTURE = r"""
#include <cstdlib>
#include <cstdio>

static inline bool imma_musa_u3_dense_r8_logits_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_U3_DENSE_R8_LOGITS");
    if (!v || v[0] == '\0') return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr, "FATAL: invalid HERD_MUSA_U3_DENSE_R8_LOGITS='%s'\n", v);
    std::abort();
}

bool imma_u3_lmhead_argmax(const ImmaU4DenseMeta& w, const float* x, int rows, void* out_likeliest,
                           void* scratch, size_t scratch_bytes, void* stream, float out_scale,
                           int logical_n_out_override) {
    if (!w.base || !w.is_u3 || !x || !out_likeliest || !scratch || !stream) return false;
    if (rows < 1 || rows > 16 || w.n_in != 2048 || w.n_out < 64) return false;
    if (use_inline_quant) {
        if (rows == 1) { imma_u3_g256_dense_r1_inline_f32_argmax_kernel<<<unsigned(blocks), 256, 0, st>>>(w_u4, w_meta, x, d_bmax, d_bidx, d_bsum, eff_n_out, out_scale); }
        else if (rows == 2) { imma_u3_g256_dense_rN_argmax_kernel<2, true><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>(w_u4, w_meta, x, nullptr, nullptr, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale); }
        else { imma_u3_g256_dense_rN_argmax_kernel<4, true><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(w_u4, w_meta, x, nullptr, nullptr, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale); }
    } else {
        if (rows == 1) {
            imma_u3_g256_dense_r1_argmax_kernel<<<unsigned(blocks), 256, 0, st>>>(w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, eff_n_out, out_scale);
        } else if (rows == 2) {
            imma_u3_g256_dense_rN_argmax_kernel<2><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>(w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
        } else {
            bool launched_r8_fast = false;
            if (rows >= 5 && rows <= 8 && imma_musa_u3_lmhead_r8_32row_enabled()) {
                const int blocks32 = (eff_n_out + 31) / 32;
                imma_u3_g256_dense_r8_32row_argmax_kernel<<<dim3(unsigned(blocks32), 1u), 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, blocks32, eff_n_out, rows, out_scale);
                launched_r8_fast = true;
            }
            if (!launched_r8_fast && rows >= 5 && rows <= 8 && imma_musa_u3_lmhead_r8_16row_enabled()) {
                const int blocks16 = (eff_n_out + 15) / 16;
                imma_u3_g256_dense_r8_16row_argmax_kernel<<<dim3(unsigned(blocks16), 1u), 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, blocks16, eff_n_out, rows, out_scale);
                launched_r8_fast = true;
            }
            if (!launched_r8_fast) {
                if (rows <= 4 || imma_musa_u3_lmhead_r8_split4_enabled()) {
                    imma_u3_g256_dense_rN_argmax_kernel<4><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(
                        w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
                } else {
                    imma_u3_g256_dense_r8_argmax_kernel<<<dim3(unsigned(blocks), unsigned((rows + 7) / 8)), 256, 0, st>>>(
                        w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
                }
            }
        }
    }
    imma_u3_argmax_final_kernel<<<dim3(1u, unsigned(rows)), 512, 0, st>>>(d_bmax, d_bidx, d_bsum, final_blocks, eff_n_out, lm_out);
    return true;
}

bool imma_u4_dense_decode_prequant(const ImmaU4DenseMeta& w, const ImmaCompactX& cx, float* y,
                                   void* stream, float out_scale) {
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (w.is_u3) {
        const int blocks = n_pad / 64;
        if (cx.rows == 1) {
            imma_u3_g256_dense_r1_prequant_kernel<<<unsigned(blocks), 256, 0, st>>>(
                w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, out_scale);
        } else if (cx.rows == 2) {
            imma_u3_g256_dense_rN_prequant_kernel<2><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>(
                w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, cx.rows, out_scale);
        } else {
            if (cx.rows >= 5 && cx.rows <= 8 && imma_musa_u3_dense_r8_logits_enabled()) {
                imma_u3_g256_dense_r8_16row_logits_kernel<<<dim3(unsigned((n_pad + 15) / 16), unsigned((cx.rows + 7) / 8)), 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, cx.rows, out_scale);
            } else {
                imma_u3_g256_dense_rN_prequant_kernel<4><<<dim3(unsigned(blocks), unsigned((cx.rows + 3) / 4)), 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, cx.rows, out_scale);
            }
        }
        return true;
    }
    if (dense_256cta_on && cx.rows >= 1 && cx.rows <= 8 && n_pad >= 1024 &&
        (n_pad <= 4096 || (cx.rows >= 5 && n_pad <= 16384)) && ((w.n_in & 1023) == 0)) {
        imma_u4_c64_prequant_256cta_rN_kernel<8><<<blocks8, 256, 0, st>>>(w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        return true;
    }
    return true;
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
    const int k_sub = tid >> 5;
    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : ((R == 8) ? 64 : 32));
    constexpr int k_p = kStride >> 5;
    const int r_grp = k_sub / k_p;
    const int kt = k_sub & (k_p - 1);
    const int r_base = r_grp * 2;
    __shared__ union {
        uint32_t sx[512];
        float sr_f[R][k_p * 8];
    } sm;
    __shared__ float s_hsc[16];
    __shared__ int32_t s_hbi[16];
    __shared__ int32_t s_ep[4];
    static_assert(sizeof(sm) + sizeof(s_hsc) + sizeof(s_hbi) + sizeof(s_ep) == 2192u,
                  "PerHead128 256cta rN raw SMEM must stay <= 2,192 B (<< 2,500 B)");
    auto load_chunk = [&](int p) {
        const int ltid = int(threadIdx.x);
        if constexpr (R == 2) {
            sm.sx[ltid] = x_u32[p * 256 + ltid];
        } else if constexpr (R == 4) {
            sm.sx[ltid] = x_u32[p * 128 + (ltid & 127)];
        } else if constexpr (R == 8) {
            const int ri = ltid >> 6;
            const int wi = ltid & 63;
            sm.sx[ri * 64 + wi] = x_u32[ri * 64 + p * 64 + wi];
        } else {
            const int ri = ltid >> 4;
            const int wi = ltid & 15;
            const int off = p * 32 + wi;
            sm.sx[ri * 32 + wi]        = (ri < rows) ? x_u32[size_t(ri) * size_t(n_in >> 2) + size_t(off)]        : 0x80808080u;
            sm.sx[ri * 32 + 16 + wi]   = (ri < rows) ? x_u32[size_t(ri) * size_t(n_in >> 2) + size_t(off + 16)]   : 0x80808080u;
        }
    };
    load_chunk(0);
    __syncthreads();
    return;
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_perhead128_256cta_slc_rN_kernel(const uint4* __restrict__ w_u4,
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
        float sf[512];
        float sr_f[R][k_p * 8];
    } sm;
    __shared__ int32_t s_ep[4];
    static_assert(sizeof(sm) + sizeof(s_ep) == 2064u,
                  "PerHead128 256cta slc rN raw SMEM must stay <= 2,064 B");
    return;
}

bool imma_u4_dense_decode_perhead128(const ImmaU4DenseMeta& w, const ImmaPerHead128X& px, float* y,
                                     void* stream, float out_scale) {
    if (!w.base || w.asym_group != 0 || w.smooth_off != 0u || w.is_u3) return false;
    if (!px.x_u32 || !px.h_scale || !px.h_bias || !y || !stream) return false;
    if (px.n_in != w.n_in || (w.n_in != 2048 && w.n_in != 4096) || px.rows < 1 || px.rows > 16) return false;
    if (imma_musa_wo_slc_direct_enabled()) {
        if (px.rows <= 2) {
            imma_u4_c64_perhead128_256cta_slc_rN_kernel<2><<<blocks8, 256, 0, st>>>(w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        } else if (px.rows <= 4) {
            imma_u4_c64_perhead128_256cta_slc_rN_kernel<4><<<blocks8, 256, 0, st>>>(w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        } else if (px.rows <= 8) {
            imma_u4_c64_perhead128_256cta_slc_rN_kernel<8><<<blocks8, 256, 0, st>>>(w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        } else {
            imma_u4_c64_perhead128_256cta_slc_rN_kernel<16><<<blocks8, 256, 0, st>>>(w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        }
    } else if (px.rows <= 2) {
        imma_u4_c64_perhead128_256cta_rN_kernel<2><<<blocks8, 256, 0, st>>>(w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
    } else if (px.rows <= 4) {
        imma_u4_c64_perhead128_256cta_rN_kernel<4><<<blocks8, 256, 0, st>>>(w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
    } else if (px.rows <= 8) {
        imma_u4_c64_perhead128_256cta_rN_kernel<8><<<blocks8, 256, 0, st>>>(w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
    } else {
        imma_u4_c64_perhead128_256cta_rN_kernel<16><<<blocks8, 256, 0, st>>>(w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
    }
    return true;
}

__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_r8_16row_logits_kernel(const uint4* __restrict__ w_u4,
                                          const uint2* __restrict__ w_meta,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          float* __restrict__ y,
                                          int logical_n_out, int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b16 = int(blockIdx.x);
    const int b64 = b16 >> 2;
    const int sub4 = b16 & 3;
    const int row_base = int(blockIdx.y) * 8;
    const int rem = min(8, total_rows - row_base);
    const int grp = tid >> 6;
    const int lt64 = tid & 63;
    const int r16 = lt64 >> 2;
    const int k4 = lt64 & 3;
    constexpr int kRowStride = 36;
    __shared__ union {
        struct {
            uint32_t sx[8 * kRowStride];
            uint32_t s_w[3][64];
        } work;
        uint32_t sm[8][16];
    } u;
    __shared__ uint32_t sxs[8 * 4];
    float acc0 = 0.0f, acc1 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u;
    for (int step = 0; step < 4; ++step) {
        u3_dp12_u4_rN<2, kRowStride>(a0, a1, a0, u.work.sx, k4 * 9, rem, a0, a1, a0, a1);
        if ((step & 1) == 1) {
            const uint2 wm = w_meta[size_t(b64) * 256u + size_t(sub4 * 64 + lt64)];
            const uint32_t m = ((step >> 1) == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[grp * 4 + k4] * 7u + 256u * 896u)), sc, acc0);
            if (1 < rem) acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[(grp * 2 + 1) * 4 + k4] * 7u + 256u * 896u)), sc, acc1);
            a0 = 0u; a1 = 0u;
        }
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    const int my_r0 = grp * 2;
    const int rem_g = (my_r0 < rem) ? min(2, rem - my_r0) : 0;
    const int row_out = b16 * 16 + r16;
    if (k4 == 0) {
        if (row_out < logical_n_out) {
            if (rem_g >= 1) y[size_t(row_base + my_r0) * size_t(logical_n_out) + size_t(row_out)] =
                acc0 * (x_scales[row_base + my_r0] * out_scale);
            if (rem_g >= 2) y[size_t(row_base + my_r0 + 1) * size_t(logical_n_out) + size_t(row_out)] =
                acc1 * (x_scales[row_base + my_r0 + 1] * out_scale);
        }
    }
}
"""


def build_mutants(fixture: str) -> List[Tuple[str, str]]:
    muts: List[Tuple[str, str]] = []

    def rep(src: str, old: str, new: str, name: str, count: int = 1) -> str:
        if old not in src:
            raise AssertionError(f"mutant {name}: anchor not found: {old[:80]!r}")
        return src.replace(old, new, count)

    muts.append(("M01_SPLIT4_BACK_TO_ROWS8",
                 rep(fixture, "rows <= 4 || imma_musa_u3_lmhead_r8_split4_enabled()",
                     "rows <= 4 || (rows <= 8 && imma_musa_u3_lmhead_r8_split4_enabled())",
                     "M01")))
    muts.append(("M02_DENSE256_BACK_TO_NPAD4096",
                 rep(fixture, "(n_pad <= 4096 || (cx.rows >= 5 && n_pad <= 16384))", "(n_pad <= 4096)",
                     "M02")))
    muts.append(("M03_PH128_RN_MISSING_R16_ASSERT",
                 rep(fixture, "static_assert(R == 2 || R == 4 || R == 8 || R == 16);",
                     "static_assert(R == 2 || R == 4 || R == 8);", "M03")))
    # M04: second occurrence (slc kernel) missing R==16 assert
    first = fixture.find("static_assert(R == 2 || R == 4 || R == 8 || R == 16);")
    second = fixture.find("static_assert(R == 2 || R == 4 || R == 8 || R == 16);", first + 1)
    assert first >= 0 and second > first
    m04 = fixture[:second] + "static_assert(R == 2 || R == 4 || R == 8);" + \
        fixture[second + len("static_assert(R == 2 || R == 4 || R == 8 || R == 16);"):]
    muts.append(("M04_PH128_SLC_MISSING_R16_ASSERT", m04))
    muts.append(("M05_PH128_KSTRIDE_R16_WRONG_64",
                 rep(fixture, "((R == 8) ? 64 : 32)", "((R == 8) ? 64 : 64)", "M05")))
    m06 = fixture
    m06 = m06.replace(
        "sm.sx[ri * 32 + wi]        = (ri < rows) ? x_u32[size_t(ri) * size_t(n_in >> 2) + size_t(off)]        : 0x80808080u;",
        "sm.sx[ri * 32 + wi]        = x_u32[size_t(ri) * size_t(n_in >> 2) + size_t(off)];")
    m06 = m06.replace(
        "sm.sx[ri * 32 + 16 + wi]   = (ri < rows) ? x_u32[size_t(ri) * size_t(n_in >> 2) + size_t(off + 16)]   : 0x80808080u;",
        "sm.sx[ri * 32 + 16 + wi]   = x_u32[size_t(ri) * size_t(n_in >> 2) + size_t(off + 16)];")
    assert m06 != fixture
    muts.append(("M06_PH128_R16_LOAD_NO_OOB_GUARD", m06))
    muts.append(("M07_PH128_DISPATCH_BACK_TO_ROWS8",
                 rep(fixture, "px.rows > 16", "px.rows > 8", "M07")))
    muts.append(("M08_PH128_MISSING_SLC_R16_DISPATCH",
                 rep(fixture, "imma_u4_c64_perhead128_256cta_slc_rN_kernel<16>",
                     "imma_u4_c64_perhead128_256cta_slc_rN_kernel<8>", "M08")))
    muts.append(("M09_ENV_INVALID_NO_ABORT",
                 rep(fixture, "std::abort();", "return false;", "M09")))
    muts.append(("M10_R8_16ROW_LOGITS_SMEM_BLOAT",
                 rep(fixture, "__shared__ uint32_t sxs[8 * 4];", "__shared__ uint32_t sxs[8 * 8];", "M10")))
    muts.append(("M11_R8_16ROW_LOGITS_NO_OUT_GUARD",
                 rep(fixture, "if (row_out < logical_n_out) {", "if (true) {", "M11")))
    m12 = re.sub(
        r"if\s*\(cx\.rows\s*>=\s*5\s*&&\s*cx\.rows\s*<=\s*8\s*&&\s*imma_musa_u3_dense_r8_logits_enabled\(\)\)\s*\{.*?\}\s*else\s*\{",
        "",
        fixture,
        count=1,
        flags=re.S,
    )
    # remove the now-unmatched closing brace of the else block
    if m12 != fixture:
        idx = m12.find("imma_u3_g256_dense_rN_prequant_kernel<4>")
        end = m12.find("}", idx)
        if end > 0:
            m12 = m12[:end] + m12[end + 1:]
    else:
        raise AssertionError("mutant M12: dispatch anchor not found")
    muts.append(("M12_MISSING_R8_16ROW_LOGITS_DISPATCH", m12))
    return muts


# =============================================================================
# Test cases
# =============================================================================

class TestWaveX19cLmhead16Wo16U3Logits(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = U4_HIP.read_text()
        cls.clean = strip_comments(cls.raw)

    def _fail_if(self, errs: List[Tuple[str, str]], label: str) -> None:
        if errs:
            msg = "\n".join(f"  - [{c}] {m}" for c, m in errs)
            self.fail(f"{label} failed with {len(errs)} violation(s):\n{msg}")

    def test_r1_lmhead16_split4_dispatch_and_dense_256cta_npad16384(self) -> None:
        errs: List[Tuple[str, str]] = []
        audit_r1(self.clean, errs)
        self._fail_if(errs, "R1_LMHEAD16_SPLIT4_DISPATCH_AND_DENSE_256CTA_NPAD16384")

    def test_r2_perhead128_wo_r16_smem_and_slc_kernels_contract(self) -> None:
        errs: List[Tuple[str, str]] = []
        audit_r2(self.clean, errs)
        self._fail_if(errs, "R2_PERHEAD128_WO_R16_SMEM_AND_SLC_KERNELS_CONTRACT")

    def test_r3_u3_r8_16row_logits_kernel_env_and_cpp20_0ulp_oracle(self) -> None:
        errs: List[Tuple[str, str]] = []
        audit_r3_static(self.clean, errs)
        self._fail_if(errs, "R3_U3_R8_16ROW_LOGITS_KERNEL_ENV_AND_CPP20_0ULP_ORACLE")

        # 1) Env switch fail-closed CCT (10 coordinates)
        env_fn = extract_plain_fn(self.clean, "imma_musa_u3_dense_r8_logits_enabled")
        self.assertIsNotNone(env_fn, "imma_musa_u3_dense_r8_logits_enabled missing")
        cct_src = (
            "#include <cstdlib>\n#include <cstdio>\n"
            + env_fn
            + '\nint main() { std::printf("%d\\n", imma_musa_u3_dense_r8_logits_enabled() ? 1 : 0); return 0; }\n'
        )
        cct_exe, cct_err = compile_cpp(cct_src, "x19c_env_cct")
        self.assertIsNotNone(cct_exe, f"env CCT compile failed: {cct_err}")
        valid_cases = [
            (None, "0"), ("", "0"), ("1", "1"), ("0", "0"),
        ]
        for val, want in valid_cases:
            env = os.environ.copy()
            env.pop("HERD_MUSA_U3_DENSE_R8_LOGITS", None)
            if val is not None:
                env["HERD_MUSA_U3_DENSE_R8_LOGITS"] = val
            r = subprocess.run([str(cct_exe)], env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(r.returncode, 0, f"valid env {val!r} aborted: {r.stderr[:300]}")
            self.assertEqual(r.stdout.strip(), want, f"env {val!r}: expected {want}, got {r.stdout!r}")
        for val in ("2", "-1", "true", "01", "1 ", "abc"):
            env = os.environ.copy()
            env["HERD_MUSA_U3_DENSE_R8_LOGITS"] = val
            r = subprocess.run([str(cct_exe)], env=env, capture_output=True, text=True, timeout=10)
            self.assertNotEqual(r.returncode, 0, f"illegal env {val!r} did not fail-closed")
            self.assertTrue((r.stderr or "").strip(), f"illegal env {val!r} produced no diagnostic")

        # 2) C++20 behavioral oracle: PH128 R=16 (SMEM & SLC) + U3 r8_16row_logits 0-ULP
        oracle_exe, oracle_err = compile_cpp(ORACLE_CPP, "x19c_oracle")
        self.assertIsNotNone(oracle_exe, f"oracle compile failed: {oracle_err[:1200]}")
        r = subprocess.run([str(oracle_exe)], capture_output=True, text=True, timeout=120)
        if r.returncode != 0 or "PH128_ALL_OK" not in r.stdout or "U3_ALL_OK" not in r.stdout:
            self.fail(
                f"C++20 oracle failed rc={r.returncode}\nSTDOUT:\n{r.stdout[-4000:]}\nSTDERR:\n{r.stderr[-1000:]}"
            )

    def test_r4_adversarial_12_single_fault_mutants(self) -> None:
        cal_errs: List[Tuple[str, str]] = []
        audit_source(CLEAN_FIXTURE, cal_errs)
        self.assertEqual(
            cal_errs, [],
            "clean fixture self-check failed (audit false positives):\n" +
            "\n".join(f"  - [{c}] {m}" for c, m in cal_errs),
        )
        muts = build_mutants(CLEAN_FIXTURE)
        self.assertEqual(len(muts), 12)
        kills: List[str] = []
        for name, msrc in muts:
            errs: List[Tuple[str, str]] = []
            audit_source(msrc, errs)
            self.assertTrue(errs, f"mutant {name} escaped audit undetected")
            kills.append(f"{name}->{[c for c, _ in errs][:2]}")
        print(f"MUTANTS_KILLED {len(kills)}/{len(muts)}: " + "; ".join(kills))


if __name__ == "__main__":
    unittest.main(verbosity=2)
