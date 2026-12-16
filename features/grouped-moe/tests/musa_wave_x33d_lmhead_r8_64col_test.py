#!/usr/bin/env python3
"""Wave X33-D adversarial QA suite (pure CPU).

Contract under test (features/grouped-moe/src/imma_u4_experts.hip):
  R1 static & resource invariants:
    - u3_dp12_u4_r8_full<int RowStride=132>: 8-row 4xdp2 sliding 3-bit unpack,
      do_row(0..3) -> asm volatile("" ::: "memory") -> do_row(4..7) per dp2,
      dp2 offsets {0,2,4,6}, exact masks identical to u3_dp12_u4_rN, fence between dp2 #2 and #3.
    - u3_stream128_u4_r8_full: 2-deep uint4 streaming (wp[0], wp[stride]),
      #pragma unroll 1 4-iter loop, single-operand "+R"(c) pin only.
    - u3_load_prequant_r8_full: no `rem` branch, 8-row tile load, 32-thread sxs accumulate,
      >=2 convergent __syncthreads(), 0 shfl.
    - imma_u3_g256_dense_r8_64col_argmax_kernel<bool SWIZZLE_XY = false>:
      __launch_bounds__(256, 2), 0 __shfl*, 0 atomic/threadfence,
      strict early-return `if (row_base + 8 > total_rows) return;`,
      SWIZZLE_XY maps b64/row_base, calls both R8 helpers,
      single-operand "+R" pins only (mp_21 erratum: no multi-"+R" in one asm),
      native SFU herd::musa_math::expf_fast (no slow expf),
      raw SMEM <= 4608 B.
    - imma_musa_u3_lmhead_r8_64col_enabled(): fail-closed toggle on
      HERD_MUSA_U3_LMHEAD_R8_64COL. Default ON (unset/""/"1" -> true, "0" -> false,
      invalid -> stderr + abort).
    - Host imma_u3_lmhead_argmax dispatch:
      r8_64col launch is guarded by `!launched_r8_fast && rows >= 8 && rows <= 16 &&
      (rows & 7) == 0 && toggle`, ordered AFTER r8_32row/r8_16row and BEFORE the
      split4 fallback, uses swizzle toggle to choose <true> dim3(rows/8, blocks) vs
      <false> dim3(blocks, rows/8), sets launched_r8_fast = true and keeps final_blocks = blocks.
  R2 10-point fail-closed env CCT (subprocess, unset/""/"1"/"0" + 6 invalid).
  R3 true C++20 UBSan 256-fiber 0-ULP bit-exact oracle:
    live new kernel vs live split4 reference imma_u3_g256_dense_rN_argmax_kernel<4,false,false>
    over rows {8,16} x SWIZZLE_XY {false,true} x logical_n_out {64,65,127,128,130}
    (tail masking, all-negative logits, all-tie tie-break, subnormal half scales,
    zero x_scales, >20 exp cutoff) + guard canaries + negative witnesses.
  R4 >=14 single-fault mutants killed with exact rule IDs.
"""

import hashlib
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
HIP_PATH = REPO_ROOT / "features/grouped-moe/src/imma_u4_experts.hip"
CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_x33d_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SMEM_BUDGET_B = 4608
ENV_VAR = "HERD_MUSA_U3_LMHEAD_R8_64COL"
ENV_FN = "imma_musa_u3_lmhead_r8_64col_enabled"
KERNEL_NAME = "imma_u3_g256_dense_r8_64col_argmax_kernel"


# ---------------------------------------------------------------------------
# Source parsing helpers
# ---------------------------------------------------------------------------

def strip_comments(s: str) -> str:
    out: List[str] = []
    i, n = 0, len(s)
    state = "normal"
    while i < n:
        c = s[i]
        if state == "normal":
            if c == "/" and i + 1 < n and s[i + 1] == "/":
                state = "line"
                i += 2
                continue
            if c == "/" and i + 1 < n and s[i + 1] == "*":
                state = "block"
                i += 2
                continue
            if c == '"':
                state = "str"
                out.append(c)
                i += 1
                continue
            if c == "'":
                state = "chr"
                out.append(c)
                i += 1
                continue
            out.append(c)
            i += 1
        elif state == "line":
            if c == "\n":
                out.append("\n")
                state = "normal"
            i += 1
        elif state == "block":
            if c == "*" and i + 1 < n and s[i + 1] == "/":
                state = "normal"
                i += 2
            else:
                if c == "\n":
                    out.append("\n")
                i += 1
        elif state == "str":
            out.append(c)
            i += 1
            if c == "\\" and i < n:
                out.append(s[i])
                i += 1
            elif c == '"':
                state = "normal"
        elif state == "chr":
            out.append(c)
            i += 1
            if c == "\\" and i < n:
                out.append(s[i])
                i += 1
            elif c == "'":
                state = "normal"
    return "".join(out)


def find_matching(s: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    if open_pos < 0 or open_pos >= len(s) or s[open_pos] != open_ch:
        return -1
    depth = 0
    i = open_pos
    n = len(s)
    while i < n:
        c = s[i]
        if c == '"':
            i += 1
            while i < n:
                ch = s[i]
                i += 1
                if ch == "\\" and i < n:
                    i += 1
                elif ch == '"':
                    break
            continue
        if c == "'":
            i += 1
            while i < n:
                ch = s[i]
                i += 1
                if ch == "\\" and i < n:
                    i += 1
                elif ch == "'":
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


def nosp(s: str) -> str:
    return re.sub(r"\s+", "", s)


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def strip_asm_volatile(s: str) -> str:
    return re.sub(r"\basm\s+volatile\s*\([^;]*\);", "", s)


def split_top_level(s: str) -> List[str]:
    parts: List[str] = []
    depth_p = depth_b = depth_c = 0
    start = 0
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c == '"':
            i += 1
            while i < n:
                ch = s[i]
                i += 1
                if ch == "\\" and i < n:
                    i += 1
                elif ch == '"':
                    break
            continue
        if c == "'":
            i += 1
            while i < n:
                ch = s[i]
                i += 1
                if ch == "\\" and i < n:
                    i += 1
                elif ch == "'":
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
            depth_c += 1
        elif c == "}":
            depth_c -= 1
        elif c == "," and depth_p == 0 and depth_b == 0 and depth_c == 0:
            parts.append(s[start:i])
            start = i + 1
        i += 1
    tail = s[start:]
    if tail.strip() or parts:
        parts.append(tail)
    return parts


def _split_lines_back(src: str, pos: int) -> int:
    line_start = src.rfind("\n", 0, pos) + 1
    start = line_start
    while start > 0:
        prev_end = start - 1
        if src[prev_end] != "\n":
            break
        prev_start = src.rfind("\n", 0, prev_end) + 1
        prev_line = src[prev_start:prev_end].strip()
        if not prev_line:
            break
        if prev_line.endswith(";") or prev_line.endswith("}") or prev_line.endswith("{"):
            break
        if prev_line.startswith("#"):
            break
        if (prev_line.startswith("template") or prev_line.startswith("__")
                or prev_line.startswith("static") or prev_line.startswith("inline")
                or prev_line.startswith("constexpr")):
            start = prev_start
            continue
        if ("<" in prev_line and ">" not in prev_line) or ("," in prev_line and "(" not in prev_line):
            start = prev_start
            continue
        break
    return start


def extract_definition(src: str, name: str) -> Optional[str]:
    """Extract a top-level function/kernel definition (including template prefix)."""
    for m in re.finditer(r"\b" + re.escape(name) + r"\s*\(", src):
        pos = m.start()
        # Skip the word before name if it's not part of a definition (calls have no tail)
        op = src.find("(", m.end() - 1)
        cp = find_matching(src, op, "(", ")")
        if cp < 0:
            continue
        j = cp + 1
        while j < len(src) and src[j] in " \t\r\n":
            j += 1
        if j >= len(src):
            continue
        tail = src[j:j + 48]
        ok_tail = False
        if src[j] == "{":
            ok_tail = True
        elif re.match(r"(?:const\b|noexcept\b|override\b|final\b|volatile\b|__restrict\b|__restrict__\b|->|:)", tail):
            ok_tail = True
        if not ok_tail:
            continue
        k = j
        depth = 0
        found_brace = -1
        found_semi = -1
        while k < len(src):
            c = src[k]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            elif depth == 0:
                if c == "{":
                    found_brace = k
                    break
                if c == ";":
                    found_semi = k
                    break
            k += 1
        if found_brace < 0:
            continue
        if 0 <= found_semi < found_brace:
            continue
        if depth != 0:
            continue
        end = find_matching(src, found_brace, "{", "}")
        if end < 0:
            continue
        start = _split_lines_back(src, pos)
        return src[start:end + 1]
    return None


def extract_shared_decls(func_src: str) -> List[str]:
    decls: List[str] = []
    pos = 0
    while True:
        m = re.search(r"\b__shared__\b", func_src[pos:])
        if not m:
            break
        start = pos + m.start()
        i = start + len("__shared__")
        depth = 0
        while i < len(func_src):
            c = func_src[i]
            if c in "{(":
                depth += 1
            elif c in "})":
                depth -= 1
            elif c == ";" and depth == 0:
                decls.append(func_src[start:i + 1])
                pos = i + 1
                break
            i += 1
        else:
            break
    return decls


def compile_cpp(code: str, tag: str, flags: Optional[List[str]] = None) -> Tuple[Optional[pathlib.Path], str]:
    flags = flags or []
    h = hashlib.sha256((tag + "\n" + " ".join(flags) + "\n" + code).encode()).hexdigest()[:20]
    cpp = CACHE_DIR / f"{tag}_{h}.cpp"
    exe = CACHE_DIR / f"{tag}_{h}"
    if exe.exists():
        return exe, ""
    cpp.write_text(code)
    cmd = ["g++", "-std=c++20", *flags, str(cpp), "-o", str(exe)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        return None, f"g++ failed for {tag} rc={r.returncode}:\n{r.stderr[:4000]}"
    return exe, ""


_SMEM_CACHE: Dict[str, Tuple[Optional[int], str]] = {}


def measure_raw_smem(func_src: str, label: str, constexprs: Optional[List[str]] = None) -> Tuple[Optional[int], str]:
    decls = extract_shared_decls(func_src)
    if not decls:
        return None, f"{label}: no __shared__ declarations found"
    key = "\n".join(decls) + "||" + "\n".join(constexprs or [])
    if key in _SMEM_CACHE:
        return _SMEM_CACHE[key]
    lines: List[str] = []
    names: List[str] = []
    for d in decls:
        d2 = re.sub(r"^__shared__\s*", "", d.strip())
        if d2.endswith(";"):
            d2 = d2[:-1]
        d2 = re.sub(r"\b__shared__\b", "", d2)
        m_name = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)*$", d2)
        if not m_name:
            res = (None, f"{label}: cannot parse shared decl name: {d}")
            _SMEM_CACHE[key] = res
            return res
        vname = m_name.group(1)
        names.append(vname)
        lines.append(f"    {d2};")
    code = (
        "#include <cstdint>\n#include <cstddef>\n#include <cstdio>\n"
        "int main(){\n"
        + "\n".join(f"    {ce}" for ce in (constexprs or [])) + "\n"
        + "\n".join(lines) + "\n"
        "    std::printf(\"SMEM=%zu\\n\", static_cast<size_t>("
        + " + ".join(f"sizeof({v})" for v in names) + "));\n"
        "    return 0;\n}\n"
    )
    exe, err = compile_cpp(code, f"x33d_smem_{label}", ["-O0"])
    if exe is None:
        res = (None, err)
        _SMEM_CACHE[key] = res
        return res
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=20)
    m = re.search(r"SMEM=(\d+)", r.stdout)
    if r.returncode != 0 or not m:
        res = (None, f"{label}: measure exec failed rc={r.returncode} out={r.stdout!r} err={r.stderr[:200]!r}")
    else:
        res = (int(m.group(1)), "")
    _SMEM_CACHE[key] = res
    return res


def find_asm_statements(text: str) -> List[str]:
    out: List[str] = []
    for m in re.finditer(r"\basm\s+volatile\s*\(", text):
        op = text.find("(", m.start())
        cp = find_matching(text, op, "(", ")")
        if cp < 0:
            continue
        k = cp + 1
        while k < len(text) and text[k].isspace():
            k += 1
        if k < len(text) and text[k] == ";":
            out.append(text[m.start():k + 1])
    return out


# ---------------------------------------------------------------------------
# R1 static contract audit
# ---------------------------------------------------------------------------

def find_enclosing_if(text: str, target_pos: int, cond_needle: str):
    """Return (cond, body_open, body_close, then_text) for innermost if containing target with cond_needle."""
    best = None
    for m in re.finditer(r"\bif\s*\(", text):
        op = text.find("(", m.start())
        cp = find_matching(text, op, "(", ")")
        if cp < 0:
            continue
        j = cp + 1
        while j < len(text) and text[j].isspace():
            j += 1
        if j >= len(text) or text[j] != "{":
            continue
        cb = find_matching(text, j, "{", "}")
        if cb < 0:
            continue
        if not (j < target_pos < cb):
            continue
        cond = text[op + 1:cp]
        if cond_needle not in cond:
            continue
        if best is None or m.start() > best[0]:
            best = (m.start(), cond, j, cb, text[j + 1:cb])
    if best is None:
        return None
    return best[1], best[2], best[3], best[4]


def audit_env_fn(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    fn = extract_definition(src, ENV_FN)
    if fn is None:
        return [("R1_ENV_FN_MISSING", f"missing {ENV_FN}")]
    if not re.search(r"\bbool\s+" + re.escape(ENV_FN) + r"\s*\(\s*\)", fn):
        errs.append(("R1_ENV_FN_MISSING", f"bad signature for {ENV_FN}"))
    if not re.search(r'getenv\s*\(\s*"' + re.escape(ENV_VAR) + r'"\s*\)', fn):
        errs.append(("R1_ENV_VAR_WRONG", f'getenv("{ENV_VAR}") missing'))
    if not re.search(r"if\s*\([^)]*!\s*v\b[^)]*\)\s*return\s+true\s*;", fn):
        errs.append(("R1_ENV_DEFAULT_NOT_TRUE", "toggle must default ON (unset/empty -> true)"))
    if not re.search(r"if\s*\([^)]*v\s*\[\s*0\s*\]\s*==\s*'1'[^)]*\)\s*return\s+true\s*;", fn):
        errs.append(("R1_ENV_ONE_TRUE_MISSING", "toggle must return true for '1'"))
    if not re.search(r"if\s*\([^)]*v\s*\[\s*0\s*\]\s*==\s*'0'[^)]*\)\s*return\s+false\s*;", fn):
        errs.append(("R1_ENV_ZERO_FALSE_MISSING", "toggle must return false for '0'"))
    if "stderr" not in fn:
        errs.append(("R1_ENV_STDERR_DIAG_MISSING", "toggle missing stderr diagnostic"))
    if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", fn):
        errs.append(("R1_ENV_ABORT_MISSING", "toggle missing abort() on invalid value"))
    return errs


def audit_r8_helpers(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []

    dp12 = extract_definition(src, "u3_dp12_u4_r8_full")
    if dp12 is None:
        errs.append(("R1_DP12_R8_MISSING", "missing u3_dp12_u4_r8_full"))
    else:
        body = dp12[dp12.find("{"):] if "{" in dp12 else dp12
        for i in range(8):
            if not re.search(r"\bdo_row\s*\(\s*" + str(i) + r"\b", body):
                errs.append(("R1_DP12_R8_ROW_MISSING", f"u3_dp12_u4_r8_full missing do_row({i})"))
                break
        # every do_row(3) must be followed by asm volatile("" ::: "memory") before do_row(4)
        saw_row4 = False
        for m in re.finditer(r"\bdo_row\s*\(\s*3\b", body):
            seg = body[m.end(): m.end() + 500]
            m4 = re.search(r"\bdo_row\s*\(\s*4\b", seg)
            if m4 is None:
                continue
            saw_row4 = True
            gap = seg[:m4.start()]
            if not re.search(r'\basm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)\s*;', gap):
                errs.append(("R1_DP12_R8_ROW_BARRIER_MISSING",
                             "u3_dp12_u4_r8_full missing asm memory barrier between do_row(3) and do_row(4)"))
                break
        if not saw_row4:
            errs.append(("R1_DP12_R8_ROW_BARRIER_MISSING", "u3_dp12_u4_r8_full missing do_row(3)->do_row(4) pair"))
        for mask in ("0x07070707", "0x03030303", "0x04040404", "0x01010101", "0x06060606"):
            if mask not in body:
                errs.append(("R1_DP12_R8_MASK_MISSING", f"u3_dp12_u4_r8_full missing mask {mask}"))
        # 4 dp2 calls with offsets 0/2/4/6
        dp2_calls: List[Tuple[int, int, str]] = []
        for m in re.finditer(r"\bdp2\s*\(", body):
            op = body.find("(", m.start())
            cp = find_matching(body, op, "(", ")")
            if cp < 0:
                continue
            args = split_top_level(body[op + 1:cp])
            if len(args) >= 3:
                dp2_calls.append((m.start(), cp, nosp(args[-1])))
        offsets = {a for _, _, a in dp2_calls}
        if not {"0", "2", "4", "6"}.issubset(offsets):
            errs.append(("R1_DP12_R8_MASK_MISSING",
                         f"u3_dp12_u4_r8_full dp2 offsets must cover 0/2/4/6, got {sorted(offsets)}"))
        if len(dp2_calls) >= 4:
            gap = body[dp2_calls[1][1] + 1: dp2_calls[2][0]]
            if not re.search(r'\basm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)\s*;', gap):
                errs.append(("R1_DP12_R8_MID_FENCE_MISSING",
                             "u3_dp12_u4_r8_full missing fence between dp2 #2 and #3"))
        for st in find_asm_statements(body):
            if st.count('"+R"') > 1:
                errs.append(("R1_ASM_MULTI_PIN", "u3_dp12_u4_r8_full has multi-operand +R asm (mp_21 erratum)"))

    stream = extract_definition(src, "u3_stream128_u4_r8_full")
    if stream is None:
        errs.append(("R1_STREAM_R8_MISSING", "missing u3_stream128_u4_r8_full"))
    else:
        body = stream[stream.find("{"):] if "{" in stream else stream
        if not re.search(r"#\s*pragma\s+unroll\s+1", stream):
            errs.append(("R1_STREAM_R8_UNROLL_MISSING", "u3_stream128_u4_r8_full missing #pragma unroll 1"))
        if not re.search(r"\bu3_dp12_u4_r8_full\b", body):
            errs.append(("R1_STREAM_R8_NO_R8_CALL", "u3_stream128_u4_r8_full does not call u3_dp12_u4_r8_full"))
        if not (re.search(r"\buint4\s+\w+\s*=\s*wp\s*\[\s*0u?\s*\]", stream)
                and re.search(r"\buint4\s+\w+\s*=\s*wp\s*\[\s*stride\s*\]", stream)):
            errs.append(("R1_STREAM_R8_NOT_2DEEP", "u3_stream128_u4_r8_full must be 2-deep uint4 (wp[0], wp[stride])"))
        if not re.search(r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\(\s*c\s*\)', stream):
            errs.append(("R1_STREAM_R8_PIN_MISSING", 'u3_stream128_u4_r8_full missing single-operand "+R"(c) pin'))
        for st in find_asm_statements(body):
            if st.count('"+R"') > 1:
                errs.append(("R1_ASM_MULTI_PIN", "u3_stream128_u4_r8_full has multi-operand +R asm"))

    load = extract_definition(src, "u3_load_prequant_r8_full")
    if load is None:
        errs.append(("R1_LOAD_R8_MISSING", "missing u3_load_prequant_r8_full"))
    else:
        body = load[load.find("{"):] if "{" in load else load
        if re.search(r"\brem\b", body):
            errs.append(("R1_LOAD_R8_REM_BRANCH", "u3_load_prequant_r8_full must be rem-branch free"))
        if len(re.findall(r"__syncthreads\s*\(\s*\)", body)) < 2:
            errs.append(("R1_LOAD_R8_BARRIER_COUNT", "u3_load_prequant_r8_full must have >=2 convergent __syncthreads()"))
        if not re.search(r"\btid\s*<\s*32\b", body):
            errs.append(("R1_LOAD_R8_SXS_THREADS", "u3_load_prequant_r8_full missing tid < 32 sxs accumulation"))
        if "__dp4a" not in body:
            errs.append(("R1_LOAD_R8_DP4A_MISSING", "u3_load_prequant_r8_full missing __dp4a sxs sum"))
        if "__shfl" in load:
            errs.append(("R1_LOAD_R8_SHFL", "u3_load_prequant_r8_full must be 0-shfl"))
    return errs


def audit_kernel(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    kern = extract_definition(src, KERNEL_NAME)
    if kern is None:
        return [("R1_KERNEL_MISSING", f"missing {KERNEL_NAME}")]
    header = kern[:kern.find("{")] if "{" in kern else kern
    if not re.search(r"template\s*<\s*bool\s+SWIZZLE_XY\s*=\s*false\s*>", header):
        errs.append(("R1_KERNEL_TEMPLATE_PARAM", "kernel must have template <bool SWIZZLE_XY = false>"))
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*2\s*\)", header):
        errs.append(("R1_KERNEL_LAUNCH_BOUNDS", "kernel must be __launch_bounds__(256, 2)"))
    body = kern[kern.find("{"):] if "{" in kern else kern
    if "__shfl" in body:
        errs.append(("R1_KERNEL_SHFL", "kernel must not contain __shfl*"))
    if re.search(r"\batomic\w*|__threadfence\w*", body, re.I):
        errs.append(("R1_KERNEL_ATOMIC", "kernel must not contain atomics/threadfence"))
    if not re.search(r"if\s*\(\s*row_base\s*\+\s*8\s*>\s*total_rows\s*\)\s*(?:\{\s*)?return\s*;(?:\s*\})?", body):
        errs.append(("R1_KERNEL_EARLY_RETURN", "kernel missing `if (row_base + 8 > total_rows) return;`"))
    if not re.search(r"SWIZZLE_XY\s*\?\s*(?:int\s*\(\s*)?blockIdx\.y\s*\)?\s*:\s*(?:int\s*\(\s*)?blockIdx\.x\s*\)?", body):
        errs.append(("R1_KERNEL_SWIZZLE_MAP", "kernel b64 must map SWIZZLE_XY ? blockIdx.y : blockIdx.x"))
    if not re.search(r"SWIZZLE_XY\s*\?\s*(?:int\s*\(\s*)?blockIdx\.x\s*\)?\s*:\s*(?:int\s*\(\s*)?blockIdx\.y\s*\)?", body):
        errs.append(("R1_KERNEL_SWIZZLE_MAP", "kernel row_base must map SWIZZLE_XY ? blockIdx.x : blockIdx.y"))
    if not re.search(r"\bu3_stream128_u4_r8_full\b", body) or not re.search(r"\bu3_load_prequant_r8_full\b", body):
        errs.append(("R1_KERNEL_NOT_USING_R8_HELPERS", "kernel must call u3_stream128_u4_r8_full and u3_load_prequant_r8_full"))
    pin_count = 0
    for st in find_asm_statements(body):
        n_r = st.count('"+R"')
        if n_r > 1:
            errs.append(("R1_ASM_MULTI_PIN", "kernel has multi-operand +R asm (mp_21 erratum)"))
        pin_count += n_r
    if pin_count < 1:
        errs.append(("R1_KERNEL_PIN_MISSING", "kernel missing single-operand +R epilogue pins"))
    if "herd::musa_math::expf_fast" not in body:
        errs.append(("R1_KERNEL_SFU_MISSING", "kernel missing herd::musa_math::expf_fast"))
    if re.search(r"(?<!__)\bexpf\s*\(", body):
        errs.append(("R1_KERNEL_SFU_MISSING", "kernel contains slow expf("))
    constexprs = re.findall(r"constexpr\s+int\s+\w+\s*=\s*[^;]+;", body)
    smem, serr = measure_raw_smem(kern, "x33d_kernel", constexprs)
    if smem is not None:
        if smem > SMEM_BUDGET_B:
            errs.append(("R1_KERNEL_SMEM_BUDGET", f"kernel raw SMEM {smem} B > {SMEM_BUDGET_B} B"))
    else:
        sa = re.findall(r"static_assert\s*\([^;]*<=\s*(\d+)u?", kern)
        if not sa or max(int(x) for x in sa) > SMEM_BUDGET_B:
            errs.append(("R1_KERNEL_SMEM_MEASURE_FAILED", serr))
    return errs


def _norm_dim_arg(s: str) -> str:
    s = re.sub(r"\s+", "", s)
    changed = True
    while changed:
        changed = False
        m = re.match(r"^(?:unsigned|int|size_t|std::size_t|uint)\s*\((.*)\)$", s)
        if m and find_matching(s, s.find("("), "(", ")") == len(s) - 1:
            s = m.group(1)
            changed = True
            continue
        if s.startswith("(") and find_matching(s, 0, "(", ")") == len(s) - 1:
            s = s[1:-1]
            changed = True
            continue
        m = re.match(r"^\((?:unsigned|int|size_t)\)(.*)$", s)
        if m:
            s = m.group(1)
            changed = True
    return s


def _is_rows8_expr(arg: str, alias_set: set) -> bool:
    v = _norm_dim_arg(arg)
    if re.fullmatch(r"rows/(?:8u?)|rows>>(?:3u?)", v):
        return True
    return v in alias_set


def _is_blocks_expr(arg: str, alias_set: set) -> bool:
    v = _norm_dim_arg(arg)
    if re.fullmatch(r"blocksu?", v):
        return True
    return v in alias_set


def _parse_launch_grid(config: str, scope_text: str) -> Optional[List[str]]:
    args = split_top_level(config)
    if not args:
        return None
    g = args[0].strip()
    m = re.match(r"dim3\s*\(", g)
    if m:
        op = g.find("(")
        cp = find_matching(g, op, "(", ")")
        if cp < 0:
            return None
        return split_top_level(g[op + 1:cp])
    if re.match(r"^[A-Za-z_]\w*$", g):
        for dm in re.finditer(r"\bdim3\s+" + re.escape(g) + r"\s*\(([^)]*)\)", scope_text):
            return split_top_level(dm.group(1))
    return None


def audit_host(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    host = extract_definition(src, "imma_u3_lmhead_argmax")
    if host is None:
        return [("R1_HOST_MISSING", "missing imma_u3_lmhead_argmax")]
    p64 = host.find(KERNEL_NAME)
    if p64 < 0:
        return [("R1_HOST_KERNEL_LAUNCH_MISSING", f"imma_u3_lmhead_argmax missing {KERNEL_NAME} launch")]
    p16 = host.find("imma_u3_g256_dense_r8_16row_argmax_kernel")
    psplit = host.find("imma_u3_g256_dense_rN_argmax_kernel<4", p16 if p16 >= 0 else 0)
    if not (p16 >= 0 and p16 < p64 and (psplit < 0 or p64 < psplit)):
        errs.append(("R1_HOST_ORDER_BAD",
                     "r8_64col must be ordered after r8_16row and before split4 rN<4> fallback"))
    guard = find_enclosing_if(host, p64, ENV_FN)
    if guard is None:
        errs.append(("R1_HOST_ENV_CALL_MISSING", "64col launch not guarded by imma_musa_u3_lmhead_r8_64col_enabled()"))
        return errs
    cond, _, _, then_text = guard
    if not re.search(r"!\s*launched_r8_fast|launched_r8_fast\s*==\s*false", cond):
        errs.append(("R1_HOST_GUARD_LAUNCHED_MISSING", "64col guard missing !launched_r8_fast"))
    if not (re.search(r"rows\s*>=\s*8\b|rows\s*>\s*7\b", cond)
            and re.search(r"rows\s*<=\s*16\b|rows\s*<\s*17\b", cond)):
        errs.append(("R1_HOST_GUARD_ROWS_BAD", "64col guard must restrict rows to [8, 16]"))
    if not re.search(r"\(\s*rows\s*&\s*7u?\s*\)\s*==\s*0\b|rows\s*%\s*8u?\s*==\s*0\b", cond):
        errs.append(("R1_HOST_GUARD_ROWS_BAD", "64col guard must restrict rows to multiples of 8"))
    if not re.search(r"\b" + re.escape(ENV_FN) + r"\s*\(\s*\)", cond):
        errs.append(("R1_HOST_ENV_CALL_MISSING", "64col guard missing env toggle call"))
    if not re.search(r"launched_r8_fast\s*=\s*true\s*;", then_text):
        errs.append(("R1_HOST_LAUNCHED_FLAG_MISSING", "64col branch must set launched_r8_fast = true"))
    if not re.search(r"\bimma_musa_u3_lmhead_slc_swizzle_enabled\s*\(\s*\)", then_text):
        errs.append(("R1_HOST_SWIZZLE_GRID_BAD", "64col branch must dispatch via swizzle toggle"))
    for m in re.finditer(r"final_blocks\s*=\s*([^;]+);", then_text):
        if _norm_dim_arg(m.group(1)) != "blocks":
            errs.append(("R1_HOST_FINAL_BLOCKS_BAD", f"64col branch sets final_blocks = {m.group(1).strip()}"))
    # launch grid checks
    launches = list(re.finditer(
        r"\b" + re.escape(KERNEL_NAME) + r"\s*(<[^<>]*>)?\s*<<<(.*?)>>>", then_text, re.S))
    true_grid = None
    false_grid = None
    for lm in launches:
        targs = lm.group(1) or ""
        grid_args = _parse_launch_grid(lm.group(2), then_text + "\n" + host)
        is_true = bool(re.search(r"\btrue\b", targs))
        if is_true:
            true_grid = grid_args
        else:
            false_grid = grid_args
    rows8_aliases = set()
    blocks_aliases = set()
    for dm in re.finditer(r"(?:const\s+)?(?:int|unsigned|size_t|std::size_t)\s+(\w+)\s*=\s*([^;]+);", then_text + "\n" + host):
        v = _norm_dim_arg(dm.group(2))
        if re.fullmatch(r"rows/(?:8u?)|rows>>(?:3u?)", v):
            rows8_aliases.add(dm.group(1))
        elif re.fullmatch(r"blocksu?", v):
            blocks_aliases.add(dm.group(1))
    if not launches:
        errs.append(("R1_HOST_SWIZZLE_GRID_BAD", "no r8_64col kernel launches found"))
    if true_grid is None or len(true_grid) < 2:
        errs.append(("R1_HOST_SWIZZLE_GRID_BAD", "missing <true> swizzle launch with dim3(rows/8, blocks)"))
    elif not (_is_rows8_expr(true_grid[0], rows8_aliases) and _is_blocks_expr(true_grid[1], blocks_aliases)):
        errs.append(("R1_HOST_SWIZZLE_GRID_BAD",
                     f"<true> grid must be (rows/8, blocks), got ({true_grid[0].strip()}, {true_grid[1].strip()})"))
    if false_grid is None or len(false_grid) < 2:
        errs.append(("R1_HOST_SWIZZLE_GRID_BAD", "missing <false> plain launch with dim3(blocks, rows/8)"))
    elif not (_is_blocks_expr(false_grid[0], blocks_aliases) and _is_rows8_expr(false_grid[1], rows8_aliases)):
        errs.append(("R1_HOST_SWIZZLE_GRID_BAD",
                     f"<false> grid must be (blocks, rows/8), got ({false_grid[0].strip()}, {false_grid[1].strip()})"))
    return errs


def audit_source(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    errs.extend(audit_env_fn(src))
    errs.extend(audit_r8_helpers(src))
    errs.extend(audit_kernel(src))
    errs.extend(audit_host(src))
    return errs


# ---------------------------------------------------------------------------
# R3 C++20 UBSan 256-fiber 0-ULP oracle (live new kernel vs live split4 ref)
# ---------------------------------------------------------------------------

ORACLE_PRELUDE = r'''
#include <algorithm>
#include <cmath>
#include <math.h>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <functional>
#include <random>
#include <vector>
#include <ucontext.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <signal.h>

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__ __restrict
#define __shared__ static

struct uint4 { uint32_t x = 0, y = 0, z = 0, w = 0; };
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    return uint4{x, y, z, w};
}
struct uint2 { uint32_t x = 0, y = 0; };
static inline uint2 make_uint2(uint32_t x, uint32_t y) { return uint2{x, y}; }
typedef unsigned int uint;
typedef unsigned char uchar;
typedef unsigned short ushort;

struct __half { uint16_t bits; };
static inline float half_bits_to_float(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t fbits;
    if (exp == 0u) {
        if (mant == 0u) {
            fbits = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0u) { mant <<= 1; --e; }
            mant &= 0x3FFu;
            fbits = sign | (uint32_t(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        fbits = sign | 0x7F800000u | (mant << 13);
    } else {
        fbits = sign | (uint32_t(exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &fbits, 4);
    return f;
}
static inline float __half2float(__half h) { return half_bits_to_float(h.bits); }
#define __expf(x) std::exp(x)
namespace herd { namespace musa_math {
static inline float expf_fast(float x) { return std::exp(x); }
static inline float sigmoidf_fast(float x) { return 1.0f / (1.0f + std::exp(-x)); }
} }
static inline int min(int a, int b) { return a < b ? a : b; }
static inline int max(int a, int b) { return a > b ? a : b; }
static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t acc) {
    uint32_t s = acc;
    for (int i = 0; i < 4; ++i) {
        s += ((a >> (8 * i)) & 0xFFu) * ((b >> (8 * i)) & 0xFFu);
    }
    return s;
}
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
static thread_local dim3 blockIdx{0, 0, 0};
static thread_local dim3 threadIdx{0, 0, 0};
static thread_local dim3 gridDim{1, 1, 1};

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
    std::function<void()> body;
    std::exception_ptr err;
    static CtaRuntime* g_cta;
    bool reverse_sched = false;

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
    int run(dim3 bidx, std::function<void()> fn) {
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
        while (finished_count < kThreads) {
            const int active_start = kThreads - finished_count;
            arrived_in_epoch = 0;
            for (int step = 0; step < kThreads; ++step) {
                const int t = reverse_sched ? (kThreads - 1 - step) : step;
                if (finished[t]) continue;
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
        }
        g_cta = nullptr;
        return total_barriers;
    }
};
CtaRuntime* CtaRuntime::g_cta = nullptr;
static inline void __syncthreads() { CtaRuntime::g_cta->barrier(); }

// Stubs for discarded-branch helpers referenced by rN_argmax_kernel (never instantiated for R=4, INLINE_F32=false).
__device__ __forceinline__ void u3_load_prequant_r2_g0(const uint32_t* __restrict__, int, int,
                                                       uint32_t*, uint32_t*, uint32_t&, uint32_t&) {}
__device__ __forceinline__ void u3_quant_f32_r2_g0(const float* __restrict__, int, int,
                                                   uint32_t*, uint32_t*, float*, uint32_t*,
                                                   uint32_t&, uint32_t&) {}
__device__ __forceinline__ void u3_quant_f32_r4_step0(const float* __restrict__, int, int,
                                                      uint32_t*, uint32_t*, float*, uint32_t*,
                                                      uint32_t&, uint32_t&, uint32_t&, uint32_t&,
                                                      uint32_t&, uint32_t&, uint32_t&, uint32_t&) {}
__device__ __forceinline__ void u3_swap_f32_r4_step(int, int, uint32_t*,
                                                    uint32_t, uint32_t, uint32_t, uint32_t,
                                                    uint32_t, uint32_t, uint32_t, uint32_t) {}
'''

ORACLE_DRIVER = r'''
struct CaseSpec {
    int rows;
    bool swiz;
    int nout;
    int mode;
    uint32_t seed;
    float out_scale;
};

static void fill_sentinel(std::vector<uint32_t>& v) {
    for (auto& x : v) x = 0xDEADBEEFu;
}

static bool outputs_equal(const uint32_t* g_bmax, const uint32_t* g_bidx, const uint32_t* g_bsum,
                          const uint32_t* r_bmax, const uint32_t* r_bidx, const uint32_t* r_bsum,
                          int rows, int blocks, const char* tag, bool verbose) {
    const size_t n = size_t(rows) * size_t(blocks);
    const char* names[3] = {"bmax", "bidx", "bsum"};
    const uint32_t* gs[3] = {g_bmax, g_bidx, g_bsum};
    const uint32_t* rs[3] = {r_bmax, r_bidx, r_bsum};
    for (int f = 0; f < 3; ++f) {
        for (size_t i = 0; i < n; ++i) {
            if (gs[f][i] != rs[f][i]) {
                if (verbose) {
                    std::printf("MISMATCH %s %s at row=%zu block=%zu got=%08x ref=%08x\n",
                                tag, names[f], i / size_t(blocks), i % size_t(blocks),
                                gs[f][i], rs[f][i]);
                }
                return false;
            }
        }
    }
    return true;
}

static bool guard_intact(const std::vector<uint32_t>& bits, size_t n, const char* tag) {
    for (size_t i = n; i < bits.size(); ++i) {
        if (bits[i] != 0xDEADBEEFu) {
            std::printf("GUARD_CORRUPTED %s at idx=%zu val=%08x\n", tag, i, bits[i]);
            return false;
        }
    }
    return true;
}

template <bool SWIZ>
static bool run_one_case(const CaseSpec& c, CtaRuntime& rt, bool do_negative, bool& neg_done) {
    const int rows = c.rows;
    const int blocks = (c.nout + 63) / 64;
    const size_t w_u4_n = size_t(blocks) * 12u * 256u;  // uint4 per block = 12 * 256
    const size_t w_meta_n = size_t(blocks) * 256u;
    const size_t x_n = size_t(rows) * 512u;
    std::vector<uint4> w_u4(w_u4_n);
    std::vector<uint2> w_meta(w_meta_n);
    std::vector<uint32_t> x_u32(x_n);
    std::vector<float> x_scales(size_t(rows), 0.0f);
    std::mt19937 rng(c.seed);

    auto mk_meta_normal = [&]() -> uint32_t {
        uint32_t r = rng();
        uint32_t exp = 1u + (r % 30u);
        uint32_t mant = (r >> 8) & 0x3FFu;
        uint32_t sign = (r >> 20) & 1u;
        uint32_t hh = (sign << 15) | (exp << 10) | mant;
        return ((rng() & 0x1FFFu) << 16) | hh;
    };
    auto mk_meta_subnormal = [&]() -> uint32_t {
        uint32_t r = rng();
        uint32_t mant = 1u + (r & 0x3FFu);
        uint32_t sign = (r >> 20) & 1u;
        uint32_t hh = (sign << 15) | mant;  // exp == 0, mant != 0
        return ((rng() & 0x1FFFu) << 16) | hh;
    };

    for (auto& v : w_u4) v = make_uint4(rng(), rng(), rng(), rng());
    for (auto& v : x_u32) v = rng();
    std::uniform_real_distribution<float> ds(0.5f, 1.5f);
    for (auto& s : x_scales) s = ds(rng);

    if (c.mode == 0) {
        for (auto& m : w_meta) { m.x = mk_meta_normal(); m.y = mk_meta_normal(); }
    } else if (c.mode == 1) {
        for (auto& m : w_meta) { m.x = mk_meta_normal(); m.y = mk_meta_normal(); }
        for (auto& s : x_scales) s = -ds(rng);
    } else if (c.mode == 2) {
        // All-tie: all weights zero, identical meta across all tid, same x -> all 64 cols equal per block.
        for (auto& v : w_u4) v = make_uint4(0u, 0u, 0u, 0u);
        uint32_t hh = 0x3C00u;  // 1.0f in half
        uint32_t meta_word = (0x0123u << 16) | hh;
        for (auto& m : w_meta) { m.x = meta_word; m.y = meta_word; }
    } else if (c.mode == 3) {
        for (auto& m : w_meta) { m.x = mk_meta_subnormal(); m.y = mk_meta_subnormal(); }
    } else if (c.mode == 4) {
        for (auto& m : w_meta) { m.x = mk_meta_normal(); m.y = mk_meta_normal(); }
        for (auto& s : x_scales) s = 0.0f;
    } else if (c.mode == 5) {  // huge dynamic range to exercise exp cutoff (v <= m - 20)
        for (size_t b = 0; b < size_t(blocks); ++b) {
            for (int tid = 0; tid < 256; ++tid) {
                uint16_t hh = (tid == 0) ? uint16_t(0x7BFFu) : uint16_t(0x0001u);
                uint32_t upper = (rng() & 0x1FFFu);
                w_meta[b * 256u + size_t(tid)] = make_uint2((upper << 16) | hh, (upper << 16) | hh);
            }
        }
    } else {  // mode == 6: NaN / +Inf / -Inf half scales (isnan(v) epilogue mask)
        for (size_t b = 0; b < size_t(blocks); ++b) {
            for (int tid = 0; tid < 256; ++tid) {
                uint16_t hh;
                if ((tid % 7) == 0) hh = uint16_t(0x7E01u);       // +Inf
                else if ((tid % 7) == 1) hh = uint16_t(0xFE01u);   // -Inf
                else if ((tid % 7) == 2) hh = uint16_t(0x7E00u | uint16_t(1 + (tid & 63)));  // NaN
                else hh = uint16_t(0x3C00u);                        // 1.0
                uint32_t upper = (rng() & 0x1FFFu);
                w_meta[b * 256u + size_t(tid)] = make_uint2((upper << 16) | hh, (upper << 16) | hh);
            }
        }
    }

    const size_t n = size_t(rows) * size_t(blocks);
    const size_t guard = 16u;
    std::vector<uint32_t> ref_bmax_bits(n + guard), ref_bidx_bits(n + guard), ref_bsum_bits(n + guard);
    std::vector<uint32_t> got_bmax_bits(n + guard), got_bidx_bits(n + guard), got_bsum_bits(n + guard);
    fill_sentinel(ref_bmax_bits); fill_sentinel(ref_bidx_bits); fill_sentinel(ref_bsum_bits);
    fill_sentinel(got_bmax_bits); fill_sentinel(got_bidx_bits); fill_sentinel(got_bsum_bits);
    float* ref_bmax = reinterpret_cast<float*>(ref_bmax_bits.data());
    int32_t* ref_bidx = reinterpret_cast<int32_t*>(ref_bidx_bits.data());
    float* ref_bsum = reinterpret_cast<float*>(ref_bsum_bits.data());
    float* got_bmax = reinterpret_cast<float*>(got_bmax_bits.data());
    int32_t* got_bidx = reinterpret_cast<int32_t*>(got_bidx_bits.data());
    float* got_bsum = reinterpret_cast<float*>(got_bsum_bits.data());

    // Reference split4 kernel (rows/4 row groups, blocks b64 groups).
    const int n_rb_ref = (rows + 3) / 4;
    for (int b64 = 0; b64 < blocks; ++b64) {
        for (int rg = 0; rg < n_rb_ref; ++rg) {
            rt.run(dim3(unsigned(b64), unsigned(rg), 0u), [&]() {
                imma_u3_g256_dense_rN_argmax_kernel<4, false, false>(
                    w_u4.data(), w_meta.data(), nullptr, x_u32.data(), x_scales.data(),
                    ref_bmax, ref_bidx, ref_bsum, blocks, c.nout, rows, c.out_scale);
            });
        }
    }
    // New single-pass 8-row 64-col kernel.
    const int n_rb_new = rows / 8;
    const int gx = SWIZ ? n_rb_new : blocks;
    const int gy = SWIZ ? blocks : n_rb_new;
    for (int by = 0; by < gy; ++by) {
        for (int bx = 0; bx < gx; ++bx) {
            rt.run(dim3(unsigned(bx), unsigned(by), 0u), [&]() {
                imma_u3_g256_dense_r8_64col_argmax_kernel<SWIZ>(
                    w_u4.data(), w_meta.data(), x_u32.data(), x_scales.data(),
                    got_bmax, got_bidx, got_bsum, blocks, c.nout, rows, c.out_scale);
            });
        }
    }

    char tag[128];
    std::snprintf(tag, sizeof(tag), "rows=%d swiz=%d nout=%d mode=%d seed=%u",
                  rows, int(c.swiz), c.nout, c.mode, c.seed);
    if (!guard_intact(got_bmax_bits, n, tag) || !guard_intact(got_bidx_bits, n, tag)
        || !guard_intact(got_bsum_bits, n, tag)) {
        return false;
    }
    if (!guard_intact(ref_bmax_bits, n, tag) || !guard_intact(ref_bidx_bits, n, tag)
        || !guard_intact(ref_bsum_bits, n, tag)) {
        return false;
    }
    if (!outputs_equal(got_bmax_bits.data(), got_bidx_bits.data(), got_bsum_bits.data(),
                       ref_bmax_bits.data(), ref_bidx_bits.data(), ref_bsum_bits.data(),
                       rows, blocks, tag, true)) {
        return false;
    }
    if (do_negative && !neg_done) {
        // Negative witnesses: perturb one entry in a single row/block field -> detector must reject.
        std::vector<uint32_t> t;
        t = got_bmax_bits; t[0] ^= 1u;
        if (outputs_equal(t.data(), got_bidx_bits.data(), got_bsum_bits.data(),
                          ref_bmax_bits.data(), ref_bidx_bits.data(), ref_bsum_bits.data(),
                          rows, blocks, "neg_bmax", false)) {
            std::printf("NEG_WITNESS_MISSED bmax\n");
            return false;
        }
        t = got_bidx_bits; t[(size_t(rows) - 1) * size_t(blocks) + size_t(blocks) - 1] += 1u;
        if (outputs_equal(got_bmax_bits.data(), t.data(), got_bsum_bits.data(),
                          ref_bmax_bits.data(), ref_bidx_bits.data(), ref_bsum_bits.data(),
                          rows, blocks, "neg_bidx", false)) {
            std::printf("NEG_WITNESS_MISSED bidx\n");
            return false;
        }
        t = got_bsum_bits; t[(size_t(rows) / 2) * size_t(blocks) + size_t(blocks) / 2] ^= 0x80000000u;
        if (outputs_equal(got_bmax_bits.data(), got_bidx_bits.data(), t.data(),
                          ref_bmax_bits.data(), ref_bidx_bits.data(), ref_bsum_bits.data(),
                          rows, blocks, "neg_bsum", false)) {
            std::printf("NEG_WITNESS_MISSED bsum\n");
            return false;
        }
        neg_done = true;
        std::printf("NEG_WITNESS_OK bmax_bidx_bsum_detected\n");
    }
    return true;
}

int main() {
    CtaRuntime rt;
    rt.reverse_sched = true;
    std::vector<CaseSpec> cases;
    uint32_t seed = 9100u;
    const int nouts[5] = {64, 65, 127, 128, 130};
    int idx = 0;
    for (int rows : {8, 16}) {
        for (int sw : {0, 1}) {
            for (int nout : nouts) {
                CaseSpec c{rows, sw != 0, nout, idx % 5, seed++, 0.73f};
                if (c.mode == 4) c.out_scale = 1.0f;
                if (c.mode == 1) c.out_scale = -0.73f;
                cases.push_back(c);
                ++idx;
            }
        }
    }
    // Special adversarial cases.
    cases.push_back(CaseSpec{8, false, 64, 2, seed++, 1.0f});    // all-tie (+)
    cases.push_back(CaseSpec{8, true, 128, 2, seed++, -0.73f});   // all-tie (-)
    cases.push_back(CaseSpec{16, false, 130, 3, seed++, 0.73f});  // subnormal half
    cases.push_back(CaseSpec{16, true, 130, 3, seed++, -1.0f});
    cases.push_back(CaseSpec{8, false, 130, 4, seed++, 1.0f});    // zero x_scales
    cases.push_back(CaseSpec{16, true, 64, 4, seed++, 0.73f});
    cases.push_back(CaseSpec{8, true, 130, 5, seed++, 0.73f});    // >20 gap cutoff
    cases.push_back(CaseSpec{16, false, 127, 5, seed++, -0.73f});
    cases.push_back(CaseSpec{8, false, 1, 0, seed++, 0.73f});      // 1-column vocab (tail masking)
    cases.push_back(CaseSpec{8, true, 31, 1, seed++, 0.73f});      // <64 columns, negative scales
    cases.push_back(CaseSpec{16, false, 63, 2, seed++, 0.73f});    // 63-col all-tie
    cases.push_back(CaseSpec{16, true, 127, 6, seed++, 0.73f});    // NaN/Inf scales epilogue

    bool neg_done = false;
    int ok = 0;
    for (const auto& c : cases) {
        const bool res = c.swiz ? run_one_case<true>(c, rt, true, neg_done)
                                : run_one_case<false>(c, rt, true, neg_done);
        if (!res) {
            std::printf("ORACLE_FAIL after %d cases\n", ok);
            return 1;
        }
        ++ok;
    }
    if (!neg_done) {
        std::printf("ORACLE_FAIL negative witnesses never executed\n");
        return 1;
    }
    std::printf("ORACLE_OK cases=%d neg_witness=1\n", ok);
    return 0;
}
'''


def build_oracle_code(hip_raw: str) -> Tuple[Optional[str], str]:
    clean = strip_comments(hip_raw)
    parts: List[str] = []
    for nm in (
        "u3_dp12_u4_rN", "u3_stream128_u4_rN", "u3_load_prequant_r4_tile",
        "imma_u3_g256_dense_rN_argmax_kernel",
        "u3_dp12_u4_r8_full", "u3_stream128_u4_r8_full",
        "u3_load_prequant_r8_full", KERNEL_NAME,
    ):
        d = extract_definition(clean, nm)
        if d is None:
            return None, f"missing live definition `{nm}` (expected RED until Wave X33-D lands)"
        parts.append(strip_asm_volatile(d))
    code = ORACLE_PRELUDE + "\n" + "\n\n".join(parts) + "\n" + ORACLE_DRIVER
    return code, ""


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestWaveX33dLmheadR8Col(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hip_raw = HIP_PATH.read_text()
        cls.hip_clean = strip_comments(cls.hip_raw)

    def test_r1_static_contract_live(self):
        errs = audit_source(self.hip_clean)
        if errs:
            self.fail(f"R1 static contract violated ({len(errs)}):\n  - "
                      + "\n  - ".join(f"{c}: {m}" for c, m in errs))

    def test_r2_fail_closed_env_cct_10_points(self):
        fn = extract_definition(self.hip_clean, ENV_FN)
        if fn is None:
            self.fail(f"R2 missing live env function `{ENV_FN}` (expected RED before GREEN)")
        driver = (
            "#include <cstdio>\n#include <cstdlib>\n"
            + fn + "\n"
            + r'''
int main() {
    const bool r = imma_musa_u3_lmhead_r8_64col_enabled();
    std::printf("%d\n", r ? 1 : 0);
    return 0;
}
'''
        )
        exe, err = compile_cpp(driver, "x33d_env_cct",
                               ["-O0", "-fsanitize=undefined", "-fno-sanitize-recover=undefined"])
        if exe is None:
            self.fail(f"R2 compile failed: {err}")
        env = {k: v for k, v in __import__("os").environ.items() if k != ENV_VAR}
        points = [("__UNSET__", "1"), ("", "1"), ("1", "1"), ("0", "0")]
        invalid = ["2", "true", " 1", "10", "-1", "yes"]
        failures: List[str] = []
        for val, want in points:
            e = dict(env)
            if val != "__UNSET__":
                e[ENV_VAR] = val
            r = subprocess.run([str(exe)], env=e, capture_output=True, text=True, timeout=15)
            if r.returncode == -6 or r.returncode == 134 or r.returncode != 0:
                failures.append(f"val={val!r} unexpected rc={r.returncode} stderr={r.stderr[:200]!r}")
            elif r.stdout.strip() != want:
                failures.append(f"val={val!r} got={r.stdout.strip()!r} want={want!r}")
        for val in invalid:
            e = dict(env)
            e[ENV_VAR] = val
            r = subprocess.run([str(exe)], env=e, capture_output=True, text=True, timeout=15)
            if r.returncode not in (-6, 134):
                failures.append(f"invalid val={val!r} expected abort(-6/134), got rc={r.returncode}")
            if ENV_VAR not in r.stderr:
                failures.append(f"invalid val={val!r} stderr missing {ENV_VAR}: {r.stderr[:160]!r}")
        if failures:
            self.fail("R2 fail-closed CCT failures:\n  - " + "\n  - ".join(failures))

    def test_r3_cpp20_ubsan_256fiber_0ulp_oracle(self):
        code, err = build_oracle_code(self.hip_raw)
        if code is None:
            self.fail(err)
        exe, cerr = compile_cpp(
            code, "x33d_oracle",
            ["-O1", "-fno-fast-math", "-ffp-contract=off",
             "-fsanitize=undefined", "-fno-sanitize-recover=undefined", "-lm", "-Wno-unknown-pragmas"],
        )
        if exe is None:
            self.fail(f"R3 oracle compile failed:\n{cerr}")
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
        if r.returncode != 0:
            self.fail(f"R3 oracle failed rc={r.returncode}:\nSTDOUT:\n{r.stdout[:3000]}\nSTDERR:\n{r.stderr[:1500]}")
        self.assertIn("ORACLE_OK cases=32", r.stdout)
        self.assertIn("NEG_WITNESS_OK", r.stdout)

    def test_r4_adversarial_single_fault_mutants(self):
        clean = self.hip_clean
        env_fn = extract_definition(clean, ENV_FN)
        host_fn = extract_definition(clean, "imma_u3_lmhead_argmax")
        dp12_fn = extract_definition(clean, "u3_dp12_u4_r8_full")
        stream_fn = extract_definition(clean, "u3_stream128_u4_r8_full")
        load_fn = extract_definition(clean, "u3_load_prequant_r8_full")
        kern_fn = extract_definition(clean, KERNEL_NAME)
        missing = [n for n, v in [("env", env_fn), ("host", host_fn), ("dp12", dp12_fn),
                                  ("stream", stream_fn), ("load", load_fn), ("kern", kern_fn)] if v is None]
        if missing:
            self.fail(f"R4 missing live definitions for mutant generation: {missing} (expected RED before GREEN)")

        def add_fn_mut(muts, name, fn, transform, expected):
            if fn is None:
                self.fail(f"{name}: base function missing")
            fn2 = transform(fn)
            self.assertNotEqual(fn2, fn, f"{name}: mutation anchor not found")
            src = clean.replace(fn, fn2, 1)
            self.assertNotEqual(src, clean)
            muts.append((name, src, expected))

        def add_host_mut(muts, name, transform, expected):
            h2 = transform(host_fn)
            self.assertNotEqual(h2, host_fn, f"{name}: mutation anchor not found")
            src = clean.replace(host_fn, h2, 1)
            muts.append((name, src, expected))

        muts: List[Tuple[str, str, str]] = []

        # M01: remove row barrier between do_row(3) and do_row(4)
        add_fn_mut(muts, "M01_DP12_ROW_BARRIER_REMOVED", dp12_fn,
                   lambda f: re.sub(
                       r"(do_row\s*\(\s*3\b[^;]*;[ \t\r\n]*)asm\s+volatile\s*\(\s*\"\"\s*:::\s*\"memory\"\s*\)\s*;",
                       r"\1", f, count=1),
                   "R1_DP12_R8_ROW_BARRIER_MISSING")
        # M02: break 3-bit mask
        add_fn_mut(muts, "M02_DP12_MASK_BAD", dp12_fn,
                   lambda f: f.replace("0x07070707", "0x0F0F0F0F", 1)
                   if f.count("0x07070707") == 1 else re.sub(r"0x07070707", "0x0F0F0F0F", f),
                   "R1_DP12_R8_MASK_MISSING")
        # M03: change dp2 offset 6 -> 8
        def mut_off6(f: str) -> str:
            return re.sub(r"(dp2\s*\([^;]*?,\s*)6(\s*\)\s*;)", r"\g<1>8\2", f)
        add_fn_mut(muts, "M03_DP12_OFFSET6_BAD", dp12_fn, mut_off6, "R1_DP12_R8_MASK_MISSING")
        # M04: remove #pragma unroll 1 from stream helper
        add_fn_mut(muts, "M04_STREAM_NO_UNROLL", stream_fn,
                   lambda f: re.sub(r"#\s*pragma\s+unroll\s+1", "", f),
                   "R1_STREAM_R8_UNROLL_MISSING")
        # M05: multi-operand +R pin in stream helper
        add_fn_mut(muts, "M05_STREAM_MULTI_PIN", stream_fn,
                   lambda f: re.sub(r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\(\s*c\s*\)',
                                    'asm volatile("" : "+R"(c), "+R"(c)',
                                    f, count=1),
                   "R1_ASM_MULTI_PIN")
        # M06: stream stops calling r8 dp12 helper
        add_fn_mut(muts, "M06_STREAM_NO_R8_CALL", stream_fn,
                   lambda f: f.replace("u3_dp12_u4_r8_full", "u3_dp12_u4_rN", 1),
                   "R1_STREAM_R8_NO_R8_CALL")
        # M07: re-introduce rem reference in load helper
        add_fn_mut(muts, "M07_LOAD_REM_BRANCH", load_fn,
                   lambda f: f.replace("{", "{ (void)rem; ", 1),
                   "R1_LOAD_R8_REM_BRANCH")
        # M08: drop one __syncthreads() from load helper
        add_fn_mut(muts, "M08_LOAD_MISSING_SYNC", load_fn,
                   lambda f: re.sub(r"__syncthreads\s*\(\s*\)\s*;", "", f, count=1),
                   "R1_LOAD_R8_BARRIER_COUNT")
        # M09: inject __shfl into kernel
        add_fn_mut(muts, "M09_KERNEL_SHFL_INJECT", kern_fn,
                   lambda f: f.replace("{", "{ (void)__shfl_xor_sync(0xffffffffu, 0u, 1); ", 1),
                   "R1_KERNEL_SHFL")
        # M10: inject atomicAdd into kernel
        add_fn_mut(muts, "M10_KERNEL_ATOMIC_INJECT", kern_fn,
                   lambda f: f.replace("{", "{ atomicAdd((unsigned int*)0, 1u); ", 1),
                   "R1_KERNEL_ATOMIC")
        # M11: remove early return
        add_fn_mut(muts, "M11_KERNEL_EARLY_RETURN_REMOVED", kern_fn,
                   lambda f: re.sub(r"if\s*\(\s*row_base\s*\+\s*8\s*>\s*total_rows\s*\)\s*return\s*;",
                                    ";", f, count=1),
                   "R1_KERNEL_EARLY_RETURN")
        # M12: template default flipped to true
        add_fn_mut(muts, "M12_KERNEL_TEMPLATE_DEFAULT_TRUE", kern_fn,
                   lambda f: re.sub(r"bool\s+SWIZZLE_XY\s*=\s*false", "bool SWIZZLE_XY = true", f, count=1),
                   "R1_KERNEL_TEMPLATE_PARAM")
        # M13: launch bounds lowered
        add_fn_mut(muts, "M13_KERNEL_LAUNCH_BOUNDS", kern_fn,
                   lambda f: f.replace("__launch_bounds__(256, 2)", "__launch_bounds__(128, 2)", 1),
                   "R1_KERNEL_LAUNCH_BOUNDS")
        # M14: multi-operand +R pin in kernel
        add_fn_mut(muts, "M14_KERNEL_MULTI_PIN", kern_fn,
                   lambda f: f.replace(
                       "{",
                       "{ int _qa_a = 0, _qa_b = 0; asm volatile(\"\" : \"+R\"(_qa_a), \"+R\"(_qa_b)); ", 1),
                   "R1_ASM_MULTI_PIN")
        # M15: slow expf in kernel
        add_fn_mut(muts, "M15_KERNEL_SFU_SLOW", kern_fn,
                   lambda f: f.replace("herd::musa_math::expf_fast", "expf", 1),
                   "R1_KERNEL_SFU_MISSING")
        # M16: SMEM bloat over budget
        add_fn_mut(muts, "M16_KERNEL_SMEM_BLOAT", kern_fn,
                   lambda f: f.replace("{", "{ __shared__ uint32_t _qa_bloat[1024]; ", 1),
                   "R1_KERNEL_SMEM_BUDGET")
        # M17: env default flipped to false
        add_fn_mut(muts, "M17_ENV_DEFAULT_FALSE", env_fn,
                   lambda f: re.sub(r"(if\s*\([^)]*!\s*v\b[^)]*\)\s*return\s+)true",
                                    r"\1false", f, count=1),
                   "R1_ENV_DEFAULT_NOT_TRUE")
        # M18: env wrong var name
        add_fn_mut(muts, "M18_ENV_WRONG_VAR", env_fn,
                   lambda f: f.replace(ENV_VAR, "HERD_WRONG_ENV", 1),
                   "R1_ENV_VAR_WRONG")
        # M19: env missing abort
        add_fn_mut(muts, "M19_ENV_NO_ABORT", env_fn,
                   lambda f: re.sub(r"\b(?:std::)?abort\s*\(\s*\)\s*;", "return false;", f, count=1),
                   "R1_ENV_ABORT_MISSING")
        # M20: env missing stderr diagnostic
        add_fn_mut(muts, "M20_ENV_NO_STDERR", env_fn,
                   lambda f: f.replace("stderr", "stdout", 1),
                   "R1_ENV_STDERR_DIAG_MISSING")
        # M21: env '1' returns false
        add_fn_mut(muts, "M21_ENV_ONE_FALSE", env_fn,
                   lambda f: re.sub(r"(if\s*\([^)]*v\s*\[\s*0\s*\]\s*==\s*'1'[^)]*\)\s*return\s+)true",
                                    r"\1false", f, count=1),
                   "R1_ENV_ONE_TRUE_MISSING")
        # M22: host drops (rows & 7) == 0
        add_host_mut(muts, "M22_HOST_DROP_ROWS_MASK",
                     lambda f: re.sub(r"\(\s*rows\s*&\s*7u?\s*\)\s*==\s*0", "true", f, count=1)
                     if re.search(r"\(\s*rows\s*&\s*7u?\s*\)\s*==\s*0", f)
                     else re.sub(r"rows\s*%\s*8u?\s*==\s*0", "true", f, count=1),
                     "R1_HOST_GUARD_ROWS_BAD")
        # M23: host hoists 64col mention before 16row
        add_host_mut(muts, "M23_HOST_ORDER_HOISTED",
                     lambda f: f.replace("{", "{ (void)&" + KERNEL_NAME + "; ", 1),
                     "R1_HOST_ORDER_BAD")
        # M24: host swaps swizzle <true> grid dims
        def mut_swap_true_grid(f: str) -> str:
            m = re.search(r"(" + re.escape(KERNEL_NAME) + r"\s*<\s*true\s*>\s*<<<\s*)(.*?)(\s*>>>)", f, re.S)
            if not m:
                return f
            cfg = m.group(2)
            dm = re.search(r"dim3\s*\(", cfg)
            if not dm:
                return f
            op = cfg.find("(")
            cp = find_matching(cfg, op, "(", ")")
            if cp < 0:
                return f
            bad_cfg = cfg[:dm.start()] + "dim3(unsigned(blocks), unsigned(blocks))" + cfg[cp + 1:]
            return f[:m.start(2)] + bad_cfg + f[m.end(2):]
        add_host_mut(muts, "M24_HOST_SWIZZLE_GRID_SWAP", mut_swap_true_grid, "R1_HOST_SWIZZLE_GRID_BAD")
        # M25: host removes launched_r8_fast = true inside 64col branch
        def mut_drop_launch_flag(f: str) -> str:
            p = f.find(KERNEL_NAME)
            if p < 0:
                return f
            m = re.search(r"launched_r8_fast\s*=\s*true\s*;", f[p:])
            if not m:
                return f
            abs_start = p + m.start()
            abs_end = p + m.end()
            return f[:abs_start] + ";" + f[abs_end:]
        add_host_mut(muts, "M25_HOST_DROP_LAUNCHED_FLAG", mut_drop_launch_flag, "R1_HOST_LAUNCHED_FLAG_MISSING")
        # M26: host raises rows upper bound to 17
        add_host_mut(muts, "M26_HOST_GUARD_ROWS_UPPER",
                     lambda f: re.sub(r"rows\s*<=\s*16\b", "rows <= 17", f, count=1),
                     "R1_HOST_GUARD_ROWS_BAD")
        # M27: kernel drops call to r8 helpers
        add_fn_mut(muts, "M27_KERNEL_NO_R8_HELPER", kern_fn,
                   lambda f: f.replace("u3_stream128_u4_r8_full", "u3_stream128_u4_rN", 1),
                   "R1_KERNEL_NOT_USING_R8_HELPERS")

        self.assertGreaterEqual(len(muts), 14)
        survivors: List[str] = []
        for name, mutated, expected in muts:
            errs = audit_source(mutated)
            ids = [c for c, _ in errs]
            if expected not in ids:
                survivors.append(f"{name}: expected {expected}, got {ids}")
        if survivors:
            self.fail(f"R4 surviving mutants ({len(survivors)}):\n  - " + "\n  - ".join(survivors))


if __name__ == "__main__":
    unittest.main(verbosity=2)
