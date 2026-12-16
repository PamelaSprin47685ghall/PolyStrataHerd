#!/usr/bin/env python3
"""Wave X26-A independent adversarial QA suite (pure CPU).

Contract under test (features/grouped-moe/src/imma_u4_experts.hip):
  1. Fail-closed toggles:
     - imma_musa_u3_r4_2c_prequant_enabled() reads HERD_MUSA_U3_R4_2C_PREQUANT
     - imma_musa_moe_gu_r16_prefetch_enabled() reads HERD_MUSA_MOE_GU_R16_PREFETCH
     Both: unset / "" / "1" -> true, "0" -> false, invalid -> stderr + abort.
  2. Wave X26-A1: imma_u3_g256_dense_r4_2c_prequant_kernel<bool SWIZZLE_XY = false>
     (__launch_bounds__(256, 2|4), 0 shfl, 0 atomic, raw SMEM <= 2560 B,
      coordinates b64/row_base/rem, u3_load_prequant_r4_tile + u3_stream128_u4_rN<4,132,false>,
      s_ptrs/s_ep parking, convergent WAR __syncthreads() before union sr epilogue,
      0-shfl 4-lane exact reduction (sr[tid]+sr[tid+1])+(sr[tid+2]+sr[tid+3]),
      write guarded by k4==0 && row < e_nout).
     Host imma_u4_dense_decode_prequant w.is_u3 nested dispatch:
       - swizzle branch: toggle ? <true> dim3((rows+3)/4, blocks) : legacy <4, true>
       - plain branch:   toggle ? <false> dim3(blocks, (rows+3)/4) : legacy <4>
     Legacy imma_u3_g256_dense_rN_prequant_kernel remains intact.
  3. Wave X26-B: imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel
     gains `bool PREFETCH_W = false` (3rd template param, default false):
       - dp_u4_r2 retains asm volatile("" ::: "memory") fence between step_w(w.y,8) and step_w(w.z,16)
       - PREFETCH_W && SPLIT_PROJ branch loads g_next BEFORE dp_u4_r2 with exact
         k+1<kTiles / pass==0 (9u-kTiles)*256u step guards (no OOB at pass==1,k==7)
       - else branch retains legacy load-after-dp path
       - imma_launch_moe_dedup_r16 launch_gu uses toggle for <..., true> and retains fallback <...>.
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
CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_x26a_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SMEM_BUDGET_B = 2560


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


def strip_asm_volatile(s: str) -> str:
    return re.sub(r"\basm\s+volatile\s*\([^;]*\);", "", s)


def _backward_decl_start(src: str, line_start: int) -> int:
    pos = line_start
    while pos > 0:
        prev_end = pos - 1
        if src[prev_end] != "\n":
            break
        prev_start = src.rfind("\n", 0, prev_end) + 1
        prev_line = src[prev_start:prev_end].strip()
        if not prev_line:
            pos = prev_start
            continue
        if prev_line.startswith("#") or prev_line.startswith("//"):
            break
        if prev_line.endswith((";", "{", "}", ",")):
            break
        if "//" in prev_line or "/*" in prev_line:
            break
        if prev_line.startswith("template"):
            pos = prev_start
            continue
        if ("__launch_bounds__" in prev_line
                or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_:]*(?:\s*<[^>]*>)?(?:\s+[A-Za-z_][A-Za-z0-9_:]*(?:\s*<[^>]*>)?)*\s*(?:\*|&)?", prev_line)):
            pos = prev_start
            continue
        break
    return pos


def extract_named_block(src: str, name: str) -> Optional[str]:
    """Find a function definition (with preceding template/type lines) and return source text."""
    for m in re.finditer(rf"\b{re.escape(name)}\s*\(", src):
        op = m.end() - 1
        cp = find_matching(src, op, "(", ")")
        if cp < 0:
            continue
        j = cp + 1
        # skip optional qualifiers such as noexcept / const
        while j < len(src):
            while j < len(src) and src[j].isspace():
                j += 1
            mq = re.match(r"(?:noexcept(?:\s*\([^)]*\))?|const)\b", src[j:])
            if mq:
                j += mq.end()
                continue
            break
        if j >= len(src) or src[j] != "{":
            continue
        cb = find_matching(src, j, "{", "}")
        if cb < 0:
            continue
        line_start = src.rfind("\n", 0, m.start()) + 1
        start = _backward_decl_start(src, line_start)
        return src[start:cb + 1]
    return None


def extract_body(fn: str) -> str:
    op = fn.find("{")
    if op < 0:
        return ""
    cp = find_matching(fn, op, "{", "}")
    if cp < 0:
        return ""
    return fn[op + 1:cp]


def extract_if_block(text: str, needle: str, start: int = 0):
    """Return (if_pos, cond, block_open, block_close, then_text) for first `if (...) { ... }` whose cond contains needle."""
    for m in re.finditer(r"\bif\s*\(", text[start:]):
        pos = start + m.start()
        op = start + m.end() - 1
        cp = find_matching(text, op, "(", ")")
        if cp < 0:
            continue
        cond = text[op + 1:cp]
        if needle not in cond:
            continue
        j = cp + 1
        while j < len(text) and text[j].isspace():
            j += 1
        if j < len(text) and text[j] == "{":
            cb = find_matching(text, j, "{", "}")
            if cb > j:
                return pos, cond, j, cb, text[j + 1:cb]
    return None


def extract_else_block(text: str, close_pos: int):
    j = close_pos + 1
    while j < len(text) and text[j].isspace():
        j += 1
    if not text.startswith("else", j):
        return None
    j += 4
    while j < len(text) and text[j].isspace():
        j += 1
    if j < len(text) and text[j] == "{":
        cb = find_matching(text, j, "{", "}")
        if cb > j:
            return j, cb, text[j + 1:cb]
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


_SMEM_CACHE: Dict[str, Tuple[Optional[int], str]] = {}


def compile_cpp(code: str, tag: str, flags: Optional[List[str]] = None) -> Optional[pathlib.Path]:
    flags = flags or []
    h = hashlib.sha256((tag + "\n" + " ".join(flags) + "\n" + code).encode()).hexdigest()[:20]
    cpp = CACHE_DIR / f"{tag}_{h}.cpp"
    exe = CACHE_DIR / f"{tag}_{h}"
    if not exe.exists():
        cpp.write_text(code)
        cmd = ["g++", "-std=c++20", *flags, str(cpp), "-o", str(exe)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            return None
        return exe
    return exe


def _compile_cpp_err(code: str, tag: str, flags: Optional[List[str]] = None) -> Tuple[Optional[pathlib.Path], str]:
    flags = flags or []
    h = hashlib.sha256((tag + "\n" + " ".join(flags) + "\n" + code).encode()).hexdigest()[:20]
    cpp = CACHE_DIR / f"{tag}_{h}.cpp"
    exe = CACHE_DIR / f"{tag}_{h}"
    if not exe.exists():
        cpp.write_text(code)
        cmd = ["g++", "-std=c++20", *flags, str(cpp), "-o", str(exe)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            return None, f"g++ failed for {tag} rc={r.returncode}:\n{r.stderr[:3000]}"
    return exe, ""


def measure_kernel_raw_smem(func_src: str, label: str) -> Tuple[Optional[int], str]:
    decls = extract_shared_decls(func_src)
    if not decls:
        return None, f"{label}: no __shared__ declarations found"
    key = "\n".join(decls)
    if key in _SMEM_CACHE:
        return _SMEM_CACHE[key]
    lines = []
    names = []
    for idx, d in enumerate(decls):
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
        "int main(){\n" + "\n".join(lines) + "\n"
        "    std::printf(\"SMEM=%zu\\n\", static_cast<size_t>("
        + " + ".join(f"sizeof({v})" for v in names) + "));\n    return 0;\n}\n"
    )
    exe, err = _compile_cpp_err(code, f"x26a_smem_{label}", ["-O0"])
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


# ---------------------------------------------------------------------------
# R1 static contract audit
# ---------------------------------------------------------------------------

def audit_env_fn(src: str, fn_name: str, var_name: str, code_prefix: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    fn = extract_named_block(src, fn_name)
    if fn is None:
        return [(f"R1_{code_prefix}_ENV_FN_MISSING", f"missing {fn_name}")]
    n = nosp(fn)
    if not re.search(rf'getenv\s*\(\s*"{re.escape(var_name)}"\s*\)', fn):
        errs.append((f"R1_{code_prefix}_ENV_BAD", f"{fn_name} must call getenv(\"{var_name}\")"))
    if r"if(!v||v[0]=='\0')returntrue;" not in n:
        errs.append((f"R1_{code_prefix}_ENV_BAD",
                     f"{fn_name} must default ON for unset/empty"))
    if "if(v[0]=='1'&&v[1]=='\\0')returntrue;" not in n:
        errs.append((f"R1_{code_prefix}_ENV_BAD", f"{fn_name} must accept exact '1'"))
    if "if(v[0]=='0'&&v[1]=='\\0')returnfalse;" not in n:
        errs.append((f"R1_{code_prefix}_ENV_BAD", f"{fn_name} must accept exact '0'"))
    if "stderr" not in fn:
        errs.append((f"R1_{code_prefix}_ENV_BAD", f"{fn_name} missing stderr diagnostic"))
    if not re.search(r"\b(?:std::)?abort\s*\(", fn):
        errs.append((f"R1_{code_prefix}_ENV_BAD", f"{fn_name} missing abort() on invalid value"))
    return errs


def audit_new_kernel(src: str, k_fn: Optional[str]) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    if k_fn is None:
        return [("R1_NEW_KERNEL_MISSING", "missing imma_u3_g256_dense_r4_2c_prequant_kernel")]
    header_part = k_fn[:k_fn.find("{")] if "{" in k_fn else k_fn
    hn = nosp(header_part)
    if "template<boolSWIZZLE_XY=false>" not in hn:
        errs.append(("R1_NEW_KERNEL_HEADER_BAD", "kernel must have template <bool SWIZZLE_XY = false>"))
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*(?:2|4)\s*\)", k_fn):
        errs.append(("R1_NEW_KERNEL_LAUNCH_BOUNDS", "kernel must be __launch_bounds__(256, 2|4)"))
    kn = nosp(k_fn)
    if "__shfl" in k_fn:
        errs.append(("R1_NEW_KERNEL_SHFL", "kernel must not contain __shfl*"))
    if re.search(r"\batomic\w*", k_fn, re.I):
        errs.append(("R1_NEW_KERNEL_ATOMIC", "kernel must not contain atomics"))
    if "u3_swap_prequant_r4_step" in k_fn:
        errs.append(("R1_NEW_KERNEL_SWAP_HELPER", "kernel must not use u3_swap_prequant_r4_step"))
    if re.search(r"\bp0_0\b", k_fn):
        errs.append(("R1_NEW_KERNEL_P0_LIVE", "kernel must not hold p0_0 live variables"))
    for chk, code in [
        ("constintb64=SWIZZLE_XY?int(blockIdx.y):int(blockIdx.x);", "R1_NEW_KERNEL_COORD"),
        ("constintrow_base=(SWIZZLE_XY?int(blockIdx.x):int(blockIdx.y))*4;", "R1_NEW_KERNEL_COORD"),
        ("constintrem=min(4,total_rows-row_base);", "R1_NEW_KERNEL_REM"),
        ("if(rem<=0)return;", "R1_NEW_KERNEL_REM"),
    ]:
        if chk not in kn:
            errs.append((code, f"kernel missing required statement: {chk}"))
    # SMEM declarations and measure
    if not re.search(r"union\s*\{[^}]*uint32_t\s+sx\s*\[\s*4\s*\*\s*132\s*\]\s*;[^}]*float\s+sr\s*\[\s*256\s*\]\s*;", k_fn, re.S):
        errs.append(("R1_NEW_KERNEL_SMEM_DECL", "union must alias sx[4*132] and sr[256]"))
    if not re.search(r"\bsxs\s*\[\s*4\s*\*\s*8\s*\]", k_fn):
        errs.append(("R1_NEW_KERNEL_SMEM_DECL", "missing sxs[4 * 8]"))
    if not re.search(r"\bs_ptrs\s*\[\s*2\s*\]", k_fn):
        errs.append(("R1_NEW_KERNEL_SMEM_DECL", "missing s_ptrs[2]"))
    if not re.search(r"volatile\s+int\s+s_ep\s*\[\s*4\s*\]", k_fn):
        errs.append(("R1_NEW_KERNEL_SMEM_DECL", "missing volatile int s_ep[4]"))
    if "static_assert" not in k_fn:
        errs.append(("R1_NEW_KERNEL_STATIC_ASSERT", "kernel must contain static_assert SMEM budget"))
    smem, serr = measure_kernel_raw_smem(k_fn, "r4_2c")
    if smem is None:
        errs.append(("R1_NEW_KERNEL_SMEM_MEASURE", serr))
    elif smem > SMEM_BUDGET_B:
        errs.append(("R1_NEW_KERNEL_SMEM_BUDGET", f"raw SMEM {smem} B > {SMEM_BUDGET_B} B"))
    # Helpers / parking
    if "u3_load_prequant_r4_tile" not in k_fn:
        errs.append(("R1_NEW_KERNEL_TILE", "kernel must call u3_load_prequant_r4_tile"))
    if "u3_stream128_u4_rN<4,132,false>" not in kn:
        errs.append(("R1_NEW_KERNEL_STREAM_CALL", "kernel must call u3_stream128_u4_rN<4, 132, false>"))
    for tok in ("s_ptrs[0]", "s_ptrs[1]", "s_ep[0]", "s_ep[1]", "s_ep[2]", "s_ep[3]"):
        if tok not in k_fn:
            errs.append(("R1_NEW_KERNEL_PARKING", f"kernel missing parking token {tok}"))
    if "s_ptrs[0]=reinterpret_cast<uint64_t>(x_u32);" not in kn:
        errs.append(("R1_NEW_KERNEL_PARKING", "kernel missing s_ptrs[0] = x_u32 parking write"))
    if "s_ptrs[1]=reinterpret_cast<uint64_t>(w_meta);" not in kn:
        errs.append(("R1_NEW_KERNEL_PARKING", "kernel missing s_ptrs[1] = w_meta parking write"))
    # Convergent WAR barrier before epilogue + exact reduction + guarded write
    if not re.search(r"\}\s*__syncthreads\s*\(\s*\)\s*;\s*const\s+int\s+e_b64\s*=\s*s_ep\s*\[\s*0\s*\]", strip_comments(k_fn)):
        errs.append(("R1_NEW_KERNEL_WAR_BARRIER", "missing convergent __syncthreads() before epilogue"))
    if "(u.sr[tid]+u.sr[tid+1])+(u.sr[tid+2]+u.sr[tid+3])" not in kn:
        errs.append(("R1_NEW_KERNEL_REDUCTION",
                     "epilogue must use exact 0-shfl reduction (u.sr[tid]+u.sr[tid+1])+(u.sr[tid+2]+u.sr[tid+3])"))
    if "if(k4==0&&row<e_nout)" not in kn:
        errs.append(("R1_NEW_KERNEL_WRITE_GUARD", "epilogue write must be guarded by k4==0 && row < e_nout"))
    if "y[size_t(e_rbase+ri)*size_t(e_nout)+size_t(row)]=a*(x_scales[e_rbase+ri]*out_scale);" not in kn:
        errs.append(("R1_NEW_KERNEL_SCALE_WRITE", "epilogue write/index/scale expression mismatch"))
    return errs


def audit_host_dispatch(src: str, host_fn: Optional[str]) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    if host_fn is None:
        return [("R1_HOST_MISSING", "missing imma_u4_dense_decode_prequant")]
    body = extract_body(host_fn)
    u3_if = extract_if_block(body, "w.is_u3")
    if u3_if is None:
        return [("R1_HOST_DISPATCH", "missing if (w.is_u3) block")]
    u3_body = u3_if[4]
    swiz_if = extract_if_block(u3_body, "cx.rows > 4 && imma_musa_u3_lmhead_slc_swizzle_enabled()")
    if swiz_if is None:
        errs.append(("R1_HOST_DISPATCH", "missing swizzle else-if block"))
        return errs
    swiz_pos, swiz_cond, swiz_open, swiz_close, swiz_body = swiz_if
    swiz_n = nosp(swiz_body)
    if "if(imma_musa_u3_r4_2c_prequant_enabled())" not in swiz_n:
        errs.append(("R1_HOST_DISPATCH", "swizzle block missing toggle guard"))
    if not re.search(
        r"imma_u3_g256_dense_r4_2c_prequant_kernel\s*<\s*true\s*>\s*<<<\s*dim3\s*\(\s*unsigned\s*\(\s*\(\s*cx\.rows\s*\+\s*3\s*\)\s*/\s*4\s*\)\s*,\s*unsigned\s*\(\s*blocks\s*\)\s*\)\s*,\s*256\s*,\s*0\s*,\s*st\s*>>>\s*\(\s*w_u4\s*,\s*w_meta\s*,\s*cx\.x_u32\s*,\s*cx\.x_scales\s*,\s*y\s*,\s*w\.n_out\s*,\s*cx\.rows\s*,\s*out_scale\s*\)",
        swiz_body, re.S):
        errs.append(("R1_HOST_DISPATCH", "swizzle <true> launch/grid/args mismatch"))
    if not re.search(
        r"imma_u3_g256_dense_rN_prequant_kernel\s*<\s*4\s*,\s*true\s*>\s*<<<\s*dim3\s*\(\s*unsigned\s*\(\s*\(\s*cx\.rows\s*\+\s*3\s*\)\s*/\s*4\s*\)\s*,\s*unsigned\s*\(\s*blocks\s*\)\s*\)\s*,\s*256\s*,\s*0\s*,\s*st\s*>>>",
        swiz_body, re.S):
        errs.append(("R1_HOST_DISPATCH", "swizzle fallback <4, true> launch/grid mismatch"))
    else_blk = extract_else_block(u3_body, swiz_close)
    if else_blk is None:
        errs.append(("R1_HOST_DISPATCH", "missing plain else block after swizzle branch"))
        return errs
    _, _, plain_body = else_blk
    plain_n = nosp(plain_body)
    if "if(imma_musa_u3_r4_2c_prequant_enabled())" not in plain_n:
        errs.append(("R1_HOST_DISPATCH", "plain block missing toggle guard"))
    if not re.search(
        r"imma_u3_g256_dense_r4_2c_prequant_kernel\s*<\s*false\s*>\s*<<<\s*dim3\s*\(\s*unsigned\s*\(\s*blocks\s*\)\s*,\s*unsigned\s*\(\s*\(\s*cx\.rows\s*\+\s*3\s*\)\s*/\s*4\s*\)\s*\)\s*,\s*256\s*,\s*0\s*,\s*st\s*>>>\s*\(\s*w_u4\s*,\s*w_meta\s*,\s*cx\.x_u32\s*,\s*cx\.x_scales\s*,\s*y\s*,\s*w\.n_out\s*,\s*cx\.rows\s*,\s*out_scale\s*\)",
        plain_body, re.S):
        errs.append(("R1_HOST_DISPATCH", "plain <false> launch/grid/args mismatch"))
    if not re.search(
        r"imma_u3_g256_dense_rN_prequant_kernel\s*<\s*4\s*>\s*<<<\s*dim3\s*\(\s*unsigned\s*\(\s*blocks\s*\)\s*,\s*unsigned\s*\(\s*\(\s*cx\.rows\s*\+\s*3\s*\)\s*/\s*4\s*\)\s*\)\s*,\s*256\s*,\s*0\s*,\s*st\s*>>>",
        plain_body, re.S):
        errs.append(("R1_HOST_DISPATCH", "plain fallback <4> launch/grid mismatch"))
    return errs


def audit_gu_kernel(src: str, k_fn: Optional[str]) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    if k_fn is None:
        return [("R1_GU_KERNEL_MISSING", "missing imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel")]
    header = k_fn[:k_fn.find("{")] if "{" in k_fn else k_fn
    hn = nosp(header)
    if "template<boolHAS_SHARED,boolSPLIT_PROJ=true,boolPREFETCH_W=false>" not in hn:
        errs.append(("R1_GU_KERNEL_HEADER",
                     "GU R16 kernel must have template <bool HAS_SHARED, bool SPLIT_PROJ = true, bool PREFETCH_W = false>"))
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", k_fn):
        errs.append(("R1_GU_KERNEL_HEADER", "GU R16 kernel must be __launch_bounds__(256, 4)"))
    # dp_u4_r2 fence between step_w(w.y,8) and step_w(w.z,16)
    m_dp = re.search(r"auto\s+dp_u4_r2\s*=", k_fn)
    if not m_dp:
        errs.append(("R1_GU_FENCE_MISSING", "missing dp_u4_r2 lambda"))
    else:
        dp_txt = k_fn[m_dp.start():m_dp.start() + 1600]
        p_y = dp_txt.find("step_w(w.y, 8);")
        p_z = dp_txt.find("step_w(w.z, 16);")
        p_f = dp_txt.find('asm volatile("" ::: "memory");')
        if not (0 <= p_y < p_f < p_z):
            errs.append(("R1_GU_FENCE_MISSING",
                         "dp_u4_r2 must keep asm volatile memory fence between step_w(w.y,8) and step_w(w.z,16)"))
    # K-loop prefetch branch (`if constexpr (PREFETCH_W && SPLIT_PROJ) { ... } else { ... }`).
    # Skip the earlier fence occurrence inside dp_u4_r2 by requiring g_next/dp_u4_r2 in the block.
    found_pref = None
    for m_pref in re.finditer(r"\bif\s+constexpr\s*\(\s*PREFETCH_W\s*&&\s*SPLIT_PROJ\s*\)", k_fn):
        ob_c = k_fn.find("{", m_pref.end())
        cb_c = find_matching(k_fn, ob_c, "{", "}") if ob_c >= 0 else -1
        if ob_c >= 0 and cb_c >= 0:
            body_c = k_fn[ob_c + 1:cb_c]
            if "g_next" in body_c or "dp_u4_r2(g, sm.sx + ko, ag0, ag1, has1);" in body_c:
                found_pref = (ob_c, cb_c, body_c)
                break
    if found_pref is None:
        errs.append(("R1_GU_PREFETCH_BRANCH", "missing if constexpr (PREFETCH_W && SPLIT_PROJ) K-loop branch"))
        return errs
    ob, close_pos, then_body = found_pref
    p_load = then_body.find("wg_it += 256u; g_next = wg_it[0];")
    p_step = then_body.find("else if (pass == 0) { wg_it += (9u - kTiles) * 256u; g_next = wg_it[0]; }")
    p_dp = then_body.find("dp_u4_r2(g, sm.sx + ko, ag0, ag1, has1);")
    p_assign = then_body.find("g = g_next;")
    if not (0 <= p_load and p_step >= 0 and p_dp >= 0 and p_assign >= 0 and p_load < p_dp < p_assign):
        errs.append(("R1_GU_PREFETCH_ORDER",
                     "prefetch branch must guard k+1<kTiles / pass==0 step, load g_next before dp_u4_r2, then g = g_next"))
    if "if (k + 1 < kTiles) { wg_it += 256u; g_next = wg_it[0]; }" not in then_body:
        errs.append(("R1_GU_PREFETCH_OOB_GUARD", "prefetch branch missing if (k + 1 < kTiles) OOB guard"))
    if "else if (pass == 0) { wg_it += (9u - kTiles) * 256u; g_next = wg_it[0]; }" not in then_body:
        errs.append(("R1_GU_PREFETCH_STEP", "prefetch branch missing pass==0 (9u - kTiles)*256u step"))
    else_blk = extract_else_block(k_fn, close_pos)
    if else_blk is None:
        errs.append(("R1_GU_FALLBACK_BRANCH", "prefetch if constexpr must keep else fallback branch"))
    else:
        _, _, else_body = else_blk
        p_edp = else_body.find("dp_u4_r2(g, sm.sx + ko, ag0, ag1, has1);")
        p_el = else_body.find("if (k + 1 < kTiles) { wg_it += 256u; g = wg_it[0]; }")
        p_es = else_body.find("else if (pass == 0) { wg_it += (9u - kTiles) * 256u; g = wg_it[0]; }")
        if not (0 <= p_edp < p_el and p_es >= 0):
            errs.append(("R1_GU_FALLBACK_BRANCH", "else fallback must keep load-after-dp legacy order"))
    return errs


def audit_gu_host(src: str, fn: Optional[str]) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    if fn is None:
        return [("R1_GU_HOST_MISSING", "missing imma_launch_moe_dedup_r16")]
    n = nosp(fn)
    if "imma_musa_moe_gu_r16_prefetch_enabled()" not in fn:
        errs.append(("R1_GU_HOST_DISPATCH", "launcher missing imma_musa_moe_gu_r16_prefetch_enabled()"))
    if not re.search(r"const\s+bool\s+gu_prefetch_w\s*=\s*imma_musa_moe_gu_r16_prefetch_enabled\s*\(\s*\)\s*;", fn):
        errs.append(("R1_GU_HOST_DISPATCH", "launcher missing gu_prefetch_w toggle"))
    pref_if = extract_if_block(fn, "gu_prefetch_w")
    if pref_if is None:
        errs.append(("R1_GU_HOST_DISPATCH", "launcher missing if (gu_prefetch_w) dispatch"))
        return errs
    _, _, _, pref_close, then_body = pref_if
    for tag in ("<true, split_proj, true>", "<false, split_proj, true>"):
        if not re.search(
            rf"imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel\s*{re.escape(tag)}\s*<<<\s*dim3\s*\(\s*16\s*,\s*y_gu\s*\)\s*,\s*256\s*,\s*0\s*,\s*st\s*>>>",
            then_body, re.S):
            errs.append(("R1_GU_HOST_DISPATCH", f"prefetch branch missing launch {tag} with grid dim3(16, y_gu), 256"))
    else_blk = extract_else_block(fn, pref_close)
    if else_blk is None:
        errs.append(("R1_GU_HOST_DISPATCH", "launcher missing else fallback branch"))
        return errs
    _, _, fb_body = else_blk
    for tag in ("<true, split_proj>", "<false, split_proj>"):
        if not re.search(
            rf"imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel\s*{re.escape(tag)}\s*<<<\s*dim3\s*\(\s*16\s*,\s*y_gu\s*\)\s*,\s*256\s*,\s*0\s*,\s*st\s*>>>",
            fb_body, re.S):
            errs.append(("R1_GU_HOST_DISPATCH", f"fallback branch missing legacy launch {tag}"))
    if "launch_gu(std::true_type{})" not in n or "launch_gu(std::false_type{})" not in n:
        errs.append(("R1_GU_HOST_LAYOUT", "launcher missing split_proj layout dispatch calls"))
    return errs


def audit_r1_static(hip_raw: str) -> List[Tuple[str, str]]:
    src = strip_comments(hip_raw)
    errs: List[Tuple[str, str]] = []
    errs += audit_env_fn(src, "imma_musa_u3_r4_2c_prequant_enabled", "HERD_MUSA_U3_R4_2C_PREQUANT", "R42C")
    errs += audit_env_fn(src, "imma_musa_moe_gu_r16_prefetch_enabled", "HERD_MUSA_MOE_GU_R16_PREFETCH", "GU_PREF")
    legacy = extract_named_block(src, "imma_u3_g256_dense_rN_prequant_kernel")
    if legacy is None:
        errs.append(("R1_LEGACY_PREQ_MISSING", "legacy imma_u3_g256_dense_rN_prequant_kernel missing"))
    else:
        if "u3_swap_prequant_r4_step" not in legacy:
            errs.append(("R1_LEGACY_PREQ_MISSING", "legacy rN_prequant kernel body altered"))
    new_k = extract_named_block(src, "imma_u3_g256_dense_r4_2c_prequant_kernel")
    errs += audit_new_kernel(src, new_k)
    host = extract_named_block(src, "imma_u4_dense_decode_prequant")
    errs += audit_host_dispatch(src, host)
    gu_k = extract_named_block(src, "imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel")
    errs += audit_gu_kernel(src, gu_k)
    gu_host = extract_named_block(src, "imma_launch_moe_dedup_r16")
    errs += audit_gu_host(src, gu_host)
    return errs


# ---------------------------------------------------------------------------
# R3 256-fiber C++20 UBSan oracle harness shared prelude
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
static inline uint2 make_uint2(uint32_t x, uint32_t y) {
    return uint2{x, y};
}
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
static inline int min(int a, int b) { return a < b ? a : b; }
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
            for (int t = 0; t < kThreads; ++t) {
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
'''


PART_A_MAIN = r'''
static void ref_cta(const uint4* w_u4, const uint2* w_meta, const uint32_t* x_u32,
                    const float* x_scales, float* ref_y, int logical_n_out,
                    int total_rows, float out_scale, int b64, int row_base) {
    const int rem = std::min(4, total_rows - row_base);
    if (rem <= 0) return;
    for (int r = 0; r < 64; ++r) {
        const int col = b64 * 64 + r;
        if (col >= logical_n_out) continue;
        for (int ri = 0; ri < rem; ++ri) {
            const int row = row_base + ri;
            const uint32_t* xrow = x_u32 + size_t(row) * 512u;
            float lane_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int k4 = 0; k4 < 4; ++k4) {
                const int tid = r * 4 + k4;
                uint32_t a = 0u;
                float acc = 0.0f;
                for (int step = 0; step < 4; ++step) {
                    const int g = step >> 1;
                    const size_t base = size_t(b64) * 3072u + size_t(step) * 768u + size_t(tid);
                    const uint4 v0 = w_u4[base + 0u];
                    const uint4 v1 = w_u4[base + 256u];
                    const uint4 v2 = w_u4[base + 512u];
                    int slice_off;
                    if (step == 0) slice_off = k4 * 64;
                    else if (step == 1) slice_off = k4 * 64 + 32;
                    else if (step == 2) slice_off = (4 + k4) * 64;
                    else slice_off = (4 + k4) * 64 + 32;
                    const uint32_t* xs = xrow + slice_off;
                    for (int c = 0; c < 4; ++c) {
                        uint32_t w0, w1, w2;
                        if (c == 0) { w0 = v0.x; w1 = v0.y; w2 = v0.z; }
                        else if (c == 1) { w0 = v0.w; w1 = v1.x; w2 = v1.y; }
                        else if (c == 2) { w0 = v1.z; w1 = v1.w; w2 = v2.x; }
                        else { w0 = v2.y; w1 = v2.z; w2 = v2.w; }
                        const uint32_t* xp = xs + c * 8;
                        a += __dp4a(w0 & 0x07070707u, xp[0], 0u);
                        a += __dp4a((w0 >> 3) & 0x07070707u, xp[1], 0u);
                        a += __dp4a(((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u), xp[2], 0u);
                        a += __dp4a((w1 >> 1) & 0x07070707u, xp[3], 0u);
                        a += __dp4a((w1 >> 4) & 0x07070707u, xp[4], 0u);
                        a += __dp4a(((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u), xp[5], 0u);
                        a += __dp4a((w2 >> 2) & 0x07070707u, xp[6], 0u);
                        a += __dp4a((w2 >> 5) & 0x07070707u, xp[7], 0u);
                    }
                    if ((step & 1) == 1) {
                        const int gidx = g * 4 + k4;
                        const uint32_t* gw = xrow + size_t(gidx) * 64u;
                        uint32_t sxs_val = 0u;
                        for (int wi = 0; wi < 64; ++wi) sxs_val = __dp4a(0x01010101u, gw[wi], sxs_val);
                        const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
                        const uint32_t m = (g == 0) ? wm.x : wm.y;
                        const uint16_t hh = uint16_t(m & 0xffffu);
                        const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
                        const uint32_t wsu8 = (m >> 16) << 8;
                        const uint32_t uval = (a << 1) - wsu8 - sxs_val * 7u + 256u * 896u;
                        acc = fmaf(float(int32_t(uval)), sc, acc);
                        a = 0u;
                    }
                }
                lane_acc[k4] = acc;
            }
            const float sum = (lane_acc[0] + lane_acc[1]) + (lane_acc[2] + lane_acc[3]);
            ref_y[size_t(row) * size_t(logical_n_out) + size_t(col)] = sum * (x_scales[row] * out_scale);
        }
    }
}

template <bool SWIZ>
static int run_case(const char* name, int total_rows, int logical_n_out, uint32_t seed, CtaRuntime& rt) {
    const int blocks = (logical_n_out + 63) / 64;
    const int n_rb = (total_rows + 3) / 4;
    std::vector<uint4> w_u4(size_t(blocks) * 3072u);
    std::vector<uint2> w_meta(size_t(blocks) * 256u);
    std::vector<uint32_t> x_u32(size_t(total_rows) * 512u);
    std::vector<float> x_scales(total_rows);
    std::mt19937 rng(seed);
    for (auto& v : w_u4) v = make_uint4(rng(), rng(), rng(), rng());
    auto mkmeta = [&]() -> uint32_t {
        uint32_t r = rng();
        uint32_t exp = 1u + (r % 30u);           // finite normal half (1..30); avoids NaN payload fragility
        uint32_t mant = (r >> 8) & 0x3FFu;
        uint32_t sign = (r >> 20) & 1u;
        uint32_t hh = (sign << 15) | (exp << 10) | mant;
        return ((rng() & 0x1FFFu) << 16) | hh;   // finite wsum upper 16 bits too
    };
    for (auto& m : w_meta) { m.x = mkmeta(); m.y = mkmeta(); }
    for (auto& v : x_u32) v = rng();
    std::uniform_real_distribution<float> ds(0.5f, 1.5f);
    for (auto& s : x_scales) s = ds(rng);
    const float out_scale = 0.73f;
    const size_t y_words = size_t(total_rows) * size_t(logical_n_out);
    const size_t guard = 32u;
    std::vector<uint32_t> got_buf(y_words + guard, 0xDEADBEEFu);
    std::vector<uint32_t> ref_buf(y_words + guard, 0xDEADBEEFu);
    float* got_y = reinterpret_cast<float*>(got_buf.data());
    float* ref_y = reinterpret_cast<float*>(ref_buf.data());
    const int gx = SWIZ ? n_rb : blocks;
    const int gy = SWIZ ? blocks : n_rb;
    for (int by = 0; by < gy; ++by) {
        for (int bx = 0; bx < gx; ++bx) {
            const int b64 = SWIZ ? by : bx;
            const int row_base = (SWIZ ? bx : by) * 4;
            if (row_base >= total_rows || b64 >= blocks) continue;
            ref_cta(w_u4.data(), w_meta.data(), x_u32.data(), x_scales.data(),
                    ref_y, logical_n_out, total_rows, out_scale, b64, row_base);
            rt.run(dim3(unsigned(bx), unsigned(by), 0u), [&]() {
                imma_u3_g256_dense_r4_2c_prequant_kernel<SWIZ>(
                    w_u4.data(), w_meta.data(), x_u32.data(), x_scales.data(),
                    got_y, logical_n_out, total_rows, out_scale);
            });
        }
    }
    if (std::memcmp(got_buf.data(), ref_buf.data(), y_words * sizeof(uint32_t)) != 0) {
        for (size_t i = 0; i < y_words; ++i) {
            if (got_buf[i] != ref_buf[i]) {
                std::printf("FAIL %s first diff at word %zu (row=%zu col=%zu): got=%08x ref=%08x\n",
                            name, i, i / size_t(logical_n_out), i % size_t(logical_n_out),
                            got_buf[i], ref_buf[i]);
                break;
            }
        }
        return 1;
    }
    for (size_t i = y_words; i < got_buf.size(); ++i) {
        if (got_buf[i] != 0xDEADBEEFu) {
            std::printf("FAIL %s guard sentinel corrupted at word %zu: %08x\n", name, i, got_buf[i]);
            return 1;
        }
    }
    return 0;
}

static int negative_witness() {
    std::vector<uint32_t> a(16, 0x3F800000u), b = a;
    b[7] ^= 1u;
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(uint32_t)) == 0) {
        std::printf("NEG_WITNESS_FLIP_MISSED\n");
        return 1;
    }
    std::vector<uint32_t> g(16, 0xDEADBEEFu);
    g[15] = 0u;
    bool guard_caught = false;
    for (size_t i = 12; i < g.size(); ++i) {
        if (g[i] != 0xDEADBEEFu) guard_caught = true;
    }
    if (!guard_caught) {
        std::printf("NEG_WITNESS_GUARD_MISSED\n");
        return 1;
    }
    // Wrong row/col coordinate mapping must be caught by reference comparison.
    std::vector<uint32_t> got(16), ref(16);
    for (int i = 0; i < 16; ++i) { got[i] = uint32_t(i * 3 + 1); ref[i] = uint32_t(i * 3 + 1); }
    ref[(0 * 4 + 1)] = 0xFFFFFFFFu; // wrong mapping writes col 1 instead of col 0/1 pattern
    if (std::memcmp(got.data(), ref.data(), 16 * sizeof(uint32_t)) == 0) {
        std::printf("NEG_WITNESS_MAP_MISSED\n");
        return 1;
    }
    std::printf("NEG_WITNESS_OK\n");
    return 0;
}

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::string(argv[1]) == "neg") {
            return negative_witness();
        }
        CtaRuntime rt;
        const int rows_grid[] = {3, 4, 5, 7, 8, 9, 13, 16};
        const int nout_grid[] = {64, 127, 192, 250};
        int cases = 0;
        for (int total_rows : rows_grid) {
            for (int logical_n_out : nout_grid) {
                for (int sw = 0; sw < 2; ++sw) {
                    ++cases;
                    const uint32_t seed = uint32_t(total_rows * 1009 + logical_n_out * 37 + sw * 13 + 7);
                    const int rc = sw ? run_case<true>("swiz", total_rows, logical_n_out, seed, rt)
                                      : run_case<false>("plain", total_rows, logical_n_out, seed, rt);
                    if (rc != 0) return rc;
                }
            }
        }
        std::printf("PART_A_OK cases=%d\n", cases);
        return 0;
    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        return 2;
    }
}
'''


PART_B_MAIN_TEMPLATE = r'''
// Placeholder appended from Python with extracted live dp_u4_r2 lambda + pass loop.
static struct { uint32_t sx[512]; } sm;
static uint32_t g_out[512];

struct SelStub { const uint32_t* x_u32; };

@RUN_KLOOP_IMPL@

static uint4* alloc_guarded_wbuf(size_t n_vec) {
    const size_t bytes = n_vec * sizeof(uint4);
    if (bytes % 4096u != 0u) return nullptr;
    const size_t pages = bytes / 4096u;
    void* p = mmap(nullptr, (pages + 1u) * 4096u, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    if (mprotect(reinterpret_cast<char*>(p) + bytes, 4096u, PROT_NONE) != 0) return nullptr;
    return reinterpret_cast<uint4*>(p);
}

int main() {
    try {
        constexpr size_t kNVec = 4096; // 16 tiles * 256 uint4; wbuf[4096] lies in PROT_NONE guard page
        uint4* wbuf = alloc_guarded_wbuf(kNVec);
        if (!wbuf) { std::printf("MAP_FAILED\n"); return 1; }
        std::mt19937 rng(0x26B2026u);
        for (size_t i = 0; i < kNVec; ++i) {
            wbuf[i] = make_uint4(rng(), rng(), rng(), rng());
        }
        std::vector<uint32_t> xbuf(8u * 512u);
        for (auto& v : xbuf) v = rng();

        CtaRuntime rt;
        const int tok_pairs[2][2] = {{2, 5}, {0, 7}};
        int combos = 0;
        for (int hi = 0; hi < 2; ++hi) {
            const bool has1 = (hi == 1);
            for (int tp = 0; tp < 2; ++tp) {
                const int tok0 = tok_pairs[tp][0], tok1 = tok_pairs[tp][1];
                const uint32_t t_sub = (uint32_t(tok1) << 8) | uint32_t(tok0);
                uint32_t out_true[512], out_false[512];
                std::memset(&sm, 0, sizeof(sm));
                rt.run(dim3(0u, 0u, 0u), [&]() {
                    const int tid = int(threadIdx.x);
                    sm.sx[tid] = xbuf[size_t(tok0) * 512u + size_t(tid)];
                    if (has1) sm.sx[256 + tid] = xbuf[size_t(tok1) * 512u + size_t(tid)];
                    __syncthreads();
                    run_kloop_impl<true>(tid, has1, t_sub, xbuf.data(), wbuf, out_true);
                });
                std::memset(&sm, 0, sizeof(sm));
                rt.run(dim3(0u, 0u, 0u), [&]() {
                    const int tid = int(threadIdx.x);
                    sm.sx[tid] = xbuf[size_t(tok0) * 512u + size_t(tid)];
                    if (has1) sm.sx[256 + tid] = xbuf[size_t(tok1) * 512u + size_t(tid)];
                    __syncthreads();
                    run_kloop_impl<false>(tid, has1, t_sub, xbuf.data(), wbuf, out_false);
                });
                for (int i = 0; i < 512; ++i) {
                    if (out_true[i] != out_false[i]) {
                        std::printf("FAIL prefetch_vs_plain has1=%d tp=%d idx=%d true=%08x false=%08x\n",
                                    int(has1), tp, i, out_true[i], out_false[i]);
                        return 1;
                    }
                }
                ++combos;
                if (combos == 1) {
                    // Negative comparator witness: flipping one bit must be detected.
                    uint32_t bad[512];
                    std::memcpy(bad, out_true, sizeof(bad));
                    bad[123] ^= 1u;
                    if (std::memcmp(bad, out_true, sizeof(bad)) == 0) {
                        std::printf("NEG_CMP_MISSED\n");
                        return 1;
                    }
                    // Guard-page negative witness: reading wbuf[kNVec] must SIGSEGV.
                    pid_t pid = fork();
                    if (pid == 0) {
                        volatile uint4 oob = wbuf[kNVec];
                        (void)oob;
                        _exit(0);
                    }
                    int status = 0;
                    waitpid(pid, &status, 0);
                    if (!(WIFSIGNALED(status) && WTERMSIG(status) == SIGSEGV)) {
                        std::printf("NEG_GUARD_PAGE_NOT_CAUGHT\n");
                        return 1;
                    }
                }
            }
        }
        std::printf("PART_B_OK combos=%d NEG_CMP_OK GUARD_OOB_OK\n", combos);
        return 0;
    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        return 2;
    }
}
'''


def extract_dp_lambda_and_pass_loop(gu_kern_src: str) -> Tuple[Optional[str], Optional[str], str]:
    src = strip_comments(gu_kern_src)
    m = re.search(r"auto\s+dp_u4_r2\s*=", src)
    if not m:
        return None, None, "missing dp_u4_r2 lambda"
    lb = src.find("{", src.find("]", m.start()))
    if lb < 0:
        return None, None, "cannot find dp_u4_r2 lambda brace"
    rb = find_matching(src, lb, "{", "}")
    if rb < 0:
        return None, None, "unmatched dp_u4_r2 lambda brace"
    semi = src.find(";", rb)
    if semi < 0:
        return None, None, "missing dp_u4_r2 lambda semicolon"
    dp_txt = strip_asm_volatile(src[m.start():semi + 1])
    m_pass = re.search(r"\bfor\s*\(\s*int\s+pass\s*=\s*0\s*;\s*pass\s*<\s*2\s*;\s*\+\+\s*pass\s*\)", src)
    if not m_pass:
        return None, None, "missing pass loop"
    pb = src.find("{", m_pass.end() - 1)
    if pb < 0:
        return None, None, "missing pass loop brace"
    pe = find_matching(src, pb, "{", "}")
    if pe < 0:
        return None, None, "unmatched pass loop brace"
    pass_txt = strip_asm_volatile(src[m_pass.start():pe + 1])
    return dp_txt, pass_txt, ""


def build_part_a_source(hip_raw: str, kernel_override: Optional[str] = None) -> Tuple[Optional[str], str]:
    clean = strip_asm_volatile(strip_comments(hip_raw))
    dp12 = extract_named_block(clean, "u3_dp12_u4_rN")
    stream = extract_named_block(clean, "u3_stream128_u4_rN")
    tile = extract_named_block(clean, "u3_load_prequant_r4_tile")
    kern = kernel_override if kernel_override is not None else extract_named_block(clean, "imma_u3_g256_dense_r4_2c_prequant_kernel")
    missing = [nm for nm, v in [
        ("u3_dp12_u4_rN", dp12), ("u3_stream128_u4_rN", stream),
        ("u3_load_prequant_r4_tile", tile),
        ("imma_u3_g256_dense_r4_2c_prequant_kernel", kern),
    ] if v is None]
    if missing:
        return None, f"missing functions for Part A oracle: {missing}"
    src = (
        FIBER_PRELUDE
        + "\n// === EXTRACTED LIVE KERNEL HELPERS ===\n"
        + "\n\n".join(v for v in (dp12, stream, tile, kern) if v is not None)
        + PART_A_MAIN
    )
    return src, ""


def build_part_b_source(hip_raw: str) -> Tuple[Optional[str], str]:
    clean = strip_comments(hip_raw)
    gu_k = extract_named_block(clean, "imma_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel")
    if gu_k is None:
        gu_k = extract_named_block(clean, "imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel")
    if gu_k is None:
        return None, "missing GU R16 kernel for Part B"
    dp_txt, pass_txt, err = extract_dp_lambda_and_pass_loop(gu_k)
    if dp_txt is None or pass_txt is None:
        return None, f"Part B extraction failed: {err}"
    # Add declarations of variables referenced even in discarded branches to satisfy g++ name lookup.
    wrapper = (
        "template <bool PREFETCH_W>\n"
        "static void run_kloop_impl(int tid, bool has1, uint32_t t_sub, const uint32_t* xbuf, const uint4* wbuf, uint32_t* out) {\n"
        "    constexpr bool SPLIT_PROJ = true;\n"
        "    constexpr int kTiles = 8;\n"
        "    const int ko_base = 0;\n"
        "    const uint4* wu_it = nullptr;\n"
        "    uint4 u = make_uint4(0u, 0u, 0u, 0u);\n"
        "    struct EmptyStub { unsigned int v0 = 0u, v1 = 0u; } au;\n"
        "    (void)wu_it; (void)u; (void)au;\n"
        "    uint32_t q0_hi = 0u, q1_hi = 0u;\n"
        "    (void)q0_hi; (void)q1_hi;\n"
        "    SelStub s_sel;\n"
        "    s_sel.x_u32 = xbuf;\n"
        "    auto token_pair = [&]() -> uint32_t { return t_sub; };\n"
        + dp_txt + "\n"
        "    const uint4* wg_it = wbuf + size_t(tid);\n"
        "    uint4 g = wg_it[0];\n"
        "    (void)g;\n"
        "    unsigned int ag0 = 0u, ag1 = 0u;\n"
        "    (void)ag0; (void)ag1;\n"
        + pass_txt + "\n"
        "    out[tid * 2 + 0] = ag0;\n"
        "    out[tid * 2 + 1] = ag1;\n"
        "}\n"
    )
    main_src = PART_B_MAIN_TEMPLATE.replace("@RUN_KLOOP_IMPL@", wrapper)
    src = FIBER_PRELUDE + "\n// === EXTRACTED LIVE GU R16 K-LOOP ===\n" + main_src
    return src, ""


# ---------------------------------------------------------------------------
# R4 single-fault static mutants (>= 28)
# ---------------------------------------------------------------------------

def build_static_mutants(hip_raw: str) -> List[Tuple[str, str, str]]:
    """Return list of (name, mutated_source, expected_error_code)."""
    hip_raw = strip_comments(hip_raw)
    mutants: List[Tuple[str, str, str]] = []

    def add(name: str, old: str, new: str, code: str, count: int = 1):
        if old not in hip_raw:
            raise AssertionError(f"mutant {name} anchor missing: {old[:60]!r}")
        mutants.append((name, hip_raw.replace(old, new, count), code))

    # Env mutants
    add("M01_R42C_ENV_VAR_TYPO", '"HERD_MUSA_U3_R4_2C_PREQUANT"', '"HERD_MUSA_U3_R4_2C_TYPO"', "R1_R42C_ENV_BAD")
    add("M02_R42C_ENV_DEFAULT_OFF",
        "if (!v || v[0] == '\\0') return true;\n        if (v[0] == '1' && v[1] == '\\0') return true;\n        if (v[0] == '0' && v[1] == '\\0') return false;\n        std::fprintf(stderr,\n                     \"[herd-musa] invalid HERD_MUSA_U3_R4_2C_PREQUANT='%s' \"",
        "if (!v || v[0] == '\\0') return false;\n        if (v[0] == '1' && v[1] == '\\0') return true;\n        if (v[0] == '0' && v[1] == '\\0') return false;\n        std::fprintf(stderr,\n                     \"[herd-musa] invalid HERD_MUSA_U3_R4_2C_PREQUANT='%s' \"",
        "R1_R42C_ENV_BAD")
    # Remove abort only in the r4_2c env function
    m_r42c_fn = extract_named_block(strip_comments(hip_raw), "imma_musa_u3_r4_2c_prequant_enabled")
    if m_r42c_fn is not None and "std::abort();" in hip_raw:
        mut_fn = m_r42c_fn.replace("std::abort();", "")
        mutants.append(("M03_R42C_ENV_NO_ABORT", hip_raw.replace(m_r42c_fn, mut_fn, 1), "R1_R42C_ENV_BAD"))
    add("M04_GU_PREF_ENV_VAR_TYPO", '"HERD_MUSA_MOE_GU_R16_PREFETCH"', '"HERD_MUSA_MOE_GU_R16_TYPO"', "R1_GU_PREF_ENV_BAD")
    m_gu_fn = extract_named_block(strip_comments(hip_raw), "imma_musa_moe_gu_r16_prefetch_enabled")
    if m_gu_fn is not None:
        mutants.append(("M05_GU_PREF_ENV_DEFAULT_OFF",
                        hip_raw.replace(m_gu_fn, m_gu_fn.replace("return true;", "return false;", 1), 1),
                        "R1_GU_PREF_ENV_BAD"))
        mutants.append(("M06_GU_PREF_ENV_NO_STDERR",
                        hip_raw.replace(m_gu_fn, m_gu_fn.replace("stderr", "stdout", 1), 1),
                        "R1_GU_PREF_ENV_BAD"))
        mutants.append(("M07_GU_PREF_ENV_NO_ABORT",
                        hip_raw.replace(m_gu_fn, m_gu_fn.replace("std::abort();", ""), 1),
                        "R1_GU_PREF_ENV_BAD"))

    # New kernel mutants
    m_kern = extract_named_block(strip_comments(hip_raw), "imma_u3_g256_dense_r4_2c_prequant_kernel")
    if m_kern is not None:
        add("M08_NEW_KERNEL_LAUNCH_BOUNDS_1",
            "__global__ void __launch_bounds__(256, 2)\nimma_u3_g256_dense_r4_2c_prequant_kernel",
            "__global__ void __launch_bounds__(256, 1)\nimma_u3_g256_dense_r4_2c_prequant_kernel",
            "R1_NEW_KERNEL_LAUNCH_BOUNDS")
        add("M09_NEW_KERNEL_TEMPLATE_DEFAULT_TRUE",
            "template <bool SWIZZLE_XY = false>\n__global__ void __launch_bounds__(256, 2)\nimma_u3_g256_dense_r4_2c_prequant_kernel",
            "template <bool SWIZZLE_XY = true>\n__global__ void __launch_bounds__(256, 2)\nimma_u3_g256_dense_r4_2c_prequant_kernel",
            "R1_NEW_KERNEL_HEADER_BAD")
        mutants.append(("M10_NEW_KERNEL_SHFL_INJECT",
                        hip_raw.replace(m_kern, m_kern.replace("const int k4 = tid & 3;",
                                                               "const int k4 = tid & 3;\n    (void)__shfl_xor_sync(0xffffffffu, 0u, 1);", 1), 1),
                        "R1_NEW_KERNEL_SHFL"))
        mutants.append(("M11_NEW_KERNEL_ATOMIC_INJECT",
                        hip_raw.replace(m_kern, m_kern.replace("const int k4 = tid & 3;",
                                                               "const int k4 = tid & 3;\n    atomicAdd((unsigned int*)0, 1u);", 1), 1),
                        "R1_NEW_KERNEL_ATOMIC"))
        mutants.append(("M12_NEW_KERNEL_SWAP_HELPER",
                        hip_raw.replace(m_kern, m_kern.replace("const int k4 = tid & 3;",
                                                               "const int k4 = tid & 3;\n    u3_swap_prequant_r4_step(0, 0, nullptr, 0,0,0,0,0,0,0,0);", 1), 1),
                        "R1_NEW_KERNEL_SWAP_HELPER"))
        mutants.append(("M13_NEW_KERNEL_P0_LIVE",
                        hip_raw.replace(m_kern, m_kern.replace("const int k4 = tid & 3;",
                                                               "const int k4 = tid & 3;\n    uint32_t p0_0 = 0u;", 1), 1),
                        "R1_NEW_KERNEL_P0_LIVE"))
        mutants.append(("M14_NEW_KERNEL_B64_SWAP",
                        hip_raw.replace(m_kern, m_kern.replace(
                            "SWIZZLE_XY ? int(blockIdx.y) : int(blockIdx.x)",
                            "SWIZZLE_XY ? int(blockIdx.x) : int(blockIdx.y)", 1), 1),
                        "R1_NEW_KERNEL_COORD"))
        mutants.append(("M15_NEW_KERNEL_ROW_BASE_SWAP",
                        hip_raw.replace(m_kern, m_kern.replace(
                            "(SWIZZLE_XY ? int(blockIdx.x) : int(blockIdx.y)) * 4",
                            "(SWIZZLE_XY ? int(blockIdx.y) : int(blockIdx.x)) * 4", 1), 1),
                        "R1_NEW_KERNEL_COORD"))
        mutants.append(("M16_NEW_KERNEL_REM_NO_MIN",
                        hip_raw.replace(m_kern, m_kern.replace(
                            "const int rem = min(4, total_rows - row_base);",
                            "const int rem = 4;", 1), 1),
                        "R1_NEW_KERNEL_REM"))
        mutants.append(("M17_NEW_KERNEL_NO_EARLY_RETURN",
                        hip_raw.replace(m_kern, m_kern.replace("if (rem <= 0) return;", "", 1), 1),
                        "R1_NEW_KERNEL_REM"))
        mutants.append(("M18_NEW_KERNEL_SMEM_DECL_BAD",
                        hip_raw.replace(m_kern, m_kern.replace("float sr[256];", "float sr[255];", 1), 1),
                        "R1_NEW_KERNEL_SMEM_DECL"))
        mutants.append(("M19_NEW_KERNEL_STATIC_ASSERT_REMOVED",
                        hip_raw.replace(m_kern, re.sub(r"static_assert\([^;]*\);", "", m_kern, count=1), 1),
                        "R1_NEW_KERNEL_STATIC_ASSERT"))
        mutants.append(("M20_NEW_KERNEL_SMEM_OVER_BUDGET",
                        hip_raw.replace(m_kern, m_kern.replace("uint32_t sx[4 * 132];", "uint32_t sx[4 * 200];", 1), 1),
                        "R1_NEW_KERNEL_SMEM_BUDGET"))
        mutants.append(("M21_NEW_KERNEL_STREAM_TEMPLATE_BAD",
                        hip_raw.replace(m_kern, m_kern.replace("u3_stream128_u4_rN<4, 132, false>", "u3_stream128_u4_rN<4, 132, true>", 1), 1),
                        "R1_NEW_KERNEL_STREAM_CALL"))
        mutants.append(("M22_NEW_KERNEL_DROP_WAR_BARRIER",
                        hip_raw.replace(m_kern, re.sub(r"\}\s*__syncthreads\(\);\s*const int e_b64", "}\n    const int e_b64", m_kern, count=1), 1),
                        "R1_NEW_KERNEL_WAR_BARRIER"))
        mutants.append(("M23_NEW_KERNEL_REDUCTION_BAD",
                        hip_raw.replace(m_kern, m_kern.replace(
                            "(u.sr[tid] + u.sr[tid + 1]) + (u.sr[tid + 2] + u.sr[tid + 3])",
                            "u.sr[tid]", 1), 1),
                        "R1_NEW_KERNEL_REDUCTION"))
        mutants.append(("M24_NEW_KERNEL_WRITE_GUARD_REMOVED",
                        hip_raw.replace(m_kern, m_kern.replace("if (k4 == 0 && row < e_nout)", "if (k4 == 0)", 1), 1),
                        "R1_NEW_KERNEL_WRITE_GUARD"))
        mutants.append(("M25_NEW_KERNEL_SCALE_DROP_OUT_SCALE",
                        hip_raw.replace(m_kern, m_kern.replace(
                            "a * (x_scales[e_rbase + ri] * out_scale)",
                            "a * x_scales[e_rbase + ri]", 1), 1),
                        "R1_NEW_KERNEL_SCALE_WRITE"))
        mutants.append(("M26_NEW_KERNEL_DROP_S_PARKING",
                        hip_raw.replace(m_kern, m_kern.replace("s_ptrs[1] = reinterpret_cast<uint64_t>(w_meta);", "", 1), 1),
                        "R1_NEW_KERNEL_PARKING"))

    # Host dispatch mutants
    m_host = extract_named_block(strip_comments(hip_raw), "imma_u4_dense_decode_prequant")
    if m_host is not None:
        mutants.append(("M27_HOST_SWIZ_NO_TOGGLE",
                        hip_raw.replace(m_host, m_host.replace(
                            "if (imma_musa_u3_r4_2c_prequant_enabled()) {\n                imma_u3_g256_dense_r4_2c_prequant_kernel<true>",
                            "if (true) {\n                imma_u3_g256_dense_r4_2c_prequant_kernel<true>", 1), 1),
                        "R1_HOST_DISPATCH"))
        mutants.append(("M28_HOST_SWIZ_WRONG_GRID",
                        hip_raw.replace(m_host, m_host.replace(
                            "imma_u3_g256_dense_r4_2c_prequant_kernel<true><<<dim3(unsigned((cx.rows + 3) / 4), unsigned(blocks)), 256, 0, st>>>",
                            "imma_u3_g256_dense_r4_2c_prequant_kernel<true><<<dim3(unsigned(blocks), unsigned((cx.rows + 3) / 4)), 256, 0, st>>>", 1), 1),
                        "R1_HOST_DISPATCH"))
        mutants.append(("M29_HOST_SWIZ_FALLBACK_REMOVED",
                        hip_raw.replace(m_host, m_host.replace(
                            "imma_u3_g256_dense_rN_prequant_kernel<4, true><<<dim3(unsigned((cx.rows + 3) / 4), unsigned(blocks)), 256, 0, st>>>",
                            "imma_u3_g256_dense_rN_prequant_kernel<4, true><<<dim3(1, 1), 256, 0, st>>>", 1), 1),
                        "R1_HOST_DISPATCH"))
        mutants.append(("M30_HOST_PLAIN_NO_TOGGLE",
                        hip_raw.replace(m_host, m_host.replace(
                            "if (imma_musa_u3_r4_2c_prequant_enabled()) {\n                imma_u3_g256_dense_r4_2c_prequant_kernel<false>",
                            "if (true) {\n                imma_u3_g256_dense_r4_2c_prequant_kernel<false>", 1), 1),
                        "R1_HOST_DISPATCH"))
        mutants.append(("M31_HOST_PLAIN_WRONG_GRID",
                        hip_raw.replace(m_host, m_host.replace(
                            "imma_u3_g256_dense_r4_2c_prequant_kernel<false><<<dim3(unsigned(blocks), unsigned((cx.rows + 3) / 4)), 256, 0, st>>>",
                            "imma_u3_g256_dense_r4_2c_prequant_kernel<false><<<dim3(unsigned((cx.rows + 3) / 4), unsigned(blocks)), 256, 0, st>>>", 1), 1),
                        "R1_HOST_DISPATCH"))
    add("M32_LEGACY_PREQ_DELETED",
        "template <int R, bool SWIZZLE_XY = false>\n__global__ void __launch_bounds__(256, 4)\nimma_u3_g256_dense_rN_prequant_kernel",
        "template <int R, bool SWIZZLE_XY = false>\n__global__ void __launch_bounds__(256, 4)\nimma_u3_g256_dense_rN_prequant_deleted_kernel",
        "R1_LEGACY_PREQ_MISSING")

    # GU R16 mutants
    m_gu = extract_named_block(strip_comments(hip_raw), "imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel")
    if m_gu is not None:
        add("M33_GU_TEMPLATE_DROP_PREFETCH",
            "template <bool HAS_SHARED, bool SPLIT_PROJ = true, bool PREFETCH_W = false>\n__global__ void __launch_bounds__(256, 4)\nimma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel",
            "template <bool HAS_SHARED, bool SPLIT_PROJ = true>\n__global__ void __launch_bounds__(256, 4)\nimma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel",
            "R1_GU_KERNEL_HEADER")
        add("M34_GU_TEMPLATE_DEFAULT_TRUE",
            "template <bool HAS_SHARED, bool SPLIT_PROJ = true, bool PREFETCH_W = false>\n__global__ void __launch_bounds__(256, 4)\nimma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel",
            "template <bool HAS_SHARED, bool SPLIT_PROJ = true, bool PREFETCH_W = true>\n__global__ void __launch_bounds__(256, 4)\nimma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel",
            "R1_GU_KERNEL_HEADER")
        add("M35_GU_LAUNCH_BOUNDS_2",
            "template <bool HAS_SHARED, bool SPLIT_PROJ = true, bool PREFETCH_W = false>\n__global__ void __launch_bounds__(256, 4)\nimma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel",
            "template <bool HAS_SHARED, bool SPLIT_PROJ = true, bool PREFETCH_W = false>\n__global__ void __launch_bounds__(256, 2)\nimma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel",
            "R1_GU_KERNEL_HEADER")
        mutants.append(("M36_GU_FENCE_REMOVED",
                        hip_raw.replace(m_gu, m_gu.replace(
                            "if constexpr (PREFETCH_W && SPLIT_PROJ) {\n            asm volatile(\"\" ::: \"memory\");\n        }",
                            "", 1), 1),
                        "R1_GU_FENCE_MISSING"))
        mutants.append(("M37_GU_PREFETCH_LOAD_AFTER_DP",
                        hip_raw.replace(m_gu, m_gu.replace(
                            "uint4 g_next = make_uint4(0u, 0u, 0u, 0u);\n                    if (k + 1 < kTiles) { wg_it += 256u; g_next = wg_it[0]; }\n                    else if (pass == 0) { wg_it += (9u - kTiles) * 256u; g_next = wg_it[0]; }\n                    dp_u4_r2(g, sm.sx + ko, ag0, ag1, has1);\n                    g = g_next;",
                            "dp_u4_r2(g, sm.sx + ko, ag0, ag1, has1);\n                    uint4 g_next = make_uint4(0u, 0u, 0u, 0u);\n                    if (k + 1 < kTiles) { wg_it += 256u; g_next = wg_it[0]; }\n                    else if (pass == 0) { wg_it += (9u - kTiles) * 256u; g_next = wg_it[0]; }\n                    g = g_next;", 1), 1),
                        "R1_GU_PREFETCH_ORDER"))
        mutants.append(("M38_GU_PREFETCH_STEP_WRONG",
                        hip_raw.replace(m_gu, m_gu.replace(
                            "else if (pass == 0) { wg_it += (9u - kTiles) * 256u; g_next = wg_it[0]; }",
                            "else if (pass == 0) { wg_it += (8u - kTiles) * 256u; g_next = wg_it[0]; }", 1), 1),
                        "R1_GU_PREFETCH_STEP"))
        mutants.append(("M39_GU_PREFETCH_OOB_GUARD_REMOVED",
                        hip_raw.replace(m_gu, m_gu.replace(
                            "if (k + 1 < kTiles) { wg_it += 256u; g_next = wg_it[0]; }",
                            "{ wg_it += 256u; g_next = wg_it[0]; }", 1), 1),
                        "R1_GU_PREFETCH_OOB_GUARD"))

    m_gu_host = extract_named_block(strip_comments(hip_raw), "imma_launch_moe_dedup_r16")
    if m_gu_host is not None:
        mutants.append(("M40_GU_HOST_DROP_TOGGLE",
                        hip_raw.replace(m_gu_host, m_gu_host.replace("if (gu_prefetch_w)", "if (true)", 1), 1),
                        "R1_GU_HOST_DISPATCH"))
        mutants.append(("M41_GU_HOST_DROP_TRUE_TAG",
                        hip_raw.replace(m_gu_host, m_gu_host.replace(
                            "imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel<true, split_proj, true>",
                            "imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel<false, split_proj, true>", 1), 1),
                        "R1_GU_HOST_DISPATCH"))
        mutants.append(("M42_GU_HOST_DROP_FALSE_TAG",
                        hip_raw.replace(m_gu_host, m_gu_host.replace(
                            "imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel<false, split_proj, true>",
                            "imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel<true, split_proj, true>", 1), 1),
                        "R1_GU_HOST_DISPATCH"))
        mutants.append(("M43_GU_HOST_DROP_LAYOUT_FALSE",
                        hip_raw.replace(m_gu_host, m_gu_host.replace(
                            "else launch_gu(std::false_type{});", "", 1), 1),
                        "R1_GU_HOST_LAYOUT"))

    return mutants


# ---------------------------------------------------------------------------
# Unittest suite
# ---------------------------------------------------------------------------

ENV_SPECS = [
    ("r42c", "imma_musa_u3_r4_2c_prequant_enabled", "HERD_MUSA_U3_R4_2C_PREQUANT"),
    ("gupref", "imma_musa_moe_gu_r16_prefetch_enabled", "HERD_MUSA_MOE_GU_R16_PREFETCH"),
]


class TestWaveX26aU3R42cAndMoeGuPrefetch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hip_raw = HIP_PATH.read_text()

    def test_r1_static_contract_live(self):
        errs = audit_r1_static(self.hip_raw)
        if errs:
            self.fail(f"R1 static contract violated ({len(errs)}):\n  - "
                      + "\n  - ".join(f"{c}: {m}" for c, m in errs))

    def test_r2_fail_closed_env_cct_20_points(self):
        src = strip_comments(self.hip_raw)
        fn_texts = []
        for _, fn_name, _ in ENV_SPECS:
            fn = extract_named_block(src, fn_name)
            if fn is None:
                self.fail(f"R2 missing live env function {fn_name} (expected RED before GREEN)")
            fn_texts.append(fn)
        driver = r'''
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
''' + fn_texts[0] + "\n" + fn_texts[1] + r'''
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    std::string which = argv[1];
    std::string val = argv[2];
    const char* var = (which == "r42c") ? "HERD_MUSA_U3_R4_2C_PREQUANT" : "HERD_MUSA_MOE_GU_R16_PREFETCH";
    if (val == "__UNSET__") unsetenv(var);
    else setenv(var, val.c_str(), 1);
    bool r = (which == "r42c") ? imma_musa_u3_r4_2c_prequant_enabled()
                               : imma_musa_moe_gu_r16_prefetch_enabled();
    std::printf("%d\n", r ? 1 : 0);
    return 0;
}
'''
        exe, err = _compile_cpp_err(driver, "x26a_env_cct", ["-O0", "-fsanitize=undefined", "-fno-sanitize-recover=undefined"])
        if exe is None:
            self.fail(f"R2 compile failed: {err}")
        points = [("__UNSET__", "1"), ("", "1"), ("1", "1"), ("0", "0")]
        invalid_vals = ["2", "-1", "true", "01", "1 ", "abc"]
        failures = []
        for which, _, _ in ENV_SPECS:
            for val, want in points:
                r = subprocess.run([str(exe), which, val], capture_output=True, text=True, timeout=15)
                if r.returncode != 0:
                    failures.append(f"{which} val={val!r} rc={r.returncode} stderr={r.stderr[:200]!r}")
                elif r.stdout.strip() != want:
                    failures.append(f"{which} val={val!r} got={r.stdout.strip()!r} want={want!r}")
            for val in invalid_vals:
                r = subprocess.run([str(exe), which, val], capture_output=True, text=True, timeout=15)
                if r.returncode not in (-6, 134):
                    failures.append(f"{which} invalid val={val!r} expected abort(-6/134), rc={r.returncode}")
                if not r.stderr.strip():
                    failures.append(f"{which} invalid val={val!r} missing stderr diagnostic")
        if failures:
            self.fail(f"R2 fail-closed CCT failures ({len(failures)}):\n  - " + "\n  - ".join(failures))

    def _run_part_a_compiled(self, tag: str, kernel_override: Optional[str] = None, timeout: int = 300):
        code, err = build_part_a_source(self.hip_raw, kernel_override)
        if code is None:
            self.fail(err)
        exe, cerr = _compile_cpp_err(
            code, tag,
            ["-O1", "-fno-fast-math", "-ffp-contract=off",
             "-fsanitize=undefined", "-fno-sanitize-recover=undefined", "-lm"],
        )
        if exe is None:
            self.fail(f"Part A compile failed ({tag}): {cerr}")
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            self.fail(f"Part A oracle failed ({tag}) rc={r.returncode}:\nSTDOUT:\n{r.stdout[:3000]}\nSTDERR:\n{r.stderr[:1500]}")
        return r.stdout

    def test_r3_part_a_256fiber_0ulp_oracle(self):
        out = self._run_part_a_compiled("x26a_part_a_oracle")
        self.assertIn("PART_A_OK cases=64", out)
        code, err = build_part_a_source(self.hip_raw)
        self.assertIsNotNone(code, err)
        exe, cerr = _compile_cpp_err(
            code, "x26a_part_a_oracle",
            ["-O1", "-fno-fast-math", "-ffp-contract=off",
             "-fsanitize=undefined", "-fno-sanitize-recover=undefined", "-lm"],
        )
        self.assertIsNotNone(exe, cerr)
        r = subprocess.run([str(exe), "neg"], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, f"negative witness failed: {r.stdout} {r.stderr}")
        self.assertIn("NEG_WITNESS_OK", r.stdout)

    def test_r3_part_b_gu_r16_prefetch_256fiber_0ulp_and_guard_page(self):
        code, err = build_part_b_source(self.hip_raw)
        if code is None:
            self.fail(f"Part B build failed: {err}")
        exe, cerr = _compile_cpp_err(
            code, "x26a_part_b_oracle",
            ["-O1", "-fno-fast-math", "-ffp-contract=off",
             "-fsanitize=undefined", "-fno-sanitize-recover=undefined", "-lm", "-Wno-unknown-pragmas"],
        )
        if exe is None:
            self.fail(f"Part B compile failed: {cerr}")
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            self.fail(f"Part B oracle failed rc={r.returncode}:\nSTDOUT:\n{r.stdout[:3000]}\nSTDERR:\n{r.stderr[:1500]}")
        self.assertIn("PART_B_OK combos=4", r.stdout)
        self.assertIn("NEG_CMP_OK", r.stdout)
        self.assertIn("GUARD_OOB_OK", r.stdout)

    def test_r4_adversarial_single_fault_mutants(self):
        clean_errs = audit_r1_static(self.hip_raw)
        self.assertEqual(clean_errs, [], f"clean fixture must have 0 errors: {clean_errs}")
        mutants = build_static_mutants(self.hip_raw)
        self.assertGreaterEqual(len(mutants), 28, f"need >= 28 single-fault mutants, got {len(mutants)}")
        survived = []
        for name, mutated, want_code in mutants:
            errs = audit_r1_static(mutated)
            codes = {c for c, _ in errs}
            if want_code not in codes:
                survived.append(f"{name}: expected {want_code}, got {sorted(codes)} ({errs[:2]})")
        self.assertEqual(survived, [], "R4 single-fault mutants survived:\n  - " + "\n  - ".join(survived))

        # Dynamic semantic mutants checked through the 256-fiber Part A oracle.
        base_src = strip_asm_volatile(strip_comments(self.hip_raw))
        base_k = extract_named_block(base_src, "imma_u3_g256_dense_r4_2c_prequant_kernel")
        self.assertIsNotNone(base_k)
        dyn_cases = [
            ("D01_COORD_B64_SWAP",
             base_k.replace("SWIZZLE_XY ? int(blockIdx.y) : int(blockIdx.x)",
                            "SWIZZLE_XY ? int(blockIdx.x) : int(blockIdx.y)", 1)),
            ("D02_DROP_WAR_BARRIER",
             re.sub(r"\}\s*__syncthreads\(\);\s*const int e_b64", "}\n    const int e_b64", base_k, count=1)),
            ("D03_DROP_SCALE_OUT",
             base_k.replace("a * (x_scales[e_rbase + ri] * out_scale)",
                            "a * x_scales[e_rbase + ri]", 1)),
            ("D04_DROP_WRITE_GUARD",
             base_k.replace("if (k4 == 0 && row < e_nout)", "if (k4 == 0)", 1)),
        ]
        for dname, mut_k in dyn_cases:
            self.assertNotEqual(mut_k, base_k, f"{dname} mutation did not change kernel")
            # Build oracle source with mutant kernel directly (bypass cache collision by tag=dname).
            clean = strip_asm_volatile(strip_comments(self.hip_raw))
            dp12 = extract_named_block(clean, "u3_dp12_u4_rN")
            stream = extract_named_block(clean, "u3_stream128_u4_rN")
            tile = extract_named_block(clean, "u3_load_prequant_r4_tile")
            src = (
                FIBER_PRELUDE
                + "\n// === DYNAMIC MUTANT ===\n"
                + "\n\n".join(v for v in (dp12, stream, tile, mut_k) if v is not None)
                + PART_A_MAIN
            )
            exe, cerr = _compile_cpp_err(
                src, f"x26a_part_a_{dname.lower()}",
                ["-O1", "-fno-fast-math", "-ffp-contract=off",
                 "-fsanitize=undefined", "-fno-sanitize-recover=undefined", "-lm"],
            )
            self.assertIsNotNone(exe, f"{dname} compile failed: {cerr}")
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
            self.assertNotEqual(r.returncode, 0,
                                f"{dname} survived Part A oracle! stdout={r.stdout[:500]}")


if __name__ == "__main__":
    unittest.main()
