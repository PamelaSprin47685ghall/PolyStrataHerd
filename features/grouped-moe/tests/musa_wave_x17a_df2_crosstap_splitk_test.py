#!/usr/bin/env python3
"""Wave X17-A Independent Adversarial QA Suite: Split-K Attention + Cross-Card DF2 Taps.

Ordered Requirements (N = 4):
  R1 (R1_SPLITK_ATTN_4WAY_AND_TOPK16_NO_UNROLL_BLOAT_ORACLE)
  R2 (R2_CROSS_CARD_TAP_LIFECYCLE_AND_SYMPP_DMA_CONTRACT)
  R3 (R3_SEAMS_CROSSTAP_READ_EVAL_WINDOW_AND_BOUNDS)
  R4 (R4_ADVERSARIAL_12_SINGLE_FAULT_MUTANTS)

Pure CPU (static contract checks + g++ -std=c++20 behavioral oracles).
Never touches remote GPU or implementation files.
"""

from __future__ import annotations

import hashlib
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
FAST_HIP = GM_SRC / "musa_fast_dflash2.hip"
SYM_HPP = GM_SRC / "musa_sym_pp.hpp"
SYM_HIP = GM_SRC / "musa_sym_pp.hip"
SEAMS_CPP = GM_SRC / "seams.cpp"

CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x17a_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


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


def find_matching(src: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i, n = open_pos, len(src)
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


def extract_function(src: str, name: str) -> Optional[str]:
    pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        lp = m.end() - 1
        rp = find_matching(src, lp, "(", ")")
        if rp < 0:
            continue
        tail = src[rp + 1 :]
        mb = re.match(r"\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:const\s*)?(?:override\s*)?\{", tail)
        if not mb:
            continue
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix = src[line_start : m.start()].strip()
        if re.search(r"\b(?:return|if|else|while|for|switch|case)\b\s*$", prefix):
            continue
        lb = rp + 1 + mb.end() - 1
        rb = find_matching(src, lb, "{", "}")
        if rb < 0:
            continue
        start = line_start
        while start > 0:
            prev_end = start - 1
            prev_start = src.rfind("\n", 0, prev_end) + 1
            prev_line = src[prev_start:prev_end].strip()
            if any(k in prev_line for k in ("__global__", "__device__", "__launch_bounds__", "template", "__forceinline__")):
                start = prev_start
            else:
                break
        return src[start : rb + 1]
    return None


def extract_struct_body(src: str, name: str) -> Optional[str]:
    m = re.search(rf"\b(?:struct|class)\s+{re.escape(name)}\b[^{{]*\{{", src)
    if not m:
        return None
    lb = m.end() - 1
    rb = find_matching(src, lb, "{", "}")
    return src[lb + 1 : rb] if rb > 0 else None


def compile_and_run(code: str, tag: str) -> str:
    digest = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
    src_p = CACHE_DIR / f"{tag}_{digest}.cpp"
    bin_p = CACHE_DIR / f"{tag}_{digest}.bin"
    if not bin_p.exists():
        src_p.write_text(code, encoding="utf-8")
        cp = subprocess.run(["g++", "-std=c++20", "-O2", str(src_p), "-o", str(bin_p)],
                            capture_output=True, text=True)
        if cp.returncode != 0:
            raise AssertionError(f"g++ compile failed for {tag}:\n{cp.stderr[:4000]}")
    run = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=30)
    if run.returncode != 0:
        raise AssertionError(f"oracle {tag} failed rc={run.returncode}:\n{run.stdout}\n{run.stderr}")
    return run.stdout.strip()


# =============================================================================
# R1: Split-K Attention + Topk16 No-Unroll-Bloat Audit
# =============================================================================

def _smem_bytes(fn: str) -> int:
    sizes = {"float": 4, "double": 8, "int": 4, "int32_t": 4, "uint32_t": 4,
             "int64_t": 8, "uint64_t": 8, "float4": 16, "char": 1, "uint8_t": 1}
    total = 0
    for m in re.finditer(r"__shared__\s+(?:alignas\s*\([^)]*\)\s+)?([A-Za-z_]\w*)\s+\w+\s*((?:\[\s*\d+\s*\])+)\s*;", fn):
        n = sizes.get(m.group(1))
        if n is None:
            continue
        for d in re.findall(r"\[\s*(\d+)\s*\]", m.group(2)):
            n *= int(d)
        total += n
    return total


def _local_array_bloat(fn: str) -> Optional[str]:
    for line in fn.splitlines():
        if "__shared__" in line:
            continue
        for m in re.finditer(r"\b(?:float|double|int|int32_t|int64_t|uint32_t|uint64_t|float4)\s+\w+\s*\[\s*(\d+)\s*\]", line):
            if int(m.group(1)) > 8:
                return m.group(0)
    return None


def audit_r1(hip_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(hip_src)
    if not re.search(r"\bkFastDf2AttnSplitK\s*=\s*4\s*;", clean):
        errs.append(("R1_SPLITK_CONST_MISSING", "kFastDf2AttnSplitK = 4 missing"))

    f0 = extract_function(clean, "fast_df2_gqa_attn_0spill_kernel")
    fpart = extract_function(clean, "fast_df2_gqa_attn_splitk_part_kernel")
    fmerge = extract_function(clean, "fast_df2_gqa_attn_splitk_merge_kernel")
    ftop = extract_function(clean, "fast_df2_topk16_part_kernel")

    if f0 is None:
        errs.append(("R1_ATTN_0SPILL_MISSING", "fast_df2_gqa_attn_0spill_kernel missing"))
    if fpart is None:
        errs.append(("R1_SPLITK_PART_MISSING", "fast_df2_gqa_attn_splitk_part_kernel missing"))
    if fmerge is None:
        errs.append(("R1_SPLITK_MERGE_MISSING", "fast_df2_gqa_attn_splitk_merge_kernel missing"))
    if ftop is None:
        errs.append(("R1_TOPK16_MISSING", "fast_df2_topk16_part_kernel missing"))

    for label, fn in (("part", fpart), ("merge", fmerge)):
        if fn is None:
            continue
        if not re.search(r"__launch_bounds__\s*\(\s*128\s*,\s*4\s*\)", fn):
            errs.append(("R1_SPLITK_LAUNCH_BOUNDS", f"splitk {label} kernel missing __launch_bounds__(128, 4)"))
        if re.search(r"__shfl\w*|__ballot\w*", fn):
            errs.append(("R1_SPLITK_SHFL_FORBIDDEN", f"splitk {label} kernel uses __shfl/__ballot"))
        if _smem_bytes(fn) > 2560:
            errs.append(("R1_SPLITK_SMEM_OVER_BUDGET", f"splitk {label} SMEM={_smem_bytes(fn)}B > 2560B"))
        bloat = _local_array_bloat(fn)
        if bloat:
            errs.append(("R1_SPLITK_LOCAL_ARRAY_BLOAT", f"splitk {label} local array {bloat}"))

    if fmerge is not None:
        if (not re.search(r"if\s*\(\s*m_all\s*!=\s*-INFINITY\s*\)", fmerge)
                or not re.search(r"if\s*\(\s*ms\s*\[\s*sp\s*\]\s*!=\s*-INFINITY\s*&&\s*ls\s*\[\s*sp\s*\]\s*>\s*0\.0f\s*\)", fmerge)
                or not re.search(r"inv_l\s*=\s*\(\s*l_tot\s*>\s*0\.0f\s*\)\s*\?\s*\(\s*1\.0f\s*/\s*l_tot\s*\)\s*:\s*0\.0f", fmerge)):
            errs.append(("R1_MERGE_EMPTY_SPLIT_GUARD_MISSING",
                         "merge kernel missing -INFINITY/l_tot empty/partial split guards"))

    if ftop is not None:
        if not re.search(r"#pragma\s+unroll\s+1\s*\n\s*for\s*\(\s*int\s+j\s*=\s*0\s*;\s*j\s*<\s*16\s*;\s*\+\+j\s*\)", ftop):
            errs.append(("R1_TOPK16_UNROLL1_MISSING", "topk16 16-slot insertion loop missing #pragma unroll 1"))
        if re.search(r"consider\s*\(\s*v4\s*\.\s*[xyzw]", ftop):
            errs.append(("R1_TOPK16_FLOAT4_LOOP_EXPANDED", "topk16 float4 scan expanded 4x consider(v4.*)"))
        ml4 = re.search(r"#pragma\s+unroll\s+1\s*\n\s*for\s*\(\s*int\s+lane4\s*=\s*0\s*;\s*lane4\s*<\s*4\s*;\s*\+\+lane4\s*\)\s*\{([\s\S]*?)\}", ftop)
        if not ml4:
            errs.append(("R1_TOPK16_FLOAT4_LOOP_MISSING", "topk16 float4 single-instance loop missing #pragma unroll 1"))
        elif "consider(vals[lane4]" not in re.sub(r"\s+", "", ml4.group(1)):
            errs.append(("R1_TOPK16_FLOAT4_LOOP_BODY_BAD", "topk16 lane4 loop body does not call consider(vals[lane4], ...)"))
        if "thresh_v" not in ftop or "thresh_i" not in ftop:
            errs.append(("R1_TOPK16_THRESHOLD_MISSING", "topk16 register threshold filter missing"))
        if "fast_df2_better_cand" not in ftop:
            errs.append(("R1_TOPK16_TIEBREAK_MISSING", "topk16 exact tie-break missing"))

    # Dispatch: eff_ctx >= 128 -> Split-K, else 1-stage; 128T grids; 0-leak Impl allocations.
    if not re.search(r"const\s+int64_t\s+eff_ctx\s*=\s*[^;\n]*win\s*>\s*0[^;\n]*\?\s*\(int64_t\)\s*win\s*:\s*s_pos\s*;", clean):
        errs.append(("R1_DISPATCH_EFF_CTX_MISSING", "eff_ctx sliding-window clamp missing"))
    if not re.search(r"const\s+bool\s+use_splitk\s*=\s*\(\s*eff_ctx\s*>=\s*128\s*\)\s*;", clean):
        errs.append(("R1_DISPATCH_THRESHOLD_BAD", "use_splitk must trigger at eff_ctx >= 128"))
    m_if = re.search(r"if\s*\(\s*use_splitk\s*\)\s*\{", clean)
    if not m_if:
        errs.append(("R1_DISPATCH_MISSING", "if (use_splitk) dispatch missing"))
    else:
        lb = m_if.end() - 1
        rb = find_matching(clean, lb, "{", "}")
        if_body = clean[lb : rb + 1]
        after = clean[rb + 1 :]
        m_else = re.match(r"\s*else\s*\{", after)
        else_body = ""
        if m_else:
            elb = rb + 1 + m_else.end() - 1
            erb = find_matching(clean, elb, "{", "}")
            else_body = clean[elb : erb + 1]
        if not re.search(r"fast_df2_gqa_attn_splitk_part_kernel\s*<<<\s*dim3\s*\(\s*B\s*,\s*im\.cfg\.num_kv_heads\s*,\s*q_groups\s*\*\s*kFastDf2AttnSplitK\s*\)\s*,\s*128\s*,\s*0\s*,\s*st\s*>>>", if_body):
            errs.append(("R1_DISPATCH_SPLITK_MISSING", "if(use_splitk) missing part kernel launch with 128 CTA/grid"))
        if not re.search(r"fast_df2_gqa_attn_splitk_merge_kernel\s*<<<\s*dim3\s*\(\s*B\s*,\s*im\.cfg\.num_kv_heads\s*,\s*q_groups\s*\)\s*,\s*128\s*,\s*0\s*,\s*st\s*>>>", if_body):
            errs.append(("R1_DISPATCH_MERGE_MISSING", "if(use_splitk) missing merge kernel launch"))
        if not re.search(r"fast_df2_gqa_attn_0spill_kernel\s*<<<\s*dim3\s*\(\s*B\s*,\s*im\.cfg\.num_kv_heads\s*,\s*q_groups\s*\)\s*,\s*128\s*,\s*0\s*,\s*st\s*>>>", else_body):
            errs.append(("R1_DISPATCH_1STAGE_MISSING", "else branch missing fast_df2_gqa_attn_0spill_kernel launch"))

    for sym in ("attn_part_m", "attn_part_l", "attn_part_o"):
        if not re.search(rf"float\s*\*\s*{sym}\s*=\s*nullptr\s*;", clean):
            errs.append(("R1_SPLITK_BUFFER_DECL_MISSING", f"Impl missing {sym} declaration"))
        if not re.search(rf"alloc_floats\s*\(\s*im\.{sym}\b", clean):
            errs.append(("R1_SPLITK_BUFFER_ALLOC_MISSING", f"Impl missing alloc_floats for {sym} (0-leak owned_dev)"))
    return errs


# =============================================================================
# R2: sym_pp Cross-Card Tap Mailbox + DMA Order + Scatter Contract
# =============================================================================

def audit_r2(hpp_src: str, hip_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    hpp = strip_comments(hpp_src)
    hip = strip_comments(hip_src)

    rt_body = extract_struct_body(hip, "SymPpRuntime")
    if rt_body is None or "pp_tap_inbox1" not in rt_body or "pp_tap_inbox_bytes" not in rt_body:
        errs.append(("R2_TAP_DECL_MISSING", "SymPpRuntime missing pp_tap_inbox1/pp_tap_inbox_bytes"))
    if not re.search(r"sym_pp_send_r_async\s*\([^;]*const\s+float\s*\*\s*extra_src0\s*=\s*nullptr[^;]*size_t\s+extra_bytes\s*=\s*0", hpp):
        errs.append(("R2_SEND_DECL_MISSING", "hpp sym_pp_send_r_async missing extra_src0/extra_bytes defaults"))
    if not re.search(r"sym_pp_scatter_g0_taps_async\s*\([^;]*float\s*\*\s*landing[^;]*const\s+int\s*\*\s*g0_slot_ids[^;]*void\s*\*\s*st1\s*\)\s*noexcept\s*;", hpp):
        errs.append(("R2_SCATTER_DECL_MISSING", "hpp missing sym_pp_scatter_g0_taps_async declaration"))
    # non-MUSA stub in hpp #else section
    m_else = re.search(r"#else\b([\s\S]*?)#endif", hpp)
    if not m_else or "sym_pp_scatter_g0_taps_async" not in m_else.group(1) or "return false;" not in m_else.group(1):
        errs.append(("R2_SCATTER_STUB_MISSING", "hpp non-MUSA #else stub missing"))

    init_fn = extract_function(hip, "sym_pp_init_runtime")
    clean_fn = extract_function(hip, "sym_cleanup_all")
    send_fn = extract_function(hip, "sym_pp_send_r_async")
    scat_fn = extract_function(hip, "sym_pp_scatter_g0_taps_async")

    # pp_tap_inbox_bytes >= 256 KiB/slot (262144 B)
    if init_fn is None:
        errs.append(("R2_INIT_MISSING", "sym_pp_init_runtime missing"))
    else:
        m_sz = re.search(r"rt\.pp_tap_inbox_bytes\s*=\s*([^;]+);", init_fn)
        if not m_sz:
            errs.append(("R2_TAP_INBOX_SIZE_MISSING", "pp_tap_inbox_bytes assignment missing"))
        else:
            expr = m_sz.group(1)
            expr = expr.replace("sizeof(float)", "4").replace("sizeof (float)", "4")
            expr = re.sub(r"size_t\s*\(([^()]*)\)", r"(\1)", expr)
            expr = re.sub(r"(\d+)[uUlL]+", r"\1", expr)
            try:
                val = eval(expr, {"__builtins__": {}}, {})
                if val < 256 * 1024:
                    errs.append(("R2_TAP_INBOX_TOO_SMALL", f"pp_tap_inbox_bytes={val} < 256 KiB"))
            except Exception as exc:
                errs.append(("R2_TAP_INBOX_SIZE_UNPARSEABLE", f"pp_tap_inbox_bytes expr {expr!r}: {exc}"))
        if not re.search(r"cudaMalloc\s*\(\s*&rt\.pp_tap_inbox1\s*\[\s*s\s*\]\s*,\s*rt\.pp_tap_inbox_bytes\s*\)", init_fn):
            errs.append(("R2_TAP_INBOX_NO_ALLOC", "sym_pp_init_runtime missing cudaMalloc for pp_tap_inbox1[s] (GPU1)"))

    if clean_fn is None:
        errs.append(("R2_CLEANUP_MISSING", "sym_cleanup_all missing"))
    else:
        for m in re.finditer(r"for\s*\(\s*int\s+s\s*=\s*0\s*;\s*s\s*<\s*kSymPpSlots\s*;\s*\+\+s\s*\)", clean_fn):
            lb = clean_fn.find("{", m.end())
            if lb < 0:
                continue
            rb = find_matching(clean_fn, lb, "{", "}")
            loop_body = clean_fn[lb : rb + 1]
            if re.search(r"cudaFree\s*\(\s*rt\.pp_tap_inbox1\s*\[\s*s\s*\]\s*\)", loop_body):
                break
        else:
            errs.append(("R2_TAP_INBOX_LEAK", "sym_cleanup_all does not cudaFree pp_tap_inbox1[s]"))

    if send_fn is None:
        errs.append(("R2_SEND_FN_MISSING", "sym_pp_send_r_async body missing"))
    else:
        if "extra_src0" not in send_fn or "extra_bytes" not in send_fn:
            errs.append(("R2_SEND_EXTRA_ARGS_MISSING", "sym_pp_send_r_async missing extra_src0/extra_bytes params"))
        if not re.search(r"extra_bytes\s*>\s*rt\.pp_tap_inbox_bytes", send_fn):
            errs.append(("R2_SEND_TAP_BOUNDS_GUARD_MISSING", "sym_pp_send_r_async missing extra_bytes bounds check"))
        m_tap = re.search(r"cudaMemcpyAsync\s*\(\s*rt\.pp_tap_inbox1\s*\[\s*slot\s*\]\s*,\s*extra_src0\s*,\s*extra_bytes\b", send_fn)
        m_flag = re.search(r"cudaMemcpyAsync\s*\(\s*rt\.pp_flag1\s*\+\s*slot\s*,", send_fn)
        if not m_tap:
            errs.append(("R2_SEND_TAP_COPY_MISSING", "sym_pp_send_r_async missing pp_tap_inbox1 D2D memcpy"))
        elif m_flag and m_tap.start() > m_flag.start():
            errs.append(("R2_TAP_D2D_AFTER_FLAG", "pp_tap_inbox1 D2D copy occurs AFTER 4B pp_flag1 write (race)"))
        elif not m_flag:
            errs.append(("R2_SEND_FLAG_COPY_MISSING", "pp_flag1 copy missing"))

    if scat_fn is None:
        errs.append(("R2_SCATTER_MISSING", "sym_pp_scatter_g0_taps_async body missing"))
    else:
        if "cudaMemcpy2DAsync" not in scat_fn:
            errs.append(("R2_SCATTER_NO_2D_COPY", "scatter must use cudaMemcpy2DAsync"))
        if "total_bytes > rt.pp_tap_inbox_bytes" not in scat_fn.replace("\n", " "):
            errs.append(("R2_SCATTER_BOUNDS_GUARD_MISSING", "scatter missing inbox byte bound guard"))
        if not re.search(r"g0_slot_ids\s*\[\s*k\s*\]\s*<\s*0\s*\|\|\s*g0_slot_ids\s*\[\s*k\s*\]\s*>=\s*n_taps", scat_fn):
            errs.append(("R2_SCATTER_SLOT_GUARD_MISSING", "scatter missing g0_slot_ids bounds guard"))
        if not re.search(r"const\s+size_t\s+spitch\s*=\s*size_t\s*\(\s*g0_n_taps\s*\)\s*\*\s*row_bytes", scat_fn):
            errs.append(("R2_SCATTER_SPITCH_BAD", "scatter spitch must be g0_n_taps * row_bytes"))
        if not re.search(r"const\s+size_t\s+dpitch\s*=\s*size_t\s*\(\s*n_taps\s*\)\s*\*\s*row_bytes", scat_fn):
            errs.append(("R2_SCATTER_DPITCH_BAD", "scatter dpitch must be n_taps * row_bytes"))
        if not re.search(r"landing\s*\+\s*\(\s*size_t\s*\(\s*out_row_off\s*\)\s*\*\s*size_t\s*\(\s*n_taps\s*\)\s*\+\s*size_t\s*\(\s*g0_slot_ids\s*\[\s*k\s*\]\s*\)\s*\)\s*\*\s*size_t\s*\(\s*n_embd\s*\)", scat_fn):
            errs.append(("R2_SCATTER_DST_INDEX_BAD", "scatter dst formula must be ((out_row_off * n_taps) + g0_slot_ids[k]) * n_embd"))
    return errs


# =============================================================================
# R3: seams.cpp Cross-Card Tap Lifecycle, Bounds, Defer, Graph Keys, Scatter
# =============================================================================

def audit_r3(seams_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(seams_src)

    if not re.search(r"void\s*\(\s*\*\s*original_q4_layer_tail\s*\)\s*\(\s*Qwen4\s*\*\s*,\s*Layer\s*&\s*,\s*int\s*,\s*int\s*\)\s*=\s*nullptr", clean):
        errs.append(("R3_LAYER_TAIL_PTR_MISSING", "original_q4_layer_tail function pointer missing"))
    for helper in ("musa_df2_g0_is_tap_layer", "musa_df2_g0_tap_desc", "musa_df2_g1_tap_desc"):
        if not re.search(rf"\bbool\s+{helper}\s*\(", clean):
            errs.append(("R3_G0_HELPER_MISSING", f"{helper} missing"))

    state = extract_struct_body(clean, "MusaDflash2SplitState")
    if state is None:
        errs.append(("R3_STATE_MISSING", "MusaDflash2SplitState missing"))
    else:
        for fld in ("g0_tap_slot", "g0_tap_local", "g0_slot_ids", "d_g0_tap_cur", "g0_ring_dirty", "g0_n_taps"):
            if fld not in state:
                errs.append(("R3_STATE_FIELD_MISSING", f"MusaDflash2SplitState missing {fld}"))

    # Helpers: zero-overhead crosstap counter fast path
    h_is = extract_function(clean, "musa_df2_g0_is_tap_layer")
    if h_is and "g_df2_crosstap_count.load" not in h_is:
        errs.append(("R3_G0_HELPER_NO_FASTPATH", "musa_df2_g0_is_tap_layer missing atomic counter fast path"))

    destroy = extract_function(clean, "musa_dflash2_split_destroy")
    init = extract_function(clean, "musa_dflash2_split_init")
    tail_fn = extract_function(clean, "musa_q4_layer_tail")
    read_done = extract_function(clean, "musa_q4_on_read_done")
    on_reset = extract_function(clean, "musa_q4_on_reset")

    if destroy is None:
        errs.append(("R3_DESTROY_MISSING", "musa_dflash2_split_destroy missing"))
    else:
        if "g_df2_crosstap_count.fetch_sub" not in destroy:
            errs.append(("R3_DESTROY_COUNTER_NOT_DECREMENTED", "destroy does not decrement g_df2_crosstap_count"))
        m_free = re.search(r"if\s*\(\s*st->d_g0_tap_cur\s*\)\s*\{", destroy)
        if not m_free:
            errs.append(("R3_DG0_TAP_FREE_MISSING", "destroy missing if (st->d_g0_tap_cur) free block"))
        else:
            lb = m_free.end() - 1
            rb = find_matching(destroy, lb, "{", "}")
            blk = destroy[lb : rb + 1]
            if not re.search(r"cudaSetDevice\s*\(\s*0\s*\)", blk) or not re.search(r"cudaFree\s*\(\s*st->d_g0_tap_cur\s*\)", blk):
                errs.append(("R3_DG0_TAP_FREE_MISSING", "destroy missing dev-0 cudaFree(st->d_g0_tap_cur)"))
            elif not re.search(r"cudaStreamSynchronize\s*\([^;]*st->e0->st_", blk) or blk.find("cudaStreamSynchronize") > blk.find("cudaFree"):
                errs.append(("R3_DG0_TAP_FREE_NO_SYNC", "destroy must sync e0->st_ before cudaFree(d_g0_tap_cur)"))
            if "st->d_g0_tap_cur = nullptr" not in blk:
                errs.append(("R3_DG0_TAP_FREE_NO_NULL", "destroy should null d_g0_tap_cur"))

    if init is None:
        errs.append(("R3_INIT_MISSING", "musa_dflash2_split_init missing"))
    else:
        if not (re.search(r"const\s+bool\s+on_g0\s*=\s*\(\s*il\s*>=\s*q4_0->lo_\s*&&\s*il\s*<\s*q4_0->hi_\s*\)", init)
                and re.search(r"const\s+bool\s+on_g1\s*=\s*\(\s*il\s*>=\s*q4_1->lo_\s*&&\s*il\s*<\s*q4_1->hi_\s*\)", init)
                and re.search(r"if\s*\(\s*!on_g0\s*&&\s*!on_g1\s*\)", init)):
            errs.append(("R3_TAP_BOUNDS_GUARD_MISSING", "init must validate tap in GPU0 [lo0,hi0) or GPU1 [lo1,hi1)"))
        if not ("g0_tap_local" in init and "g0_tap_slot" in init and "g0_slot_ids.push_back" in init and "g0_n_taps = int(st->g0_slot_ids.size())" in init):
            errs.append(("R3_INIT_PARTITION_MISSING", "init missing GPU0/GPU1 tap partition vectors"))
        if not ("sym_pp_enabled_by_env()" in init and "sym_pp_init_runtime" in init):
            errs.append(("R3_INIT_SYMPP_GATE_MISSING", "init must require sym_pp_enabled_by_env/sym_pp_init_runtime for GPU0 taps"))
        m_alloc = re.search(r"const\s+size_t\s+g0_bytes\s*=\s*([^;]+);", init)
        if not m_alloc or not all(tok in m_alloc.group(1) for tok in ("kMaxRows", "g0_n_taps", "n_embd_", "sizeof(float)")):
            errs.append(("R3_DG0_TAP_ALLOC_SIZE_BAD", "d_g0_tap_cur must allocate kMaxRows * g0_n_taps * n_embd * sizeof(float)"))
        if not re.search(r"cudaSetDevice\s*\(\s*0\s*\)[^;]*;\s*[\s\S]{0,400}?cudaMalloc\s*\(\s*&st->d_g0_tap_cur", init):
            errs.append(("R3_INIT_GPU0_ALLOC_BUG", "init must cudaSetDevice(0) then cudaMalloc(&st->d_g0_tap_cur)"))

    if tail_fn is None:
        errs.append(("R3_LAYER_TAIL_FN_MISSING", "musa_q4_layer_tail missing"))
    else:
        i_orig = tail_fn.find("original_q4_layer_tail(self, L, il, n)")
        if i_orig < 0:
            errs.append(("R3_LAYER_TAIL_ORIG_NOT_CALLED", "musa_q4_layer_tail must call original_q4_layer_tail first"))
        elif tail_fn.find("g_df2_crosstap_count.load") >= 0 and i_orig > tail_fn.find("g_df2_crosstap_count.load"):
            errs.append(("R3_LAYER_TAIL_FASTPATH_BEFORE_ORIG", "original_q4_layer_tail must run before fast-path logic"))
        if "self->df2_ != nullptr" not in tail_fn:
            errs.append(("R3_LAYER_TAIL_NO_E1_GUARD", "musa_q4_layer_tail must skip when self->df2_ != nullptr (GPU1 self-handles)"))
        if not (re.search(r"!self->in_read_\s*&&\s*self->df2_row_off_\s*\+\s*n\s*<=\s*DFlash2Drafter::kMaxRows", tail_fn)
                and re.search(r"tap_hc_mean\s*\(\s*self->r_\s*,\s*dst\s*,\s*int64_t\s*\(\s*st->g0_n_taps\s*\)\s*\*\s*int64_t\s*\(\s*N\s*\)", tail_fn)
                and "st->d_g0_tap_cur" in tail_fn and "st->g0_tap_local" in tail_fn):
            errs.append(("R3_LAYER_TAIL_DECODE_CAPTURE_MISSING", "musa_q4_layer_tail missing decode d_g0_tap_cur capture"))
        if not (re.search(r"!self->recording_\s*&&\s*self->gr_gate_\s*&&\s*st->e1->h_df2_ring_", tail_fn)
                and re.search(r"tap_hc_mean\s*\(\s*self->r_\s*,\s*self->gr_gate_\s*,\s*int64_t\s*\(\s*N\s*\)", tail_fn)
                and re.search(r"cudaMemcpy2DAsync\s*\([^;]*cudaMemcpyDeviceToHost\s*,\s*static_cast<cudaStream_t>\s*\(\s*self->st_\s*\)", tail_fn)
                and re.search(r"const\s+size_t\s+dpitch\s*=\s*size_t\s*\(\s*nt\s*\)\s*\*\s*size_t\s*\(\s*N\s*\)\s*\*\s*sizeof\s*\(\s*float\s*\)", tail_fn)
                and re.search(r"%\s*Qwen4::kDf2Ring", tail_fn)
                and "st->g0_ring_dirty = true" in tail_fn):
            errs.append(("R3_LAYER_TAIL_PREFILL_CAPTURE_MISSING", "musa_q4_layer_tail missing prefill gr_gate_ -> h_df2_ring_ D2H2D capture"))

    if read_done is None:
        errs.append(("R3_READ_DONE_MISSING", "musa_q4_on_read_done missing"))
    else:
        m_blk = re.search(r"if\s*\(\s*st\s*&&\s*st->g0_ring_dirty\s*\)\s*\{", read_done)
        if not m_blk:
            errs.append(("R3_READ_DONE_DIRTY_BLOCK_MISSING", "musa_q4_on_read_done missing g0_ring_dirty sync block"))
        else:
            lb = m_blk.end() - 1
            rb = find_matching(read_done, lb, "{", "}")
            blk = read_done[lb : rb + 1]
            if not re.search(r"cudaSetDevice\s*\(\s*0\s*\)", blk):
                errs.append(("R3_READ_DONE_GPU0_SYNC_MISSING", "read_done g0_ring_dirty block must switch dev 0"))
            if not re.search(r"cudaStreamSynchronize\s*\([^;]*st->e0->st_", blk):
                errs.append(("R3_READ_DONE_GPU0_SYNC_MISSING", "read_done g0_ring_dirty block must sync st->e0->st_"))
            if "st->g0_ring_dirty = false" not in blk or "self->df2_ring_dirty_ = true" not in blk:
                errs.append(("R3_READ_DONE_DIRTY_PROPAGATION_MISSING", "read_done must clear g0_ring_dirty and set self->df2_ring_dirty_"))
            i_orig = read_done.find("original_q4_on_read_done(self")
            i_fast_fail = read_done.find("if (!st || !st->fast_df2")
            if i_orig >= 0 and m_blk.start() > i_orig:
                errs.append(("R3_READ_DONE_ORDER_VIOLATION", "g0_ring_dirty block must precede original_q4_on_read_done"))
            if i_fast_fail >= 0 and m_blk.start() > i_fast_fail:
                errs.append(("R3_READ_DONE_FALLBACK_ORDER_VIOLATION", "g0_ring_dirty block must precede fast_df2 early-return (fallback path)"))

    if on_reset is None or "g0_ring_dirty = false" not in on_reset:
        errs.append(("R3_RESET_DIRTY_NOT_CLEARED", "musa_q4_on_reset must clear g0_ring_dirty"))

    # can_down_combine guard
    m_has = re.search(r"const\s+bool\s+has_df2_tap\s*=\s*([^;]+);", clean)
    if not m_has or "df2_tap_slot_" not in m_has.group(1) or "musa_df2_g0_is_tap_layer" not in m_has.group(1):
        errs.append(("R3_DOWN_COMBINE_GUARD_MISSING", "has_df2_tap must cover both GPU1 df2_tap_slot_ and GPU0 tap layers"))
    m_can = re.search(r"const\s+bool\s+can_down_combine\s*=\s*([^;]+);", clean)
    if not m_can or "!has_df2_tap" not in m_can.group(1):
        errs.append(("R3_DOWN_COMBINE_GUARD_MISSING", "can_down_combine must include !has_df2_tap"))

    # Seam registration
    m_seams = re.search(r"\bseams\s*\[\s*\]\s*=\s*\{", clean)
    seams_block = ""
    if m_seams:
        lb = m_seams.end() - 1
        rb = find_matching(clean, lb, "{", "}")
        seams_block = clean[lb : rb + 1]
    if ('"_ZN6strata4poly5Qwen410layer_tailERNS0_5LayerEii"' not in seams_block
            or "herd::raw(&musa_q4_layer_tail)" not in seams_block
            or "&original_q4_layer_tail" not in seams_block):
        errs.append(("R3_LAYER_TAIL_SEAM_UNREGISTERED", "Dobby seam for Qwen4::layer_tail not registered"))

    # Stage0 (launch + window): tap desc, wkey isolation, !is_g0_tap defer block, send_r_async piggyback
    for fn_name, wkey_base in (("sym_pp_launch_stage0", "0x53594D00"), ("sym_pp_window_stage0", "0x53594D20")):
        fn = extract_function(clean, fn_name)
        if fn is None:
            errs.append(("R3_STAGE0_FN_MISSING", f"{fn_name} missing"))
            continue
        if "musa_df2_g0_tap_desc(e0, g0_tap)" not in fn or "DFlash2Drafter::kMaxRows" not in fn:
            errs.append(("R3_STAGE0_TAP_DESC_MISSING", f"{fn_name} must query musa_df2_g0_tap_desc(e0, g0_tap) with kMaxRows bound"))
        if not re.search(rf"wkey\.push_back\s*\(\s*{wkey_base}\s*\|\s*\(\s*g0_has_df2_tap\s*\?\s*16\s*:\s*0\s*\)\s*\)", fn):
            errs.append(("R3_STAGE0_WKEY_COLLISION", f"{fn_name} wkey[0] missing g0_has_df2_tap?16:0 graph isolation"))
        m_iso = re.search(r"const\s+bool\s+is_g0_tap\s*=\s*g0_has_df2_tap\s*&&\s*musa_df2_g0_is_tap_layer\s*\(\s*e0\s*,\s*il\s*\)\s*;", fn)
        if not m_iso:
            errs.append(("R3_STAGE0_TAP_DEFER_NOT_BLOCKED", f"{fn_name} missing is_g0_tap computation"))
        else:
            if fn_name == "sym_pp_launch_stage0":
                m_ad = re.search(r"g_allow_defer_moe_combine\s*=\s*\(([^;]+)\)\s*;", fn)
                if not m_ad or "!is_g0_tap" not in m_ad.group(1):
                    errs.append(("R3_STAGE0_TAP_DEFER_NOT_BLOCKED", "launch_stage0 allow_defer missing !is_g0_tap"))
            else:
                m_ad = re.search(r"const\s+bool\s+allow_defer\s*=\s*\(([^;]+)\)\s*;", fn)
                if not m_ad or "!is_g0_tap" not in m_ad.group(1):
                    errs.append(("R3_STAGE0_TAP_DEFER_NOT_BLOCKED", "window_stage0 allow_defer missing !is_g0_tap"))
        if not re.search(r"sym_pp_send_r_async\s*\([^;]*g0_tap_src\s*,\s*g0_tap_bytes\s*\)", fn):
            errs.append(("R3_STAGE0_SEND_PIGGYBACK_MISSING", f"{fn_name} missing sym_pp_send_r_async(..., g0_tap_src, g0_tap_bytes)"))
        if not re.search(r"size_t\s*\(\s*[nt]\s*\)\s*\*\s*size_t\s*\(\s*g0_tap\.g0_n_taps\s*\)\s*\*\s*size_t\s*\(\s*e0->n_embd_\s*\)\s*\*\s*sizeof\s*\(\s*float\s*\)", fn):
            errs.append(("R3_STAGE0_TAP_BYTES_BAD", f"{fn_name} g0_tap_bytes formula wrong"))

    # Stage1 (launch + window): scatter AFTER begin_step AND AFTER sym_pp_exec_graph, OUTSIDE graph lambda
    for fn_name, rows_var in (("sym_pp_launch_stage1", "n"), ("sym_pp_window_stage1", "t")):
        fn = extract_function(clean, fn_name)
        if fn is None:
            errs.append(("R3_STAGE1_FN_MISSING", f"{fn_name} missing"))
            continue
        m_sc = re.search(r"gm::sym_pp_scatter_g0_taps_async\s*\(", fn)
        if not m_sc:
            errs.append(("R3_STAGE1_SCATTER_MISSING", f"{fn_name} missing sym_pp_scatter_g0_taps_async call"))
            continue
        i_sc = m_sc.start()
        i_begin = fn.find("begin_step(")
        if i_begin < 0 or i_sc < i_begin:
            errs.append(("R3_STAGE1_SCATTER_ORDER_VIOLATION", f"{fn_name} scatter must be after begin_step"))
        m_gr = re.search(r"sym_pp_exec_graph\s*\(", fn)
        if not m_gr:
            errs.append(("R3_STAGE1_GRAPH_MISSING", f"{fn_name} missing sym_pp_exec_graph"))
        else:
            # find lambda open brace and matching close
            i_lb = fn.find("{", m_gr.end())
            i_rb = find_matching(fn, i_lb, "{", "}") if i_lb >= 0 else -1
            if i_rb < 0 or i_sc <= i_rb:
                errs.append(("R3_STAGE1_SCATTER_ORDER_VIOLATION", f"{fn_name} scatter must be outside/after sym_pp_exec_graph lambda (MUSA Graph capture safe)"))
            elif i_sc < m_gr.start():
                errs.append(("R3_STAGE1_SCATTER_ORDER_VIOLATION", f"{fn_name} scatter appears before sym_pp_exec_graph"))
        call_end = fn.find(";", m_sc.end())
        call_txt = fn[m_sc.start() : call_end if call_end > 0 else len(fn)]
        if not ("q4_1_tap->df2_->landing()" in call_txt and "g0_tap.g0_n_taps" in call_txt
                and "g0_tap.g0_slot_ids" in call_txt and "e1->n_embd_" in call_txt and "e1->st_" in call_txt):
            errs.append(("R3_STAGE1_SCATTER_CONTRACT_BUG", f"{fn_name} scatter call arguments incomplete"))
    return errs


# =============================================================================
# C++20 Oracles
# =============================================================================

ORACLE_SPLITK_CPP = r'''
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static constexpr int kSplitK = 4;
static constexpr int kNHeads = 16;
static constexpr int kNKv = 2;
static constexpr int kD = 128;
static constexpr int kGqa = kNHeads / kNKv;

struct Case { int ctx; int ring_slots; int n_blk; int is_causal; int window; uint32_t epoch; int corrupt; int B; };

static inline float score_from_qk(const float* qv, const float* k) {
    float dp[32];
    for (int lane = 0; lane < 32; ++lane) {
        const float* q = qv + 4 * lane;
        const float* kk = k + 4 * lane;
        dp[lane] = std::fmaf(q[0], kk[0], std::fmaf(q[1], kk[1], std::fmaf(q[2], kk[2], q[3] * kk[3])));
    }
    float s[8];
    for (int l = 0; l < 8; ++l) s[l] = (dp[l] + dp[l + 8]) + (dp[l + 16] + dp[l + 24]);
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}

struct Online {
    float m = -INFINITY;
    float l = 0.0f;
    float acc[128];

    Online() { std::memset(acc, 0, sizeof(acc)); }

    void tile4(const unsigned mask, const float* sc, const float (*vptr)[128]) {
        if (mask == 0u) return;
        float tmax = m;
        for (int kk = 0; kk < 4; ++kk) if (mask & (1u << kk)) tmax = std::fmaxf(tmax, sc[kk]);
        const float alpha = (m == -INFINITY) ? 0.0f : std::expf(m - tmax);
        l *= alpha;
        for (int d = 0; d < 128; ++d) acc[d] *= alpha;
        for (int kk = 0; kk < 4; ++kk) {
            if (!(mask & (1u << kk))) continue;
            const float pw = std::expf(sc[kk] - tmax);
            l += pw;
            for (int d = 0; d < 128; ++d) acc[d] = std::fmaf(pw, vptr[kk][d], acc[d]);
        }
        m = tmax;
    }
};

static float rel_err_max(const std::vector<float>& a, const std::vector<double>& b) {
    double mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double e = std::fabs(double(a[i]) - b[i]);
        if (e > mx) mx = e;
    }
    return float(mx);
}

static int run_case(const Case& c, uint32_t seed, double& out_max_err, int& out_checked) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int ring = c.ring_slots;
    std::vector<float> kring(size_t(kNKv) * ring * kD), vring(size_t(kNKv) * ring * kD);
    std::vector<int64_t> tag(ring, -1);
    auto kptr = [&](int kvh, int sl) { return kring.data() + (size_t(kvh) * ring + sl) * kD; };
    auto vptr = [&](int kvh, int sl) { return vring.data() + (size_t(kvh) * ring + sl) * kD; };
    const int64_t ep = int64_t(uint32_t(c.epoch)) << 32;
    const int64_t old_ep = int64_t(uint32_t(c.epoch ^ 1u)) << 32;

    for (int p = 0; p < c.ctx; ++p) {
        int sl = p % ring;
        for (int kvh = 0; kvh < kNKv; ++kvh) {
            for (int d = 0; d < kD; ++d) {
                kptr(kvh, sl)[d] = dist(rng);
                vptr(kvh, sl)[d] = dist(rng);
            }
        }
        tag[sl] = ep | int64_t(uint32_t(p));
        if (c.corrupt > 0 && (p % c.corrupt) == 0) tag[sl] = old_ep | int64_t(uint32_t(p));
    }

    std::vector<float> bk(size_t(c.n_blk) * kNKv * kD), bv(size_t(c.n_blk) * kNKv * kD);
    for (auto& x : bk) x = dist(rng);
    for (auto& x : bv) x = dist(rng);
    std::vector<float> q(size_t(c.B) * kNHeads * kD);
    for (auto& x : q) x = dist(rng);

    const float scale = 1.0f / std::sqrt(128.0f);
    std::vector<float> part_m(size_t(c.B) * kNHeads * kSplitK), part_l(size_t(c.B) * kNHeads * kSplitK);
    std::vector<float> part_o(size_t(c.B) * kNHeads * kSplitK * kD);
    std::vector<float> out(size_t(c.B) * kNHeads * kD, 0.0f);
    std::vector<float> qv(kD);

    auto pidx = [&](int b, int qh, int sp) { return (size_t(b) * kNHeads + qh) * kSplitK + sp; };

    for (int b = 0; b < c.B; ++b) {
        const int64_t s = c.ctx;
        const int64_t q_pos = s + b;
        const int64_t win_lo = (c.window > 0 && (q_pos - (c.window - 1)) > 0) ? (q_pos - (c.window - 1)) : 0;
        const int64_t ctx_hi = s;
        const int64_t total_ctx = (ctx_hi > win_lo) ? (ctx_hi - win_lo) : 0;
        const int64_t per_sp = (total_ctx + kSplitK - 1) / kSplitK;
        const int j_hi = c.is_causal ? (b + 1) : c.n_blk;
        for (int kvh = 0; kvh < kNKv; ++kvh) {
            for (int qgrp = 0; qgrp < (kGqa / 4); ++qgrp) {
                for (int sub = 0; sub < 4; ++sub) {
                    const int qh = kvh * kGqa + qgrp * 4 + sub;
                    const float* qrow = q.data() + (size_t(b) * kNHeads + qh) * kD;
                    for (int d = 0; d < kD; ++d) qv[d] = qrow[d] * scale;
                    for (int sp = 0; sp < kSplitK; ++sp) {
                        const int64_t seg_lo = win_lo + int64_t(sp) * per_sp;
                        const int64_t seg_hi_raw = seg_lo + per_sp;
                        const int64_t seg_hi = (seg_hi_raw < ctx_hi) ? seg_hi_raw : ctx_hi;
                        Online on;
                        for (int64_t p0 = seg_lo; p0 < seg_hi; p0 += 4) {
                            unsigned mask = 0u;
                            float sc[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
                            alignas(16) float vk[4][128];
                            for (int kk = 0; kk < 4; ++kk) {
                                int64_t p = p0 + kk;
                                if (p < seg_hi) {
                                    int sl = int(p % ring);
                                    if (tag[sl] == (ep | p)) {
                                        mask |= (1u << kk);
                                        sc[kk] = score_from_qk(qv.data(), kptr(kvh, sl));
                                        std::memcpy(vk[kk], vptr(kvh, sl), sizeof(float) * 128);
                                    }
                                }
                            }
                            if (mask) on.tile4(mask, sc, vk);
                        }
                        if (sp == kSplitK - 1) {
                            for (int j0 = 0; j0 < j_hi; j0 += 4) {
                                unsigned mask = 0u;
                                float sc[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
                                alignas(16) float vk[4][128];
                                for (int kk = 0; kk < 4; ++kk) {
                                    int j = j0 + kk;
                                    if (j < j_hi) {
                                        mask |= (1u << kk);
                                        const float* kp = bk.data() + (size_t(j) * kNKv + kvh) * kD;
                                        const float* vp = bv.data() + (size_t(j) * kNKv + kvh) * kD;
                                        sc[kk] = score_from_qk(qv.data(), kp);
                                        std::memcpy(vk[kk], vp, sizeof(float) * 128);
                                    }
                                }
                                if (mask) on.tile4(mask, sc, vk);
                            }
                        }
                        const size_t pi = pidx(b, qh, sp);
                        part_m[pi] = on.m;
                        part_l[pi] = on.l;
                        std::memcpy(part_o.data() + pi * kD, on.acc, sizeof(float) * 128);
                    }
                    // merge kernel
                    const size_t base = pidx(b, qh, 0);
                    float ms[kSplitK], ls[kSplitK];
                    float m_all = -INFINITY;
                    for (int sp = 0; sp < kSplitK; ++sp) {
                        ms[sp] = part_m[base + sp];
                        ls[sp] = part_l[base + sp];
                        m_all = std::fmaxf(m_all, ms[sp]);
                    }
                    float l_tot = 0.0f;
                    float acc[128] = {};
                    if (m_all != -INFINITY) {
                        for (int sp = 0; sp < kSplitK; ++sp) {
                            if (ms[sp] != -INFINITY && ls[sp] > 0.0f) {
                                float w = std::expf(ms[sp] - m_all);
                                l_tot += w * ls[sp];
                                const float* ov = part_o.data() + (base + sp) * kD;
                                for (int d = 0; d < 128; ++d) acc[d] = std::fmaf(w, ov[d], acc[d]);
                            }
                        }
                    }
                    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
                    float* dst = out.data() + (size_t(b) * kNHeads + qh) * kD;
                    for (int d = 0; d < 128; ++d) dst[d] = acc[d] * inv_l;
                }
            }
        }
    }

    // Naive FP64 reference
    std::vector<double> ref(size_t(c.B) * kNHeads * kD, 0.0);
    const double inv_sqrt_d = 1.0 / std::sqrt(128.0);
    for (int b = 0; b < c.B; ++b) {
        const int64_t s = c.ctx;
        const int64_t q_pos = s + b;
        const int64_t win_lo = (c.window > 0 && (q_pos - (c.window - 1)) > 0) ? (q_pos - (c.window - 1)) : 0;
        const int64_t ctx_hi = s;
        const int j_hi = c.is_causal ? (b + 1) : c.n_blk;
        for (int qh = 0; qh < kNHeads; ++qh) {
            const int kvh = qh / kGqa;
            const float* qrow = q.data() + (size_t(b) * kNHeads + qh) * kD;
            std::vector<double> scores;
            std::vector<const float*> vlist;
            auto add_key = [&](const float* kp, const float* vp) {
                double dot = 0.0;
                for (int d = 0; d < kD; ++d) dot += double(qrow[d]) * double(kp[d]);
                scores.push_back(dot * inv_sqrt_d);
                vlist.push_back(vp);
            };
            for (int64_t p = win_lo; p < ctx_hi; ++p) {
                int sl = int(p % ring);
                if (tag[sl] == (ep | p)) add_key(kptr(kvh, sl), vptr(kvh, sl));
            }
            for (int j = 0; j < j_hi; ++j) {
                add_key(bk.data() + (size_t(j) * kNKv + kvh) * kD,
                        bv.data() + (size_t(j) * kNKv + kvh) * kD);
            }
            double* dst = ref.data() + (size_t(b) * kNHeads + qh) * kD;
            if (scores.empty()) continue;
            double mx = -1e300;
            for (double v : scores) mx = std::max(mx, v);
            double z = 0.0;
            std::vector<double> w(scores.size());
            for (size_t i = 0; i < scores.size(); ++i) { w[i] = std::exp(scores[i] - mx); z += w[i]; }
            for (size_t i = 0; i < scores.size(); ++i) {
                double wn = w[i] / z;
                const float* vp = vlist[i];
                for (int d = 0; d < kD; ++d) dst[d] += wn * double(vp[d]);
            }
        }
    }

    out_max_err = double(rel_err_max(out, ref));
    out_checked = int(out.size());
    return out_max_err < 2e-5 ? 0 : 1;
}

static int merge_check(double& max_err) {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    alignas(16) float part_o[kSplitK][128];
    for (int sp = 0; sp < kSplitK; ++sp) for (int d = 0; d < 128; ++d) part_o[sp][d] = dist(rng);
    struct M { float ms[4]; float ls[4]; };
    const M cases[] = {
        {{-INFINITY, -INFINITY, -INFINITY, -INFINITY}, {0, 0, 0, 0}},
        {{-INFINITY, 2.0f, -INFINITY, 1.0f}, {0, 1.5f, 0, 0.5f}},
        {{-INFINITY, -INFINITY, -INFINITY, 3.0f}, {0, 0, 0, 2.0f}},
        {{1.0f, -INFINITY, 2.0f, -INFINITY}, {0.0f, 0, 1.0f, 0}},
        {{-INFINITY, 0.5f, 0.5f, 0.5f}, {0, 0.0f, 0.0f, 0.0f}},
        {{-5.0f, -6.0f, -7.0f, -8.0f}, {1.0f, 2.0f, 3.0f, 4.0f}},
    };
    max_err = 0.0;
    for (const auto& mc : cases) {
        float m_all = -INFINITY;
        for (int sp = 0; sp < kSplitK; ++sp) m_all = std::fmaxf(m_all, mc.ms[sp]);
        float l_tot = 0.0f;
        float acc[128] = {};
        if (m_all != -INFINITY) {
            for (int sp = 0; sp < kSplitK; ++sp) {
                if (mc.ms[sp] != -INFINITY && mc.ls[sp] > 0.0f) {
                    float w = std::expf(mc.ms[sp] - m_all);
                    l_tot += w * mc.ls[sp];
                    for (int d = 0; d < 128; ++d) acc[d] = std::fmaf(w, part_o[sp][d], acc[d]);
                }
            }
        }
        float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        // FP64 reference
        double ml = -1e300;
        for (int sp = 0; sp < kSplitK; ++sp) if (mc.ms[sp] != -INFINITY) ml = std::max(ml, double(mc.ms[sp]));
        double lt = 0.0, racc[128] = {};
        if (mc.ms[0] != -INFINITY || mc.ms[1] != -INFINITY || mc.ms[2] != -INFINITY || mc.ms[3] != -INFINITY) {
            for (int sp = 0; sp < kSplitK; ++sp) {
                if (mc.ms[sp] != -INFINITY && mc.ls[sp] > 0.0f) {
                    double w = std::exp(double(mc.ms[sp]) - ml);
                    lt += w * mc.ls[sp];
                    for (int d = 0; d < 128; ++d) racc[d] += w * double(part_o[sp][d]);
                }
            }
        }
        double rinv = (lt > 0.0) ? (1.0 / lt) : 0.0;
        for (int d = 0; d < 128; ++d) {
            float got = acc[d] * inv_l;
            double want = racc[d] * rinv;
            if (std::isnan(got) || std::isnan(want)) return -1;
            double e = std::fabs(double(got) - want);
            if (e > max_err) max_err = e;
        }
    }
    return max_err < 1e-6 ? 0 : -1;
}

int main() {
    const Case cases[] = {
        {128, 2048, 8, 1, 0,    1u, 0, 8},
        {129, 2048, 8, 1, 0,    2u, 0, 8},
        {131, 64,   8, 1, 0,    3u, 0, 8},
        {288, 2048, 8, 1, 256,  4u, 0, 8},
        {288, 64,   8, 0, 0,    5u, 0, 8},
        {1024, 256, 8, 1, 0,    6u, 0, 8},
        {1024, 2048, 8, 1, 2048, 7u, 0, 8},
        {1024, 128, 8, 0, 256,  8u, 7, 8},
        {0,    2048, 8, 1, 0,    9u, 0, 8},
    };
    double max_err = 0.0;
    int total_checked = 0;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        double e = 0.0; int chk = 0;
        if (run_case(cases[i], 1000u + uint32_t(i), e, chk) != 0) {
            std::printf("SPLITK_ORACLE_FAIL case=%zu max_err=%.3e\n", i, e);
            return 1;
        }
        if (e > max_err) max_err = e;
        total_checked += chk;
    }
    double merr = 0.0;
    if (merge_check(merr) != 0) {
        std::printf("MERGE_EMPTY_ORACLE_FAIL max_err=%.3e\n", merr);
        return 2;
    }
    std::printf("SPLITK_ORACLE_OK cases=%zu checked=%d max_err=%.3e merge_max_err=%.3e\n",
                sizeof(cases) / sizeof(cases[0]), total_checked, max_err, merr);
    return 0;
}
'''

ORACLE_CROSSTAP_CPP = r'''
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static constexpr int kNLayer = 40;
static constexpr int kN = 16;
static constexpr int kNMaxRows = 8;
static constexpr int kRing = 64;

static inline float tap_val(int il, int pos, int d) {
    return float((il * 131 + pos * 17 + d * 7) % 101 - 50) * 0.25f;
}

struct TapSet {
    int split;
    std::vector<int> taps;
    const char* name;
};

struct SplitModel {
    int split = 0;
    int n_taps = 0;
    std::vector<int> taps;
    std::vector<int> g0_slot_ids;
    std::vector<int> g0_tap_slot;
    std::vector<int> g0_tap_local;
    std::vector<int> g1_tap_slot;
    int g0_n_taps = 0;
    bool bad_tap = false;

    void init(int n_layer, const TapSet& ts) {
        split = ts.split; taps = ts.taps; n_taps = int(taps.size());
        g0_slot_ids.clear();
        g0_tap_slot.assign(n_layer, -1);
        g0_tap_local.assign(n_layer, -1);
        g1_tap_slot.assign(n_layer, -1);
        bad_tap = false;
        for (int s = 0; s < n_taps; ++s) {
            int il = taps[s];
            if (il >= split && il < n_layer) {
                g1_tap_slot[il] = s;
            } else if (il >= 0 && il < split) {
                int lk = int(g0_slot_ids.size());
                g0_tap_slot[il] = s;
                g0_tap_local[il] = lk;
                g0_slot_ids.push_back(s);
            } else {
                bad_tap = true;
            }
        }
        g0_n_taps = int(g0_slot_ids.size());
    }
};

static void ref_read(std::vector<float>& ring, const TapSet& ts, int pos0, int n) {
    for (int p = pos0; p < pos0 + n; ++p) {
        int rslot = p % kRing;
        for (int s = 0; s < int(ts.taps.size()); ++s) {
            int il = ts.taps[s];
            for (int d = 0; d < kN; ++d)
                ring[(size_t(rslot) * ts.taps.size() + s) * kN + d] = tap_val(il, p, d);
        }
    }
}

static void dual_read(std::vector<float>& ring, const SplitModel& m, int pos0, int n) {
    for (int il = 0; il < kNLayer; ++il) {
        int slot = -1;
        if (m.g1_tap_slot[il] >= 0) slot = m.g1_tap_slot[il];
        else if (m.g0_tap_slot[il] >= 0) slot = m.g0_tap_slot[il];
        else continue;
        const int nt = m.n_taps;
        int off = 0;
        while (off < n) {
            int rslot = (pos0 + off) % kRing;
            int mm = std::min(n - off, kRing - rslot);
            for (int r = 0; r < mm; ++r) {
                int p = pos0 + off + r;
                for (int d = 0; d < kN; ++d)
                    ring[(size_t(rslot + r) * nt + slot) * kN + d] = tap_val(il, p, d);
            }
            off += mm;
        }
    }
}

static bool window_assembly(const SplitModel& m, int pos0, int t, int out_row_off) {
    const int nt = m.n_taps;
    const float SENT = -777.0f;
    std::vector<float> ref_land(size_t(kNMaxRows) * nt * kN, SENT);
    std::vector<float> dual_land(size_t(kNMaxRows) * nt * kN, SENT);
    std::vector<float> staging(size_t(kNMaxRows) * std::max(1, m.g0_n_taps) * kN, SENT);
    // Reference: all taps at out_row_off..out_row_off+t-1
    for (int r = 0; r < t; ++r) {
        int pos = pos0 + r;
        for (int s = 0; s < nt; ++s) {
            int il = m.taps[s];
            for (int d = 0; d < kN; ++d)
                ref_land[(size_t(out_row_off + r) * nt + s) * kN + d] = tap_val(il, pos, d);
        }
    }
    // Dual model: GPU1 writes directly to landing at out_row_off+r; GPU0 writes staging row r
    for (int il = 0; il < kNLayer; ++il) {
        if (m.g1_tap_slot[il] >= 0) {
            int s = m.g1_tap_slot[il];
            for (int r = 0; r < t; ++r)
                for (int d = 0; d < kN; ++d)
                    dual_land[(size_t(out_row_off + r) * nt + s) * kN + d] = tap_val(il, pos0 + r, d);
        } else if (m.g0_tap_local[il] >= 0) {
            int lk = m.g0_tap_local[il];
            for (int r = 0; r < t; ++r)
                for (int d = 0; d < kN; ++d)
                    staging[(size_t(r) * m.g0_n_taps + lk) * kN + d] = tap_val(il, pos0 + r, d);
        }
    }
    // Send staging -> inbox (contiguous copy) & scatter: inbox[ r*g0_n_taps + k ] -> land[out_row_off + r][g0_slot_ids[k]]
    std::vector<float> inbox(size_t(t) * std::max(1, m.g0_n_taps) * kN, SENT);
    if (m.g0_n_taps > 0) {
        std::memcpy(inbox.data(), staging.data(), sizeof(float) * size_t(t) * m.g0_n_taps * kN);
        for (int k = 0; k < m.g0_n_taps; ++k) {
            int slot = m.g0_slot_ids[k];
            if (slot < 0 || slot >= nt) return false;
            for (int r = 0; r < t; ++r)
                for (int d = 0; d < kN; ++d)
                    dual_land[(size_t(out_row_off + r) * nt + slot) * kN + d] =
                        inbox[(size_t(r) * m.g0_n_taps + k) * kN + d];
        }
    }
    for (size_t i = 0; i < ref_land.size(); ++i) {
        if (std::memcmp(&ref_land[i], &dual_land[i], sizeof(float)) != 0) {
            std::printf("WINDOW_MISMATCH i=%zu ref=%f dual=%f out_row_off=%d\n", i, ref_land[i], dual_land[i], out_row_off);
            return false;
        }
    }
    return true;
}

int main() {
    const TapSet sets[] = {
        {22, {19, 23, 27, 31, 35}, "split22_taps19_35"},
        {19, {19, 23, 27, 31, 35}, "split19_all_g1"},
        {22, {15, 19, 23, 27, 31}, "split22_two_g0"},
        {22, {10, 12, 14, 16, 18}, "split22_all_g0"},
        {22, {22, 24, 26, 28, 30}, "split22_zero_g0"},
        {25, {0, 5, 10, 15, 20},   "split25_five_g0"},
        {21, {20, 21, 22, 23, 24}, "split21_boundary"},
    };
    int checked = 0;
    for (const auto& ts : sets) {
        SplitModel m;
        m.init(kNLayer, ts);
        if (m.bad_tap) { std::printf("BAD_TAP %s\n", ts.name); return 1; }
        int expect_g0 = 0;
        for (int il : ts.taps) if (il < ts.split) expect_g0++;
        if (m.g0_n_taps != expect_g0) { std::printf("COUNT_MISMATCH %s\n", ts.name); return 2; }
        // Verify g0_slot_ids preserve tap order and local mapping points to global slot
        int lk = 0;
        for (int s = 0; s < int(ts.taps.size()); ++s) {
            int il = ts.taps[s];
            if (il < ts.split) {
                if (m.g0_slot_ids[lk] != s || m.g0_tap_local[il] != lk || m.g0_tap_slot[il] != s) {
                    std::printf("MAP_MISMATCH %s slot=%d\n", ts.name, s); return 3;
                }
                lk++;
            } else if (m.g1_tap_slot[il] != s) {
                std::printf("G1_MAP_MISMATCH %s slot=%d\n", ts.name, s); return 4;
            }
        }
        // Reject out-of-range tap
        TapSet bad = {22, {19, 23, 27, 31, kNLayer}, "bad"};
        SplitModel mb; mb.init(kNLayer, bad);
        if (!mb.bad_tap) { std::printf("OUT_OF_RANGE_ACCEPTED\n"); return 5; }

        // Read+window composite: chunks sum 75 -> wraps kRing=64
        const int chunks[] = {7, 3, 5, 8, 11, 9, 13, 19};
        std::vector<float> ref_ring(size_t(kRing) * ts.taps.size() * kN, -555.0f);
        std::vector<float> dual_ring(size_t(kRing) * ts.taps.size() * kN, -555.0f);
        int pos = 0;
        for (int ch : chunks) {
            ref_read(ref_ring, ts, pos, ch);
            dual_read(dual_ring, m, pos, ch);
            for (size_t i = 0; i < ref_ring.size(); ++i) {
                if (std::memcmp(&ref_ring[i], &dual_ring[i], sizeof(float)) != 0) {
                    std::printf("RING_MISMATCH %s pos=%d ch=%d i=%zu\n", ts.name, pos, ch, i);
                    return 6;
                }
            }
            pos += ch;
        }
        // Decode windows incl. out_row_off > 0 and t=8
        if (!window_assembly(m, 75, 5, 0)) return 7;
        if (!window_assembly(m, 80, 8, 0)) return 8;
        if (!window_assembly(m, 88, 3, 2)) return 9;
        if (!window_assembly(m, 91, 4, 4)) return 10;
        checked++;
    }
    std::printf("CROSSTAP_ORACLE_OK sets=%d\n", checked);
    return 0;
}
'''


# =============================================================================
# R4: 12 Surgical Single-Fault Mutants
# =============================================================================

def run_12_mutants(hip_src: str, hpp_src: str, sym_hip_src: str, seams_src: str) -> List[str]:
    fails: List[str] = []

    def expect_code(name: str, errs: Sequence[Tuple[str, str]], prefix: str) -> None:
        codes = [c for c, _ in errs]
        if not any(c.startswith(prefix) for c in codes):
            fails.append(f"MUTANT SURVIVED {name}: expected {prefix}*, got {codes}")

    # M01: delete Split-K part kernel definition
    fpart = extract_function(strip_comments(hip_src), "fast_df2_gqa_attn_splitk_part_kernel")
    assert fpart is not None
    m1 = hip_src.replace(fpart, "/* splitk part kernel deleted */", 1)
    assert m1 != hip_src
    expect_code("M01_SPLITK_PART_DELETED", audit_r1(m1), "R1_SPLITK_PART_MISSING")

    # M02: remove m_all != -INFINITY empty-split guard in merge kernel
    m2 = hip_src.replace("if (m_all != -INFINITY) {", "if (true) {", 1)
    assert m2 != hip_src
    expect_code("M02_MERGE_EMPTY_SPLIT_GUARD", audit_r1(m2), "R1_MERGE_EMPTY_SPLIT_GUARD_MISSING")

    # M03: remove #pragma unroll 1 before 16-slot insertion loop
    m3 = re.sub(r"#pragma unroll 1\s*\n(\s*for \(int j = 0; j < 16; \+\+j\))", r"\1", hip_src, count=1)
    assert m3 != hip_src
    expect_code("M03_TOPK16_UNROLL1_DELETED", audit_r1(m3), "R1_TOPK16_UNROLL1_MISSING")

    # M04: expand float4 loop 4x consider(v4.x/y/z/w)
    m4 = re.sub(
        r"#pragma unroll 1\s*\n\s*for \(int lane4 = 0; lane4 < 4; \+\+lane4\) \{\s*consider\(vals\[lane4\], base_id \+ lane4\);\s*\}",
        "consider(v4.x, base_id + 0); consider(v4.y, base_id + 1); consider(v4.z, base_id + 2); consider(v4.w, base_id + 3);",
        hip_src, count=1)
    assert m4 != hip_src, "M04 failed to apply"
    expect_code("M04_TOPK16_EXPANDED_4X", audit_r1(m4), "R1_TOPK16_FLOAT4_LOOP_EXPANDED")

    # M05: move tap D2D copy AFTER pp_flag1 write in sym_pp_send_r_async
    tap_line = "        (extra_src0 && extra_bytes > 0 &&\n         cudaMemcpyAsync(rt.pp_tap_inbox1[slot], extra_src0, extra_bytes, cudaMemcpyDeviceToDevice, ds0) != cudaSuccess) ||\n"
    flag_line = "        cudaMemcpyAsync(rt.pp_flag1 + slot, rt.pp_seq_tx0 + slot, sizeof(uint32_t), cudaMemcpyDeviceToDevice, ds0) != cudaSuccess ||\n"
    assert tap_line in sym_hip_src and flag_line in sym_hip_src
    m5 = sym_hip_src.replace(tap_line + flag_line, flag_line + tap_line, 1)
    assert m5 != sym_hip_src
    expect_code("M05_TAP_D2D_AFTER_FLAG", audit_r2(hpp_src, m5), "R2_TAP_D2D_AFTER_FLAG")

    # M06: leak pp_tap_inbox1 (remove cudaFree in cleanup)
    m6 = sym_hip_src.replace(
        "if (rt.pp_tap_inbox1[s]) { cudaFree(rt.pp_tap_inbox1[s]); rt.pp_tap_inbox1[s] = nullptr; }",
        "/* leak pp_tap_inbox1 */", 1)
    assert m6 != sym_hip_src
    expect_code("M06_TAP_INBOX_LEAK", audit_r2(hpp_src, m6), "R2_TAP_INBOX_LEAK")

    # M07: unregister layer_tail seam
    m7 = seams_src.replace(
        '        {"_ZN6strata4poly5Qwen410layer_tailERNS0_5LayerEii", "grouped-moe.musa-q4-layer-tail", herd::raw(&musa_q4_layer_tail), reinterpret_cast<void**>(&original_q4_layer_tail), Pad::compiler},\n',
        "", 1)
    assert m7 != seams_src
    expect_code("M07_LAYER_TAIL_SEAM_UNREGISTERED", audit_r3(m7), "R3_LAYER_TAIL_SEAM_UNREGISTERED")

    # M08: remove GPU0 st0 sync in on_read_done g0_ring_dirty block
    rd_fn = extract_function(strip_comments(seams_src), "musa_q4_on_read_done")
    assert rd_fn is not None
    sync_stmt = "            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(st->e0->st_));\n"
    assert sync_stmt in rd_fn
    m8 = seams_src.replace(rd_fn, rd_fn.replace(sync_stmt, "            /* missing gpu0 sync */\n", 1), 1)
    assert m8 != seams_src
    expect_code("M08_READ_DONE_NO_GPU0_SYNC", audit_r3(m8), "R3_READ_DONE_GPU0_SYNC_MISSING")

    # M09: drop !is_g0_tap from stage0 allow_defer
    m9 = seams_src.replace("&& !is_g0_tap && !q4_0->opt_.dump", "&& !q4_0->opt_.dump", 1)
    assert m9 != seams_src, "M09 failed to apply"
    # also handle window_stage0 occurrence if launch_stage0 replaced first; launch has `&& !is_g0_tap && !q4_0->opt_.dump`; window has `&& !is_g0_tap && !q4_0->opt_.dump`? check both
    m9 = m9.replace("&& !is_g0_tap && !q4_0->opt_.dump", "&& !q4_0->opt_.dump", 1)
    assert m9 != seams_src
    expect_code("M09_STAGE0_DEFER_NOT_BLOCKED", audit_r3(m9), "R3_STAGE0_TAP_DEFER_NOT_BLOCKED")

    # M10: remove GPU0 wkey isolation bit
    m10 = seams_src.replace("0x53594D20 | (g0_has_df2_tap ? 16 : 0)", "0x53594D20", 1)
    assert m10 != seams_src
    expect_code("M10_STAGE0_WKEY_COLLISION", audit_r3(m10), "R3_STAGE0_WKEY_COLLISION")

    # M11: remove d_g0_tap_cur free in destroy
    des_fn = extract_function(strip_comments(seams_src), "musa_dflash2_split_destroy")
    assert des_fn is not None
    free_line = "        (void)cudaFree(st->d_g0_tap_cur);\n"
    assert free_line in des_fn
    m11 = seams_src.replace(des_fn, des_fn.replace(free_line, "        /* leak d_g0_tap_cur */\n", 1), 1)
    assert m11 != seams_src
    expect_code("M11_DG0_TAP_FREE_MISSING", audit_r3(m11), "R3_DG0_TAP_FREE_MISSING")

    # M12: remove stage1 scatter_g0_taps call
    m12 = re.sub(r"if\s*\(\s*!gm::sym_pp_scatter_g0_taps_async\([^;]*\)\s*\)\s*\{\s*return false;\s*\}",
                 "/* scatter removed */", seams_src)
    assert m12 != seams_src, "M12 failed to apply"
    expect_code("M12_STAGE1_SCATTER_MISSING", audit_r3(m12), "R3_STAGE1_SCATTER_MISSING")
    return fails


# =============================================================================
# Test Cases
# =============================================================================

class TestWaveX17ADf2CrosstapSplitk(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hip_src = FAST_HIP.read_text(encoding="utf-8")
        cls.hpp_src = SYM_HPP.read_text(encoding="utf-8")
        cls.sym_hip_src = SYM_HIP.read_text(encoding="utf-8")
        cls.seams_src = SEAMS_CPP.read_text(encoding="utf-8")

    def test_r1_splitk_attn_4way_and_topk16_oracle(self) -> None:
        errs = audit_r1(self.hip_src)
        self.assertFalse(errs, f"R1 static contract violations: {errs}")
        out = compile_and_run(ORACLE_SPLITK_CPP, "splitk_oracle")
        self.assertIn("SPLITK_ORACLE_OK", out, out)
        self.assertIn("merge_max_err=", out, out)

    def test_r2_cross_card_tap_lifecycle_and_sympp_dma(self) -> None:
        errs = audit_r2(self.hpp_src, self.sym_hip_src)
        self.assertFalse(errs, f"R2 static contract violations: {errs}")

    def test_r3_seams_crosstap_read_eval_window_and_bounds(self) -> None:
        errs = audit_r3(self.seams_src)
        self.assertFalse(errs, f"R3 static contract violations: {errs}")
        out = compile_and_run(ORACLE_CROSSTAP_CPP, "crosstap_oracle")
        self.assertIn("CROSSTAP_ORACLE_OK sets=7", out, out)

    def test_r4_adversarial_12_single_fault_mutants(self) -> None:
        # Clean baseline first
        clean_errs = audit_r1(self.hip_src) + audit_r2(self.hpp_src, self.sym_hip_src) + audit_r3(self.seams_src)
        self.assertFalse(clean_errs, f"clean baseline failed: {clean_errs}")
        fails = run_12_mutants(self.hip_src, self.hpp_src, self.sym_hip_src, self.seams_src)
        self.assertFalse(fails, "; ".join(fails))


if __name__ == "__main__":
    unittest.main(verbosity=2)
