#!/usr/bin/env python3
"""Wave X21-B independent adversarial TDD suite (pure CPU, no source edits, no remote GPU).

Ordered requirements (N = 4):
  R1  Static contract audit on features/grouped-moe/src/imma_u4_experts.hip:
      - mid-block scheduling fences in u3_dp12_u4_r2 / u3_stream128_u4_r2_lean
        (straight-line, 0-ULP, no runtime rem);
      - DOWN dedup #pragma unroll 1 + out_col/ne/out_r/d_sub_ep sunk after second
        __syncthreads() into if (k2 == 0), 0-shfl;
      - GU and DOWN dedup native R == 16 (static_assert, conditional dst[(R<=8)?2:4],
        safe dst_lo/dst_hi packing with cnt < 16 guard, raw SMEM budget probes);
      - host use_u3_dedup widened to n <= 16 and imma_launch_u3_moe_dedup_rN<16> dispatch.
  R2  Live extracted C++20 UBSan 0-ULP oracle: fenced u3_dp12_u4_r2 and
      u3_stream128_u4_r2_lean vs u3_stream128_u4_rN<2>, HAS1={false,true},
      RowStride={130,260}, randomized packed U3 + edge activation words.
  R3  C++20 UBSan R == 16 128-slot cross-token dedup + dst_lo/dst_hi oracle:
      16-token/128-slot adversarial routing matrices (all-same-expert cnt=16,
      all-distinct, odd cnt, duplicate within token, negative ids, slot 127,
      random seeded cases) and exact decode of dst[0..3] via off>>2 / (off&2)*8.
  R4  >=12 adversarial single-fault mutants on a clean canonical fixture; each must be
      killed by its exact expected rule id.

Pure CPU (g++ -std=c++20 -fsanitize=undefined -fno-sanitize-recover=all for oracles,
g++ sizeof probes for raw SMEM budgets). Never touches remote GPU or source files.
"""
from __future__ import annotations

import hashlib
import os
import pathlib
import random
import re
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
U4_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"

_CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_wave_x21b_qa_cache"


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


def extract_template_fn(src: str, name: str) -> Optional[str]:
    clean = strip_comments(src)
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
        return clean[tstart : bend + 1]
    return None


def extract_kernel_fn(src: str, name: str) -> Optional[str]:
    clean = strip_comments(src)
    pos = 0
    while True:
        m = re.search(r"\b" + re.escape(name) + r"\s*\(", clean[pos:])
        if not m:
            return None
        start_name = pos + m.start()
        paren = pos + m.end() - 1
        gpos = clean.rfind("__global__", 0, start_name)
        if gpos >= 0:
            between = clean[gpos:start_name]
            if "{" not in between and "}" not in between and ";" not in between:
                pclose = find_matching(clean, paren, "(", ")")
                if pclose > 0:
                    brace = clean.find("{", pclose + 1)
                    semi = clean.find(";", pclose + 1)
                    if brace >= 0 and (semi < 0 or brace < semi):
                        bend = find_matching(clean, brace, "{", "}")
                        if bend >= 0:
                            return clean[gpos : bend + 1]
        pos = start_name + 1


def call_spans(text: str, pattern: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    for m in re.finditer(pattern, text):
        paren = text.find("(", m.end() - 1)
        if paren < 0:
            continue
        pclose = find_matching(text, paren, "(", ")")
        if pclose > paren:
            spans.append((m.start(), pclose + 1))
    return spans


def _extract_shared_decls(kernel_body: str) -> List[str]:
    decls: List[str] = []
    clean = strip_comments(kernel_body)
    pos = 0
    while True:
        idx = clean.find("__shared__", pos)
        if idx < 0:
            break
        i = idx + len("__shared__")
        depth = 0
        n = len(clean)
        while i < n:
            c = clean[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c == ";" and depth == 0:
                break
            i += 1
        if i < n:
            decls.append(clean[idx : i + 1].strip())
            pos = i + 1
        else:
            break
    return decls


def sanitize_device_fn(src_fn: str) -> str:
    s = src_fn
    s = re.sub(r"\b__device__\b|\b__forceinline__\b|\b__restrict__\b|\b__global__\b", "", s)
    # Remove asm volatile fences/constrains (host oracle does not need compiler fences).
    s = re.sub(r'asm\s+volatile\s*\((?:[^;]|"(?:[^"\\]|\\.)*")*?\)\s*;', "", s, flags=re.S)
    s = re.sub(r"asm\s+volatile\s*\([^;]*?\)\s*;", "", s, flags=re.S)
    return s


def compile_cached_cpp(code: str, tag: str, sanitize: bool = True) -> pathlib.Path:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    flags = ["-std=c++20", "-O2"]
    if sanitize:
        flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
    h = hashlib.sha256((tag + "\0" + " ".join(flags) + "\0" + code).encode("utf-8")).hexdigest()[:16]
    exe = _CACHE_DIR / f"{tag}_{h}"
    if exe.exists():
        return exe
    src_file = _CACHE_DIR / f"{tag}_{h}.cpp"
    src_file.write_text(code, encoding="utf-8")
    tmp_exe = _CACHE_DIR / f"{tag}_{h}.tmp.{os.getpid()}"
    r = subprocess.run(
        ["g++"] + flags + [str(src_file), "-o", str(tmp_exe)],
        capture_output=True, text=True, timeout=90,
    )
    if r.returncode != 0:
        raise RuntimeError(f"g++ failed for {tag}:\n{r.stderr[:3000]}")
    tmp_exe.replace(exe)
    return exe


# =============================================================================
# R1 static audit
# =============================================================================

GU_KERNEL = "imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel"
DOWN_KERNEL = "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel"


def _audit_lean_fences(clean: str, errs: List[Tuple[str, str]]) -> None:
    dp12 = extract_template_fn(clean, "u3_dp12_u4_r2")
    stream = extract_template_fn(clean, "u3_stream128_u4_r2_lean")

    if dp12 is None:
        errs.append(("R1_LEAN_DP12_MISSING", "u3_dp12_u4_r2 missing"))
    else:
        if not (re.search(r"template\s*<[^>]*\bint\s+RowStride\b", dp12)
                and re.search(r"\bbool\s+HAS1\b", dp12)):
            errs.append(("R1_DP12_TEMPLATE_GUARD_MISSING",
                         "u3_dp12_u4_r2 must be template<int RowStride, bool HAS1>"))
        if not re.search(r"if\s+constexpr\s*\(\s*HAS1\s*\)", dp12):
            errs.append(("R1_DP12_TEMPLATE_GUARD_MISSING",
                         "u3_dp12_u4_r2 must use if constexpr (HAS1)"))
        if re.search(r"\brem\b", dp12):
            errs.append(("R1_DP12_RUNTIME_REM",
                         "u3_dp12_u4_r2 must not reference runtime rem"))
        dp_calls = call_spans(dp12, r"\bdp2\s*\(")
        if len(dp_calls) < 4:
            errs.append(("R1_DP12_CALL_DEPTH_BAD",
                         f"u3_dp12_u4_r2 expected 4 dp2 calls, found {len(dp_calls)}"))
        elif len(dp_calls) >= 3:
            # Contract: fence between 2nd and 3rd dp2 calls (indices 1 and 2).
            gap = dp12[dp_calls[1][1]:dp_calls[2][0]]
            if not re.search(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)', gap):
                errs.append(("R1_DP12_FENCE_MISSING",
                             "u3_dp12_u4_r2 missing mid-block asm volatile memory fence between dp2 #2 and #3"))

    if stream is None:
        errs.append(("R1_LEAN_STREAM_MISSING", "u3_stream128_u4_r2_lean missing"))
    else:
        if not (re.search(r"template\s*<[^>]*\bint\s+RowStride\b", stream)
                and re.search(r"\bbool\s+HAS1\b", stream)):
            errs.append(("R1_LEAN_STREAM_TEMPLATE_BAD",
                         "u3_stream128_u4_r2_lean must be template<int RowStride, bool HAS1>"))
        if re.search(r"\bfor\s*\(", stream):
            errs.append(("R1_LEAN_STREAM_STRUCTURE_BAD",
                         "u3_stream128_u4_r2_lean must be straight-line (no for loop)"))
        calls = call_spans(stream, r"\bu3_dp12_u4_r2\s*<[^>]*>\s*\(")
        if len(calls) != 4:
            errs.append(("R1_LEAN_STREAM_STRUCTURE_BAD",
                         f"u3_stream128_u4_r2_lean must call u3_dp12_u4_r2 4 times, found {len(calls)}"))
        elif len(calls) == 4:
            missing = []
            for idx in range(3):
                gap = stream[calls[idx][1]:calls[idx + 1][0]]
                if not re.search(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)', gap):
                    missing.append(idx + 1)
            if missing:
                errs.append(("R1_LEAN_STREAM_FENCE_MISSING",
                             f"u3_stream128_u4_r2_lean missing asm volatile memory fence after call(s) {missing}"))


def _extract_last_k2_block(fn: str) -> Tuple[int, int, str]:
    ms = list(re.finditer(r"if\s*\(\s*k2\s*==\s*0\s*\)\s*\{", fn))
    if not ms:
        return -1, -1, ""
    m = ms[-1]
    brace = fn.find("{", m.start())
    end = find_matching(fn, brace, "{", "}")
    if brace < 0 or end < 0:
        return -1, -1, ""
    return brace, end, fn[brace:end + 1]


def _measure_raw_smem(src: str, kernel_name: str, half_stride: int,
                      tag: str) -> Tuple[Optional[int], Optional[int]]:
    fn = extract_kernel_fn(src, kernel_name)
    if fn is None:
        return None, None
    decls = _extract_shared_decls(fn)
    if not decls:
        return None, None
    body_lines: List[str] = []
    var_names: List[str] = []
    for idx, d in enumerate(decls):
        d2 = re.sub(r"^__shared__\s*", "", d)
        d2 = re.sub(r"\b(?:volatile|__shared__)\b", "", d2)
        if d2.rstrip().endswith(";"):
            d2 = d2.rstrip()[:-1]
        m_arr = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)+$", d2)
        m_name = m_arr if m_arr else re.search(r"([A-Za-z_]\w*)\s*$", d2)
        vname = m_name.group(1) if m_name else f"v{idx}"
        var_names.append(vname)
        body_lines.append(f"        {d2};")
    sum_expr = " + ".join(f"sizeof({v})" for v in var_names)
    code = (
        "#include <cstdint>\n#include <cstddef>\n#include <cstdio>\n"
        "template <int R>\n"
        "static size_t measure_smem() {\n"
        "    constexpr int kSubR = 2;\n"
        "    constexpr int kMaxSlots = R * 8;\n"
        f"    constexpr int kHalfStride = {half_stride};\n"
        + "\n".join(body_lines) + "\n"
        "    return " + sum_expr + ";\n"
        "}\n"
        "int main() {\n"
        "    std::printf(\"R4=%zu R16=%zu\\n\", measure_smem<4>(), measure_smem<16>());\n"
        "    return 0;\n"
        "}\n"
    )
    try:
        exe = compile_cached_cpp(code, f"x21b_smem_{tag}", sanitize=False)
    except RuntimeError:
        return None, None
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
    m = re.search(r"R4=(\d+)\s+R16=(\d+)", r.stdout)
    if r.returncode != 0 or not m:
        return None, None
    return int(m.group(1)), int(m.group(2))


def audit_r1(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(src)
    _audit_lean_fences(clean, errs)

    gu = extract_kernel_fn(clean, GU_KERNEL)
    down = extract_kernel_fn(clean, DOWN_KERNEL)

    if gu is None:
        errs.append(("R1_GU_KERNEL_MISSING", f"{GU_KERNEL} not found"))
    else:
        if re.search(r"\b__shfl", gu):
            errs.append(("R1_GU_SHFL_FOUND", "GU dedup kernel must be strictly 0-shfl"))
        if not re.search(
            r"static_assert\s*\(\s*R\s*==\s*2\s*\|\|\s*R\s*==\s*4\s*\|\|\s*R\s*==\s*8\s*\|\|\s*R\s*==\s*16\s*\)",
            gu,
        ):
            errs.append(("R1_R16_STATIC_ASSERT_MISSING_GU",
                         "GU dedup static_assert must include R == 16"))
        if not re.search(r"uint32_t\s+dst\s*\[\s*\(?\s*R\s*<=?\s*8\s*\)?\s*\?\s*2\s*:\s*4\s*\]", gu):
            errs.append(("R1_DST_CONDITIONAL_SIZE_BAD_GU",
                         "GU s_park.rt.dst must be conditional uint32_t dst[(R <= 8) ? 2 : 4]"))
        if not (re.search(r"\bdst_hi\b", gu)
                and re.search(r"cnt\s*<\s*8", gu)
                and re.search(r"cnt\s*<\s*16", gu)
                and re.search(r"cnt\s*-\s*8", gu)):
            errs.append(("R1_DST_PACK_GUARD_MISSING_GU",
                         "GU dedup must safely pack dst_lo (cnt<8) and dst_hi (cnt<16, cnt-8)"))

    if down is None:
        errs.append(("R1_DOWN_KERNEL_MISSING", f"{DOWN_KERNEL} not found"))
    else:
        if re.search(r"\b__shfl", down):
            errs.append(("R1_DOWN_SHFL_FOUND", "DOWN dedup kernel must be strictly 0-shfl"))
        if not re.search(
            r"static_assert\s*\(\s*R\s*==\s*2\s*\|\|\s*R\s*==\s*4\s*\|\|\s*R\s*==\s*8\s*\|\|\s*R\s*==\s*16\s*\)",
            down,
        ):
            errs.append(("R1_R16_STATIC_ASSERT_MISSING_DOWN",
                         "DOWN dedup static_assert must include R == 16"))
        if not re.search(r"uint32_t\s+dst\s*\[\s*\(?\s*R\s*<=?\s*8\s*\)?\s*\?\s*2\s*:\s*4\s*\]", down):
            errs.append(("R1_DST_CONDITIONAL_SIZE_BAD_DOWN",
                         "DOWN s_park.rt.dst must be conditional uint32_t dst[(R <= 8) ? 2 : 4]"))
        if not (re.search(r"\bdst_hi\b", down)
                and re.search(r"cnt\s*<\s*8", down)
                and re.search(r"cnt\s*<\s*16", down)
                and re.search(r"cnt\s*-\s*8", down)):
            errs.append(("R1_DST_PACK_GUARD_MISSING_DOWN",
                         "DOWN dedup must safely pack dst_lo (cnt<8) and dst_hi (cnt<16, cnt-8)"))
        if not re.search(r"#\s*pragma\s+unroll\s+1\s*\n\s*for\s*\(\s*int\s+mi\s*=\s*0\s*;\s*mi\s*<\s*m_sub\s*;", down):
            errs.append(("R1_DOWN_MISSING_UNROLL1",
                         "DOWN dedup quant loop `for (int mi...)` must carry #pragma unroll 1"))
        brace, end, block = _extract_last_k2_block(down)
        if brace < 0 or not block:
            errs.append(("R1_DOWN_EPILOGUE_HOISTED", "DOWN dedup missing if (k2 == 0) epilogue block"))
        else:
            # Scope the hoist audit to the routed dedup loop (Shared early-exit branch legitimately
            # has its own local `ne = pks.n_embd` before this region).
            loop_m = re.search(r"for\s*\(\s*int\s+off\s*=\s*0\s*;\s*off\s*<\s*tot_cnt\s*;\s*off\s*\+=\s*kSubR", down)
            scope_start = loop_m.start() if loop_m else 0
            prefix = down[scope_start:brace]
            hoisted = []
            if re.search(r"\bconst\s+int\s+out_col\b", prefix):
                hoisted.append("out_col")
            if re.search(r"\bconst\s+int\s+ne\b", prefix):
                hoisted.append("ne")
            if re.search(r"\bfloat\s*\*\s*out_r\b", prefix):
                hoisted.append("out_r")
            if hoisted:
                errs.append(("R1_DOWN_EPILOGUE_HOISTED",
                             f"DOWN dedup epilogue values hoisted before if (k2 == 0): {hoisted}"))
            for sym, pat in (("out_col", r"\bout_col\b"), ("ne", r"\bne\b"), ("out_r", r"\bout_r\b")):
                if not re.search(pat, block):
                    errs.append(("R1_DOWN_EPILOGUE_HOISTED",
                                 f"DOWN dedup epilogue if (k2 == 0) missing {sym}"))
            if not re.search(r"pk\.dst|d_sub_ep", block):
                errs.append(("R1_DOWN_EPILOGUE_HOISTED",
                             "DOWN dedup if (k2 == 0) must re-read destination from volatile pk.dst"))

    # Raw SMEM probes: R<=8 must keep exact existing budget; R=16 adds at most 8 B (2 uint32 dst slots).
    if gu is not None:
        r4, r16 = _measure_raw_smem(src, GU_KERNEL, 260, "gu")
        if r4 is None or r16 is None:
            errs.append(("R1_SMEM_PROBE_FAILED_GU", "GU raw SMEM probe failed to compile/run"))
        else:
            if r4 > 2176:
                errs.append(("R1_SMEM_BUDGET_EXCEEDED_GU", f"GU R<=8 raw SMEM {r4} B > 2176 B"))
            if r16 > 2184:
                errs.append(("R1_SMEM_BUDGET_EXCEEDED_GU", f"GU R=16 raw SMEM {r16} B > 2184 B"))
    if down is not None:
        r4, r16 = _measure_raw_smem(src, DOWN_KERNEL, 130, "down")
        if r4 is None or r16 is None:
            errs.append(("R1_SMEM_PROBE_FAILED_DOWN", "DOWN raw SMEM probe failed to compile/run"))
        else:
            if r4 > 1176:
                errs.append(("R1_SMEM_BUDGET_EXCEEDED_DOWN", f"DOWN R<=8 raw SMEM {r4} B > 1176 B"))
            if r16 > 1184:
                errs.append(("R1_SMEM_BUDGET_EXCEEDED_DOWN", f"DOWN R=16 raw SMEM {r16} B > 1184 B"))

    # Host use_u3_dedup range and R=16 dispatch.
    if not re.search(r"use_u3_dedup\s*=[\s\S]{0,400}?n\s*<=\s*16", clean):
        errs.append(("R1_U3_DEDUP_RANGE_MISSING",
                     "use_u3_dedup must be widened to n <= 16 in imma_u4_moe_decode"))
    if not re.search(r"\bimma_launch_u3_moe_dedup_rN\s*<\s*16\s*>\s*\(", clean):
        errs.append(("R1_U3_R16_DISPATCH_MISSING",
                     "imma_u4_moe_decode must dispatch imma_launch_u3_moe_dedup_rN<16>"))
    return errs


# =============================================================================
# R2 live extracted 0-ULP oracle
# =============================================================================

HOST_ORACLE_HARNESS = r"""
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <random>
#include <vector>

struct uint4 { uint32_t x = 0, y = 0, z = 0, w = 0; };

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t acc) {
    uint32_t s = acc;
    for (int i = 0; i < 4; ++i) {
        uint32_t ai = (a >> (8 * i)) & 0xFFu;
        uint32_t bi = (b >> (8 * i)) & 0xFFu;
        s += ai * bi;
    }
    return s;
}

__LEGACY_DP12__
__LEGACY_STREAM__
__LEAN_DP12__
__LEAN_STREAM__

template <int RowStride>
static int run_stride() {
    int fails = 0;
    for (int has1_i = 0; has1_i < 2; ++has1_i) {
        const bool has1 = (has1_i != 0);
        for (int seed = 0; seed < 64; ++seed) {
            std::mt19937 r(0x1234567u + (uint32_t)(seed * 7919 + RowStride * 131 + has1_i * 17));
            std::vector<uint4> wp(128 * 3 + 16);
            for (auto& v : wp) { v.x = r(); v.y = r(); v.z = r(); v.w = r(); }
            std::vector<uint32_t> sx(2 * RowStride + 64);
            for (auto& x : sx) { x = r(); }
            // Include adversarial all-zero / all-0x80 words in first few slots.
            if (seed == 0) { for (auto& x : sx) x = 0u; }
            if (seed == 1) { for (auto& x : sx) x = 0x80808080u; }
            int xoff = (RowStride > 32) ? int(r() % uint32_t(RowStride - 31)) : 0;
            const uint32_t* wptr = reinterpret_cast<const uint32_t*>(wp.data());
            uint32_t la0 = 0, la1 = 0, la2 = 0, la3 = 0;
            const int rem = has1 ? 2 : 1;
            u3_stream128_u4_rN<2, RowStride, true>(
                reinterpret_cast<const uint4*>(wptr), 128u, sx.data(), xoff, rem, la0, la1, la2, la3);
            uint32_t a0 = 0, a1 = 0;
            if (has1) {
                u3_stream128_u4_r2_lean<RowStride, true>(
                    reinterpret_cast<const uint4*>(wptr), 128u, sx.data(), xoff, a0, a1);
            } else {
                u3_stream128_u4_r2_lean<RowStride, false>(
                    reinterpret_cast<const uint4*>(wptr), 128u, sx.data(), xoff, a0, a1);
            }
            if (a0 != la0 || a1 != la1 || (!has1 && (la2 != 0 || la3 != 0 || a1 != 0))) {
                std::printf("STREAM_MISMATCH stride=%d has1=%d seed=%d got=(%u,%u) ref=(%u,%u)\n",
                            RowStride, int(has1), seed, a0, a1, la0, la1);
                fails++;
            }
            uint32_t w0 = r(), w1 = r(), w2 = r();
            uint32_t da0 = 0, da1 = 0, da2 = 0, da3 = 0;
            u3_dp12_u4_rN<2, RowStride, true>(w0, w1, w2, sx.data(), xoff, rem, da0, da1, da2, da3);
            uint32_t b0 = 0, b1 = 0;
            if (has1) {
                u3_dp12_u4_r2<RowStride, true>(w0, w1, w2, sx.data(), xoff, b0, b1);
            } else {
                u3_dp12_u4_r2<RowStride, false>(w0, w1, w2, sx.data(), xoff, b0, b1);
            }
            if (b0 != da0 || b1 != da1 || (!has1 && (da2 != 0 || da3 != 0 || b1 != 0))) {
                std::printf("DP12_MISMATCH stride=%d has1=%d seed=%d got=(%u,%u) ref=(%u,%u)\n",
                            RowStride, int(has1), seed, b0, b1, da0, da1);
                fails++;
            }
        }
    }
    return fails;
}

int main() {
    int fails = 0;
    fails += run_stride<260>();
    fails += run_stride<130>();
    if (fails == 0) std::printf("ORACLE_OK\n");
    return fails == 0 ? 0 : 1;
}
"""


def run_r2_oracle(src: str) -> List[Tuple[str, str]]:
    clean = strip_comments(src)
    leg_dp = extract_template_fn(clean, "u3_dp12_u4_rN")
    leg_st = extract_template_fn(clean, "u3_stream128_u4_rN")
    lean_dp = extract_template_fn(clean, "u3_dp12_u4_r2")
    lean_st = extract_template_fn(clean, "u3_stream128_u4_r2_lean")
    if not all([leg_dp, leg_st, lean_dp, lean_st]):
        return [("R2_EXTRACT_FAILED", "failed to extract legacy/lean U3 helpers")]
    code = (
        HOST_ORACLE_HARNESS
        .replace("__LEGACY_DP12__", sanitize_device_fn(leg_dp))
        .replace("__LEGACY_STREAM__", sanitize_device_fn(leg_st))
        .replace("__LEAN_DP12__", sanitize_device_fn(lean_dp))
        .replace("__LEAN_STREAM__", sanitize_device_fn(lean_st))
    )
    try:
        exe = compile_cached_cpp(code, "x21b_r2_oracle", sanitize=True)
    except RuntimeError as e:
        return [("R2_ORACLE_COMPILE_ERROR", str(e)[:1200])]
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    if r.returncode != 0 or "ORACLE_OK" not in r.stdout:
        return [("R2_ORACLE_MISMATCH", f"rc={r.returncode} out={r.stdout[-1000:]!r} err={r.stderr[:600]!r}")]
    return []


# =============================================================================
# R3 C++20 UBSan R == 16 128-slot dedup + dst_lo/dst_hi oracle
# =============================================================================

DEDUP_R16_ORACLE = r"""
#include <array>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

static inline void pack_dst(std::array<uint32_t, 4>& dst, uint64_t& dst_lo, uint64_t& dst_hi,
                            int cnt, int da) {
    if (cnt < 8) dst_lo |= uint64_t(da) << (cnt * 8);
    else if (cnt < 16) dst_hi |= uint64_t(da) << ((cnt - 8) * 8);
}

static inline void store_dst(const uint64_t& dst_lo, const uint64_t& dst_hi,
                             std::array<uint32_t, 4>& dst) {
    dst[0] = uint32_t(dst_lo);
    dst[1] = uint32_t(dst_lo >> 32);
    dst[2] = uint32_t(dst_hi);
    dst[3] = uint32_t(dst_hi >> 32);
}

static inline int decode_dst_byte(const std::array<uint32_t, 4>& dst, int off) {
    // Mirrors: pk.dst[off >> 2] >> ((off & 2) * 8)
    return int((dst[off >> 2] >> ((off & 2) * 8)) & 0xFFu);
}

static int run_case(const std::vector<int>& ids, bool print_first = false) {
    const int n = 16;
    // Reference: every routed slot that is the earliest slot of its expert within its token
    // must be written exactly once, regardless of cross-token dedup packing.
    std::vector<int> expected(n * 8, 0);
    for (int tok = 0; tok < n; ++tok) {
        for (int s = 0; s < 8; ++s) {
            const int eid = ids[size_t(tok * 8 + s)];
            if (eid < 0) continue;
            bool seen_earlier_slot = false;
            for (int q = 0; q < s; ++q) {
                if (ids[size_t(tok * 8 + q)] == eid) { seen_earlier_slot = true; break; }
            }
            if (!seen_earlier_slot) expected[size_t(tok * 8 + s)] = 1;
        }
    }

    std::vector<int> written(n * 8, 0);
    for (int a = 0; a < n * 8; ++a) {
        const int tok = a >> 3;
        const int slot = a & 7;
        const int eid = ids[size_t(a)];
        if (eid < 0) continue;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (ids[size_t(tok * 8 + s)] == eid) { first_in_tok = false; break; }
        }
        if (!first_in_tok) continue;
        bool earlier_owner = false;
        for (int idx = 0; idx < tok * 8; ++idx) {
            if (ids[size_t(idx)] == eid) { earlier_owner = true; break; }
        }
        if (earlier_owner) continue;

        uint64_t dst_lo = uint64_t(a), dst_hi = 0ULL;
        int cnt = 1;
        std::array<uint32_t, 4> dst_unused{};
        for (int tn = tok + 1; tn < n; ++tn) {
            for (int s = 0; s < 8; ++s) {
                if (ids[size_t(tn * 8 + s)] == eid) {
                    const int da = tn * 8 + s;
                    pack_dst(dst_unused, dst_lo, dst_hi, cnt, da);
                    ++cnt;
                    break;
                }
            }
        }
        if (cnt < 1 || cnt > 16) return 1;
        std::array<uint32_t, 4> dst{};
        store_dst(dst_lo, dst_hi, dst);
        // Decode exactly like kernel: off += 2, dst[off >> 2] >> ((off & 2) * 8), 2 bytes per chunk.
        for (int off = 0; off < cnt; off += 2) {
            const int m_sub = (cnt - off < 2) ? (cnt - off) : 2;
            const int d_sub = int(dst[size_t(off >> 2)] >> ((off & 2) * 8));
            for (int mi = 0; mi < m_sub; ++mi) {
                const int da = (d_sub >> (mi * 8)) & 0xFF;
                if (da < 0 || da >= n * 8) return 2;
                written[size_t(da)]++;
            }
        }
        if (print_first && tok == 0 && a == 0) {
            // Verify high half is populated for cnt > 8 cases when requested elsewhere.
        }
    }
    for (int i = 0; i < n * 8; ++i) {
        if (written[size_t(i)] != expected[size_t(i)]) {
            std::printf("WRITE_MISMATCH i=%d written=%d expected=%d\n",
                        i, written[size_t(i)], expected[size_t(i)]);
            return 3;
        }
    }
    return 0;
}

static int run_half_hi_case() {
    // Force cnt == 16 all the way to da == 127, ensuring dst_hi occupies dst[2]/dst[3]
    // and every offset 8..15 decodes without UB or truncation.
    std::vector<int> ids(128, 7);
    if (run_case(ids) != 0) return 1;
    // All distinct eids
    for (int i = 0; i < 128; ++i) ids[size_t(i)] = i;
    if (run_case(ids) != 0) return 2;
    // One expert per token (all 8 slots duplicate within token) -> cnt=1 per owner
    for (int tok = 0; tok < 16; ++tok) for (int s = 0; s < 8; ++s) ids[size_t(tok * 8 + s)] = tok;
    if (run_case(ids) != 0) return 3;
    // Negative ids and odd cnt patterns
    for (int i = 0; i < 128; ++i) ids[size_t(i)] = (i % 3 == 0) ? -1 : ((i * 5) % 17);
    if (run_case(ids) != 0) return 4;
    return 0;
}

int main() {
    if (run_half_hi_case() != 0) return 10;
    std::mt19937 r(0xC0FFEEu);
    for (int seed = 0; seed < 300; ++seed) {
        std::vector<int> ids(128);
        const int mode = seed % 5;
        for (int i = 0; i < 128; ++i) {
            if (mode == 0) ids[size_t(i)] = int(r() % 8) - 1;
            else if (mode == 1) ids[size_t(i)] = int(r() % 24);
            else if (mode == 2) ids[size_t(i)] = (r() % 4 == 0) ? -1 : int(r() % 5);
            else if (mode == 3) ids[size_t(i)] = (i % 7 == 0) ? 63 : int(r() % 3);
            else ids[size_t(i)] = int(r() % 64) - 2;
        }
        if (run_case(ids) != 0) {
            std::printf("SEED_FAILED seed=%d\n", seed);
            return 20;
        }
    }
    std::printf("DEDUP_R16_OK\n");
    return 0;
}
"""


# =============================================================================
# R4 canonical fixture + mutants
# =============================================================================

CLEAN_FIXTURE = r"""
template <int RowStride, bool HAS1>
__device__ __forceinline__ void u3_dp12_u4_r2(uint32_t w0, uint32_t w1, uint32_t w2,
                                              const uint32_t* __restrict__ sx, int xoff,
                                              uint32_t& a0, uint32_t& a1) {
    auto dp2 = [&](uint32_t ka, uint32_t kb, int off) {
        const uint32_t* p0 = sx + xoff + off;
        a0 = __dp4a(ka, p0[0], a0);
        a0 = __dp4a(kb, p0[1], a0);
        if constexpr (HAS1) {
            const uint32_t* p1 = p0 + RowStride;
            a1 = __dp4a(ka, p1[0], a1);
            a1 = __dp4a(kb, p1[1], a1);
        }
    };
    dp2(w0 & 0x07070707u, (w0 >> 3) & 0x07070707u, 0);
    dp2(((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u), (w1 >> 1) & 0x07070707u, 2);
    asm volatile("" ::: "memory");
    dp2((w1 >> 4) & 0x07070707u, ((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u), 4);
    dp2((w2 >> 2) & 0x07070707u, (w2 >> 5) & 0x07070707u, 6);
}

template <int RowStride, bool HAS1>
__device__ __forceinline__ void u3_stream128_u4_r2_lean(const uint4* __restrict__ wp, size_t stride,
                                                        const uint32_t* __restrict__ sx, int xoff,
                                                        uint32_t& a0, uint32_t& a1) {
    uint4 a = wp[0];
    const uint4 b = wp[stride];
    u3_dp12_u4_r2<RowStride, HAS1>(a.x, a.y, a.z, sx, xoff + 0, a0, a1);
    asm volatile("" ::: "memory");
    const uint32_t a0_w = a.w;
    a = wp[stride * 2u];
    u3_dp12_u4_r2<RowStride, HAS1>(a0_w, b.x, b.y, sx, xoff + 8, a0, a1);
    asm volatile("" ::: "memory");
    u3_dp12_u4_r2<RowStride, HAS1>(b.z, b.w, a.x, sx, xoff + 16, a0, a1);
    asm volatile("" ::: "memory");
    u3_dp12_u4_r2<RowStride, HAS1>(a.y, a.z, a.w, sx, xoff + 24, a0, a1);
}

__global__ void __launch_bounds__(256, 4)
imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel(const void* const* d_slots_layer,
                                              const int32_t* d_ids) {
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    constexpr int kHalfStride = 4 * 65;
    __shared__ union {
        int32_t s_ti[kMaxSlots];
        struct {
            uint32_t sx[kSubR * kHalfStride];
            uint32_t sxs[kSubR * 4];
        } work;
    } sm;
    __shared__ union {
        struct {
            uint64_t x_u32_addr;
            uint32_t cnt;
            uint32_t dst[(R <= 8) ? 2 : 4];
        } rt;
    } s_park;
    int a = int(blockIdx.y);
    int tok = a >> 3;
    int slot = a & 7;
    int eid = d_ids[a];
    if (eid < 0) return;
    bool first_in_tok = true;
    for (int s = 0; s < slot; ++s) if (d_ids[tok * 8 + s] == eid) first_in_tok = false;
    if (!first_in_tok) return;
    uint64_t dst_lo = uint64_t(a), dst_hi = 0ULL;
    int cnt = 1;
    for (int tn = tok + 1; tn < n; ++tn) {
        for (int s = 0; s < 8; ++s) {
            if (d_ids[tn * 8 + s] == eid) {
                const int da = tn * 8 + s;
                if (cnt < 8) dst_lo |= uint64_t(da) << (cnt * 8);
                else if (cnt < 16) dst_hi |= uint64_t(da) << ((cnt - 8) * 8);
                ++cnt;
                break;
            }
        }
    }
    if (tid == 0) {
        s_park.rt.cnt = uint32_t(cnt);
        s_park.rt.dst[0] = uint32_t(dst_lo);
        s_park.rt.dst[1] = uint32_t(dst_lo >> 32);
        if constexpr (R == 16) {
            s_park.rt.dst[2] = uint32_t(dst_hi);
            s_park.rt.dst[3] = uint32_t(dst_hi >> 32);
        }
    }
}

__global__ void __launch_bounds__(256, 4)
imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(const void* const* d_slots_layer,
                                                          const int32_t* d_ids) {
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    constexpr int kHalfStride = 4 * 65;
    __shared__ union {
        int32_t s_ti[kMaxSlots];
        struct {
            uint32_t sh[kSubR * 130];
            float s_wmax[8];
            uint32_t s_wsum[8];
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
    } s_park;
    int a = int(blockIdx.y);
    int tok = a >> 3;
    int slot = a & 7;
    int eid = d_ids[a];
    if (eid < 0) return;
    bool first_in_tok = true;
    for (int s = 0; s < slot; ++s) if (d_ids[tok * 8 + s] == eid) first_in_tok = false;
    if (!first_in_tok) return;
    uint64_t dst_lo = uint64_t(a), dst_hi = 0ULL;
    int cnt = 1;
    for (int tn = tok + 1; tn < n; ++tn) {
        for (int s = 0; s < 8; ++s) {
            if (d_ids[tn * 8 + s] == eid) {
                const int da = tn * 8 + s;
                if (cnt < 8) dst_lo |= uint64_t(da) << (cnt * 8);
                else if (cnt < 16) dst_hi |= uint64_t(da) << ((cnt - 8) * 8);
                ++cnt;
                break;
            }
        }
    }
    if (tid == 0) {
        s_park.rt.cnt = uint32_t(cnt);
        s_park.rt.dst[0] = uint32_t(dst_lo);
        s_park.rt.dst[1] = uint32_t(dst_lo >> 32);
        if constexpr (R == 16) {
            s_park.rt.dst[2] = uint32_t(dst_hi);
            s_park.rt.dst[3] = uint32_t(dst_hi >> 32);
        }
    }
    const volatile auto& pk = s_park.rt;
    const int tot_cnt = int(pk.cnt);
    const int sub = tid >> 7;
    const int l128 = tid & 127;
    const int r = l128 >> 1;
    const int k2 = l128 & 1;
#pragma unroll 1
    for (int off = 0; off < tot_cnt; off += kSubR) {
        const int m_sub = min(kSubR, tot_cnt - off);
        const uint32_t d_sub = pk.dst[off >> 2] >> ((off & 2) * 8);
#pragma unroll 1
        for (int mi = 0; mi < m_sub; ++mi) {
            const int dst_mi = int((d_sub >> (mi * 8)) & 0xFFu);
            sm.w.sh[mi * 130 + tid] = uint32_t(dst_mi);
        }
        __syncthreads();
        const int b64 = pk.bx * 2 + sub;
        const uint32_t m_inv = 0u;
        const uint16_t hh = uint16_t(m_inv & 0xffffu);
        const float wsc = hh;
        const float f0 = wsc, f1 = wsc;
        __syncthreads();
        float* rf = reinterpret_cast<float*>(sm.w.sh);
        if (k2 == 1) {
            rf[tid >> 1] = f0;
            if (m_sub >= 2) rf[128 + (tid >> 1)] = f1;
        }
        __syncthreads();
        if (k2 == 0) {
            const uint32_t d_sub_ep = pk.dst[off >> 2] >> ((off & 2) * 8);
            const int out_col = b64 * 64 + r;
            const int ne = pk.n_embd;
            float* out_r = reinterpret_cast<float*>(uintptr_t(pk.d_buf_addr));
            const int dst0 = int(d_sub_ep & 0xFFu);
            out_r[size_t(dst0) * size_t(ne) + size_t(out_col)] = (f0 + rf[tid >> 1]) * sm.w.hmax;
            if (m_sub >= 2) {
                const int dst1 = int((d_sub_ep >> 8) & 0xFFu);
                out_r[size_t(dst1) * size_t(ne) + size_t(out_col)] =
                    (f1 + rf[128 + (tid >> 1)]) * sm.w.hmax;
            }
        }
    }
}

bool imma_u4_moe_decode(const void* const* d_slots_layer, const int32_t* d_ids,
                        const void* xn, float* h_buf, float* d_buf) {
    const bool use_u3_dedup =
        imma_musa_moe_dedup_enabled() && (n >= 2 && n <= 16) &&
        ((info.n_embd & 127) == 0) && sh_out_aligned16;
    if (use_u3_dedup) {
        if (n == 2) {
            imma_launch_u3_moe_dedup_rN<2>(d_slots_layer, info, cx, ids_use, inline_route,
                do_inline_route, shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr,
                clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_h, sh_cl, sh_gs, sh_us, st);
        } else if (n <= 4) {
            imma_launch_u3_moe_dedup_rN<4>(d_slots_layer, info, cx, ids_use, inline_route,
                do_inline_route, shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr,
                clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_h, sh_cl, sh_gs, sh_us, st);
        } else if (n <= 8) {
            imma_launch_u3_moe_dedup_rN<8>(d_slots_layer, info, cx, ids_use, inline_route,
                do_inline_route, shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr,
                clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_h, sh_cl, sh_gs, sh_us, st);
        } else {
            imma_launch_u3_moe_dedup_rN<16>(d_slots_layer, info, cx, ids_use, inline_route,
                do_inline_route, shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr,
                clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_h, sh_cl, sh_gs, sh_us, st);
        }
        return true;
    }
    return false;
}
"""


def replace_nth(src: str, old: str, new: str, nth: int) -> str:
    pos = -1
    for _ in range(nth + 1):
        pos = src.find(old, pos + 1)
        if pos < 0:
            raise AssertionError(f"mutation target not found (nth={nth}): {old[:80]!r}")
    return src[:pos] + new + src[pos + len(old):]


def build_mutants() -> List[Tuple[str, str, str]]:
    base = CLEAN_FIXTURE
    ms: List[Tuple[str, str, str]] = []

    # M01: remove fence between dp2 #2 and #3 in u3_dp12_u4_r2
    m = base.replace('    asm volatile("" ::: "memory");\n    dp2(', '    dp2(', 1)
    ms.append(("M01_DP12_FENCE_REMOVED", m, "R1_DP12_FENCE_MISSING"))

    # M02: remove first fence in u3_stream128_u4_r2_lean
    m = base.replace('    asm volatile("" ::: "memory");\n    u3_dp12_u4_r2<RowStride, HAS1>(',
                     '    u3_dp12_u4_r2<RowStride, HAS1>(', 1)
    ms.append(("M02_LEAN_STREAM_FENCE_REMOVED", m, "R1_LEAN_STREAM_FENCE_MISSING"))

    # M03: inject for loop into u3_stream128_u4_r2_lean
    m = base.replace('    uint4 a = wp[0];',
                     '    for (int c = 0; c < 4; ++c) { }\n    uint4 a = wp[0];', 1)
    ms.append(("M03_LEAN_STREAM_C_LOOP", m, "R1_LEAN_STREAM_STRUCTURE_BAD"))

    # M04: hoist out_col before if (k2 == 0) in DOWN
    m = base.replace('        if (k2 == 0) {\n            const uint32_t d_sub_ep = pk.dst[off >> 2] >> ((off & 2) * 8);\n            const int out_col',
                     '        const int out_col_hoisted = 0;\n        const int out_col_unused = out_col_hoisted;\n        if (k2 == 0) {\n            const uint32_t d_sub_ep = pk.dst[off >> 2] >> ((off & 2) * 8);\n            const int out_col',
                     1)
    # use exact declaration name so audit catches prefix `const int out_col`
    m = base.replace('        if (k2 == 0) {\n            const uint32_t d_sub_ep',
                     '        const int out_col = 0;\n        if (k2 == 0) {\n            const uint32_t d_sub_ep', 1)
    ms.append(("M04_DOWN_HOIST_OUT_COL", m, "R1_DOWN_EPILOGUE_HOISTED"))

    # M05: hoist out_r before if (k2 == 0) in DOWN
    m = base.replace('        if (k2 == 0) {\n            const uint32_t d_sub_ep',
                     '        float* out_r = nullptr;\n        if (k2 == 0) {\n            const uint32_t d_sub_ep', 1)
    ms.append(("M05_DOWN_HOIST_OUT_R", m, "R1_DOWN_EPILOGUE_HOISTED"))

    # M06: remove #pragma unroll 1 before for (int mi...)
    m = base.replace('#pragma unroll 1\n        for (int mi = 0; mi < m_sub; ++mi) {',
                     'for (int mi = 0; mi < m_sub; ++mi) {', 1)
    ms.append(("M06_DOWN_MISSING_UNROLL1", m, "R1_DOWN_MISSING_UNROLL1"))

    # M07: GU missing R == 16 static_assert
    m = replace_nth(base, "R == 2 || R == 4 || R == 8 || R == 16", "R == 2 || R == 4 || R == 8", 0)
    ms.append(("M07_GU_MISSING_R16_STATIC", m, "R1_R16_STATIC_ASSERT_MISSING_GU"))

    # M08: DOWN missing R == 16 static_assert
    m = replace_nth(base, "R == 2 || R == 4 || R == 8 || R == 16", "R == 2 || R == 4 || R == 8", 1)
    ms.append(("M08_DOWN_MISSING_R16_STATIC", m, "R1_R16_STATIC_ASSERT_MISSING_DOWN"))

    # M09: GU dst array fixed [2] (R=16 overflow)
    m = base.replace("dst[(R <= 8) ? 2 : 4]", "dst[2]", 1)
    ms.append(("M09_GU_DST_FIXED2", m, "R1_DST_CONDITIONAL_SIZE_BAD_GU"))

    # M10: DOWN dst array fixed [2]
    m = replace_nth(base, "dst[(R <= 8) ? 2 : 4]", "dst[2]", 1)
    ms.append(("M10_DOWN_DST_FIXED2", m, "R1_DST_CONDITIONAL_SIZE_BAD_DOWN"))

    # M11: GU dst fixed [4] (bloats R<=8 SMEM + breaks conditional)
    m = base.replace("dst[(R <= 8) ? 2 : 4]", "dst[4]", 1)
    ms.append(("M11_GU_DST_FIXED4", m, "R1_DST_CONDITIONAL_SIZE_BAD_GU"))

    # M12: GU dst unpack guard removed (unsafe shift for cnt >= 8)
    old = "                if (cnt < 8) dst_lo |= uint64_t(da) << (cnt * 8);\n                else if (cnt < 16) dst_hi |= uint64_t(da) << ((cnt - 8) * 8);"
    m = base.replace(old, "                dst_lo |= uint64_t(da) << (cnt * 8);", 1)
    ms.append(("M12_GU_UNSAFE_DST_PACK", m, "R1_DST_PACK_GUARD_MISSING_GU"))

    # M13: DOWN dst unpack guard removed
    m = replace_nth(base, old, "                dst_lo |= uint64_t(da) << (cnt * 8);", 1)
    ms.append(("M13_DOWN_UNSAFE_DST_PACK", m, "R1_DST_PACK_GUARD_MISSING_DOWN"))

    # M14: use_u3_dedup still n <= 8
    m = base.replace("(n >= 2 && n <= 16)", "(n >= 2 && n <= 8)", 1)
    ms.append(("M14_DEDUP_RANGE_STILL_8", m, "R1_U3_DEDUP_RANGE_MISSING"))

    # M15: remove R=16 dispatch
    m = base.replace("            imma_launch_u3_moe_dedup_rN<16>(", "            // removed R16 dispatch\n            //(", 1)
    ms.append(("M15_R16_DISPATCH_REMOVED", m, "R1_U3_R16_DISPATCH_MISSING"))

    # M16: forbid __shfl in GU
    m = base.replace("    int eid = d_ids[a];\n    if (eid < 0) return;",
                     "    int eid = d_ids[a];\n    eid ^= __shfl_xor_sync(1u, eid, 1);\n    if (eid < 0) return;", 1)
    ms.append(("M16_GU_SHFL_INJECTED", m, "R1_GU_SHFL_FOUND"))

    # M17: SMEM bloat in GU (probe exceeds budget)
    m = base.replace("    __shared__ union {\n        int32_t s_ti[kMaxSlots];",
                     "    __shared__ uint32_t bloat[64];\n    __shared__ union {\n        int32_t s_ti[kMaxSlots];", 1)
    ms.append(("M17_GU_SMEM_BLOAT", m, "R1_SMEM_BUDGET_EXCEEDED_GU"))

    # M18: runtime rem in u3_dp12_u4_r2
    m = base.replace("if constexpr (HAS1) {", "if (rem) {", 1)
    ms.append(("M18_DP12_RUNTIME_REM", m, "R1_DP12_TEMPLATE_GUARD_MISSING"))

    return ms


class TestWaveX21bU3DedupVgpr64R16(unittest.TestCase):
    def _live(self) -> str:
        self.assertTrue(U4_HIP.exists(), f"missing {U4_HIP}")
        return strip_comments(U4_HIP.read_text(encoding="utf-8"))

    def _assert_no_errs(self, errs: List[Tuple[str, str]], label: str) -> None:
        if errs:
            self.fail(label + " failed:\n" + "\n".join(f"  [{r}] {m}" for r, m in errs[:40]))

    def test_r1_static_contract_fences_epilogue_r16_and_smem(self) -> None:
        errs = audit_r1(self._live())
        self._assert_no_errs(errs, "R1_STATIC_CONTRACT")

    def test_r2_live_lean_helpers_0ulp_ubsan_oracle(self) -> None:
        errs = run_r2_oracle(self._live())
        self._assert_no_errs(errs, "R2_UBSAN_0ULP_ORACLE")

    def test_r3_cpp20_ubsan_r16_128slot_dedup_pack_oracle(self) -> None:
        try:
            exe = compile_cached_cpp(DEDUP_R16_ORACLE, "x21b_r3_dedup", sanitize=True)
        except RuntimeError as e:
            self.fail(f"R3 oracle compile failed: {e}")
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0,
                         f"R3 UBSan dedup oracle rc={r.returncode}\nOUT:\n{r.stdout[-1500:]}\nERR:\n{r.stderr[-1500:]}")
        self.assertIn("DEDUP_R16_OK", r.stdout)

    def test_r4_adversarial_single_fault_mutants(self) -> None:
        clean_errs = audit_r1(CLEAN_FIXTURE)
        self.assertEqual(clean_errs, [], f"canonical fixture must be clean, got: {clean_errs}")
        killed: List[str] = []
        for name, mutated, expected in build_mutants():
            self.assertNotEqual(mutated, CLEAN_FIXTURE, f"mutant {name} did not change source")
            errs = audit_r1(mutated)
            ids = [r for r, _ in errs]
            self.assertIn(expected, ids,
                          f"Mutant {name} NOT killed by {expected}; got {ids}")
            killed.append(name)
        self.assertGreaterEqual(len(killed), 12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
