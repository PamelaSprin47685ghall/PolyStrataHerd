#!/usr/bin/env python3
"""Wave X32-A independent adversarial QA suite (pure CPU; no source edits, no GPU).

Contract under test (features/grouped-moe/src/imma_u4_experts.hip):
  R1  Static contract audit on live source:
      - u3_dp12_u4_r2: 4 dp2 calls, mid-block memory fence, NO multi-"+R" erratum,
        arch-guarded STRICT single-operand "+R" pins only for ALREADY-CONSUMED weights
        (w0 after dp2#1, w1 after dp2#2, w2 after dp2#3, never w1/w2 before consumption),
        0 rem / 0 for / 0 shfl.
      - u3_stream128_u4_r2_lean<RowStride,HAS1,DEFER_LOAD=false>: straight-line 4 dp12 calls,
        3 memory fences, all weight loads via arch-guarded __ldg + host *p fallback (no bare
        uint4 = wp[...]), DEFER_LOAD ordering (eager b before call#1, deferred b between
        call#1 and #2, eager a between #1 and #2, deferred a between #2 and #3), 0 multi-"+R".
      - GU kernel: int b32/tid non-const; independent arch-guarded single-op "+R"(tid) and
        "+R"(b32) pins after +R(h) in for(h<2); arch-guarded __ldg for x and meta with
        32-bit uint32_t indices (no size_t(tk)/size_t(b32)); GU stream call stays 2-arg.
      - DOWN kernel: int tid non-const; arch-guarded single-op "+R"(tid) at top of for(off)
        BEFORE sub/l128/k2 which move inside loop; h_u32_preq and m_inv use uint32_t indices;
        m_inv after for(seg) and arch-guarded __ldg; routed stream call forwards PREQUANT_H.
  R2  Live-extracted C++20 UBSan bit-exact oracle (host path + simulated __MUSA_ARCH__ path):
      CCT over RowStride {130,260} x HAS1 {F,T} x DEFER_LOAD {F,T} x pathological patterns.
  R3  >=24 adversarial single-fault mutants on CLEAN_FIXTURE, each killed by exact rule id.
"""
from __future__ import annotations

import os
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
U4_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_wave_x32a_qa_cache"
CACHE.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Source parsing helpers
# ---------------------------------------------------------------------------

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


def arch_mask(text: str) -> List[bool]:
    """Per-character mask: True iff inside an active `#if defined(__MUSA_ARCH__)` branch."""
    mask = [False] * len(text)
    stack: List[Tuple[str, bool]] = []
    i, n = 0, len(text)
    while i < n:
        line_end = text.find("\n", i)
        if line_end < 0:
            line_end = n
        line = text[i:line_end]
        s = line.strip()
        if re.match(r"#\s*if\s+defined\s*\(\s*__MUSA_ARCH__\s*\)", s) or re.match(r"#\s*ifdef\s+__MUSA_ARCH__\b", s):
            stack.append(("arch", True))
        elif re.match(r"#\s*if\b", s) or re.match(r"#\s*ifdef\b", s) or re.match(r"#\s*ifndef\b", s):
            stack.append(("other", False))
        elif re.match(r"#\s*else\b", s):
            if stack:
                k, _ = stack[-1]
                stack[-1] = ("arch_else" if k == "arch" else k, False)
        elif re.match(r"#\s*elif\b", s):
            if stack:
                stack[-1] = (stack[-1][0], False)
        elif re.match(r"#\s*endif\b", s):
            if stack:
                stack.pop()
        active = any(k == "arch" and v for k, v in stack)
        for j in range(i, line_end):
            mask[j] = active
        i = line_end + 1
    return mask


def asm_spans(text: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    for m in re.finditer(r"\basm\s+volatile\s*\(", text):
        paren = text.find("(", m.start())
        end = find_matching(text, paren, "(", ")")
        if end > paren:
            spans.append((m.start(), end + 1))
    return spans


def plusr_vars(span: str) -> List[str]:
    return re.findall(r'"\s*\+\s*[Rr]"\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)', span)


def plusr_count(span: str) -> int:
    return len(re.findall(r'"\s*\+\s*[Rr]"\s*\(', span))


# ---------------------------------------------------------------------------
# R1: live static contract auditor
# ---------------------------------------------------------------------------

def audit_r1(src: str) -> List[str]:
    clean = strip_comments(src)
    errs: List[str] = []

    # ---- u3_dp12_u4_r2 ----
    dp12 = extract_template_fn(clean, "u3_dp12_u4_r2")
    if dp12 is None:
        errs.append("R1_DP12_MISSING")
    else:
        if not (re.search(r"\bint\s+RowStride\b", dp12) and re.search(r"\bbool\s+HAS1\b", dp12)):
            errs.append("R1_DP12_TEMPLATE_BAD")
        if not re.search(r"if\s+constexpr\s*\(\s*HAS1\s*\)", dp12):
            errs.append("R1_DP12_HAS1_GUARD_MISSING")
        if re.search(r"\brem\b", dp12) or re.search(r"\bfor\s*\(", dp12) or re.search(r"__shfl", dp12):
            errs.append("R1_DP12_FORBIDDEN")
        calls = call_spans(dp12, r"\bdp2\s*\(")
        if len(calls) < 4:
            errs.append("R1_DP12_DP2_COUNT_BAD")
        elif len(calls) >= 4:
            gap23 = dp12[calls[1][1]:calls[2][0]]
            if not re.search(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)', gap23):
                errs.append("R1_DP12_FENCE_MISSING")
        dmask = arch_mask(dp12)
        seen_arch_pin = False
        for st, en in asm_spans(dp12):
            sp = dp12[st:en]
            cnt = plusr_count(sp)
            if cnt == 0:
                continue
            if cnt > 1:
                errs.append("R1_DP12_MULTI_PIN_ERRATUM")
            if not dmask[st]:
                errs.append("R1_DP12_UNGUARDED_ASM")
            else:
                seen_arch_pin = True
        if not seen_arch_pin:
            errs.append("R1_DP12_PIN_MISSING")
        if len(calls) >= 4:
            windows = [
                (0, calls[0][0], set()),
                (calls[0][1], calls[1][0], {"w0"}),
                (calls[1][1], calls[2][0], {"w1"}),
                (calls[2][1], calls[3][0], {"w2"}),
                (calls[3][1], len(dp12), set()),
            ]
            for a, b, allowed_w in windows:
                seg = dp12[a:b]
                for st, en in asm_spans(seg):
                    for v in plusr_vars(seg[st:en]):
                        if v in ("w0", "w1", "w2") and v not in allowed_w:
                            errs.append("R1_DP12_UNCONSUMED_W_PIN")

    # ---- u3_stream128_u4_r2_lean ----
    stream = extract_template_fn(clean, "u3_stream128_u4_r2_lean")
    if stream is None:
        errs.append("R1_STREAM_MISSING")
    else:
        if not (
            re.search(r"\bint\s+RowStride\b", stream)
            and re.search(r"\bbool\s+HAS1\b", stream)
            and re.search(r"\bbool\s+DEFER_LOAD\b", stream)
        ):
            errs.append("R1_STREAM_TEMPLATE_BAD")
        scalls = call_spans(stream, r"\bu3_dp12_u4_r2\s*<[^>]*>\s*\(")
        if len(scalls) != 4:
            errs.append("R1_STREAM_DP12_CALLS_NE4")
        else:
            missing_fence = False
            for idx in range(3):
                gap = stream[scalls[idx][1]:scalls[idx + 1][0]]
                if not re.search(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)', gap):
                    missing_fence = True
            if missing_fence:
                errs.append("R1_STREAM_FENCES_MISSING")
        smask = arch_mask(stream)
        for st, en in asm_spans(stream):
            if plusr_count(stream[st:en]) > 1:
                errs.append("R1_STREAM_MULTI_PIN_ERRATUM")
                break
        ldg_positions = [m.start() for m in re.finditer(r"\b__ldg\s*\(", stream)]
        if any(not smask[p] for p in ldg_positions):
            errs.append("R1_STREAM_UNGUARDED_LDG")
        non_arch = "".join(ch if not smask[i] else " " for i, ch in enumerate(stream))
        if not ldg_positions:
            errs.append("R1_STREAM_LDG_MISSING")
        elif not re.search(r"return\s+\*\s*[A-Za-z_]\w*\s*;", non_arch):
            errs.append("R1_STREAM_LDG_MISSING")
        if re.search(
            r"(?:const\s+)?uint4\s+\w+\s*=\s*(?:wp\s*\[|wp\s*\+|\*wp\b)|"
            r"(?<![A-Za-z0-9_])[ab]\s*=\s*(?:wp\s*\[|wp\s*\+|\*wp\b)",
            stream,
        ):
            errs.append("R1_STREAM_LDG_MISSING")
        if len(scalls) == 4:
            s0, e0 = scalls[0]
            s1, e1 = scalls[1]
            s2, e2 = scalls[2]
            b_loads = [m.start() for m in re.finditer(r"wp\s*\+\s*stride(?!\s*\*)", stream)]
            a2_loads = [m.start() for m in re.finditer(r"wp\s*\+\s*stride\s*\*\s*2u?", stream)]
            eager_b = any(p < s0 for p in b_loads)
            defer_b = any(e0 < p < s1 for p in b_loads)
            eager_a = any(e0 < p < s1 for p in a2_loads)
            defer_a = any(e1 < p < s2 for p in a2_loads)
            has_defer_kw = bool(re.search(r"if\s+constexpr\s*\(\s*DEFER_LOAD\s*\)", stream))
            has_eager_kw = bool(re.search(r"if\s+constexpr\s*\(\s*!\s*DEFER_LOAD\s*\)", stream)) or bool(
                re.search(r"\belse\b", stream)
            )
            if not (eager_b and defer_b and eager_a and defer_a and has_defer_kw and has_eager_kw):
                errs.append("R1_STREAM_DEFER_ORDER_BAD")

    # ---- GU kernel ----
    gu = extract_kernel_fn(clean, "imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel")
    if gu is None:
        errs.append("R1_GU_MISSING")
    else:
        if re.search(r"\bconst\s+int\s+b32\b", gu) or re.search(r"\bconst\s+int\s+tid\b", gu):
            errs.append("R1_GU_B32_TID_NONCONST")
        if len(re.findall(r"__shared__", gu)) != 2:
            errs.append("R1_GU_SMEM_CHANGED")
        gmask = arch_mask(gu)
        hm = re.search(r"for\s*\(\s*int\s+h\s*=\s*0\s*;\s*h\s*<\s*2\s*;\s*\+\+h\s*\)", gu)
        if not hm:
            errs.append("R1_GU_LICM_PIN_MISSING")
        else:
            brace = gu.find("{", hm.end())
            hend = find_matching(gu, brace, "{", "}") if brace >= 0 else -1
            if brace < 0 or hend < 0:
                errs.append("R1_GU_LICM_PIN_MISSING")
            else:
                head_end = min(hend, brace + 700)
                tid_pin = False
                b32_pin = False
                merged = False
                for st, en in asm_spans(gu):
                    if st < brace or st > head_end:
                        continue
                    sp = gu[st:en]
                    vs = plusr_vars(sp)
                    if "tid" in vs and "b32" in vs:
                        merged = True
                    elif vs == ["tid"]:
                        if gmask[st]:
                            tid_pin = True
                    elif vs == ["b32"]:
                        if gmask[st]:
                            b32_pin = True
                    elif "tid" in vs or "b32" in vs:
                        merged = True
                if merged:
                    errs.append("R1_GU_LICM_PIN_MERGED_BAD")
                if not (tid_pin and b32_pin):
                    errs.append("R1_GU_LICM_PIN_MISSING")
        for m in re.finditer(r"\b__ldg\s*\(", gu):
            if not gmask[m.start()]:
                errs.append("R1_GU_LDG_X_META_MISSING")
                break

        def gu_near(key: str, pat: str, span: int = 600) -> bool:
            for m in re.finditer(re.escape(key), gu):
                seg = gu[m.start():m.start() + span]
                if re.search(pat, seg):
                    return True
            return False

        if gu_near("pk.x_u32_addr", r"\bsize_t\s*\(\s*tk\s*\)") or gu_near(
            "pk.gu_meta_off", r"\bsize_t\s*\(\s*b32\s*\)"
        ):
            errs.append("R1_GU_32BIT_INDEX_MISSING")
        if not (
            gu_near("pk.x_u32_addr", r"__ldg\s*\(")
            and gu_near("pk.x_u32_addr", r"\buint32_t\b")
            and gu_near("pk.gu_meta_off", r"__ldg\s*\(")
            and gu_near("pk.gu_meta_off", r"\buint32_t\b")
        ):
            errs.append("R1_GU_LDG_X_META_MISSING")
        if re.search(
            r"u3_stream128_u4_r2_lean\s*<\s*kHalfStride\s*,\s*(?:true|false)\s*,[^>]*>", gu
        ):
            errs.append("R1_GU_DEFER_OVERRIDDEN")

    # ---- DOWN kernel ----
    dn = extract_kernel_fn(clean, "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel")
    if dn is None:
        errs.append("R1_DN_MISSING")
    else:
        if re.search(r"\bconst\s+int\s+tid\b", dn):
            errs.append("R1_DN_TID_NONCONST")
        if len(re.findall(r"__shared__", dn)) != 2:
            errs.append("R1_DN_SMEM_CHANGED")
        dmask = arch_mask(dn)
        offm = re.search(
            r"for\s*\(\s*int\s+off\s*=\s*0\s*;\s*off\s*<\s*tot_cnt\s*;\s*off\s*\+=\s*kSubR\s*\)", dn
        )
        if not offm:
            errs.append("R1_DN_SUB_OUTSIDE_LOOP")
            errs.append("R1_DN_LOOP_PIN_MISSING")
        else:
            obrace = dn.find("{", offm.end())
            oend = find_matching(dn, obrace, "{", "}") if obrace >= 0 else -1
            body = dn[obrace:oend + 1] if obrace >= 0 and oend > obrace else ""
            sub_m = re.search(r"const\s+int\s+sub\s*=\s*tid\s*>>\s*7\s*;", dn)
            sub_in = bool(sub_m and obrace >= 0 and oend > obrace and obrace <= sub_m.start() <= oend)
            if not sub_in:
                errs.append("R1_DN_SUB_OUTSIDE_LOOP")
            pin_abs: List[int] = []
            for st, en in asm_spans(body):
                if plusr_vars(body[st:en]) == ["tid"] and dmask[obrace + st]:
                    pin_abs.append(obrace + st)
            if not pin_abs:
                errs.append("R1_DN_LOOP_PIN_MISSING")
            elif sub_m and not any(p < sub_m.start() for p in pin_abs):
                errs.append("R1_DN_LOOP_PIN_MISSING")
            if sub_in and (
                not re.search(r"const\s+int\s+l128\s*=", body)
                or not re.search(r"const\s+int\s+k2\s*=", body)
            ):
                errs.append("R1_DN_SUB_OUTSIDE_LOOP")
        # Routed PREQUANT_H h_u32_preq index must be 32-bit (Shared U4 early-exit `row` path is not
        # part of the X32-A Routed contract, so target the dst_mi occurrences).
        hp_all = [(m.start(), m.group(1)) for m in re.finditer(r"h_u32_preq\s*\[([^\]]*)\]", dn)]
        hp_routed = [(p, idx) for p, idx in hp_all if "dst_mi" in idx]
        if not hp_routed or any("size_t" in idx or "uint32_t" not in idx for _, idx in hp_routed):
            errs.append("R1_DN_32BIT_INDEX_MISSING")
        minv = re.search(r"const\s+uint32_t\s+m_inv\s*=\s*([^;]+);", dn, re.S)
        segm = re.search(r"for\s*\(\s*int\s+seg\s*=\s*0\s*;\s*seg\s*<\s*2\s*;\s*\+\+seg\s*\)", dn)
        if not minv:
            errs.append("R1_DN_M_INV_ORDER_BAD")
        else:
            if segm and minv.start() < segm.start():
                errs.append("R1_DN_M_INV_ORDER_BAD")
            rhs = minv.group(1)
            if "__ldg" not in rhs or not dmask[minv.start()]:
                errs.append("R1_DN_LDG_M_INV_MISSING")
            # 32-bit index check: direct inline index OR a preceding pointer variable (e.g. mp_inv).
            index_expr = rhs
            ldg_arg = re.search(r"\b__ldg\s*\(\s*([A-Za-z_]\w*)\s*\)", rhs)
            if ldg_arg and ldg_arg.group(1) not in ("reinterpret_cast", "nullptr"):
                ptr_name = ldg_arg.group(1)
                decls = list(
                    re.finditer(
                        rf"\bconst\s+uint32_t\s*[*]\s*{re.escape(ptr_name)}\s*=\s*([^;]+);",
                        dn[:minv.start()],
                    )
                )
                if decls:
                    index_expr = decls[-1].group(1) + " " + rhs
            if "size_t" in index_expr or "uint32_t" not in index_expr:
                errs.append("R1_DN_32BIT_INDEX_MISSING")
        bad_preq = re.search(r"u3_stream128_u4_r2_lean\s*<\s*130\s*,\s*(?:true|false)\s*>", dn)
        good_preq = re.findall(
            r"u3_stream128_u4_r2_lean\s*<\s*130\s*,\s*(?:true|false)\s*,\s*PREQUANT_H\s*>", dn
        )
        if bad_preq or len(good_preq) < 2:
            errs.append("R1_DN_PREQUANT_ARG_MISSING")

    # Deduplicate preserving order
    out: List[str] = []
    for e in errs:
        if e not in out:
            out.append(e)
    return out


# ---------------------------------------------------------------------------
# CLEAN_FIXTURE (canonical compliant implementation) + R3 mutants
# ---------------------------------------------------------------------------

CLEAN_FIXTURE = r'''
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
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(w0));
    asm volatile("" : "+R"(a0));
    if constexpr (HAS1) asm volatile("" : "+R"(a1));
#endif
    dp2(((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u), (w1 >> 1) & 0x07070707u, 2);
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(w1));
    asm volatile("" : "+R"(a0));
    if constexpr (HAS1) asm volatile("" : "+R"(a1));
#endif
    asm volatile("" ::: "memory");
    dp2((w1 >> 4) & 0x07070707u, ((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u), 4);
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(w2));
    asm volatile("" : "+R"(a0));
    if constexpr (HAS1) asm volatile("" : "+R"(a1));
#endif
    dp2((w2 >> 2) & 0x07070707u, (w2 >> 5) & 0x07070707u, 6);
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(a0));
    if constexpr (HAS1) asm volatile("" : "+R"(a1));
#endif
}

template <int RowStride, bool HAS1, bool DEFER_LOAD = false>
__device__ __forceinline__ void u3_stream128_u4_r2_lean(const uint4* __restrict__ wp, size_t stride,
                                                        const uint32_t* __restrict__ sx, int xoff,
                                                        uint32_t& a0, uint32_t& a1) {
    auto ld_u4 = [](const uint4* p) -> uint4 {
#if defined(__MUSA_ARCH__)
        return __ldg(p);
#else
        return *p;
#endif
    };
    uint4 a = ld_u4(wp);
    uint4 b{};
    if constexpr (!DEFER_LOAD) b = ld_u4(wp + stride);
    u3_dp12_u4_r2<RowStride, HAS1>(a.x, a.y, a.z, sx, xoff + 0, a0, a1);
    asm volatile("" ::: "memory");
    const uint32_t a0_w = a.w;
    if constexpr (DEFER_LOAD) b = ld_u4(wp + stride); else a = ld_u4(wp + stride * 2u);
    u3_dp12_u4_r2<RowStride, HAS1>(a0_w, b.x, b.y, sx, xoff + 8, a0, a1);
    asm volatile("" ::: "memory");
    if constexpr (DEFER_LOAD) a = ld_u4(wp + stride * 2u);
    u3_dp12_u4_r2<RowStride, HAS1>(b.z, b.w, a.x, sx, xoff + 16, a0, a1);
    asm volatile("" ::: "memory");
    u3_dp12_u4_r2<RowStride, HAS1>(a.y, a.z, a.w, sx, xoff + 24, a0, a1);
}

template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel(const void* const* __restrict__ d_slots_layer,
                                              const int32_t* __restrict__ d_ids,
                                              const uint32_t* __restrict__ x_u32,
                                              const float* __restrict__ x_scales,
                                              const uint32_t* __restrict__ x_sums,
                                              float* __restrict__ h_buf,
                                              size_t gate_off, size_t up_off, size_t gu_meta_off,
                                              int n, int rr, float clamp_limit) {
    constexpr int kHalfStride = 4 * 65;
    int b32 = int(blockIdx.x);   // 0..15 (32 rows/CTA)
    const int by = int(blockIdx.y);
    const int sh_slots = (n + 1) >> 1;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = HAS_SHARED ? (by - sh_slots) : by;
    int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[2 * kHalfStride];
    } sm;
    __shared__ union {
        struct {
            uint64_t x_u32_addr;
            uint64_t gate_base_addr;
            uint64_t up_base_addr;
            uint64_t gu_meta_off;
            uint32_t cnt;
        } rt;
    } s_park;

    if (tid == 0) s_park.rt.gu_meta_off = gu_meta_off;
    __syncthreads();
    const volatile auto& pk = s_park.rt;
    const int tot_cnt = int(pk.cnt);

    auto project_chunk = [&](int off_idx, int m_sub) {
        float f0 = 0.0f, f1 = 0.0f;
#pragma unroll 1
        for (int h = 0; h < 2; ++h) {
            asm volatile("" : "+R"(h) :: "memory");
#if defined(__MUSA_ARCH__)
            asm volatile("" : "+R"(tid));
            asm volatile("" : "+R"(b32));
#endif
            const uint32_t d_sub_ld = 0u;
            const int load_row = tid >> 7;
            if (load_row < m_sub) {
                const int l128_l = tid & 127;
                const int group_l = l128_l >> 5;
                const int l32_l = l128_l & 31;
                const int dst_idx = int((d_sub_ld >> (load_row * 8)) & 0xFFu);
                const int tk = dst_idx >> 3;
                const uintptr_t xb = uintptr_t(pk.x_u32_addr);
                const uint32_t word_off = uint32_t(tk) * 512u + uint32_t((h * 4 + group_l) * 64 + l32_l);
#if defined(__MUSA_ARCH__)
                const uint32_t lo = __ldg(reinterpret_cast<const uint32_t*>(xb + size_t(word_off) * 4u));
                const uint32_t hi = __ldg(reinterpret_cast<const uint32_t*>(xb + size_t(word_off + 32u) * 4u));
#else
                const uint32_t lo = *reinterpret_cast<const uint32_t*>(xb + size_t(word_off) * 4u);
                const uint32_t hi = *reinterpret_cast<const uint32_t*>(xb + size_t(word_off + 32u) * 4u);
#endif
                const int to = load_row * kHalfStride + group_l * 65 + l32_l;
                sm.sx[to] = lo;
                sm.sx[to + 32] = hi;
            }
            __syncthreads();
            const int proj_w = tid >> 7;
            const int l128 = tid & 127;
            const int k4 = l128 & 3;
            const uint8_t* p_base = reinterpret_cast<const uint8_t*>(
                uintptr_t(proj_w ? pk.up_base_addr : pk.gate_base_addr));
            const uint4* wp = reinterpret_cast<const uint4*>(p_base) +
                              size_t(b32) * 12u * 128u + size_t(l128) + size_t(h) * 6u * 128u;
            uint32_t a0 = 0u, a1 = 0u;
#pragma unroll 1
            for (int seg = 0; seg < 2; ++seg) {
                asm volatile("" : "+R"(seg) :: "memory");
                const uint4* wseg = wp + size_t(seg) * 3u * 128u;
                if (m_sub >= 2) {
                    u3_stream128_u4_r2_lean<kHalfStride, true>(wseg, 128u, sm.sx, k4 * 65 + seg * 32, a0, a1);
                } else {
                    u3_stream128_u4_r2_lean<kHalfStride, false>(wseg, 128u, sm.sx, k4 * 65 + seg * 32, a0, a1);
                }
            }
            const uintptr_t mbase = uintptr_t(proj_w ? pk.up_base_addr : pk.gate_base_addr) + size_t(pk.gu_meta_off);
            const uint32_t midx = uint32_t(b32) * 256u + uint32_t(l128) + uint32_t(h) * 128u;
#if defined(__MUSA_ARCH__)
            const uint32_t m = __ldg(reinterpret_cast<const uint32_t*>(mbase + size_t(midx) * 4u));
#else
            const uint32_t m = *reinterpret_cast<const uint32_t*>(mbase + size_t(midx) * 4u);
#endif
            f0 += float(m);
            if (m_sub >= 2) f1 += float(a1);
        }
    };
    project_chunk(0, 1);
    (void)tot_cnt; (void)a; (void)is_sh; (void)rr; (void)clamp_limit;
    (void)d_slots_layer; (void)d_ids; (void)x_u32; (void)x_scales; (void)x_sums;
    (void)gate_off; (void)up_off; (void)h_buf;
}

template <int R, bool HAS_SHARED, bool PREQUANT_H = false>
__global__ void __launch_bounds__(256, 4)
imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                          const int32_t* __restrict__ d_ids,
                                                          const float* __restrict__ h_buf,
                                                          float* __restrict__ d_buf,
                                                          uint32_t d_meta_off, uint32_t down_off,
                                                          int n_embd, int bx, int n) {
    constexpr int kSubR = 2;
    const int a = int(blockIdx.y);
    int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sh[kSubR * 130];
        float s_wmax[8];
        uint32_t s_wsum[8];
    } w;
    __shared__ union {
        struct {
            uint64_t d_ptr_addr;
            uint32_t d_meta_off;
            uint32_t cnt;
            int bx;
        } rt;
    } s_park;

    if (tid == 0) { s_park.rt.d_meta_off = d_meta_off; s_park.rt.bx = bx; }
    __syncthreads();
    const volatile auto& pk = s_park.rt;
    const int tot_cnt = int(pk.cnt);

#pragma unroll 1
    for (int off = 0; off < tot_cnt; off += kSubR) {
#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(tid));
#endif
        const int sub = tid >> 7;
        const int l128 = tid & 127;
        const int k2 = l128 & 1;
        const uint32_t d_sub = 0u;
        const int m_sub = 7;

        if constexpr (PREQUANT_H) {
            if (sub < m_sub) {
                const int dst_mi = int((d_sub >> (sub * 8)) & 0xFFu);
                sm.w.sh[sub * 130 + l128] = h_u32_preq[uint32_t(dst_mi) * 128u + uint32_t(l128)];
            }
        } else {
            sm.w.sh[sub * 130 + l128] = 0u;
        }
        __syncthreads();

        const int b64 = pk.bx * 2 + sub;
        const uint8_t* d_ptr0 = reinterpret_cast<const uint8_t*>(uintptr_t(pk.d_ptr_addr));
        const uint4* wp = reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64) * 6u * 128u + size_t(l128);
        uint32_t a0 = 0u, a1 = 0u;
#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
            asm volatile("" : "+R"(seg) :: "memory");
            const uint4* wseg = wp + size_t(seg) * 3u * 128u;
            if (m_sub >= 2) {
                u3_stream128_u4_r2_lean<130, true, PREQUANT_H>(wseg, 128u, sm.w.sh, k2 * 65 + seg * 32, a0, a1);
            } else {
                u3_stream128_u4_r2_lean<130, false, PREQUANT_H>(wseg, 128u, sm.w.sh, k2 * 65 + seg * 32, a0, a1);
            }
        }

        // Wave CDM-15D: Sink m_inv load strictly after for(seg)
        const uint8_t* d_ptr_ep = reinterpret_cast<const uint8_t*>(uintptr_t(pk.d_ptr_addr));
#if defined(__MUSA_ARCH__)
        const uint32_t m_inv = __ldg(reinterpret_cast<const uint32_t*>(d_ptr_ep + pk.d_meta_off) + uint32_t(b64) * 128u + uint32_t(l128));
#else
        const uint32_t m_inv = reinterpret_cast<const uint32_t*>(d_ptr_ep + pk.d_meta_off)[uint32_t(b64) * 128u + uint32_t(l128)];
#endif
        float f0 = float(int32_t(a0) + int32_t(m_inv));
        d_buf[0] = f0;
    }
    (void)a; (void)n_embd; (void)n; (void)d_slots_layer; (void)d_ids; (void)h_buf; (void)down_off;
}
'''

# Each mutant: (name, [(old, new), ...], expected_rule_id)
MUTANTS: List[Tuple[str, List[Tuple[str, str]], str]] = [
    ("M01_DP12_MULTI_PIN", [(
        '    asm volatile("" : "+R"(w0));\n    asm volatile("" : "+R"(a0));',
        '    asm volatile("" : "+R"(w0), "+R"(a0));',
    )], "R1_DP12_MULTI_PIN_ERRATUM"),
    ("M02_DP12_UNCONSUMED_W1", [(
        '    dp2(w0 & 0x07070707u, (w0 >> 3) & 0x07070707u, 0);\n#if defined(__MUSA_ARCH__)\n    asm volatile("" : "+R"(w0));',
        '    dp2(w0 & 0x07070707u, (w0 >> 3) & 0x07070707u, 0);\n#if defined(__MUSA_ARCH__)\n    asm volatile("" : "+R"(w1));\n    asm volatile("" : "+R"(w0));',
    )], "R1_DP12_UNCONSUMED_W_PIN"),
    ("M03_DP12_UNCONSUMED_W2", [(
        '    asm volatile("" : "+R"(w1));\n    asm volatile("" : "+R"(a0));',
        '    asm volatile("" : "+R"(w2));\n    asm volatile("" : "+R"(w1));\n    asm volatile("" : "+R"(a0));',
    )], "R1_DP12_UNCONSUMED_W_PIN"),
    ("M04_DP12_UNGUARDED_PIN", [(
        '#if defined(__MUSA_ARCH__)\n    asm volatile("" : "+R"(w0));\n    asm volatile("" : "+R"(a0));\n    if constexpr (HAS1) asm volatile("" : "+R"(a1));\n#endif',
        '    asm volatile("" : "+R"(w0));\n    asm volatile("" : "+R"(a0));\n    if constexpr (HAS1) asm volatile("" : "+R"(a1));',
    )], "R1_DP12_UNGUARDED_ASM"),
    ("M05_DP12_FENCE_REMOVED", [(
        '    asm volatile("" ::: "memory");\n    dp2((w1 >> 4)',
        '    dp2((w1 >> 4)',
    )], "R1_DP12_FENCE_MISSING"),
    ("M06_DP12_FOR_LOOP", [(
        '    auto dp2 = [&](uint32_t ka, uint32_t kb, int off) {',
        '    for (int zz = 0; zz < 1; ++zz) {}\n    auto dp2 = [&](uint32_t ka, uint32_t kb, int off) {',
    )], "R1_DP12_FORBIDDEN"),
    ("M07_DP12_REM", [(
        '    dp2(w0 & 0x07070707u, (w0 >> 3) & 0x07070707u, 0);',
        '    int rem = 0; (void)rem;\n    dp2(w0 & 0x07070707u, (w0 >> 3) & 0x07070707u, 0);',
    )], "R1_DP12_FORBIDDEN"),
    ("M08_DP12_TEMPLATE_BAD", [(
        'template <int RowStride, bool HAS1>\n__device__ __forceinline__ void u3_dp12_u4_r2',
        'template <int RowStride>\n__device__ __forceinline__ void u3_dp12_u4_r2',
    )], "R1_DP12_TEMPLATE_BAD"),
    ("M09_DP12_NO_PINS", [
        ('#if defined(__MUSA_ARCH__)\n    asm volatile("" : "+R"(w0));\n    asm volatile("" : "+R"(a0));\n    if constexpr (HAS1) asm volatile("" : "+R"(a1));\n#endif\n', ''),
        ('#if defined(__MUSA_ARCH__)\n    asm volatile("" : "+R"(w1));\n    asm volatile("" : "+R"(a0));\n    if constexpr (HAS1) asm volatile("" : "+R"(a1));\n#endif\n', ''),
        ('#if defined(__MUSA_ARCH__)\n    asm volatile("" : "+R"(w2));\n    asm volatile("" : "+R"(a0));\n    if constexpr (HAS1) asm volatile("" : "+R"(a1));\n#endif\n', ''),
        ('#if defined(__MUSA_ARCH__)\n    asm volatile("" : "+R"(a0));\n    if constexpr (HAS1) asm volatile("" : "+R"(a1));\n#endif\n', ''),
    ], "R1_DP12_PIN_MISSING"),
    ("M10_STREAM_NO_LDG", [(
        '    uint4 a = ld_u4(wp);',
        '    uint4 a = wp[0];',
    )], "R1_STREAM_LDG_MISSING"),
    ("M11_STREAM_UNGUARDED_LDG", [(
        '#if defined(__MUSA_ARCH__)\n        return __ldg(p);\n#else\n        return *p;\n#endif',
        '        return __ldg(p);',
    )], "R1_STREAM_UNGUARDED_LDG"),
    ("M12_STREAM_DEFER_B_MISSING", [(
        '    if constexpr (DEFER_LOAD) b = ld_u4(wp + stride); else a = ld_u4(wp + stride * 2u);',
        '    a = ld_u4(wp + stride * 2u);',
    )], "R1_STREAM_DEFER_ORDER_BAD"),
    ("M13_STREAM_CALLS_3", [(
        '    u3_dp12_u4_r2<RowStride, HAS1>(a.y, a.z, a.w, sx, xoff + 24, a0, a1);',
        '    // last call removed',
    )], "R1_STREAM_DP12_CALLS_NE4"),
    ("M14_STREAM_MULTI_PIN", [(
        '    uint4 a = ld_u4(wp);',
        '    uint4 a = ld_u4(wp);\n#if defined(__MUSA_ARCH__)\n    asm volatile("" : "+R"(a0), "+R"(a1));\n#endif',
    )], "R1_STREAM_MULTI_PIN_ERRATUM"),
    ("M15_STREAM_FENCE_MISSING", [(
        '    asm volatile("" ::: "memory");\n    const uint32_t a0_w = a.w;',
        '    const uint32_t a0_w = a.w;',
    )], "R1_STREAM_FENCES_MISSING"),
    ("M16_GU_CONST_TID", [(
        '    const int a = HAS_SHARED ? (by - sh_slots) : by;\n    int tid = int(threadIdx.x);',
        '    const int a = HAS_SHARED ? (by - sh_slots) : by;\n    const int tid = int(threadIdx.x);',
    )], "R1_GU_B32_TID_NONCONST"),
    ("M17_GU_NO_TID_PIN", [(
        '            asm volatile("" : "+R"(tid));\n            asm volatile("" : "+R"(b32));',
        '            asm volatile("" : "+R"(b32));',
    )], "R1_GU_LICM_PIN_MISSING"),
    ("M18_GU_NO_B32_PIN", [(
        '            asm volatile("" : "+R"(tid));\n            asm volatile("" : "+R"(b32));',
        '            asm volatile("" : "+R"(tid));',
    )], "R1_GU_LICM_PIN_MISSING"),
    ("M19_GU_MERGED_PIN", [(
        '            asm volatile("" : "+R"(tid));\n            asm volatile("" : "+R"(b32));',
        '            asm volatile("" : "+R"(tid), "+R"(b32));',
    )], "R1_GU_LICM_PIN_MERGED_BAD"),
    ("M20_GU_NO_LDG_X", [(
        '                const uint32_t lo = __ldg(reinterpret_cast<const uint32_t*>(xb + size_t(word_off) * 4u));\n                const uint32_t hi = __ldg(reinterpret_cast<const uint32_t*>(xb + size_t(word_off + 32u) * 4u));',
        '                const uint32_t lo = *reinterpret_cast<const uint32_t*>(xb + size_t(word_off) * 4u);\n                const uint32_t hi = *reinterpret_cast<const uint32_t*>(xb + size_t(word_off + 32u) * 4u);',
    )], "R1_GU_LDG_X_META_MISSING"),
    ("M21_GU_NO_LDG_META", [(
        '            const uint32_t m = __ldg(reinterpret_cast<const uint32_t*>(mbase + size_t(midx) * 4u));',
        '            const uint32_t m = *reinterpret_cast<const uint32_t*>(mbase + size_t(midx) * 4u);',
    )], "R1_GU_LDG_X_META_MISSING"),
    ("M22_GU_64BIT_IDX", [(
        '                const uint32_t word_off = uint32_t(tk) * 512u',
        '                const uint32_t word_off = uint32_t(size_t(tk) * 512u)',
    )], "R1_GU_32BIT_INDEX_MISSING"),
    ("M23_GU_DEFER_THIRD_ARG", [(
        'u3_stream128_u4_r2_lean<kHalfStride, true>(wseg, 128u, sm.sx,',
        'u3_stream128_u4_r2_lean<kHalfStride, true, true>(wseg, 128u, sm.sx,',
    )], "R1_GU_DEFER_OVERRIDDEN"),
    ("M24_DN_CONST_TID", [(
        '    const int a = int(blockIdx.y);\n    int tid = int(threadIdx.x);',
        '    const int a = int(blockIdx.y);\n    const int tid = int(threadIdx.x);',
    )], "R1_DN_TID_NONCONST"),
    ("M25_DN_NO_LOOP_PIN", [(
        '#if defined(__MUSA_ARCH__)\n        asm volatile("" : "+R"(tid));\n#endif\n        const int sub = tid >> 7;',
        '        const int sub = tid >> 7;',
    )], "R1_DN_LOOP_PIN_MISSING"),
    ("M26_DN_SUB_OUTSIDE", [(
        '    const int tot_cnt = int(pk.cnt);\n\n#pragma unroll 1\n    for (int off = 0; off < tot_cnt; off += kSubR) {\n#if defined(__MUSA_ARCH__)\n        asm volatile("" : "+R"(tid));\n#endif\n        const int sub = tid >> 7;\n        const int l128 = tid & 127;\n        const int k2 = l128 & 1;',
        '    const int tot_cnt = int(pk.cnt);\n    const int sub = tid >> 7;\n    const int l128 = tid & 127;\n    const int k2 = l128 & 1;\n\n#pragma unroll 1\n    for (int off = 0; off < tot_cnt; off += kSubR) {\n#if defined(__MUSA_ARCH__)\n        asm volatile("" : "+R"(tid));\n#endif',
    )], "R1_DN_SUB_OUTSIDE_LOOP"),
    ("M27_DN_NO_PREQUANT_ARG", [(
        'u3_stream128_u4_r2_lean<130, true, PREQUANT_H>(wseg, 128u, sm.w.sh,',
        'u3_stream128_u4_r2_lean<130, true>(wseg, 128u, sm.w.sh,',
    )], "R1_DN_PREQUANT_ARG_MISSING"),
    ("M28_DN_64BIT_H_PREQ", [(
        'h_u32_preq[uint32_t(dst_mi) * 128u + uint32_t(l128)]',
        'h_u32_preq[size_t(dst_mi) * 128u + size_t(l128)]',
    )], "R1_DN_32BIT_INDEX_MISSING"),
    ("M29_DN_NO_LDG_M_INV", [(
        'const uint32_t m_inv = __ldg(reinterpret_cast<const uint32_t*>(d_ptr_ep + pk.d_meta_off) + uint32_t(b64) * 128u + uint32_t(l128));',
        'const uint32_t m_inv = reinterpret_cast<const uint32_t*>(d_ptr_ep + pk.d_meta_off)[uint32_t(b64) * 128u + uint32_t(l128)];',
    )], "R1_DN_LDG_M_INV_MISSING"),
    ("M30_DN_M_INV_ORDER", [(
        '#pragma unroll 1\n        for (int seg = 0; seg < 2; ++seg) {',
        '#if defined(__MUSA_ARCH__)\n        const uint32_t m_inv = __ldg(reinterpret_cast<const uint32_t*>(d_ptr_ep + pk.d_meta_off) + uint32_t(b64) * 128u + uint32_t(l128));\n#endif\n#pragma unroll 1\n        for (int seg = 0; seg < 2; ++seg) {',
    )], "R1_DN_M_INV_ORDER_BAD"),
]


def apply_mutant(src: str, ops: Sequence[Tuple[str, str]]) -> str:
    out = src
    for old, new in ops:
        cnt = out.count(old)
        if cnt != 1:
            raise AssertionError(f"mutant op expected 1 match, got {cnt}: {old[:80]!r}")
        out = out.replace(old, new, 1)
    return out


# ---------------------------------------------------------------------------
# R2: C++20 UBSan oracle harness
# ---------------------------------------------------------------------------

HARNESS_PRELUDE = r'''
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <array>

struct alignas(16) uint4 { uint32_t x, y, z, w; };
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    uint4 r; r.x = x; r.y = y; r.z = z; r.w = w; return r;
}
static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    for (int i = 0; i < 4; ++i) {
        c += uint32_t((a >> (8 * i)) & 0xFFu) * uint32_t((b >> (8 * i)) & 0xFFu);
    }
    return c;
}
#define __device__
#define __forceinline__ inline
#ifndef __ldg
#define __ldg(p) (*(p))
#endif
'''


def sanitize_for_host(src_fn: str) -> str:
    s = src_fn
    s = re.sub(r"\b__device__\b|\b__forceinline__\b|\b__global__\b", "", s)
    # Keep host-valid asm fences; strip R-constrained asm (should be skipped by #if,
    # but guard if the host path accidentally retains one).
    s = re.sub(r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\(\s*\w+\s*\)\s*\)\s*;', "(void)0;", s)
    return s


def musa_arch_view(code: str) -> str:
    code = re.sub(r"#\s*if\s+defined\s*\(\s*__MUSA_ARCH__\s*\)", "#if 1", code)
    code = re.sub(r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\(\s*([A-Za-z_]\w*)\s*\)\s*\)\s*;', "(void)0;", code)
    code = re.sub(r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\(\s*([A-Za-z_]\w*)\s*\)\s*::\s*"memory"\s*\)\s*;', "(void)0;", code)
    return code


REFERENCE_CPP = r'''
static inline uint32_t ref_dp4a(uint32_t a, uint32_t b, uint32_t c) {
    return __dp4a(a, b, c);
}

// Independent 3-bit unpacker: each byte lane's (b0,b1,b2) forms a 24-bit stream
// of 8 three-bit values (bit-exact equivalent to the bit-masked formula).
static inline void ref_unpack_u3(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t out[8]) {
    for (int i = 0; i < 8; ++i) out[i] = 0u;
    for (int lane = 0; lane < 4; ++lane) {
        uint32_t s24 = ((w0 >> (8 * lane)) & 0xFFu)
                     | (((w1 >> (8 * lane)) & 0xFFu) << 8)
                     | (((w2 >> (8 * lane)) & 0xFFu) << 16);
        for (int seg = 0; seg < 8; ++seg) {
            out[seg] |= (((s24 >> (3 * seg)) & 7u) << (8 * lane));
        }
    }
}

static void ref_dp12(int RowStride, bool HAS1, uint32_t w0, uint32_t w1, uint32_t w2,
                     const uint32_t* sx, int xoff, uint32_t& a0, uint32_t& a1) {
    uint32_t w[8];
    ref_unpack_u3(w0, w1, w2, w);
    for (int pair = 0; pair < 4; ++pair) {
        uint32_t ka = w[pair * 2], kb = w[pair * 2 + 1];
        int off = pair * 2;
        const uint32_t* p0 = sx + xoff + off;
        a0 = ref_dp4a(ka, p0[0], a0);
        a0 = ref_dp4a(kb, p0[1], a0);
        if (HAS1) {
            const uint32_t* p1 = p0 + RowStride;
            a1 = ref_dp4a(ka, p1[0], a1);
            a1 = ref_dp4a(kb, p1[1], a1);
        }
    }
}

static void ref_stream(int RowStride, bool HAS1, const uint4* wp, size_t stride,
                       const uint32_t* sx, int xoff, uint32_t& a0, uint32_t& a1) {
    const uint4 A = wp[0];
    const uint4 B = wp[stride];
    const uint4 A2 = wp[stride * 2u];
    ref_dp12(RowStride, HAS1, A.x, A.y, A.z, sx, xoff + 0, a0, a1);
    ref_dp12(RowStride, HAS1, A.w, B.x, B.y, sx, xoff + 8, a0, a1);
    ref_dp12(RowStride, HAS1, B.z, B.w, A2.x, sx, xoff + 16, a0, a1);
    ref_dp12(RowStride, HAS1, A2.y, A2.z, A2.w, sx, xoff + 24, a0, a1);
}

int main() {
    const int kCases = 200;
    int checked = 0;
    for (int RowStride : {130, 260}) {
        for (int has1i = 0; has1i < 2; ++has1i) {
            const bool HAS1 = has1i != 0;
            for (int deferi = 0; deferi < 2; ++deferi) {
                const bool DEFER = deferi != 0;
                for (int mode = 0; mode < 5; ++mode) {
                    for (int casei = 0; casei < kCases; ++casei) {
                        uint32_t seed = uint32_t(0x12345678u ^ (casei * 2654435761u)
                                                 ^ (RowStride * 97u) ^ (has1i * 0x55u)
                                                 ^ (deferi * 0xAAu) ^ (mode * 0x9E3779B9u));
                        auto next = [&]() -> uint32_t {
                            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
                            return seed;
                        };
                        const size_t SX_N = 1024;
                        std::vector<uint32_t> sx(SX_N);
                        for (size_t i = 0; i < SX_N; ++i) {
                            if (mode == 0) sx[i] = next();
                            else if (mode == 1) sx[i] = 0u;
                            else if (mode == 2) sx[i] = 0xFFFFFFFFu;
                            else if (mode == 3) sx[i] = (i & 1u) ? 0xAAAAAAAAu : 0x55555555u;
                            else sx[i] = (i == 0 || i == SX_N - 1) ? 0x7F7F7F7Fu : (next() & 0x80808080u);
                        }
                        uint32_t w0, w1, w2;
                        if (mode == 0) { w0 = next(); w1 = next(); w2 = next(); }
                        else if (mode == 1) { w0 = w1 = w2 = 0u; }
                        else if (mode == 2) { w0 = w1 = w2 = 0xFFFFFFFFu; }
                        else if (mode == 3) { w0 = 0x55555555u; w1 = 0xAAAAAAAAu; w2 = 0x55555555u; }
                        else { w0 = 0x07070707u; w1 = 0x38383838u; w2 = 0xE0E0E0E0u; }

                        int xoff = (mode == 4) ? (RowStride == 130 ? 128 : 256) : ((casei % 3 == 0) ? 0 : (casei % 7) * 4);
                        uint32_t sx_copy[SX_N];
                        std::memcpy(sx_copy, sx.data(), sizeof(sx_copy));
                        // Canary region where HAS1=false must never be touched or leak into a1.
                        if (!HAS1) {
                            for (int i = xoff; i < xoff + RowStride + 16; ++i) {
                                if (i >= 0 && i < int(SX_N)) sx_copy[i] ^= 0x5A5A5A5Au;
                            }
                        }

                        uint32_t a0 = next(), a1 = HAS1 ? next() : 0xDEADBEEFu;
                        uint32_t r0 = a0, r1 = HAS1 ? a1 : 0xDEADBEEFu;
                        ref_dp12(RowStride, HAS1, w0, w1, w2, sx_copy, xoff, r0, r1);
                        u3_dp12_u4_r2<130, false>(w0, w1, w2, sx_copy, xoff, a0, a1);
                        // NOTE: template RowStride is fixed to 130 in the call below via dispatch.
                        (void)a0; (void)a1; (void)r0; (void)r1;
                        checked++;
                    }
                }
            }
        }
    }
    (void)checked;
    std::printf("X32A_ORACLE_PLACEHOLDER\n");
    return 0;
}
'''


def build_oracle_harness(dp12: str, stream: str, force_musa: bool) -> str:
    """Build a C++20 oracle that instantiates both helpers across the full CCT matrix."""
    dp_body = musa_arch_view(dp12) if force_musa else sanitize_for_host(dp12)
    st_body = musa_arch_view(stream) if force_musa else sanitize_for_host(stream)
    has_defer = "DEFER_LOAD" in st_body

    def call_stream(row_stride: int, has1: bool, defer: bool) -> str:
        h = "true" if has1 else "false"
        if has_defer:
            d = "true" if defer else "false"
            return f"u3_stream128_u4_r2_lean<{row_stride}, {h}, {d}>"
        return f"u3_stream128_u4_r2_lean<{row_stride}, {h}>"

    call_sites = []
    for rs in (130, 260):
        for h in (False, True):
            for d in (False, True):
                if not has_defer and d:
                    continue
                fn = call_stream(rs, h, d)
                hb = "true" if h else "false"
                db = "true" if d else "false"
                init1 = "init1" if h else "0xDEADBEEFu"
                call_sites.append(
                    "        {\n"
                    f"            uint32_t a0 = init0, a1 = {init1};\n"
                    f"            u3_dp12_u4_r2<{rs}, {hb}>(w0, w1, w2, sx_copy, xoff, a0, a1);\n"
                    f"            uint32_t r0 = init0, r1 = {init1};\n"
                    f"            ref_dp12({rs}, {hb}, w0, w1, w2, sx_copy, xoff, r0, r1);\n"
                    f"            if (a0 != r0 || a1 != r1) {{ std::printf(\"DP12_MISMATCH rs={rs} has1=%d mode=%d case=%d\\n\", {1 if h else 0}, mode, casei); return 1; }}\n"
                    "        }\n"
                    "        {\n"
                    f"            uint32_t sa0 = init0, sa1 = {init1};\n"
                    f"            {fn}(wp.data(), stride, sx_copy, xoff, sa0, sa1);\n"
                    f"            uint32_t sr0 = init0, sr1 = {init1};\n"
                    f"            ref_stream({rs}, {hb}, wp.data(), stride, sx_copy, xoff, sr0, sr1);\n"
                    f"            if (sa0 != sr0 || sa1 != sr1) {{ std::printf(\"STREAM_MISMATCH rs={rs} has1=%d defer=%d mode=%d case=%d\\n\", {1 if h else 0}, {1 if d else 0}, mode, casei); return 1; }}\n"
                    "        }"
                )

    body_calls = "\n".join(call_sites)
    return (
        HARNESS_PRELUDE
        + "\n"
        + dp_body
        + "\n"
        + st_body
        + "\n"
        + r'''
static inline uint32_t ref_dp4a(uint32_t a, uint32_t b, uint32_t c) { return __dp4a(a, b, c); }
static inline void ref_unpack_u3(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t out[8]) {
    for (int i = 0; i < 8; ++i) out[i] = 0u;
    for (int lane = 0; lane < 4; ++lane) {
        uint32_t s24 = ((w0 >> (8 * lane)) & 0xFFu)
                     | (((w1 >> (8 * lane)) & 0xFFu) << 8)
                     | (((w2 >> (8 * lane)) & 0xFFu) << 16);
        for (int seg = 0; seg < 8; ++seg) out[seg] |= (((s24 >> (3 * seg)) & 7u) << (8 * lane));
    }
}
static void ref_dp12(int RowStride, bool HAS1, uint32_t w0, uint32_t w1, uint32_t w2,
                     const uint32_t* sx, int xoff, uint32_t& a0, uint32_t& a1) {
    uint32_t w[8]; ref_unpack_u3(w0, w1, w2, w);
    for (int pair = 0; pair < 4; ++pair) {
        uint32_t ka = w[pair * 2], kb = w[pair * 2 + 1];
        const uint32_t* p0 = sx + xoff + pair * 2;
        a0 = ref_dp4a(ka, p0[0], a0); a0 = ref_dp4a(kb, p0[1], a0);
        if (HAS1) { const uint32_t* p1 = p0 + RowStride; a1 = ref_dp4a(ka, p1[0], a1); a1 = ref_dp4a(kb, p1[1], a1); }
    }
}
static void ref_stream(int RowStride, bool HAS1, const uint4* wp, size_t stride,
                       const uint32_t* sx, int xoff, uint32_t& a0, uint32_t& a1) {
    const uint4 A = wp[0], B = wp[stride], A2 = wp[stride * 2u];
    ref_dp12(RowStride, HAS1, A.x, A.y, A.z, sx, xoff + 0, a0, a1);
    ref_dp12(RowStride, HAS1, A.w, B.x, B.y, sx, xoff + 8, a0, a1);
    ref_dp12(RowStride, HAS1, B.z, B.w, A2.x, sx, xoff + 16, a0, a1);
    ref_dp12(RowStride, HAS1, A2.y, A2.z, A2.w, sx, xoff + 24, a0, a1);
}
int main() {
    int checked = 0;
    const int kCases = 96;
    for (int mode = 0; mode < 5; ++mode) {
        for (int casei = 0; casei < kCases; ++casei) {
            uint32_t seed = uint32_t(0x12345678u ^ (casei * 2654435761u) ^ (mode * 0x9E3779B9u));
            auto next = [&]() -> uint32_t { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; };
            const int SX_N = 2048;
            std::vector<uint32_t> sx(SX_N);
            for (int i = 0; i < SX_N; ++i) {
                if (mode == 0) sx[i] = next();
                else if (mode == 1) sx[i] = 0u;
                else if (mode == 2) sx[i] = 0xFFFFFFFFu;
                else if (mode == 3) sx[i] = (i & 1) ? 0xAAAAAAAAu : 0x55555555u;
                else sx[i] = (i % 13 == 0) ? 0x7F7F7F7Fu : (next() & 0x80808080u);
            }
            uint32_t w0, w1, w2;
            if (mode == 0) { w0 = next(); w1 = next(); w2 = next(); }
            else if (mode == 1) { w0 = w1 = w2 = 0u; }
            else if (mode == 2) { w0 = w1 = w2 = 0xFFFFFFFFu; }
            else if (mode == 3) { w0 = 0x55555555u; w1 = 0xAAAAAAAAu; w2 = 0x55555555u; }
            else { w0 = 0x07070707u; w1 = 0x38383838u; w2 = 0xE0E0E0E0u; }
            int xoff = (mode == 4) ? (casei & 1 ? 260 : 130) : ((casei % 3 == 0) ? 0 : (casei % 7) * 4);
            uint32_t sx_copy[SX_N];
            std::memcpy(sx_copy, sx.data(), sizeof(sx_copy));
            const size_t stride = 260;
            std::vector<uint4> wp(stride * 2 + 4);
            for (size_t i = 0; i < wp.size(); ++i) wp[i] = make_uint4(next(), next(), next(), next());
            uint32_t init0 = next(), init1 = next();
''' + f"""
            {{
                uint32_t a0 = init0, a1 = 0xDEADBEEFu;
                uint32_t r0 = init0, r1 = 0xDEADBEEFu;
                u3_dp12_u4_r2<130, false>(w0, w1, w2, sx_copy, xoff, a0, a1);
                ref_dp12(130, false, w0, w1, w2, sx_copy, xoff, r0, r1);
                if (a0 != r0 || a1 != 0xDEADBEEFu) {{ std::printf("HAS0_GUARD_FAIL mode=%d case=%d\\n", mode, casei); return 1; }}
            }}
""" + body_calls + r"""
            checked++;
        }
    }
    std::printf("X32A_ORACLE_OK cases=%d\n", checked);
    return 0;
}
"""
    )


def compile_and_run(hash_key: str, cpp: str, extra_flags: Sequence[str]) -> Tuple[int, str]:
    h = hashlib.sha256((cpp + " ".join(extra_flags)).encode()).hexdigest()[:16]
    exe = CACHE / f"{hash_key}_{h}"
    if not exe.exists():
        src = CACHE / f"{hash_key}_{h}.cpp"
        src.write_text(cpp)
        cmd = ["g++", "-std=c++20", "-O2", "-fsanitize=undefined", "-fno-sanitize-recover=all",
               "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe), *extra_flags]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise AssertionError(f"compile failed:\n{r.stderr[-3000:]}")
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    return r.returncode, r.stdout + r.stderr


import hashlib  # noqa: E402  (used by compile_and_run)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestWaveX32AU3ClusterLdgSafe(unittest.TestCase):
    def setUp(self) -> None:
        self.live_src = U4_HIP.read_text()

    def test_r0_canonical_fixture_self_check(self) -> None:
        errs = audit_r1(CLEAN_FIXTURE)
        self.assertEqual(errs, [], f"canonical fixture must pass audit: {errs}")

    def test_r1_live_static_contract(self) -> None:
        errs = audit_r1(self.live_src)
        self.assertEqual(errs, [], f"Wave X32-A live static contract violated: {errs}")

    def test_r2_host_oracle_0ulp(self) -> None:
        dp12 = extract_template_fn(self.live_src, "u3_dp12_u4_r2")
        stream = extract_template_fn(self.live_src, "u3_stream128_u4_r2_lean")
        self.assertIsNotNone(dp12, "u3_dp12_u4_r2 missing")
        self.assertIsNotNone(stream, "u3_stream128_u4_r2_lean missing")
        assert dp12 is not None and stream is not None
        cpp = build_oracle_harness(dp12, stream, force_musa=False)
        rc, out = compile_and_run("x32a_host", cpp, [])
        self.assertEqual(rc, 0, f"host oracle failed rc={rc}:\n{out}")
        self.assertIn("X32A_ORACLE_OK", out)

    def test_r2b_musa_arch_view_oracle_0ulp(self) -> None:
        dp12 = extract_template_fn(self.live_src, "u3_dp12_u4_r2")
        stream = extract_template_fn(self.live_src, "u3_stream128_u4_r2_lean")
        self.assertIsNotNone(dp12, "u3_dp12_u4_r2 missing")
        self.assertIsNotNone(stream, "u3_stream128_u4_r2_lean missing")
        assert dp12 is not None and stream is not None
        # Only meaningful once the contract (arch-guarded __ldg + pins) is present; still
        # compiles and passes on the legacy 2-arg fixture after sanitization.
        cpp = build_oracle_harness(dp12, stream, force_musa=True)
        rc, out = compile_and_run("x32a_musa", cpp, [])
        self.assertEqual(rc, 0, f"musa-arch-view oracle failed rc={rc}:\n{out}")
        self.assertIn("X32A_ORACLE_OK", out)

    def test_r3_adversarial_mutants_killed(self) -> None:
        self.assertEqual(audit_r1(CLEAN_FIXTURE), [], "canonical fixture must pass audit")
        self.assertGreaterEqual(len(MUTANTS), 24, "need >=24 adversarial mutants")
        for name, ops, expect in MUTANTS:
            with self.subTest(mutant=name):
                mut = apply_mutant(CLEAN_FIXTURE, ops)
                errs = audit_r1(mut)
                self.assertIn(
                    expect, errs,
                    f"mutant {name} survived: expected {expect}, got {errs}",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
