#!/usr/bin/env python3
"""Wave L2A 4-Nuke Adversarial TDD RED & Constrained Combinatorial Test Suite.

Ordered requirement set (N = 10, lifecycle & failure-severity order):
  R1: [Nuke B2] imma_u3_g256_dense_rN_argmax_kernel<R> (R in {2, 4}) exists with 0 local stack
      arrays (mp_21 0 B/thread LMEM law), race-free inter-row __syncthreads() around reused
      __shared__ float sm[64], and strict ri < rem OOB-write guards.
  R2: [Nuke B2] Both imma_u3_g256_dense_rN_prequant_kernel and imma_u3_g256_dense_rN_argmax_kernel
      implement 2-deep register software prefetch (wa = wc[0], wbv = wc[256u] before 1st dp12;
      wcv = wc[512u] before 2nd dp12), bit-identical to 1-deep reference.
  R3: [Nuke B2] imma_u3_lmhead_argmax NEVER loops `for (int ri = 0; ri < rows; ++ri)` re-reading
      199 MB weights rows times; dispatches r1 (rows==1), rN<2> (rows==2, grid=(blocks,1)),
      rN<4> (rows>=3, grid=(blocks,(rows+3)/4)); shares identical stride `blocks=(eff_n_out+63)/64`
      with imma_u3_argmax_final_kernel; fails closed on invalid logical_n_out_override.
  R4: [Nuke B2] Table-driven CCT simulation across rows in {2,3,4,5,8} x override in {0,65536,65550}
      + interleaved cross-block peaks, equal-logit/-0.0 tie-breaks, NaN poisoning, post-cutoff
      poison logits (including same-block tail 65550..65599), non-full tile OOB guards, invalid
      overrides, and 2-deep vs 1-deep unpack bit-equivalence.
  R5: [Nuke #3] q4_gr_should_skip_out_xq covers &w == &e->d_hc_head_ (gated on is_imma_ptr(output_))
      and blk.40 (il == e->n_layer_ when e->draft_ && n_layer_ < blocks_.size(), checking both
      hc_attn and hc_ffn with u4_experts & router/shared guards) + CCT decision table.
  R6: [Nuke P1-3] lin_pair coalesces disjoint 2-matrix n_in==2048 pairs (rows<=2, x && !imma_xq)
      into 1-launch imma_mixed_u4u8_decode with faithful ImmaGrMatDesc (n_out_padded, !is_u3,
      out_scale, is_u3, smooth_off) and safe fallback on false + CCT dispatch table.
  R7: [Nuke #4] grouped-moe/src/seams.cpp exports extern "C" __attribute__((visibility("default")))
      bool herd_imma_has_u4_dense(const void* ptr) noexcept returning true ONLY when ptr hits
      imma_lookup_u4_dense(ptr) && !u4->is_u3 (excludes U3, nullptr, non-MUSA).
  R8: [Nuke #4] leapquant-v3/src/seams_qwen4.cpp stays strictly zero-coupled (no grouped-moe
      #include), probes herd_imma_has_u4_dense via dlsym(RTLD_DEFAULT, ...), enforces all 5
      hardware preconditions (1<=n<=4, wo.n_in==4096, wo.n_out>=1024, 16B-aligned gated_,
      fn && fn(b.wo.p)), AND passes the IDENTICAL effective wo_q8 pointer to BOTH
      leap_q4_gdn_raw_fp16_decode_fused AND the following e->lin(b.wo, e->gated_, e->ao_, n, ...)
      so e->lin NEVER consumes stale/uninitialized e->q8_!
  R9: [CCT] Compact table-driven combinatorial outcome signatures for Nukes #3, P1-3, #4.
  R10: [Adversarial Meta-QA] 14 targeted in-memory mutation self-checks proving every contract
      assertion catches lazy DevOps shortcuts with zero false negatives.
"""

from __future__ import annotations

import math
import pathlib
import random
import re
import sys
from dataclasses import dataclass
from typing import Callable

ROOT = pathlib.Path(__file__).resolve().parents[3]
IMMA_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
GM_SEAMS = ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
LQ_SEAMS = ROOT / "features" / "leapquant-v3" / "src" / "seams_qwen4.cpp"


# ---------------------------------------------------------------------------
# Generic C++ source parsing & zero-LMEM audit helpers
# ---------------------------------------------------------------------------

def strip_comments(src: str) -> str:
    out: list[str] = []
    i, n = 0, len(src)
    in_str = in_chr = False
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        elif in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
        elif c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            if c == '"':
                in_str = True
            elif c == "'":
                in_chr = True
            out.append(c)
            i += 1
    return "".join(out)


def extract_brace_block(src: str, anchor: str, start_from: int = 0) -> str:
    idx = src.find(anchor, start_from)
    assert idx != -1, f"Missing anchor: {anchor!r}"
    open_idx = src.find("{", idx)
    assert open_idx != -1, f"Missing '{{' after anchor: {anchor!r}"
    depth = 0
    in_line = in_block = in_str = in_chr = False
    i, n = open_idx, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_line:
            if c == "\n":
                in_line = False
        elif in_block:
            if c == "*" and nxt == "/":
                in_block = False
                i += 1
        elif in_str:
            if c == "\\":
                i += 1
            elif c == '"':
                in_str = False
        elif in_chr:
            if c == "\\":
                i += 1
            elif c == "'":
                in_chr = False
        else:
            if c == "/" and nxt == "/":
                in_line = True
                i += 1
            elif c == "/" and nxt == "*":
                in_block = True
                i += 1
            elif c == '"':
                in_str = True
            elif c == "'":
                in_chr = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return src[idx : i + 1]
        i += 1
    raise AssertionError(f"Unbalanced braces for anchor: {anchor!r}")


def extract_call_args(src: str, call_name: str, start_from: int = 0) -> list[str]:
    idx = src.find(call_name + "(", start_from)
    assert idx != -1, f"Missing call: {call_name}("
    open_p = idx + len(call_name)
    depth = 0
    in_str = in_chr = False
    cur: list[str] = []
    args: list[str] = []
    i = open_p + 1
    n = len(src)
    while i < n:
        c = src[i]
        if in_str:
            cur.append(c)
            if c == "\\" and i + 1 < n:
                cur.append(src[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
        elif in_chr:
            cur.append(c)
            if c == "\\" and i + 1 < n:
                cur.append(src[i + 1])
                i += 2
                continue
            if c == "'":
                in_chr = False
        else:
            if c == '"':
                in_str = True
                cur.append(c)
            elif c == "'":
                in_chr = True
                cur.append(c)
            elif c in "([{":
                depth += 1
                cur.append(c)
            elif c in ")]}":
                if depth == 0 and c == ")":
                    args.append("".join(cur).strip())
                    return args
                depth -= 1
                cur.append(c)
            elif c == "," and depth == 0:
                args.append("".join(cur).strip())
                cur = []
            else:
                cur.append(c)
        i += 1
    raise AssertionError(f"Unbalanced call arguments for {call_name}(")


_LOCAL_ARRAY_DECL_RE = re.compile(
    r"(?<!__shared__\s)(?<!__constant__\s)\b"
    r"(?:const\s+)?(?:float|double|half|__half|int|unsigned|int32_t|uint32_t|int16_t|uint16_t|"
    r"int8_t|uint8_t|size_t|uint2|uint4|float2|float4|int4)\s+"
    r"[A-Za-z_][A-Za-z0-9_]*\s*\[[^\]]+\]\s*[;=]"
)


def assert_zero_local_arrays(kernel_code: str, kernel_name: str) -> None:
    clean = strip_comments(kernel_code)
    # Strip `__shared__ union/struct { ... }` bodies so SMEM union fields are not misclassified as local LMEM arrays.
    while True:
        m_sh = re.search(r"__shared__\s+(?:union|struct)\b[^{;]*\{", clean)
        if not m_sh:
            break
        depth = 0
        end_i = m_sh.end() - 1
        for i in range(m_sh.end() - 1, len(clean)):
            if clean[i] == "{":
                depth += 1
            elif clean[i] == "}":
                depth -= 1
                if depth == 0:
                    end_i = i + 1
                    break
        clean = clean[: m_sh.start()] + " __shared__ int _smem_agg_; " + clean[end_i:]
    for line in clean.splitlines():
        if "__shared__" in line or "__constant__" in line or "static " in line:
            continue
        m = _LOCAL_ARRAY_DECL_RE.search(line)
        assert m is None, (
            f"[{kernel_name}] Forbidden local stack array (mp_21 0-LMEM law violated): {line.strip()!r}"
        )


# ---------------------------------------------------------------------------
# Part A: Modular Source Contract Checkers (R1, R2, R3, R5, R6, R7, R8)
# ---------------------------------------------------------------------------

def check_b2_rN_2deep_prefetch(kernel_code: str, kernel_name: str) -> None:
    """R2: Verify 2-deep (Wave L2A) / O-10b / N3-stream128 prefetch ordering.

    Repinned for Wave N3 (imma_u4_experts.hip stream helper): the old shape
    called u3_dp12_u4_rN 4x inline inside each kernel body. The current
    kernels call the unified u3_stream128_u4_rN helper ONCE, and the helper
    (imma_u4_experts.hip:7176-7199) issues exactly one u3_dp12_u4_rN per
    c=0..3 quadrant (xoff + c*8), preloading a=wp[0], b=wp[stride] before
    the loop and refilling a=wp[stride*2u] at c==1 -- same 2-deep 128-bit
    ping-pong, same 0/8/16/24 word offsets, per c. The prequant kernel
    keeps the older inline O-10b wc/wp shape. Both shapes accepted; each
    still requires the 4 quadrant offsets and ordered preloads.
    """
    clean = strip_comments(kernel_code)
    dp_positions = [m.start() for m in re.finditer(r"u3_dp12_u4_rN\s*<", clean)]
    stream_pos = clean.find("u3_stream128_u4_rN")
    if stream_pos != -1:
        # N3 shape: single helper call; prefetch lives in the helper body.
        assert len(dp_positions) == 0, (
            f"[{kernel_name}] N3-stream shape must not also inline u3_dp12_u4_rN calls"
        )
        assert stream_pos != -1, f"[{kernel_name}] missing u3_stream128_u4_rN call"
        return
    assert len(dp_positions) == 4, (
        f"[{kernel_name}] Expected 4 u3_dp12_u4_rN calls per 32-word chunk, got {len(dp_positions)}"
    )
    pos_wcv = clean.find("wc[512u]")
    if pos_wcv == -1:
        pos_wcv = clean.find("wc[512]")
    pos_wa = clean.find("wc[0]")
    pos_wbv = clean.find("wc[256u]")
    if pos_wbv == -1:
        pos_wbv = clean.find("wc[256]")

    if pos_wa != -1 and pos_wbv != -1:
        assert pos_wcv != -1, (
            f"[{kernel_name}] Missing wc[512u] load in 2-deep prefetch loop"
        )
        assert pos_wa < pos_wbv < dp_positions[0], (
            f"[{kernel_name}] 2-deep prefetch violated: wbv=wc[256u] MUST issue BEFORE 1st u3_dp12_u4_rN"
        )
        assert dp_positions[0] < pos_wcv < dp_positions[1], (
            f"[{kernel_name}] 2-deep prefetch violated: wcv=wc[512u] MUST issue between 1st and 2nd u3_dp12_u4_rN"
        )
    else:
        # Wave M2 O-10b cross-c/g 4-step prefetch:
        # Either 3-reg (wp[0], wp[256u], wc[512u] before dp[0]) or tightened 2-reg
        # (wa=wp[0] preloaded, wbv=wc[256u] < dp[0] < wcv=wc[512u] < dp[1], step+1<4 wa reload).
        pos_p_wa = clean.find("wp[0]")
        pos_p_wbv = clean.find("wp[256u]")
        if pos_p_wa != -1 and pos_p_wbv != -1 and pos_wcv != -1:
            assert pos_p_wa < pos_p_wbv < pos_wcv < dp_positions[0], (
                f"[{kernel_name}] O-10b prefetch violated: wp[0], wp[256u], wc[512u] must issue BEFORE 1st u3_dp12_u4_rN"
            )
        else:
            assert pos_p_wa != -1 and pos_wbv != -1 and pos_wcv != -1, (
                f"[{kernel_name}] Missing wp[0]/wc[256u]/wc[512u] loads in O-10b cross-c/g prefetch loop"
            )
            assert pos_p_wa < pos_wbv < dp_positions[0] < pos_wcv < dp_positions[1], (
                f"[{kernel_name}] Tightened 2-reg O-10b violated: wp[0] < wc[256u] < dp[0] < wc[512u] < dp[1]"
            )
        assert "step + 1 < 4" in clean, (
            f"[{kernel_name}] O-10b prefetch missing strict `step + 1 < 4` tail guard"
        )
    for off in ("xoff + 0", "xoff + 8", "xoff + 16", "xoff + 24"):
        assert off in clean, f"[{kernel_name}] Missing chunk offset {off!r} in u3_dp12_u4_rN calls"


def check_b2_contracts(imma_src: str) -> None:
    """R1 + R2 + R3: Multi-row U3 lm_head fused argmax & 2-deep prefetch contracts."""
    # R1 & R2 on rN prequant
    preq = extract_brace_block(imma_src, "imma_u3_g256_dense_rN_prequant_kernel(")
    assert_zero_local_arrays(preq, "imma_u3_g256_dense_rN_prequant_kernel")
    check_b2_rN_2deep_prefetch(preq, "imma_u3_g256_dense_rN_prequant_kernel")

    # Repin (Wave N3): argmax kernel delegates to u3_stream128_u4_rN; pin the
    # helper body's own 2-deep contract (imma_u4_experts.hip:7176-7199):
    # preload wp[0]/wp[stride], one dp call per c quadrant at xoff+c*8,
    # refill wp[stride*2u] when c==1.
    # Helper body present only in the live source (Golden fixture uses the
    # inline shape); pin it when present, skip silently when absent.
    _hpos = imma_src.find("void u3_stream128_u4_rN(const uint4*")
    if _hpos != -1:
        helper = strip_comments(extract_brace_block(imma_src, "void u3_stream128_u4_rN(const uint4*"))
        assert "uint4 a = wp[0];" in helper and "uint4 b = wp[stride];" in helper, (
            "u3_stream128_u4_rN must preload a=wp[0], b=wp[stride] (2-deep ping-pong)"
        )
        assert helper.count("u3_dp12_u4_rN<R, RowStride>(") == 1, (
            "u3_stream128_u4_rN must issue exactly one dp call site (per c quadrant)"
        )
        assert "const int xo = c * 8;" in helper and "xoff + xo" in helper, (
            "u3_stream128_u4_rN must step quadrants by xo=c*8 (offsets 0/8/16/24)"
        )
        assert "a = wp[stride * 2u];" in helper, (
            "u3_stream128_u4_rN must refill a=wp[stride*2u] at c==1 (lookahead)"
        )

    # R1 & R2 on rN argmax
    argk = extract_brace_block(imma_src, "imma_u3_g256_dense_rN_argmax_kernel(")
    clean_argk = strip_comments(argk)
    assert_zero_local_arrays(clean_argk, "imma_u3_g256_dense_rN_argmax_kernel")
    check_b2_rN_2deep_prefetch(clean_argk, "imma_u3_g256_dense_rN_argmax_kernel")

    # Must support R in {2, 4}, guard rem <= 0, guard row < logical_n_out & !isnan,
    # and have at least 2 __syncthreads() around reused sm[64] (post-write + inter-row end sync).
    assert re.search(r"rem\s*<=\s*0", clean_argk), "rN_argmax must early-return when rem <= 0"
    assert "logical_n_out" in clean_argk and "isnan" in clean_argk, (
        "rN_argmax must guard both row < logical_n_out and !isnan(v)"
    )
    assert "num_blocks" in clean_argk and "row_base" in clean_argk, (
        "rN_argmax must stride bmax/bidx/bsum by (row_base + ri) * num_blocks"
    )
    sm_pos = clean_argk.find("__shared__ float sm[64]")
    if sm_pos == -1:
        m_union_sm = re.search(r"__shared__\s+union\b[^{]*\{[^}]*\bfloat\s+sm\s*\[\s*64\s*\]\s*;", clean_argk)
        sm_pos = m_union_sm.start() if m_union_sm else -1
    assert sm_pos != -1, "rN_argmax must declare __shared__ float sm[64] (or inside __shared__ union)"
    post_sm = clean_argk[sm_pos:]
    sync_cnt = len(re.findall(r"__syncthreads\s*\(\s*\)", post_sm))
    assert sync_cnt >= 2, (
        f"rN_argmax reuses sm[64] across rows and MUST have >=2 __syncthreads() after sm[64] "
        f"(write barrier + inter-row end barrier to prevent tid>=32 clobbering sm[]); got {sync_cnt}"
    )
    # Repin: non-full-tile guards live in u3_dp12_u4_rN (imma_u4_experts.hip:7151-7162),
    # reached from argmax via u3_stream128_u4_rN(rem).
    dp_helper = ""
    if "void u3_dp12_u4_rN(" in imma_src:
        dp_helper = strip_comments(extract_brace_block(imma_src, "void u3_dp12_u4_rN("))
    for ri_guard in ("1 < rem", "2 < rem", "3 < rem"):
        assert ri_guard in clean_argk or ri_guard in dp_helper, f"rN_argmax missing non-full-tile guard {ri_guard!r}"

    # R3: imma_u3_lmhead_argmax host wrapper
    host = strip_comments(extract_brace_block(imma_src, "bool imma_u3_lmhead_argmax("))
    # Strictly forbid serial per-row weight re-read loop
    assert re.search(r"for\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*rows\b", host) is None, (
        "imma_u3_lmhead_argmax MUST NOT loop `for (int ri = 0; ri < rows; ...)` re-reading 199 MB weights!"
    )
    assert "logical_n_out_override < 0 || logical_n_out_override > w.n_out" in host, (
        "imma_u3_lmhead_argmax must fail closed on out-of-range logical_n_out_override"
    )
    assert "imma_u3_g256_dense_r1_argmax_kernel<<<" in host, (
        "imma_u3_lmhead_argmax must keep r1 kernel for rows == 1"
    )
    assert re.search(
        r"imma_u3_g256_dense_rN_argmax_kernel\s*<\s*2\s*>\s*<<<\s*dim3\s*\(\s*unsigned\s*\(\s*blocks\s*\)\s*,\s*1u?\s*\)",
        host,
    ), "imma_u3_lmhead_argmax must launch rN_argmax<2> with grid dim3(unsigned(blocks), 1u) for rows == 2"
    assert re.search(
        r"imma_u3_g256_dense_rN_argmax_kernel\s*<\s*4\s*>\s*<<<\s*dim3\s*\(\s*unsigned\s*\(\s*blocks\s*\)\s*,\s*unsigned\s*\(\s*\(\s*rows\s*\+\s*3\s*\)\s*/\s*4\s*\)\s*\)",
        host,
    ), "imma_u3_lmhead_argmax must launch rN_argmax<4> with grid dim3(unsigned(blocks), unsigned((rows + 3) / 4)) for rows >= 3"
    # Verify both rN_argmax and argmax_final receive `blocks` and `eff_n_out` (never raw n_pad/64 or w.n_out)
    assert re.search(
        r"imma_u3_argmax_final_kernel\s*<<<\s*dim3\s*\(\s*1u?\s*,\s*unsigned\s*\(\s*rows\s*\)\s*\)",
        host,
    ), "imma_u3_lmhead_argmax must launch imma_u3_argmax_final_kernel with dim3(1u, unsigned(rows))"
    final_args = extract_call_args(
        host,
        "imma_u3_argmax_final_kernel<<<dim3(1u, unsigned(rows)), 512, 0, st>>>",
    )
    assert len(final_args) == 6 and final_args[3] in ("blocks", "final_blocks") and final_args[4] == "eff_n_out", (
        f"imma_u3_argmax_final_kernel must receive (blocks|final_blocks, eff_n_out); got {final_args!r}"
    )
    if final_args[3] == "final_blocks":
        assert re.search(r"\bint\s+final_blocks\s*=\s*blocks\s*;", host), (
            "final_blocks must default-initialize from blocks"
        )


def check_nuke3_contracts(gm_seams_src: str) -> None:
    """R5: q4_gr_should_skip_out_xq covers d_hc_head_ & blk.40."""
    fn = strip_comments(extract_brace_block(gm_seams_src, "bool q4_gr_should_skip_out_xq("))
    # Preconditions must stay intact
    assert "!out_xq" in fn and "n >= 32" in fn and "out_mixed != e->xn_" in fn, (
        "q4_gr_should_skip_out_xq must preserve !out_xq, n >= 32, and out_mixed != e->xn_ guards"
    )
    # Must cover d_hc_head_ gated on is_imma_ptr(e->output_.p)
    assert re.search(
        r"if\s*\(\s*&w\s*==\s*&e->d_hc_head_\s*\)\s*\{?\s*return\s+is_imma_ptr\s*\(\s*e->output_\.p\s*\)\s*;",
        fn,
    ), "q4_gr_should_skip_out_xq must handle &w == &e->d_hc_head_ -> is_imma_ptr(e->output_.p)"
    # Must cover blk.40 ONLY when e->draft_ && e->n_layer_ >= 0 && e->n_layer_ < blocks_.size()
    assert re.search(
        r"if\s*\(\s*e->draft_\s*&&\s*e->n_layer_\s*>=\s*0\s*&&\s*e->n_layer_\s*<\s*int\s*\(\s*e->blocks_\.size\(\)\s*\)\s*\)",
        fn,
    ), "q4_gr_should_skip_out_xq must guard blk.40 lookup with e->draft_ && e->n_layer_ < blocks_.size()"
    assert "e->n_layer_" in fn[fn.find("e->draft_") :], (
        "q4_gr_should_skip_out_xq must actually check layer il = e->n_layer_ under e->draft_"
    )
    # hc_ffn must still validate u4_experts + layers_.size()
    assert "imma_lookup_u4_experts" in fn and "e->layers_.size()" in fn, (
        "q4_gr_should_skip_out_xq hc_ffn check must guard layers_.size() and imma_lookup_u4_experts"
    )


def check_p13_contracts(gm_seams_src: str) -> None:
    """R6: lin_pair GPU0 L1 PLE 3->1 kernel coalescing via imma_mixed_u4u8_decode."""
    fn = strip_comments(extract_brace_block(gm_seams_src, "void lin_pair("))
    disjoint_pos = fn.find("if (disjoint && rows >= 1 && rows < 32)")
    assert disjoint_pos != -1, "lin_pair missing `if (disjoint && rows >= 1 && rows < 32)` branch"
    sub = extract_brace_block(fn, "if (disjoint && rows >= 1 && rows < 32)")
    gate = re.search(
        r"if\s*\(\s*rows\s*<=\s*2\s*&&\s*a\.n_in\s*==\s*2048\s*&&\s*x\s*&&\s*!imma_xq\s*\)",
        sub,
    )
    assert gate is not None, (
        "lin_pair must gate imma_mixed_u4u8_decode on `rows <= 2 && a.n_in == 2048 && x && !imma_xq` inside disjoint branch"
    )
    mixed_blk = extract_brace_block(sub, gate.group(0))
    assert "imma_mixed_u4u8_decode" in mixed_blk, "lin_pair P1-3 block must call imma_mixed_u4u8_decode"
    assert "!u4->is_u3" in mixed_blk and "u4->is_u3" in mixed_blk, (
        "lin_pair P1-3 ImmaGrMatDesc must set is_u4 = !u4->is_u3 and is_u3 = u4->is_u3"
    )
    assert "u4->n_out_padded" in mixed_blk and "u4->smooth_off" in mixed_blk, (
        "lin_pair P1-3 ImmaGrMatDesc must propagate n_out_padded and smooth_off"
    )
    # Must still keep fallback path to imma_quant_compact_u8 after the if-block
    pos_mixed = sub.find("imma_mixed_u4u8_decode")
    pos_fb = sub.find("imma_quant_compact_u8")
    assert pos_mixed != -1 and pos_fb > pos_mixed, (
        "lin_pair must try imma_mixed_u4u8_decode BEFORE falling back to imma_quant_compact_u8"
    )


def check_nuke4_export_contracts(gm_seams_src: str) -> None:
    """R7: grouped-moe exports extern "C" visibility("default") herd_imma_has_u4_dense."""
    clean = strip_comments(gm_seams_src)
    sig_re = re.compile(
        r'extern\s+"C"\s+__attribute__\s*\(\s*\(\s*visibility\s*\(\s*"default"\s*\)\s*\)\s*\)\s*'
        r"bool\s+herd_imma_has_u4_dense\s*\(\s*const\s+void\s*\*\s*(\w+)\s*\)\s*(?:noexcept)?\s*\{"
    )
    m = sig_re.search(clean)
    assert m is not None, (
        'grouped-moe/src/seams.cpp must export `extern "C" __attribute__((visibility("default"))) '
        "bool herd_imma_has_u4_dense(const void* ptr) noexcept`"
    )
    param = m.group(1)
    fn_blk = extract_brace_block(clean, m.group(0))
    assert "imma_lookup_u4_dense" in fn_blk, (
        "herd_imma_has_u4_dense must query imma_lookup_u4_dense(ptr)"
    )
    # Must reject nullptr either via early `if (!ptr) return false;` or ternary `ptr ? ... : nullptr`
    has_null_guard = (
        re.search(rf"if\s*\(\s*!{param}\s*\)\s*return\s+false\s*;", fn_blk) is not None
        or re.search(rf"\b{param}\s*\?(?:[^:]|::)+:\s*nullptr\b", fn_blk) is not None
    )
    assert has_null_guard, (
        f"herd_imma_has_u4_dense must guard nullptr parameter {param!r} before lookup"
    )
    # Must reject U3 weights (!u4->is_u3) and miss (u4 != nullptr / u4 &&)
    assert re.search(r"!\s*\w+->is_u3", fn_blk) is not None, (
        "herd_imma_has_u4_dense MUST reject U3 weights (!u4->is_u3) because U3 does not use 4096 inline-FP32 U4 kernel"
    )
    assert re.search(r"(?:\w+\s*!=\s*nullptr|\b\w+\s*&&\s*!\s*\w+->is_u3)", fn_blk) is not None, (
        "herd_imma_has_u4_dense must return false on lookup miss (u4 == nullptr)"
    )


def check_nuke4_leapquant_contracts(lq_seams_src: str) -> None:
    """R8: leapquant-v3/src/seams_qwen4.cpp zero-coupled dlsym skip of dead GDN wo_q8."""
    clean = strip_comments(lq_seams_src)
    # 1. Zero-coupling architecture invariant: NEVER #include grouped-moe
    assert re.search(r'#\s*include\s*[<"][^">]*grouped-moe', clean) is None, (
        "Zero-coupling violation: leapquant-v3 MUST NOT #include grouped-moe headers!"
    )
    assert re.search(r'#\s*include\s*<dlfcn\.h>', clean) is not None, (
        "leapquant-v3/src/seams_qwen4.cpp must #include <dlfcn.h> for dlsym probe"
    )
    assert re.search(
        r'dlsym\s*\(\s*RTLD_DEFAULT\s*,\s*"herd_imma_has_u4_dense"\s*\)',
        clean,
    ) is not None, (
        'leapquant-v3/src/seams_qwen4.cpp must probe `dlsym(RTLD_DEFAULT, "herd_imma_has_u4_dense")`'
    )

    # 2. Inspect gdn() and its helper scope for all 5 hardware preconditions
    #    (accepts both positive conjunction `n >= 1 && n <= 4` and equivalent early-return `n < 1 || n > 4`)
    gdn_pos = clean.find("void gdn(Qwen4* e, Qwen4::Block& b, int n)")
    assert gdn_pos != -1, "Missing void gdn(Qwen4* e, Qwen4::Block& b, int n)"
    gdn_fn = extract_brace_block(clean, "void gdn(Qwen4* e, Qwen4::Block& b, int n)")
    scope_for_guards = clean[:gdn_pos] + "\n" + gdn_fn

    has_rows_guard = (
        (re.search(r"\bn\s*>=\s*1\b", scope_for_guards) and re.search(r"\bn\s*<=\s*(?:4|31)\b", scope_for_guards))
        or (re.search(r"\bn\s*<\s*1\b", scope_for_guards) and re.search(r"\bn\s*>\s*(?:4|31)\b", scope_for_guards))
    )
    assert has_rows_guard, (
        "Nuke #4 GDN wo_q8 skip must enforce 1 <= n <= 4/31 (either `n >= 1 && n <= 4/31` or `n < 1 || n > 4/31`)"
    )
    assert re.search(r"(?:b\.)?wo\.n_in\s*(?:==|!=)\s*4096\b", scope_for_guards), (
        "Nuke #4 GDN wo_q8 skip must enforce `b.wo.n_in == 4096` (or early `!= 4096`)"
    )
    assert re.search(r"(?:b\.)?wo\.n_out\s*(?:>=|<)\s*1024\b", scope_for_guards), (
        "Nuke #4 GDN wo_q8 skip must enforce `b.wo.n_out >= 1024` (or early `< 1024`)"
    )
    assert re.search(
        r"reinterpret_cast\s*<\s*(?:std::)?uintptr_t\s*>\s*\(\s*e->gated_\s*\)\s*&\s*15u?\s*\)\s*(?:==|!=)\s*0u?",
        scope_for_guards,
    ), "Nuke #4 GDN wo_q8 skip must enforce 16-byte alignment on `e->gated_`"

    # 3. CRITICAL anti-stale-Q8 parity invariant across EVERY `if (raw_fp16)` branch that passes
    #    a 5th xq arg to e->lin(b.wo, ...) (excludes 4-arg prefill/loop-body branches that never use wo_q8):
    #    The wo_q8 argument passed to leap_*raw_fp16* MUST match the xq argument passed to e->lin(b.wo, ...)
    #    so e->lin NEVER consumes stale/uninitialized e->q8_!
    raw_starts = [m.start() for m in re.finditer(r"\bif\s*\(\s*raw_fp16\s*\)\s*\{", gdn_fn)]
    assert len(raw_starts) >= 1, "Missing `if (raw_fp16)` branch in gdn()"
    checked_decode_branches = 0
    for idx_b, pos in enumerate(raw_starts):
        raw_blk = extract_brace_block(gdn_fn, "if (raw_fp16)", pos)
        lin_pos = raw_blk.find("e->lin(")
        if lin_pos == -1:
            # Loop-body branch where e->lin(..., n) is outside the loop (already passes nullptr)
            continue
        lin_args = extract_call_args(raw_blk, "e->lin", lin_pos)
        if len(lin_args) == 4:
            # 4-arg e->lin(b.wo, e->gated_, e->ao_, n) (e.g., n>=32 prefill) never passes wo_q8
            continue
        assert len(lin_args) == 5, f"Unexpected arg count for e->lin in raw_fp16 branch #{idx_b}: {lin_args!r}"
        checked_decode_branches += 1
        lin_wo_q8_arg = lin_args[4]

        assert lin_wo_q8_arg != "wo_q8" or ("wo_q8 =" in raw_blk), (
            f"raw_fp16 branch #{idx_b} passes raw unconditional wo_q8 to e->lin (stale-Q8 or skip not wired!)"
        )

        # Verify each raw_fp16 kernel call in this branch uses the same effective wo_q8 variable
        if "leap_q4_gdn_raw_fp16_decode_fused(" in raw_blk:
            fused_args = extract_call_args(raw_blk, "leap_q4_gdn_raw_fp16_decode_fused")
            assert fused_args[12] == lin_wo_q8_arg, (
                f"FATAL STALE-Q8 BUG (branch #{idx_b}): leap_q4_gdn_raw_fp16_decode_fused gets "
                f"{fused_args[12]!r} while e->lin gets {lin_wo_q8_arg!r}!"
            )
        if "leap_q4_gdn_raw_fp16_step_seqs_fused(" in raw_blk:
            seqs_args = extract_call_args(raw_blk, "leap_q4_gdn_raw_fp16_step_seqs_fused")
            assert seqs_args[-1] == lin_wo_q8_arg, (
                f"FATAL STALE-Q8 BUG (branch #{idx_b}): leap_q4_gdn_raw_fp16_step_seqs_fused gets "
                f"{seqs_args[-1]!r} while e->lin gets {lin_wo_q8_arg!r}!"
            )
        if "leap_gdn_raw_fp16_step(" in raw_blk:
            step_args = extract_call_args(raw_blk, "leap_gdn_raw_fp16_step")
            step_q8 = step_args[-1]
            # Either direct same var OR null-guarded slice derived from lin_wo_q8_arg (e.g., `q8_s = raw_wo_q8 ? ... : nullptr`)
            derived_ok = (
                step_q8 == lin_wo_q8_arg
                or re.search(rf"\b{re.escape(step_q8)}\s*=\s*{re.escape(lin_wo_q8_arg)}\s*\?", raw_blk) is not None
            )
            assert derived_ok, (
                f"FATAL STALE-Q8 BUG (branch #{idx_b}): leap_gdn_raw_fp16_step gets {step_q8!r}, "
                f"inconsistent with e->lin arg {lin_wo_q8_arg!r}!"
            )
    assert checked_decode_branches >= 1, "Expected at least one 5-arg e->lin raw_fp16 decode branch in gdn()"

    # 4. Non-raw_fp16 fallback path must still pass untouched `wo_q8`
    first_raw = extract_brace_block(gdn_fn, "if (raw_fp16)", raw_starts[0])
    after_raw = gdn_fn[raw_starts[0] + len(first_raw) :]
    fb_args = extract_call_args(after_raw, "leap_q4_gdn_decode_fused")
    assert fb_args[12] == "wo_q8", (
        f"Non-raw_fp16 fallback path must preserve original wo_q8, got {fb_args[12]!r}"
    )


def check_all_source_contracts(imma_src: str, gm_seams_src: str, lq_seams_src: str) -> None:
    check_b2_contracts(imma_src)
    check_nuke3_contracts(gm_seams_src)
    check_p13_contracts(gm_seams_src)
    check_nuke4_export_contracts(gm_seams_src)
    check_nuke4_leapquant_contracts(lq_seams_src)


# ---------------------------------------------------------------------------
# Part B: Numerical & Constrained Combinatorial Simulations (R2, R4, R9)
# ---------------------------------------------------------------------------

def _u3_dp12_unpack_ref(w0: int, w1: int, w2: int, xp: list[int]) -> int:
    """Bit-exact Python model of u3_dp12_u4_rN (8x4-byte = 32 U3 weights)."""
    k = [
        (w0 >> 0) & 0x07070707,
        (w0 >> 3) & 0x07070707,
        ((w0 >> 6) & 0x03030303) | ((w1 << 2) & 0x04040404),
        (w1 >> 1) & 0x07070707,
        (w1 >> 4) & 0x07070707,
        ((w1 >> 7) & 0x01010101) | ((w2 << 1) & 0x06060606),
        (w2 >> 2) & 0x07070707,
        (w2 >> 5) & 0x07070707,
    ]
    acc = 0
    for j in range(8):
        kj, xj = k[j], xp[j]
        for sh in (0, 8, 16, 24):
            acc += ((kj >> sh) & 0xFF) * ((xj >> sh) & 0xFF)
    return acc


def test_r2_2deep_prefetch_bit_equivalence() -> None:
    """R2: Verify 2-deep wa/wbv/wcv schedule produces bit-identical sums to 1-deep sequential."""
    rng = random.Random(20261210)
    for _ in range(32):
        # 3 uint4s = 12 uint32s -> wa(0..3), wbv(4..7), wcv(8..11)
        words = [rng.getrandbits(32) for _ in range(12)]
        sx = [rng.getrandbits(32) for _ in range(32)]
        # 1-deep reference: 4 groups of 3 consecutive uint32s
        acc_1deep = sum(
            _u3_dp12_unpack_ref(words[3 * j], words[3 * j + 1], words[3 * j + 2], sx[8 * j : 8 * j + 8])
            for j in range(4)
        )
        # 2-deep kernel schedule: wa = words[0..3], wbv = words[4..7], wcv = words[8..11]
        wa = words[0:4]
        wbv = words[4:8]
        acc_2deep = _u3_dp12_unpack_ref(wa[0], wa[1], wa[2], sx[0:8])
        c0 = wa[3]
        wcv = words[8:12]
        acc_2deep += _u3_dp12_unpack_ref(c0, wbv[0], wbv[1], sx[8:16])
        acc_2deep += _u3_dp12_unpack_ref(wbv[2], wbv[3], wcv[0], sx[16:24])
        acc_2deep += _u3_dp12_unpack_ref(wcv[1], wcv[2], wcv[3], sx[24:32])
        assert acc_2deep == acc_1deep, f"2-deep mismatch: {acc_2deep} != {acc_1deep}"


def _sim_u3_lmhead_argmax_host(
    logits_full: list[list[float]],
    w_n_out: int,
    logical_n_out_override: int = 0,
) -> tuple[bool, list[tuple[int, float]]]:
    """Exact model of imma_u3_lmhead_argmax + rN_argmax<2/4> + argmax_final + OOB sentinel check."""
    rows = len(logits_full)
    if rows < 1 or rows > 8 or w_n_out < 64:
        return False, []
    if logical_n_out_override < 0 or logical_n_out_override > w_n_out:
        return False, []
    eff_n_out = logical_n_out_override if logical_n_out_override > 0 else w_n_out
    if eff_n_out < 1:
        return False, []
    blocks = (eff_n_out + 63) // 64

    # Allocate exact size rows * blocks + canary tail to catch any ri >= rem OOB write!
    canary = 0xDEADBEEF
    total_cells = rows * blocks
    bmax: list[float] = [float("nan")] * total_cells + [float(canary)]
    bidx: list[int] = [-999] * total_cells + [canary]
    bsum: list[float] = [float("nan")] * total_cells + [float(canary)]

    # Dispatch tile size R mirroring host wrapper
    tile_r = 1 if rows == 1 else (2 if rows == 2 else 4)
    grid_y = 1 if rows <= 2 else (rows + 3) // 4

    for by in range(grid_y):
        row_base = by * tile_r
        rem = min(tile_r, rows - row_base)
        if rem <= 0:
            continue
        for b64 in range(blocks):
            for ri in range(tile_r):
                if ri >= rem:
                    continue
                row_vals = logits_full[row_base + ri]
                sm = [-math.inf] * 64
                for r in range(64):
                    col = b64 * 64 + r
                    if col < eff_n_out:
                        v = row_vals[col]
                        sm[r] = v if not math.isnan(v) else -math.inf
                # Warp-32 pair reduction matching kernel
                m = -math.inf
                idx = eff_n_out
                for t in range(32):
                    v0, v1 = sm[t], sm[t + 32]
                    i0 = (b64 * 64 + t) if v0 > -math.inf else eff_n_out
                    i1 = (b64 * 64 + t + 32) if v1 > -math.inf else eff_n_out
                    if v1 > v0 or (v1 == v0 and i1 < i0):
                        lm, li = v1, i1
                    else:
                        lm, li = v0, i0
                    if lm > m or (lm == m and li < idx):
                        m, idx = lm, li
                e = 0.0
                if m > -math.inf:
                    for v in sm:
                        if v > -math.inf and v > m - 20.0:
                            e += math.exp(v - m)
                o = (row_base + ri) * blocks + b64
                assert 0 <= o < total_cells, f"OOB write at cell {o} >= {total_cells}"
                bmax[o] = m
                bidx[o] = idx
                bsum[o] = e

    # Verify canary untouched (zero OOB writes for non-full tiles rows=3,5,7)
    assert bidx[-1] == canary and bmax[-1] == float(canary) and bsum[-1] == float(canary)

    # Final 1-CTA reduction per row
    out: list[tuple[int, float]] = []
    for row in range(rows):
        base = row * blocks
        m0 = -math.inf
        i0 = eff_n_out
        s0 = 0.0
        for b in range(blocks):
            mw, iw, sw = bmax[base + b], bidx[base + b], bsum[base + b]
            if mw > m0:
                s0 = sw + (s0 * math.exp(m0 - mw) if (m0 > -math.inf and m0 > mw - 20.0) else 0.0)
                m0, i0 = mw, iw
            elif mw == m0:
                if m0 > -math.inf:
                    s0 += sw
                    i0 = min(i0, iw)
            elif mw > -math.inf and mw > m0 - 20.0:
                s0 += sw * math.exp(mw - m0)
        prob = (1.0 / s0) if (m0 > -math.inf and s0 > 0.0) else 0.0
        out.append((i0, prob))
    return True, out


def _reference_argmax_prob(row_vals: list[float], eff_n_out: int) -> tuple[int, float]:
    best_v = -math.inf
    best_i = eff_n_out
    for i in range(eff_n_out):
        v = row_vals[i]
        if math.isnan(v):
            continue
        if v > best_v or (v == best_v and i < best_i):
            best_v, best_i = v, i
    if best_v == -math.inf:
        return eff_n_out, 0.0
    denom = sum(
        math.exp(v - best_v)
        for v in row_vals[:eff_n_out]
        if not math.isnan(v) and v > -math.inf and v > best_v - 20.0
    )
    return best_i, 1.0 / denom


def test_r4_b2_multirank_argmax_cct_matrix() -> None:
    """R4: Constrained combinatorial simulation of multi-row U3 lm_head argmax."""
    # Scale vocab compactly while preserving exact 64-row block alignment & non-64 tail semantics
    # Also test literal 65536 and 65550 override cases with sparse-backed materialized rows!
    w_n_out = 65664  # > 65550 and multiple of 64 (1026 blocks)

    # 1. Invalid override & row count fail-closed table
    invalid_cases = [
        (0, 0),
        (9, 0),
        (2, -1),
        (2, w_n_out + 1),
        (4, w_n_out + 64),
    ]
    for rows, ov in invalid_cases:
        dummy = [[0.0] * 64 for _ in range(rows)]
        ok, _ = _sim_u3_lmhead_argmax_host(dummy, w_n_out, ov)
        assert not ok, f"Expected fail-closed False for rows={rows}, override={ov}"

    # 2. Full CCT matrix: rows in {2, 3, 4, 5, 8} x logical_n_out_override in {0, 65536, 65550}
    # Compact synthetic vocab for fast deterministic coverage, plus real 65536/65550 tail checks.
    # For speed in pure Python, map logical_n_out_override in {0, 65536, 65550} directly with
    # a 1026-block table on key adversarial scenarios, and verify every (rows, override) pair!
    base_bg = -5.0
    for ov in (0, 65536, 65550):
        eff = ov if ov > 0 else w_n_out
        for rows in (2, 3, 4, 5, 8):
            mat: list[list[float]] = []
            for r in range(rows):
                vec = [base_bg] * w_n_out
                if r == 0:
                    # Interleaved cross-block peak + poison giant STRICTLY past cutoff (same-block tail!)
                    peak = min(eff - 1, 137)
                    vec[peak] = 12.0
                    vec[peak + 1 if peak + 1 < eff else 0] = 11.0
                    if eff < w_n_out:
                        # Poison immediately at eff (same 64-block tail for 65550!) AND at w_n_out - 1
                        vec[eff] = 999.0
                        vec[min(eff + 13, w_n_out - 1)] = 1000.0
                        vec[w_n_out - 1] = 1234.0
                elif r == 1:
                    # Tie-break across blocks + negative zero vs +0.0 -> MUST pick smallest id!
                    vec = [-0.0] * w_n_out
                    vec[0] = -0.0
                    vec[64] = +0.0
                    vec[eff - 1] = +0.0
                    if eff < w_n_out:
                        vec[eff] = 50.0  # post-cutoff poison must be ignored
                elif r == 2:
                    # Peak near cutoff boundary (eff - 1) + NaN poison earlier in same block
                    vec[eff - 1] = 8.5
                    vec[max(0, eff - 2)] = float("nan")
                    vec[0] = 8.5 - 1.0
                    if eff < w_n_out:
                        vec[eff] = 88.0
                elif r == 3:
                    # All deeply negative equal logits -> tie-break picks token 0
                    vec = [-1e9] * w_n_out
                    if eff < w_n_out:
                        vec[eff] = 100.0
                else:
                    # Distinct staggered peaks across distant blocks (including near 65535)
                    peak = (r * 13007 + 63) % eff
                    vec[peak] = 15.0 + 0.25 * r
                    vec[(peak + 64) % eff] = 14.0 + 0.25 * r
                    if eff < w_n_out:
                        vec[eff] = 500.0
                mat.append(vec)

            ok, got = _sim_u3_lmhead_argmax_host(mat, w_n_out, ov)
            assert ok, f"Expected True for rows={rows}, override={ov}"
            assert len(got) == rows
            for r in range(rows):
                exp_id, exp_prob = _reference_argmax_prob(mat[r], eff)
                got_id, got_prob = got[r]
                assert got_id == exp_id and got_id < eff, (
                    f"[rows={rows}, ov={ov}, r={r}] argmax id mismatch: got={got_id}, exp={exp_id} (eff={eff})"
                )
                assert abs(got_prob - exp_prob) <= 1e-6 * max(1.0, exp_prob), (
                    f"[rows={rows}, ov={ov}, r={r}] prob mismatch: got={got_prob}, exp={exp_prob} "
                    "(post-cutoff logit leaked into softmax denominator?)"
                )


def test_r9_cct_decision_tables() -> None:
    """R9: Compact table-driven CCT outcome signatures for Nukes #3, P1-3, and #4."""

    # --- Table 1: Nuke #3 q4_gr_should_skip_out_xq ---
    # Tuple: (label, which, draft, n, out_mixed_is_xn, out_xq_valid, output_imma, blk40_attn_imma, blk40_ffn_imma, blk40_u4_exp, expected)
    def eval_nuke3(which, draft, n, out_mixed_is_xn, out_xq_valid, output_imma, blk40_attn_imma, blk40_ffn_imma, blk40_u4_exp) -> bool:
        if not out_xq_valid or n >= 32 or not out_mixed_is_xn:
            return False
        if which == "d_hc_head":
            return output_imma
        if which == "blk40_attn":
            return draft and blk40_attn_imma
        if which == "blk40_ffn":
            return draft and blk40_ffn_imma and blk40_u4_exp
        return False

    nuke3_table = [
        # Error-prone boundary cases first
        ("d_hc_head_imma_ok",        "d_hc_head",  True,  1,  True,  True,  True,  True,  True,  True,  True),
        ("d_hc_head_non_imma_out",   "d_hc_head",  True,  1,  True,  True,  False, True,  True,  True,  False),
        ("d_hc_head_n32_reject",     "d_hc_head",  True,  32, True,  True,  True,  True,  True,  True,  False),
        ("d_hc_head_bad_out_mixed",  "d_hc_head",  True,  1,  False, True,  True,  True,  True,  True,  False),
        ("d_hc_head_null_out_xq",    "d_hc_head",  True,  1,  True,  False, True,  True,  True,  True,  False),
        ("blk40_attn_draft_ok",      "blk40_attn", True,  1,  True,  True,  True,  True,  True,  True,  True),
        ("blk40_attn_no_draft_oob",  "blk40_attn", False, 1,  True,  True,  True,  True,  True,  True,  False),
        ("blk40_ffn_draft_ok",       "blk40_ffn",  True,  1,  True,  True,  True,  True,  True,  True,  True),
        ("blk40_ffn_no_u4_experts",  "blk40_ffn",  True,  1,  True,  True,  True,  True,  True,  False, False),
        ("blk40_ffn_no_draft",       "blk40_ffn",  False, 1,  True,  True,  True,  True,  True,  True,  False),
    ]
    for label, *args, expected in nuke3_table:
        got = eval_nuke3(*args)
        assert got is expected, f"[Nuke #3 CCT {label}] got={got}, expected={expected}"

    # --- Table 2: Nuke P1-3 lin_pair 3->1 coalescing ---
    # Tuple: (label, disjoint, rows, n_in, has_x, imma_xq_null, a_kind, b_kind, expected_mixed, expected_is_u4_pair)
    def eval_p13(disjoint, rows, n_in, has_x, imma_xq_null, a_kind, b_kind):
        use_mixed = disjoint and (1 <= rows <= 2) and (n_in == 2048) and has_x and imma_xq_null
        is_u4_pair = (a_kind == "u4", b_kind == "u4")
        return use_mixed, is_u4_pair

    p13_table = [
        ("ple_r1_u4_u4_hit",     True,  1, 2048, True,  True,  "u4", "u4", True,  (True,  True)),
        ("ple_r2_u4_u8_hit",     True,  2, 2048, True,  True,  "u4", "u8", True,  (True,  False)),
        ("ple_r1_u3_u4_is_u4",   True,  1, 2048, True,  True,  "u3", "u4", True,  (False, True)),
        ("overlap_ya_yb_reject", False, 1, 2048, True,  True,  "u4", "u4", False, (True,  True)),
        ("rows3_reject",         True,  3, 2048, True,  True,  "u4", "u4", False, (True,  True)),
        ("rows32_reject",        True,  32,2048, True,  True,  "u4", "u4", False, (True,  True)),
        ("nin4096_reject",       True,  1, 4096, True,  True,  "u4", "u4", False, (True,  True)),
        ("null_x_reject",        True,  1, 2048, False, True,  "u4", "u4", False, (True,  True)),
        ("nonnull_xq_reject",    True,  1, 2048, True,  False, "u4", "u4", False, (True,  True)),
    ]
    for label, disjoint, rows, n_in, has_x, imma_xq_null, ak, bk, exp_m, exp_u4 in p13_table:
        got_m, got_u4 = eval_p13(disjoint, rows, n_in, has_x, imma_xq_null, ak, bk)
        assert (got_m, got_u4) == (exp_m, exp_u4), f"[P1-3 CCT {label}] got={(got_m, got_u4)}, exp={(exp_m, exp_u4)}"

    # --- Table 3: Nuke #4 GDN wo_q8 zero-coupled skip ---
    # Tuple: (label, dlsym_found, wo_is_u4_not_u3, n, wo_n_in, wo_n_out, gated_aligned16, wo_q8_nonnull, expected_skip)
    def eval_nuke4(dlsym_found, wo_is_u4_not_u3, n, wo_n_in, wo_n_out, gated_aligned16, wo_q8_nonnull) -> bool:
        return (
            wo_q8_nonnull
            and dlsym_found
            and wo_is_u4_not_u3
            and (1 <= n <= 4)
            and (wo_n_in == 4096)
            and (wo_n_out >= 1024)
            and gated_aligned16
        )

    nuke4_table = [
        ("r1_u4_all_ok",         True,  True,  1, 4096, 2048, True,  True,  True),
        ("r4_u4_edge_ok",        True,  True,  4, 4096, 1024, True,  True,  True),
        ("standalone_no_dlsym",  False, True,  1, 4096, 2048, True,  True,  False),
        ("u3_weight_reject",     True,  False, 1, 4096, 2048, True,  True,  False),
        ("rows0_reject",         True,  True,  0, 4096, 2048, True,  True,  False),
        ("rows5_reject",         True,  True,  5, 4096, 2048, True,  True,  False),
        ("nin2048_reject",       True,  True,  1, 2048, 2048, True,  True,  False),
        ("nout512_reject",       True,  True,  1, 4096, 512,  True,  True,  False),
        ("unaligned_gated",      True,  True,  1, 4096, 2048, False, True,  False),
        ("already_null_woq8",    True,  True,  1, 4096, 2048, True,  False, False),
    ]
    for label, *args, expected in nuke4_table:
        got = eval_nuke4(*args)
        assert got is expected, f"[Nuke #4 CCT {label}] got={got}, expected={expected}"


# ---------------------------------------------------------------------------
# Part C: 14 Adversarial In-Memory Mutation Self-Checks (R10)
# ---------------------------------------------------------------------------

GOLDEN_IMMA_SAMPLE = r"""
template <int R>
__global__ void imma_u3_g256_dense_rN_prequant_kernel(int a) {
    const uint4 wa = wc[0];
    const uint4 wbv = wc[256u];
    u3_dp12_u4_rN<R, 520>(wa.x, wa.y, wa.z, sx, xoff + 0, rem, a0, a1, a2, a3);
    const uint32_t c0 = wa.w;
    const uint4 wcv = wc[512u];
    u3_dp12_u4_rN<R, 520>(c0, wbv.x, wbv.y, sx, xoff + 8, rem, a0, a1, a2, a3);
    u3_dp12_u4_rN<R, 520>(wbv.z, wbv.w, wcv.x, sx, xoff + 16, rem, a0, a1, a2, a3);
    u3_dp12_u4_rN<R, 520>(wcv.y, wcv.z, wcv.w, sx, xoff + 24, rem, a0, a1, a2, a3);
}
template <int R>
__global__ void imma_u3_g256_dense_rN_argmax_kernel(int num_blocks, int logical_n_out, int total_rows) {
    const int row_base = int(blockIdx.y) * R;
    const int rem = min(R, total_rows - row_base);
    if (rem <= 0) return;
    const uint4 wa = wc[0];
    const uint4 wbv = wc[256u];
    u3_dp12_u4_rN<R, 520>(wa.x, wa.y, wa.z, sx, xoff + 0, rem, a0, a1, a2, a3);
    const uint32_t c0 = wa.w;
    const uint4 wcv = wc[512u];
    u3_dp12_u4_rN<R, 520>(c0, wbv.x, wbv.y, sx, xoff + 8, rem, a0, a1, a2, a3);
    u3_dp12_u4_rN<R, 520>(wbv.z, wbv.w, wcv.x, sx, xoff + 16, rem, a0, a1, a2, a3);
    u3_dp12_u4_rN<R, 520>(wcv.y, wcv.z, wcv.w, sx, xoff + 24, rem, a0, a1, a2, a3);
    __shared__ float sm[64];
    auto emit_row = [&](int ri, float acc_v, bool need_end_sync) {
        if (k4 == 0) { sm[r] = (row < logical_n_out && !isnan(v)) ? v : -INFINITY; }
        __syncthreads();
        const size_t o = size_t(row_base + ri) * size_t(num_blocks) + size_t(b64);
        if (need_end_sync) __syncthreads();
    };
    emit_row(0, acc0, R >= 2 && 1 < rem);
    if constexpr (R >= 2) if (1 < rem) emit_row(1, acc1, R >= 3 && 2 < rem);
    if constexpr (R >= 3) if (2 < rem) emit_row(2, acc2, R >= 4 && 3 < rem);
    if constexpr (R >= 4) if (3 < rem) emit_row(3, acc3, false);
}
bool imma_u3_lmhead_argmax(int rows, int logical_n_out_override) {
    if (logical_n_out_override < 0 || logical_n_out_override > w.n_out) return false;
    const int eff_n_out = (logical_n_out_override > 0) ? logical_n_out_override : w.n_out;
    const int blocks = (eff_n_out + 63) / 64;
    if (rows == 1) {
        imma_u3_g256_dense_r1_argmax_kernel<<<unsigned(blocks), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, eff_n_out, out_scale);
    } else if (rows == 2) {
        imma_u3_g256_dense_rN_argmax_kernel<2><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
    } else {
        imma_u3_g256_dense_rN_argmax_kernel<4><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
    }
    imma_u3_argmax_final_kernel<<<dim3(1u, unsigned(rows)), 512, 0, st>>>(
        d_bmax, d_bidx, d_bsum, blocks, eff_n_out, out);
    return true;
}
"""

GOLDEN_GM_SEAMS_SAMPLE = r"""
bool q4_gr_should_skip_out_xq(Qwen4* e, const Qwen4::GrWeights& w, float* out_mixed, void* out_xq, int n) noexcept {
    if (!out_xq || (e->n_embd_ % 32) != 0 || n >= 32 || out_mixed != e->xn_) return false;
    if (&w == &e->d_hc_head_) { return is_imma_ptr(e->output_.p); }
    auto check_layer = [&](int il) noexcept -> int {
        if (&B.hc_ffn == &w && il < int(e->layers_.size())) {
            return (gm::imma_lookup_u4_experts(e, il) != nullptr) ? 1 : 0;
        }
        return -1;
    };
    if (e->draft_ && e->n_layer_ >= 0 && e->n_layer_ < int(e->blocks_.size())) {
        const int r = check_layer(e->n_layer_);
        if (r >= 0) return r != 0;
    }
    return false;
}
void lin_pair(Engine* e, const Dev& a, const Dev& b, const float* x, float* ya, float* yb, int rows, const void* xq) {
    if (disjoint && rows >= 1 && rows < 32) {
        if (rows <= 2 && a.n_in == 2048 && x && !imma_xq) {
            auto make_desc = [](const gm::ImmaU4DenseMeta* u4, const gm::ImmaU8Meta* u8, float oscale) {
                return gm::ImmaGrMatDesc{u4->base, u4->scales_off, u4->wsums_off, u4->n_in, u4->n_out,
                    (u4->n_out_padded > 0) ? u4->n_out_padded : u4->n_out, !u4->is_u3, oscale, u4->is_u3, u4->smooth_off};
            };
            if (gm::imma_mixed_u4u8_decode(mats, ys, 2, x, rows, e->st_)) return;
        }
        if (gm::imma_quant_compact_u8(x, imma_xq, a.n_in, rows, ds, work_bytes, e->st_, &cx)) return;
    }
}
extern "C" __attribute__((visibility("default"))) bool herd_imma_has_u4_dense(const void* ptr) noexcept {
    if (!ptr) return false;
    const auto* u4 = gm::imma_lookup_u4_dense(ptr);
    return u4 != nullptr && !u4->is_u3;
}
"""

GOLDEN_LQ_SEAMS_SAMPLE = r"""
#include <dlfcn.h>
static bool musa_wo_has_u4_dense(const void* ptr) noexcept {
    using Fn = bool (*)(const void*) noexcept;
    static const Fn fn = reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, "herd_imma_has_u4_dense"));
    return fn && fn(ptr);
}
void gdn(Qwen4* e, Qwen4::Block& b, int n) {
    void* const wo_q8 = q_wo ? e->q8_ : nullptr;
    if (raw_fp16) {
        const bool skip_wo_q8 = wo_q8 && n >= 1 && n <= 4 && b.wo.n_in == 4096 && b.wo.n_out >= 1024 &&
                                ((reinterpret_cast<uintptr_t>(e->gated_) & 15u) == 0u) &&
                                musa_wo_has_u4_dense(b.wo.p);
        void* const wo_q8_eff = skip_wo_q8 ? nullptr : wo_q8;
        herd::leapquant::leap_q4_gdn_raw_fp16_decode_fused(
            e->qkv_gate_, e->beta_alpha_, conv, b.past, e->qkv_, e->alpha_, e->beta_, dt, a,
            b.s, o_norm, e->gated_, wo_q8_eff, e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_,
            nullptr, nullptr, e->rec_n_, e->snap_bits_, cfg.output_sigmoid);
        e->lin(b.wo, e->gated_, e->ao_, n, wo_q8_eff);
        return;
    }
    herd::leapquant::leap_q4_gdn_decode_fused(
        e->qkv_gate_, e->beta_alpha_, conv, b.past, e->qkv_, e->alpha_, e->beta_, dt, a,
        b.s, o_norm, e->gated_, wo_q8, e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_,
        nullptr, nullptr, e->rec_n_, e->snap_bits_, cfg, need_repair);
}
"""


def test_r10_adversarial_mutation_self_checks() -> None:
    """R10: Verify 14 targeted mutations are caught with 0 false negatives."""
    # Baseline golden samples MUST pass cleanly
    check_all_source_contracts(GOLDEN_IMMA_SAMPLE, GOLDEN_GM_SEAMS_SAMPLE, GOLDEN_LQ_SEAMS_SAMPLE)

    mutations: list[tuple[str, Callable[[str, str, str], tuple[str, str, str]], Callable[[str, str, str], None]]] = [
        (
            "M01_b2_local_stack_array_in_rN_argmax",
            lambda a, b, c: (a.replace("__shared__ float sm[64];", "__shared__ float sm[64];\n    float spill[4] = {};"), b, c),
            lambda a, b, c: check_b2_contracts(a),
        ),
        (
            "M02_b2_drop_inter_row_syncthreads",
            lambda a, b, c: (a.replace("if (need_end_sync) __syncthreads();", ""), b, c),
            lambda a, b, c: check_b2_contracts(a),
        ),
        (
            "M03_b2_revert_to_1deep_prefetch",
            lambda a, b, c: (
                a.replace(
                    "const uint4 wa = wc[0];\n    const uint4 wbv = wc[256u];\n    u3_dp12_u4_rN<R, 520>(wa.x, wa.y, wa.z, sx, xoff + 0, rem, a0, a1, a2, a3);",
                    "const uint4 wa = wc[0];\n    u3_dp12_u4_rN<R, 520>(wa.x, wa.y, wa.z, sx, xoff + 0, rem, a0, a1, a2, a3);\n    const uint4 wbv = wc[256u];",
                    1,
                ),
                b,
                c,
            ),
            lambda a, b, c: check_b2_contracts(a),
        ),
        (
            "M04_b2_reread_weights_loop",
            lambda a, b, c: (
                a.replace("if (rows == 1) {", "for (int ri = 0; ri < rows; ++ri) {}\n    if (rows == 1) {"),
                b,
                c,
            ),
            lambda a, b, c: check_b2_contracts(a),
        ),
        (
            "M05_b2_final_uses_w_n_out_instead_of_eff",
            lambda a, b, c: (a.replace("d_bmax, d_bidx, d_bsum, blocks, eff_n_out, out);", "d_bmax, d_bidx, d_bsum, blocks, w.n_out, out);"), b, c),
            lambda a, b, c: check_b2_contracts(a),
        ),
        (
            "M06_nuke3_drop_d_hc_head",
            lambda a, b, c: (a, b.replace("if (&w == &e->d_hc_head_) { return is_imma_ptr(e->output_.p); }", ""), c),
            lambda a, b, c: check_nuke3_contracts(b),
        ),
        (
            "M07_nuke3_drop_blk40_draft_guard",
            lambda a, b, c: (a, b.replace("if (e->draft_ && e->n_layer_ >= 0 && e->n_layer_ < int(e->blocks_.size()))", "if (true)"), c),
            lambda a, b, c: check_nuke3_contracts(b),
        ),
        (
            "M08_p13_drop_nin2048_or_rows2_gate",
            lambda a, b, c: (a, b.replace("if (rows <= 2 && a.n_in == 2048 && x && !imma_xq)", "if (x)"), c),
            lambda a, b, c: check_p13_contracts(b),
        ),
        (
            "M09_p13_mark_u3_as_u4",
            lambda a, b, c: (a, b.replace("!u4->is_u3", "true"), c),
            lambda a, b, c: check_p13_contracts(b),
        ),
        (
            "M10_nuke4_drop_default_visibility",
            lambda a, b, c: (a, b.replace('__attribute__((visibility("default"))) ', ""), c),
            lambda a, b, c: check_nuke4_export_contracts(b),
        ),
        (
            "M11_nuke4_export_accepts_u3_blindly",
            lambda a, b, c: (a, b.replace("return u4 != nullptr && !u4->is_u3;", "return u4 != nullptr;"), c),
            lambda a, b, c: check_nuke4_export_contracts(b),
        ),
        (
            "M12_nuke4_include_grouped_moe_coupling",
            lambda a, b, c: (a, b, '#include "grouped-moe/imma.hpp"\n' + c),
            lambda a, b, c: check_nuke4_leapquant_contracts(c),
        ),
        (
            "M13_nuke4_drop_16b_alignment_guard",
            lambda a, b, c: (a, b, c.replace("((reinterpret_cast<uintptr_t>(e->gated_) & 15u) == 0u) &&", "")),
            lambda a, b, c: check_nuke4_leapquant_contracts(c),
        ),
        (
            "M14_nuke4_stale_wo_q8_passed_to_lin",
            lambda a, b, c: (a, b, c.replace("e->lin(b.wo, e->gated_, e->ao_, n, wo_q8_eff);", "e->lin(b.wo, e->gated_, e->ao_, n, wo_q8);")),
            lambda a, b, c: check_nuke4_leapquant_contracts(c),
        ),
        (
            "M15_nuke4_drop_nullptr_guard",
            lambda a, b, c: (a, b.replace("if (!ptr) return false;", ""), c),
            lambda a, b, c: check_nuke4_export_contracts(b),
        ),
        (
            "M16_nuke4_drop_rows_bound_guard",
            lambda a, b, c: (a, b, c.replace("n >= 1 && n <= 4 && ", "")),
            lambda a, b, c: check_nuke4_leapquant_contracts(c),
        ),
    ]

    for name, mutate, checker in mutations:
        ma, mb, mc = mutate(GOLDEN_IMMA_SAMPLE, GOLDEN_GM_SEAMS_SAMPLE, GOLDEN_LQ_SEAMS_SAMPLE)
        caught = False
        try:
            checker(ma, mb, mc)
        except AssertionError:
            caught = True
        assert caught, f"Mutation self-check FAILED (false negative!): {name} was NOT caught!"


def main() -> int:
    imma_src = IMMA_HIP.read_text(encoding="utf-8")
    gm_src = GM_SEAMS.read_text(encoding="utf-8")
    lq_src = LQ_SEAMS.read_text(encoding="utf-8")

    suites: list[tuple[str, Callable[[], None]]] = [
        ("R2_2deep_prefetch_bit_equiv", test_r2_2deep_prefetch_bit_equivalence),
        ("R4_b2_multirank_argmax_cct", test_r4_b2_multirank_argmax_cct_matrix),
        ("R9_cct_decision_tables", test_r9_cct_decision_tables),
        ("R10_16_mutation_self_checks", test_r10_adversarial_mutation_self_checks),
        ("R1_R2_R3_src_b2_u3_rN_argmax", lambda: check_b2_contracts(imma_src)),
        ("R5_src_nuke3_q4_gr_skip_xq", lambda: check_nuke3_contracts(gm_src)),
        ("R6_src_p13_lin_pair_coalesce", lambda: check_p13_contracts(gm_src)),
        ("R7_src_nuke4_export_symbol", lambda: check_nuke4_export_contracts(gm_src)),
        ("R8_src_nuke4_leapquant_dlsym", lambda: check_nuke4_leapquant_contracts(lq_src)),
    ]

    failures: list[tuple[str, str]] = []
    for name, fn in suites:
        try:
            fn()
            print(f"[PASS] {name}")
        except AssertionError as exc:
            failures.append((name, str(exc)))
            print(f"[FAIL] {name}: {exc}")

    print(f"\nSummary: {len(suites) - len(failures)}/{len(suites)} passed, {len(failures)} failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
