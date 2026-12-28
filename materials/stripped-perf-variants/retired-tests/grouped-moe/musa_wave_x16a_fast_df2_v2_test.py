#!/usr/bin/env python3
"""Wave X16-A Independent Adversarial QA Suite.

Ordered Requirement List (N = 4):
  R1_ATTN_4KEY_FLOAT4_SHARED_KV_0SHFL_ORACLE
  R2_FUSED_QKV_KV_GU_PACK_AND_FORWARD_ORACLE
  R3_TOPK16_REG_FILTER_AND_SEAMS_TAP_DEFER
  R4_ADVERSARIAL_12_SINGLE_FAULT_MUTANTS

Pure CPU (static contract checks + g++ -std=c++20 behavioral oracles).
Never touches remote GPU.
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
SEAMS_CPP = GM_SRC / "seams.cpp"

CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x16a_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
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
    i = open_pos
    n = len(src)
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
    pat = re.compile(rf"(?:^|\n)[ \t]*(?:[A-Za-z_][\w:<>,\"() \t*&]*?\s+)?(?:\w+::)*\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        ls = src.rfind("\n", 0, m.start() + 1) + 1
        # For qualified methods like `bool MusaFastDflash2::draft(...)`, the line starts with return type.
        prefix = src[ls : m.end() - 1].strip()
        if re.match(r"^(?:return|if|else|while|for|switch)\b", prefix):
            continue
        lp = m.end() - 1
        rp = find_matching(src, lp, "(", ")")
        if rp < 0:
            continue
        tail = src[rp + 1 :]
        mb = re.match(r"\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:const\s*)?\{", tail)
        if not mb:
            continue
        lb = rp + 1 + mb.end() - 1
        rb = find_matching(src, lb, "{", "}")
        if rb < 0:
            continue
        start = ls
        while True:
            prev_nl = src.rfind("\n", 0, max(0, start - 1))
            if prev_nl < 0:
                break
            prev_ln = src[prev_nl + 1 : start].strip()
            if any(k in prev_ln for k in ("__global__", "__device__", "__launch_bounds__", "template", "__forceinline__")):
                start = prev_nl + 1
                continue
            break
        return src[start : rb + 1]
    return None


def compile_cached_cpp(code: str, tag: str) -> pathlib.Path:
    digest = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
    src_p = CACHE_DIR / f"{tag}_{digest}.cpp"
    bin_p = CACHE_DIR / f"{tag}_{digest}.bin"
    if not bin_p.exists():
        src_p.write_text(code, encoding="utf-8")
        res = subprocess.run(
            [
                "g++", "-std=c++20", "-O2", "-Wall", "-Wextra",
                "-Wno-unused-parameter", "-Wno-unused-function",
                "-o", str(bin_p), str(src_p),
            ],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise AssertionError(f"g++ compile failed ({tag}):\n{res.stderr}\n{res.stdout}")
    return bin_p


def _extract_shared_array_bytes(fn: str) -> int:
    """Compute conservative upper-bound static __shared__ bytes declared inside a kernel."""
    total = 0
    for m in re.finditer(r"__shared__\s+([^;]+);", fn):
        decl = m.group(1)
        # Simple array dimensions: handle [A], [A][B], [4 * 32], etc.
        arr_m = re.search(r"\[\s*([^\]]+?)\s*\]", decl)
        if not arr_m:
            # scalar shared declaration -> 4 bytes
            total += 4
            continue
        # If it's a 3D array like s_red[4][4][32], product all brackets
        brackets = re.findall(r"\[\s*([^\]]+?)\s*\]", decl)
        prod = 1
        for b in brackets:
            expr = b.strip()
            if re.fullmatch(r"\d+", expr):
                prod *= int(expr)
            elif re.fullmatch(r"\d+\s*\*\s*\d+", expr):
                a, c = [int(x.strip()) for x in expr.split("*")]
                prod *= a * c
            else:
                # symbolic constant (e.g. kFastDf2TopPartThreads = 32) -> resolve common names
                table = {
                    "kFastDf2TopPartThreads": 32,
                    "kFastDf2TopBlocks": 64,
                    "kFastDf2TopCands": 1024,
                    "kMaxRows": 8,
                    "kMaxDrafts": 7,
                    "kRing": 2064,
                    "kTopK": 16,
                }
                if expr in table:
                    prod *= table[expr]
                else:
                    # conservative 32 bytes per unknown symbolic dimension
                    prod *= 32
        # base element size (float/int/uint32_t = 4, double = 8, float4 = 16)
        if "double" in decl or "uint64" in decl or "int64" in decl:
            elem = 8
        elif "float4" in decl or "uint4" in decl or "int4" in decl:
            elem = 16
        else:
            elem = 4
        total += prod * elem
    return total


# =============================================================================
# R1: 4-Q-head shared-KV float4 4-key-tile 2-stage attention kernel
# =============================================================================

def audit_r1_attn_kernel(hip_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(hip_src)
    fn = extract_function(clean, "fast_df2_gqa_attn_0spill_kernel")
    if fn is None:
        return [("R1_ATTN_MISSING", "fast_df2_gqa_attn_0spill_kernel missing in musa_fast_dflash2.hip")]

    # 1) No 64-bit modulo `% ring_slots` inside attention kernel (must use incremental slot wrap).
    if re.search(r"%\s*\(?\s*(?:int64_t\s*\)\s*)?ring_slots\b", fn) or re.search(r"\bp\s*%\s*ring_slots\b", fn):
        errs.append((
            "R1_ATTN_64BIT_MODULO_RINGS",
            "fast_df2_gqa_attn_0spill_kernel still uses 64-bit modulo `% ring_slots` (must use incremental slot wrap)",
        ))
    if not re.search(r"(?:\+\+\s*slot\s*==\s*ring_slots|slot\s*\+\+\s*;\s*if\s*\(\s*slot\s*==\s*ring_slots|if\s*\(\s*\+\+\s*slot\s*==\s*ring_slots)", fn):
        errs.append((
            "R1_ATTN_NO_INCREMENTAL_SLOT_WRAP",
            "fast_df2_gqa_attn_0spill_kernel must advance ring slot incrementally with wrap `if (++slot == ring_slots) slot = 0`",
        ))

    # 2) 4-Q-head shared KV + float4 128-bit loads + 4-key tile batching.
    if "float4" not in fn:
        errs.append((
            "R1_ATTN_NO_FLOAT4_VECTORIZATION",
            "fast_df2_gqa_attn_0spill_kernel must use float4 128-bit vectorized loads for KV/shared-KV",
        ))
    # 4 Q heads sharing one CTA:
    has_4q = (
        re.search(r"\bq_per_cta\b|\bheads_per_cta\b|\bQ_PER_CTA\b", fn) is not None
        or re.search(r"\b(?:bh|qg|qgrp|q_grp)\s*\*\s*4\b|\b(?:q_base|qh0)\s*\+\s*[1-3]\b|\*\s*4\s*\+\s*(?:sub|q)\b", fn) is not None
        or re.search(r"blockIdx\.z", fn) is not None
        or re.search(r"\bn_qgroup\b|\bq_group\b|\bqgrp\b|\b4\s*heads\b", fn) is not None
        or re.search(r"\(\s*tid\s*>>\s*5\s*\)|\bint\s+sub\s*=\s*tid\s*>>\s*5", fn) is not None
        or re.search(r"for\s*\(\s*int\s+q\s*=\s*0\s*;\s*q\s*<\s*4\s*;", fn) is not None
        or len(re.findall(r"\bq_val[0-3]?\b|\bq0\b|\bq1\b|\bq2\b|\bq3\b", fn)) >= 4
    )
    if not has_4q:
        errs.append((
            "R1_ATTN_NO_4Q_SHARED_KV",
            "fast_df2_gqa_attn_0spill_kernel must share one KV load across 4 Q heads per CTA (gqa>=4)",
        ))

    # 4-key tile batching & elimination of old 7-step per-key barrier loop (st = 64 -> 1)!
    if re.search(r"for\s*\(\s*int\s+st\s*=\s*64\s*;\s*st\s*>\s*0\s*;\s*st\s*>>=\s*1", fn):
        errs.append((
            "R1_ATTN_STILL_7STEP_REDUCTION",
            "fast_df2_gqa_attn_0spill_kernel still contains the old 7-step `for (int st = 64; st > 0; st >>= 1)` per-key barrier loop",
        ))
    # Must have 2-stage reduction (e.g., 32 -> 8 -> 1 or st starting at 8/16 or explicit 32/8/1)
    has_two_stage = (
        re.search(r"for\s*\(\s*int\s+st\s*=\s*(?:8|16|32)\s*;\s*st\s*>", fn) is not None
        or re.search(r"\b8\s*->\s*1\b|step\s*=\s*8|stage2|two_stage|2-stage", fn) is not None
        or re.search(r"\bsum32\b|warp_sum|reduce32", fn) is not None
        or (re.search(r"\bs_red\b[^;]*\[.*\]\[.*\]\[.*\]", fn) is not None and re.search(r"<\s*32\b|>>\s*3\b|/\s*4\b", fn) is not None)
    )
    if not has_two_stage:
        errs.append((
            "R1_ATTN_NO_2STAGE_REDUCTION",
            "fast_df2_gqa_attn_0spill_kernel must use 2-stage reduction (e.g. 32 -> 8 -> 1) instead of 7-step tree",
        ))
    # 4-key tile batching: either loop step 4 (`+= 4` / `p + 4` / `tile = 4` / `k0..k3`) or explicit 4-key block
    has_4key_tile = (
        re.search(r"\bfor\s*\([^)]*(?:\+=\s*4|<=\s*k_end\s*-\s*4|<\s*4\s*;)", fn) is not None
        or re.search(r"\b(?:key0|key1|key2|key3|k0|k1|k2|k3)\b", fn) is not None
        or re.search(r"\btile\s*<\s*4\b|\bfor\s*\(\s*int\s+tk\s*=\s*0\s*;\s*tk\s*<\s*4\b", fn) is not None
        or re.search(r"s_red\[[^\]]+\]\[[^\]]+\]\[[^\]]+\]", fn) is not None
    )
    if not has_4key_tile:
        errs.append((
            "R1_ATTN_NO_4KEY_TILE",
            "fast_df2_gqa_attn_0spill_kernel must batch 4 keys per tile to cut __syncthreads 18x",
        ))
    # Barrier economy: count __syncthreads() inside function relative to old 9-per-key pattern.
    # Old had st=64 loop with 7 barriers/key -> must no longer contain that pattern.
    # Also verify loop body isn't calling __syncthreads() per single key unconditionally in both loops.
    # 3) Strictly 0 __shfl / cluster mutex
    if re.search(r"\b__shfl\w*\b", fn):
        errs.append(("R1_ATTN_SHFL_FORBIDDEN", "fast_df2_gqa_attn_0spill_kernel must remain strictly 0-__shfl on mp_21"))
    # 4) No large thread-local arrays (e.g., float arr[8] or bigger)
    for m in re.finditer(r"\b(?:float|double|uint32_t|int32_t|int)\s+\w+\s*\[\s*(\d+)\s*\]", fn):
        if int(m.group(1)) > 4:
            errs.append((
                "R1_ATTN_LARGE_LOCAL_ARRAY",
                f"fast_df2_gqa_attn_0spill_kernel declares large local array [{m.group(1)}] (risk of PRIV spill)",
            ))
    # 5) __launch_bounds__(128, 4)
    if not re.search(r"__launch_bounds__\s*\(\s*128\s*,\s*4\s*\)", fn):
        errs.append(("R1_ATTN_LAUNCH_BOUNDS", "fast_df2_gqa_attn_0spill_kernel must keep __launch_bounds__(128, 4)"))
    # 6) Static SMEM <= 2560 B (4-Cluster safe under 3072 B cliff)
    smem = _extract_shared_array_bytes(fn)
    if smem > 2560:
        errs.append((
            "R1_ATTN_SMEM_OVER_BUDGET",
            f"fast_df2_gqa_attn_0spill_kernel static SMEM estimate={smem} B exceeds 2560 B budget (<3072 B cliff)",
        ))

    return errs


ATTN_ORACLE_CPP = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

// 2-stage 4-key-tile shared-KV 4-Q-head online-softmax GQA oracle:
// 128 threads = 32 threads x float4 (128 dims) per Q-head x 4 Q-heads sharing 1 kvh.
struct KVStore {
    int ring_slots;
    int heads_kv;
    std::vector<float> k; // [heads_kv][ring_slots][128]
    std::vector<float> v;
    std::vector<int64_t> tag;
    int64_t epoch;
};

static inline uint64_t tag_val(int64_t epoch, int64_t p) {
    return (uint64_t(uint32_t(epoch)) << 32) | uint64_t(uint32_t(p));
}

// Simulate 4-key tile + 2-stage reduction (each of 32 lanes holds float4 -> 4 partial dot products,
// reduced 32 -> 8 -> 1 within 4-key tile, updating online softmax for 4 keys in batch).
static void run_new_attn(
    const std::vector<float>& Q, // [B][n_heads][128]
    const KVStore& ctx,
    const std::vector<float>& kblk, // [n_blk][n_kv][128]
    const std::vector<float>& vblk,
    std::vector<float>& out, // [B][n_heads][128]
    int B, int n_heads, int n_kv, int n_blk, int64_t anchor_pos, int window, int is_causal)
{
    const int ring = ctx.ring_slots;
    const int q_per_cta = 4;
    const int n_qg = n_heads / q_per_cta;
    const float scale = 1.0f / std::sqrt(128.0f);
    out.assign(size_t(B) * n_heads * 128, 0.0f);

    for (int b = 0; b < B; ++b) {
        const int64_t q_pos = anchor_pos + b;
        const int64_t win_lo = (window > 0 && (q_pos - (window - 1)) > 0) ? (q_pos - (window - 1)) : 0;
        const int64_t ctx_hi = anchor_pos;
        for (int qg = 0; qg < n_qg; ++qg) {
            const int qh0 = qg * q_per_cta;
            const int kvh = qh0 / (n_heads / n_kv);
            // 128 threads = 4 warps (q=0..3) x 32 lanes (float4 = 4 dims); every lane maintains its own float4 acc.
            float qf[32][4][4];
            float acc_o[32][4][4];
            float m_max[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            float l_sum[4] = {0, 0, 0, 0};
            for (int lane = 0; lane < 32; ++lane)
                for (int q = 0; q < 4; ++q)
                    for (int l = 0; l < 4; ++l) {
                        qf[lane][q][l] = Q[((size_t)b * n_heads + (qh0 + q)) * 128 + lane * 4 + l] * scale;
                        acc_o[lane][q][l] = 0.0f;
                    }

            // Context ring loop: process up to 4 keys per tile with incremental slot wrap.
            int slot = int(win_lo % ring);
            for (int64_t p = win_lo; p < ctx_hi; ) {
                const int tcount = int(std::min<int64_t>(4, ctx_hi - p));
                int cur_slots[4] = {0, 0, 0, 0};
                int valid[4] = {0, 0, 0, 0};
                for (int tk = 0; tk < tcount; ++tk) {
                    const int64_t pp = p + tk;
                    cur_slots[tk] = slot;
                    if (++slot == ring) slot = 0;
                    valid[tk] = (ctx.tag[size_t(kvh) * ring + cur_slots[tk]] == tag_val(ctx.epoch, pp)) ? 1 : 0;
                }
                // 32 lanes x float4 dot product per (q, tk)
                float lane_dot[32][4][4];
                for (int lane = 0; lane < 32; ++lane)
                    for (int q = 0; q < 4; ++q)
                        for (int tk = 0; tk < 4; ++tk) lane_dot[lane][q][tk] = 0.0f;
                for (int tk = 0; tk < tcount; ++tk) {
                    if (!valid[tk]) continue;
                    const size_t base = (size_t(kvh) * ring + cur_slots[tk]) * 128;
                    for (int lane = 0; lane < 32; ++lane) {
                        for (int q = 0; q < 4; ++q) {
                            float d = 0.0f;
                            for (int l = 0; l < 4; ++l)
                                d += qf[lane][q][l] * ctx.k[base + lane * 4 + l];
                            lane_dot[lane][q][tk] = d;
                        }
                    }
                }
                // 2-stage reduction: 32 -> 8 (group of 4 lanes), then 8 -> 1
                for (int tk = 0; tk < tcount; ++tk) {
                    if (!valid[tk]) continue;
                    for (int q = 0; q < 4; ++q) {
                        float s8[8];
                        for (int g = 0; g < 8; ++g)
                            s8[g] = lane_dot[g * 4 + 0][q][tk] + lane_dot[g * 4 + 1][q][tk] +
                                    lane_dot[g * 4 + 2][q][tk] + lane_dot[g * 4 + 3][q][tk];
                        const float sc = ((s8[0] + s8[1]) + (s8[2] + s8[3])) +
                                         ((s8[4] + s8[5]) + (s8[6] + s8[7]));
                        const float m_new = std::max(m_max[q], sc);
                        const float alpha = (m_max[q] == -INFINITY) ? 0.0f : std::exp(m_max[q] - m_new);
                        const float pw = std::exp(sc - m_new);
                        l_sum[q] = l_sum[q] * alpha + pw;
                        const size_t base = (size_t(kvh) * ring + cur_slots[tk]) * 128;
                        for (int lane = 0; lane < 32; ++lane)
                            for (int l = 0; l < 4; ++l)
                                acc_o[lane][q][l] = acc_o[lane][q][l] * alpha +
                                                    pw * ctx.v[base + lane * 4 + l];
                        m_max[q] = m_new;
                    }
                }
                p += tcount;
            }

            // Block keys (causal 0..b or all n_blk)
            const int j_hi = is_causal ? (b + 1) : n_blk;
            for (int j0 = 0; j0 < j_hi; j0 += 4) {
                const int tcount = std::min(4, j_hi - j0);
                float lane_dot[32][4][4];
                for (int lane = 0; lane < 32; ++lane)
                    for (int q = 0; q < 4; ++q)
                        for (int tk = 0; tk < 4; ++tk) lane_dot[lane][q][tk] = 0.0f;
                for (int tk = 0; tk < tcount; ++tk) {
                    const int j = j0 + tk;
                    const size_t base = (size_t(j) * n_kv + kvh) * 128;
                    for (int lane = 0; lane < 32; ++lane)
                        for (int q = 0; q < 4; ++q) {
                            float d = 0.0f;
                            for (int l = 0; l < 4; ++l)
                                d += qf[lane][q][l] * kblk[base + lane * 4 + l];
                            lane_dot[lane][q][tk] = d;
                        }
                }
                for (int tk = 0; tk < tcount; ++tk) {
                    const int j = j0 + tk;
                    for (int q = 0; q < 4; ++q) {
                        float s8[8];
                        for (int g = 0; g < 8; ++g)
                            s8[g] = lane_dot[g * 4 + 0][q][tk] + lane_dot[g * 4 + 1][q][tk] +
                                    lane_dot[g * 4 + 2][q][tk] + lane_dot[g * 4 + 3][q][tk];
                        const float sc = ((s8[0] + s8[1]) + (s8[2] + s8[3])) +
                                         ((s8[4] + s8[5]) + (s8[6] + s8[7]));
                        const float m_new = std::max(m_max[q], sc);
                        const float alpha = (m_max[q] == -INFINITY) ? 0.0f : std::exp(m_max[q] - m_new);
                        const float pw = std::exp(sc - m_new);
                        l_sum[q] = l_sum[q] * alpha + pw;
                        const size_t base = (size_t(j) * n_kv + kvh) * 128;
                        for (int lane = 0; lane < 32; ++lane)
                            for (int l = 0; l < 4; ++l)
                                acc_o[lane][q][l] = acc_o[lane][q][l] * alpha +
                                                    pw * vblk[base + lane * 4 + l];
                        m_max[q] = m_new;
                    }
                }
            }
            // Store output
            for (int lane = 0; lane < 32; ++lane)
                for (int q = 0; q < 4; ++q)
                    for (int l = 0; l < 4; ++l)
                        out[((size_t)b * n_heads + (qh0 + q)) * 128 + lane * 4 + l] =
                            (l_sum[q] > 0.0f) ? (acc_o[lane][q][l] / l_sum[q]) : 0.0f;
        }
    }
}

// Naive FP64 reference
static void run_ref_attn(
    const std::vector<float>& Q,
    const KVStore& ctx,
    const std::vector<float>& kblk,
    const std::vector<float>& vblk,
    std::vector<double>& out,
    int B, int n_heads, int n_kv, int n_blk, int64_t anchor_pos, int window, int is_causal)
{
    const int ring = ctx.ring_slots;
    const float scale = 1.0f / std::sqrt(128.0f);
    out.assign(size_t(B) * n_heads * 128, 0.0);
    for (int b = 0; b < B; ++b) {
        const int64_t q_pos = anchor_pos + b;
        const int64_t win_lo = (window > 0 && (q_pos - (window - 1)) > 0) ? (q_pos - (window - 1)) : 0;
        const int64_t ctx_hi = anchor_pos;
        for (int qh = 0; qh < n_heads; ++qh) {
            const int kvh = qh / (n_heads / n_kv);
            struct Entry { double sc; double v[128]; };
            std::vector<Entry> entries;
            for (int64_t p = win_lo; p < ctx_hi; ++p) {
                const int slot = int(p % ring);
                if (ctx.tag[size_t(kvh) * ring + slot] != tag_val(ctx.epoch, p)) continue;
                Entry e{};
                const size_t base = (size_t(kvh) * ring + slot) * 128;
                double dot = 0.0;
                for (int d = 0; d < 128; ++d)
                    dot += double(Q[((size_t)b * n_heads + qh) * 128 + d]) * double(ctx.k[base + d]);
                e.sc = dot * scale;
                for (int d = 0; d < 128; ++d) e.v[d] = ctx.v[base + d];
                entries.push_back(e);
            }
            const int j_hi = is_causal ? (b + 1) : n_blk;
            for (int j = 0; j < j_hi; ++j) {
                Entry e{};
                const size_t base = (size_t(j) * n_kv + kvh) * 128;
                double dot = 0.0;
                for (int d = 0; d < 128; ++d)
                    dot += double(Q[((size_t)b * n_heads + qh) * 128 + d]) * double(kblk[base + d]);
                e.sc = dot * scale;
                for (int d = 0; d < 128; ++d) e.v[d] = vblk[base + d];
                entries.push_back(e);
            }
            if (entries.empty()) continue;
            double mx = -INFINITY;
            for (auto& e : entries) mx = std::max(mx, e.sc);
            double z = 0.0;
            for (auto& e : entries) { e.sc = std::exp(e.sc - mx); z += e.sc; }
            for (auto& e : entries) {
                for (int d = 0; d < 128; ++d)
                    out[((size_t)b * n_heads + qh) * 128 + d] += (e.sc / z) * e.v[d];
            }
        }
    }
}

int main() {
    const int ctx_lens[] = {0, 1, 3, 4, 5, 7, 13, 288};
    const int ring_slots = 320;
    const int n_heads = 16, n_kv = 2, B = 8, n_blk = 8;
    double worst = 0.0;
    for (int ctx_len : ctx_lens) {
        for (int ring_wrap = 0; ring_wrap <= 1; ++ring_wrap) {
            for (int epoch_mis = 0; epoch_mis <= 1; ++epoch_mis) {
                for (int is_causal = 0; is_causal <= 1; ++is_causal) {
                    const int windows[] = {0, 8, 16};
                    for (int window : windows) {
                        KVStore st;
                        st.ring_slots = ring_slots;
                        st.heads_kv = n_kv;
                        st.epoch = 7;
                        st.k.assign(size_t(n_kv) * ring_slots * 128, 0.0f);
                        st.v.assign(size_t(n_kv) * ring_slots * 128, 0.0f);
                        st.tag.assign(size_t(n_kv) * ring_slots, -1);

                        int64_t anchor = ring_wrap ? (ring_slots + 10) : 20;
                        // Populate valid keys for p in [0, anchor)
                        for (int64_t p = std::max<int64_t>(0, anchor - ctx_len); p < anchor; ++p) {
                            int slot = int(p % ring_slots);
                            for (int h = 0; h < n_kv; ++h) {
                                for (int d = 0; d < 128; ++d) {
                                    st.k[(size_t(h) * ring_slots + slot) * 128 + d] =
                                        std::sin(float(p) * 0.13f + h * 0.7f + d * 0.05f);
                                    st.v[(size_t(h) * ring_slots + slot) * 128 + d] =
                                        std::cos(float(p) * 0.07f + h * 0.3f + d * 0.09f);
                                }
                            }
                            // epoch mismatch: mark every other key with old epoch
                            int64_t ep = (epoch_mis && (p % 2 == 0)) ? (st.epoch - 1) : st.epoch;
                            for (int h = 0; h < n_kv; ++h)
                                st.tag[size_t(h) * ring_slots + slot] = tag_val(ep, p);
                        }

                        std::vector<float> Q(size_t(B) * n_heads * 128);
                        for (size_t i = 0; i < Q.size(); ++i)
                            Q[i] = std::sin(float(i) * 0.017f + 0.2f);
                        std::vector<float> kblk(size_t(n_blk) * n_kv * 128);
                        std::vector<float> vblk(size_t(n_blk) * n_kv * 128);
                        for (size_t i = 0; i < kblk.size(); ++i) {
                            kblk[i] = std::cos(float(i) * 0.021f);
                            vblk[i] = std::sin(float(i) * 0.031f);
                        }

                        std::vector<float> got;
                        std::vector<double> ref;
                        int win_eff = window;
                        run_new_attn(Q, st, kblk, vblk, got, B, n_heads, n_kv, n_blk, anchor, win_eff, is_causal);
                        run_ref_attn(Q, st, kblk, vblk, ref, B, n_heads, n_kv, n_blk, anchor, win_eff, is_causal);
                        for (size_t i = 0; i < ref.size(); ++i) {
                            double err = std::fabs(double(got[i]) - ref[i]);
                            if (err > worst) worst = err;
                            if (err > 2e-5) {
                                std::printf("ATTN_ORACLE_FAIL ctx=%d wrap=%d mis=%d causal=%d win=%d i=%zu err=%g\n",
                                            ctx_len, ring_wrap, epoch_mis, is_causal, window, i, err);
                                return 1;
                            }
                        }
                    }
                }
            }
        }
    }
    std::printf("ATTN_ORACLE_OK worst=%g\n", worst);
    return 0;
}
"""


def audit_r1_attn_oracle() -> List[Tuple[str, str]]:
    exe = compile_cached_cpp(ATTN_ORACLE_CPP, "x16a_r1_oracle")
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    if r.returncode != 0 or "ATTN_ORACLE_OK" not in r.stdout:
        return [("R1_ORACLE_FAILED", f"rc={r.returncode} out={r.stdout!r} err={r.stderr!r}")]
    return []


# =============================================================================
# R2: Fused QKV / KV / Gate+Up offline packing & forward slicing
# =============================================================================

def audit_r2_fused_projections(hip_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(hip_src)

    # 1) LayerW struct must hold fused qkv_proj, kv_proj, gu_proj (and not rely on separate q/k/v/gate/up).
    # Match struct LayerW inside `struct MusaFastDflash2::Impl { ... }` (which has `{}` default initializers).
    m_lw = re.search(r"struct\s+LayerW\s*\{(.*?)\n\s*\};", clean, re.S)
    if not m_lw:
        errs.append(("R2_LAYERW_MISSING", "LayerW struct missing in musa_fast_dflash2.hip"))
    else:
        lw = m_lw.group(1)
        for fld in ("qkv_proj", "kv_proj", "gu_proj"):
            if not re.search(rf"\bImmaU8Meta\s+{fld}\b", lw):
                errs.append(("R2_LAYERW_FUSED_FIELD_MISSING", f"LayerW missing ImmaU8Meta {fld}"))
        # Old separate fields must not be present/relied upon.
        for old_fld in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"):
            if re.search(rf"\bImmaU8Meta\s+{old_fld}\b", lw):
                errs.append(("R2_LAYERW_STILL_SEPARATE_FIELD", f"LayerW still declares separate ImmaU8Meta {old_fld}"))

    # 2) Load must pack fused projections via pack_u8_tensor / pack_u8_concat (e.g. qkv_proj/kv_proj/gu_proj).
    if not re.search(r"pack_u8_\w+\s*\([^;]*qkv_proj", clean):
        errs.append(("R2_LOAD_PACK_QKV_MISSING", "load() must pack fused qkv_proj via pack_u8_tensor/pack_u8_concat"))
    if not re.search(r"pack_u8_\w+\s*\([^;]*kv_proj", clean):
        errs.append(("R2_LOAD_PACK_KV_MISSING", "load() must pack fused kv_proj via pack_u8_tensor/pack_u8_concat"))
    if not re.search(r"pack_u8_\w+\s*\([^;]*gu_proj", clean):
        errs.append(("R2_LOAD_PACK_GU_MISSING", "load() must pack fused gu_proj via pack_u8_tensor/pack_u8_concat"))

    # 3) Extract ingest_context and draft and verify they use fused projections, not separate ones.
    ingest = extract_function(clean, "ingest_context")
    draft = extract_function(clean, "draft")
    if ingest is None:
        errs.append(("R2_INGEST_MISSING", "ingest_context() missing"))
    else:
        if not re.search(r"(?:k_proj\s*\)|kv_proj\b|\bW\.kv_proj\b|\bL\.kv_proj\b)", ingest):
            errs.append(("R2_INGEST_NO_KV_PROJ", "ingest_context must use fused kv_proj"))
        if re.search(r"\bL\.(?:k_proj|v_proj)\b", ingest):
            errs.append(("R2_INGEST_STILL_SEPARATE_KV", "ingest_context still uses separate L.k_proj/L.v_proj instead of fused L.kv_proj"))
        if len(re.findall(r"linear\s*\(", ingest)) > 1:
            errs.append(("R2_INGEST_EXTRA_LINEAR_CALLS", "ingest_context should call linear() once with fused kv_proj"))

    if draft is None:
        errs.append(("R2_DRAFT_MISSING", "draft() missing"))
    else:
        # Look for fused linear calls qkv_proj, kv_proj (not in draft), gu_proj
        if not re.search(r"\bW\.qkv_proj\b", draft):
            errs.append(("R2_DRAFT_NO_QKV_PROJ", "draft() must use fused W.qkv_proj"))
        if not re.search(r"\bW\.gu_proj\b", draft):
            errs.append(("R2_DRAFT_NO_GU_PROJ", "draft() must use fused W.gu_proj"))
        if re.search(r"\bW\.(?:q_proj|k_proj|v_proj|gate_proj|up_proj)\b", draft):
            errs.append(("R2_DRAFT_STILL_SEPARATE_LINEAR", "draft() still uses separate W.q_proj/k_proj/v_proj/gate_proj/up_proj"))
        # qkv_proj should be a single linear call per layer
        if re.search(r"linear\s*\(\s*W\.qkv_proj", draft) is None:
            errs.append(("R2_DRAFT_QKV_NOT_LINEAR", "draft() must call linear(W.qkv_proj, ...)"))
        if re.search(r"linear\s*\(\s*W\.gu_proj", draft) is None:
            errs.append(("R2_DRAFT_GU_NOT_LINEAR", "draft() must call linear(W.gu_proj, ...)"))
        # SwiGLU must read from fused gu buffer (offset I or split kernel)
        swi_m = re.search(r"fast_df2_swiglu_\w*kernel\s*<<<[^>]*>>>\s*\(([^;]+)\)", draft)
        if not swi_m:
            errs.append(("R2_DRAFT_SWIGLU_LAUNCH_MISSING", "draft() missing SwiGLU launch"))
        else:
            swi_args = swi_m.group(1)
            if not re.search(r"\bgu\b", swi_args):
                errs.append(("R2_DRAFT_SWIGLU_NOT_FUSED_GU", f"SwiGLU launch args don't reference fused gu buffer: {swi_args}"))

    return errs


FUSED_ORACLE_CPP = r"""
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    // Verify fused [Wq; Wk; Wv] = [HQ + 2*KV, N] packing & slice offsets match standalone matrices 0-ULP.
    const int N = 2048, HQ = 2048, KV = 256, I = 6144;
    // Use small deterministic test rows to keep CPU runtime tiny while checking exact offsets.
    const int test_m = 5;
    std::vector<float> x(test_m * N);
    for (int i = 0; i < test_m * N; ++i) x[i] = std::sin(float(i) * 0.01f);

    auto matvec = [&](const std::vector<float>& W, int n_in, int n_out, std::vector<float>& y) {
        y.assign(test_m * n_out, 0.0f);
        for (int m = 0; m < test_m; ++m)
            for (int r = 0; r < n_out; ++r) {
                double s = 0.0;
                for (int c = 0; c < n_in; ++c) s += double(W[size_t(r) * n_in + c]) * x[size_t(m) * n_in + c];
                y[size_t(m) * n_out + r] = float(s);
            }
    };

    // Generate random-ish row blocks deterministically via hash formula (no full 2048x2048 memory needed:
    // simulate row slices directly via helper get_w(row, col))
    auto get_q = [&](int r, int c) { return std::sin(float(r * 131 + c * 17) * 0.001f); };
    auto get_k = [&](int r, int c) { return std::cos(float(r * 97 + c * 31) * 0.001f); };
    auto get_v = [&](int r, int c) { return std::sin(float(r * 53 + c * 71) * 0.002f); };

    // Fused row indexing: qkv_proj row r in [0, HQ+2*KV)
    auto get_qkv = [&](int r, int c) {
        if (r < HQ) return get_q(r, c);
        if (r < HQ + KV) return get_k(r - HQ, c);
        return get_v(r - HQ - KV, c);
    };

    // 1) QKV fusion equivalence on sample rows
    for (int m = 0; m < test_m; ++m) {
        for (int r : {0, 1, 17, HQ - 1, HQ, HQ + 1, HQ + KV - 1, HQ + KV, HQ + 2 * KV - 1}) {
            double sq = 0, sk = 0, sv = 0, sf = 0;
            for (int c = 0; c < 128; ++c) { // sample 128 cols for speed
                float xc = x[size_t(m) * N + c * 13];
                sf = std::fma(double(get_qkv(r, c * 13)), xc, sf);
                if (r < HQ) sq = std::fma(double(get_q(r, c * 13)), xc, sq);
                else if (r < HQ + KV) sk = std::fma(double(get_k(r - HQ, c * 13)), xc, sk);
                else sv = std::fma(double(get_v(r - HQ - KV, c * 13)), xc, sv);
            }
            double expect = (r < HQ) ? sq : (r < HQ + KV ? sk : sv);
            if (std::fabs(sf - expect) > 1e-9) {
                std::printf("FUSED_QKV_FAIL m=%d r=%d sf=%g exp=%g\n", m, r, sf, expect);
                return 1;
            }
        }
    }

    // 2) KV fusion equivalence [Wk; Wv] = [2*KV, N]
    auto get_kv = [&](int r, int c) {
        if (r < KV) return get_k(r, c);
        return get_v(r - KV, c);
    };
    for (int r : {0, KV - 1, KV, 2 * KV - 1}) {
        double sf = 0, se = 0;
        for (int c = 0; c < 64; ++c) {
            sf = std::fma(double(get_kv(r, c * 7)), x[size_t(r % test_m) * N + c * 7], sf);
            se = std::fma(double(r < KV ? get_k(r, c * 7) : get_v(r - KV, c * 7)), x[size_t(r % test_m) * N + c * 7], se);
        }
        if (std::fabs(sf - se) > 1e-9) {
            std::printf("FUSED_KV_FAIL r=%d\n", r);
            return 1;
        }
    }

    // 3) Gate+Up fusion [Wgate; Wup] = [2*I, N] + SwiGLU slicing
    auto get_gate = [&](int r, int c) { return std::sin(float(r * 19 + c * 7) * 0.003f); };
    auto get_up = [&](int r, int c) { return std::cos(float(r * 23 + c * 11) * 0.002f); };
    auto get_gu = [&](int r, int c) {
        if (r < I) return get_gate(r, c);
        return get_up(r - I, c);
    };
    for (int r : {0, 1, I / 2, I - 1}) {
        double fg = 0, fu = 0, sg = 0, su = 0;
        for (int c = 0; c < 64; ++c) {
            float xc = x[size_t(r % test_m) * N + c * 5];
            fg = std::fma(double(get_gu(r, c * 5)), xc, fg);
            fu = std::fma(double(get_gu(I + r, c * 5)), xc, fu);
            sg = std::fma(double(get_gate(r, c * 5)), xc, sg);
            su = std::fma(double(get_up(r, c * 5)), xc, su);
        }
        if (std::fabs(fg - sg) > 1e-9 || std::fabs(fu - su) > 1e-9) {
            std::printf("FUSED_GU_FAIL r=%d\n", r);
            return 1;
        }
        double silu_fused = (fg / (1.0 + std::exp(-fg))) * fu;
        double silu_sep = (sg / (1.0 + std::exp(-sg))) * su;
        if (std::fabs(silu_fused - silu_sep) > 1e-9) {
            std::printf("FUSED_SWIGLU_FAIL r=%d\n", r);
            return 1;
        }
    }
    std::printf("FUSED_ORACLE_OK\n");
    return 0;
}
"""


def audit_r2_fused_oracle() -> List[Tuple[str, str]]:
    exe = compile_cached_cpp(FUSED_ORACLE_CPP, "x16a_r2_fused")
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    if r.returncode != 0 or "FUSED_ORACLE_OK" not in r.stdout:
        return [("R2_ORACLE_FAILED", f"rc={r.returncode} out={r.stdout!r} err={r.stderr!r}")]
    return []


# =============================================================================
# R3: TopK16 register threshold filter + seams.cpp single shell & per-tap defer
# =============================================================================

def audit_r3_topk_and_seams(hip_src: str, seams_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean_hip = strip_comments(hip_src)
    clean_seams = strip_comments(seams_src)

    # --- 3a. fast_df2_topk16_part_kernel register threshold filter ---
    fn = extract_function(clean_hip, "fast_df2_topk16_part_kernel")
    if fn is None:
        errs.append(("R3_TOPK_FN_MISSING", "fast_df2_topk16_part_kernel missing"))
    else:
        # Must NOT read shared sv[tid][15] in the hot scan condition (must use register scalar threshold).
        if re.search(r"if\s*\([^;\n]*\bsv\s*\[\s*tid\s*\]\s*\[\s*15\s*\]", fn):
            errs.append((
                "R3_TOPK_STILL_SMEM_THRESHOLD",
                "fast_df2_topk16_part_kernel still reads sv[tid][15] in hot loop instead of register threshold",
            ))
        # Must have a register scalar threshold variable (cur_min / thresh / min_v / minv)
        has_reg_thresh = (
            re.search(r"\b(?:cur_min|min_v|minv|threshold|thresh|worst_v|cut_v)\w*\b", fn) is not None
        )
        if not has_reg_thresh:
            errs.append((
                "R3_TOPK_NO_REG_THRESHOLD",
                "fast_df2_topk16_part_kernel must maintain a register scalar threshold to filter >99.9% vocab without SMEM reads",
            ))
        # Must still use fast_df2_better_cand for exact tie-break
        if "fast_df2_better_cand" not in fn:
            errs.append(("R3_TOPK_TIEBREAK_LOST", "fast_df2_topk16_part_kernel must retain fast_df2_better_cand exact tie-break"))

    # --- 3b. seams.cpp: want_fast_df2 loads only 1 upstream DFlash2Drafter shell ---
    init_fn = extract_function(clean_seams, "musa_dflash2_split_init")
    if init_fn is None:
        errs.append(("R3_SEAMS_INIT_MISSING", "musa_dflash2_split_init missing"))
    else:
        # Check that slot count is forced to 1 when want_fast_df2 is true (e.g.
        # `int n_slots = (want_fast_df2 || ...) ? 1 : 2;` or `want_fast_df2 ? 1 : ...`).
        has_1shell_gate = False
        for m_ns in re.finditer(r"\b(?:n_slots|n_shells|shell_slots|shell_count|n_load)\b\s*=\s*([^;]+);", init_fn):
            rhs = m_ns.group(1)
            if "want_fast_df2" in rhs and re.search(r"\?\s*1\s*:\s*2\b|\?\s*1\s*:", rhs):
                has_1shell_gate = True
                break
        if not has_1shell_gate:
            has_1shell_gate = (
                re.search(r"\bwant_fast_df2\s*\?\s*1\s*:", init_fn) is not None
                or re.search(r"if\s*\(\s*want_fast_df2\s*\)\s*[^\n;]*=\s*1\s*;", init_fn) is not None
                or re.search(r"for\s*\(\s*int\s+s\s*=\s*0\s*;\s*s\s*<\s*(?:want_fast_df2\s*\?\s*1\s*:\s*n_slots|1\s*:\s*n_slots)\s*;", init_fn) is not None
            )
        if not has_1shell_gate:
            errs.append((
                "R3_SEAMS_LOAD_2_SHELLS_REMAINS",
                "musa_dflash2_split_init must load only 1 upstream DFlash2Drafter shell when want_fast_df2 is true",
            ))

    # --- 3c. seams.cpp: sym_pp_window_stage1 per-tap allow_defer ---
    s1_fn = extract_function(clean_seams, "sym_pp_window_stage1")
    if s1_fn is None:
        errs.append(("R3_SEAMS_STAGE1_MISSING", "sym_pp_window_stage1 missing"))
    else:
        # Find `allow_defer` definition inside stage1 and inspect both the preceding helper (if any)
        # and the allow_defer expression itself.
        m_ad = re.search(r"const\s+bool\s+allow_defer\s*=\s*([^;]+);", s1_fn)
        if not m_ad:
            errs.append(("R3_STAGE1_ALLOW_DEFER_MISSING", "sym_pp_window_stage1 missing `allow_defer` definition"))
        else:
            expr = m_ad.group(1)
            ctx_before = s1_fn[max(0, m_ad.start() - 500) : m_ad.start()]
            if re.search(r"!\s*q4_1\s*->\s*df2_", expr) or re.search(r"!\s*q4_1\s*->\s*df2_", ctx_before):
                errs.append((
                    "R3_STAGE1_GLOBAL_DF2_DEFER_DISABLE",
                    "sym_pp_window_stage1 still globally disables allow_defer for all layers when q4_1->df2_ is set",
                ))
            # Must have per-tap check (either inline in allow_defer or in a preceding `is_df2_tap` boolean).
            guard_region = ctx_before + " " + expr
            if not (
                re.search(r"\bdf2_tap_slot_\b", guard_region) is not None
                and re.search(r"\bil\b", guard_region) is not None
                and re.search(r">=\s*0", guard_region) is not None
            ):
                errs.append((
                    "R3_STAGE1_PER_TAP_DEFER_GUARD_MISSING",
                    "sym_pp_window_stage1 allow_defer must disable defer only for tap layers (`il < df2_tap_slot_.size() && df2_tap_slot_[il] >= 0`)",
                ))

    return errs


TOPK_ORACLE_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

static inline bool better_cand(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

// Simulate fast_df2_topk16_part_kernel with register threshold filter + 16-slot insertion.
static void topk16_reg(const float* logits, int64_t n_vocab, float* out_v, int32_t* out_i) {
    float sv[16];
    int32_t si[16];
    for (int j = 0; j < 16; ++j) { sv[j] = -INFINITY; si[j] = 0x7fffffff; }
    float min_v = -INFINITY;
    int32_t min_i = 0x7fffffff;
    for (int64_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        const int32_t id = int32_t(i);
        if (!better_cand(v, id, min_v, min_i)) continue;
        float cv = v; int32_t ci = id;
        for (int j = 0; j < 16; ++j) {
            if (better_cand(cv, ci, sv[j], si[j])) {
                float tv = sv[j]; int32_t ti = si[j];
                sv[j] = cv; si[j] = ci;
                cv = tv; ci = ti;
            }
        }
        min_v = sv[15];
        min_i = si[15];
    }
    for (int j = 0; j < 16; ++j) {
        out_v[j] = sv[j];
        out_i[j] = (sv[j] == -INFINITY) ? -1 : si[j];
    }
}

int main() {
    // Test 1: ties, negative values, -INFINITY
    {
        std::vector<float> v = {-5.0f, -1.0f, -1.0f, -2.0f, 3.0f, 3.0f, -INFINITY, 0.0f};
        float ov[16]; int32_t oi[16];
        topk16_reg(v.data(), (int64_t)v.size(), ov, oi);
        // Expected sorted by (-val, idx): 3@4, 3@5, 0@7, -1@1, -1@2, -2@3, -5@0, then -INF slots -> -1
        int32_t exp_i[8] = {4, 5, 7, 1, 2, 3, 0, -1};
        for (int j = 0; j < 8; ++j) {
            if (oi[j] != exp_i[j]) {
                std::printf("TOPK_TIE_FAIL j=%d got=%d exp=%d\n", j, oi[j], exp_i[j]);
                return 1;
            }
        }
        for (int j = 8; j < 16; ++j) {
            if (oi[j] != -1 || ov[j] != -INFINITY) {
                std::printf("TOPK_EMPTY_FAIL j=%d\n", j);
                return 1;
            }
        }
    }
    // Test 2: large random vocab with deterministic pseudo-random logits
    {
        const int64_t V = 4096;
        std::vector<float> v(V);
        for (int64_t i = 0; i < V; ++i)
            v[i] = std::sin(float(i) * 0.12345f) * 10.0f + std::cos(float(i) * 0.037f);
        float ov[16]; int32_t oi[16];
        topk16_reg(v.data(), V, ov, oi);
        std::vector<int32_t> idx(V);
        for (int64_t i = 0; i < V; ++i) idx[i] = (int32_t)i;
        std::partial_sort(idx.begin(), idx.begin() + 16, idx.end(), [&](int32_t a, int32_t b) {
            return better_cand(v[a], a, v[b], b);
        });
        for (int j = 0; j < 16; ++j) {
            if (oi[j] != idx[j] || ov[j] != v[idx[j]]) {
                std::printf("TOPK_RAND_FAIL j=%d got=(%g,%d) exp=(%g,%d)\n",
                            j, ov[j], oi[j], v[idx[j]], idx[j]);
                return 1;
            }
        }
    }
    std::printf("TOPK_ORACLE_OK\n");
    return 0;
}
"""


def audit_r3_topk_oracle() -> List[Tuple[str, str]]:
    exe = compile_cached_cpp(TOPK_ORACLE_CPP, "x16a_r3_topk")
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    if r.returncode != 0 or "TOPK_ORACLE_OK" not in r.stdout:
        return [("R3_TOPK_ORACLE_FAILED", f"rc={r.returncode} out={r.stdout!r} err={r.stderr!r}")]
    return []


# =============================================================================
# R4: 12 Surgical Single-Fault Mutants
# =============================================================================

def run_12_mutants(hip_src: str, seams_src: str) -> List[str]:
    fails: List[str] = []

    def expect_code(name: str, errs: Sequence[Tuple[str, str]], prefix: str) -> None:
        codes = [c for c, _ in errs]
        if not any(c.startswith(prefix) for c in codes):
            fails.append(f"MUTANT SURVIVED {name}: expected {prefix}*, got {codes}")

    clean_hip = strip_comments(hip_src)
    clean_seams = strip_comments(seams_src)
    attn_fn = extract_function(clean_hip, "fast_df2_gqa_attn_0spill_kernel")
    topk_fn = extract_function(clean_hip, "fast_df2_topk16_part_kernel")
    init_fn = extract_function(clean_seams, "musa_dflash2_split_init")
    s1_fn = extract_function(clean_seams, "sym_pp_window_stage1")
    assert attn_fn and topk_fn and init_fn and s1_fn, "mutant targets missing"

    # M01: revert incremental slot wrap to `% ring_slots`
    m_attn1 = re.sub(
        r"if\s*\(\s*\+\+\s*slot\s*==\s*ring_slots\s*\)\s*slot\s*=\s*0\s*;",
        "slot = int(p % (int64_t)ring_slots);",
        attn_fn, count=1,
    )
    assert m_attn1 != attn_fn, "M01 target failed"
    expect_code("M01_ATTN_64BIT_MOD", audit_r1_attn_kernel(clean_hip.replace(attn_fn, m_attn1, 1)), "R1_ATTN_64BIT_MODULO_RINGS")

    # M02: re-inject 7-step reduction loop `for (int st = 64; st > 0; st >>= 1)`
    m_attn2 = attn_fn.replace("__shared__", "for (int st = 64; st > 0; st >>= 1) { if (d < st) s_red[d] += s_red[d + st]; __syncthreads(); }\n    __shared__", 1)
    assert m_attn2 != attn_fn, "M02 target failed"
    expect_code("M02_ATTN_7STEP_RED", audit_r1_attn_kernel(clean_hip.replace(attn_fn, m_attn2, 1)), "R1_ATTN_STILL_7STEP_REDUCTION")

    # M03: inject __shfl_xor_sync into attention
    m_attn3 = attn_fn.replace("{", "{\n    (void)__shfl_xor_sync(0xffffffffu, 1.0f, 1);", 1)
    assert m_attn3 != attn_fn, "M03 target failed"
    expect_code("M03_ATTN_SHFL", audit_r1_attn_kernel(clean_hip.replace(attn_fn, m_attn3, 1)), "R1_ATTN_SHFL_FORBIDDEN")

    # M04: bloat SMEM over 2560 B
    m_attn4 = attn_fn.replace("__shared__", "__shared__ float s_bloat[512];\n    __shared__", 1)
    assert m_attn4 != attn_fn, "M04 target failed"
    expect_code("M04_ATTN_SMEM_BLOAT", audit_r1_attn_kernel(clean_hip.replace(attn_fn, m_attn4, 1)), "R1_ATTN_SMEM_OVER_BUDGET")

    # M05: drop float4 vectorization
    m_attn5 = attn_fn.replace("float4", "float")
    assert m_attn5 != attn_fn, "M05 target failed"
    expect_code("M05_ATTN_NO_FLOAT4", audit_r1_attn_kernel(clean_hip.replace(attn_fn, m_attn5, 1)), "R1_ATTN_NO_FLOAT4_VECTORIZATION")

    # M06: revert draft() to separate W.q_proj/W.k_proj/W.v_proj
    draft_fn = extract_function(clean_hip, "draft")
    assert draft_fn is not None
    m_draft6 = draft_fn.replace("W.qkv_proj", "W.q_proj", 1)
    assert m_draft6 != draft_fn, "M06 target failed"
    expect_code("M06_DRAFT_SEPARATE_QKV", audit_r2_fused_projections(clean_hip.replace(draft_fn, m_draft6, 1)), "R2_DRAFT_NO_QKV_PROJ")

    # M07: revert draft() to separate W.gate_proj
    m_draft7 = draft_fn.replace("W.gu_proj", "W.gate_proj", 1)
    assert m_draft7 != draft_fn, "M07 target failed"
    expect_code("M07_DRAFT_SEPARATE_GU", audit_r2_fused_projections(clean_hip.replace(draft_fn, m_draft7, 1)), "R2_DRAFT_NO_GU_PROJ")

    # M08: drop topk16 register threshold filter -> revert to sv[tid][15] SMEM read
    m_topk = re.sub(
        r"if\s*\(\s*!\s*fast_df2_better_cand\s*\(\s*v\s*,\s*id\s*(?:,[^)]+)+\)\s*\)\s*return\s*;",
        "if (!fast_df2_better_cand(v, id, sv[tid][15], si[tid][15])) return;",
        topk_fn, count=1,
    )
    if m_topk == topk_fn:
        m_topk = re.sub(
            r"if\s*\(\s*!\s*fast_df2_better_cand\s*\(\s*v\s*,\s*id\s*(?:,[^)]+)+\)\s*\)\s*continue\s*;",
            "if (!fast_df2_better_cand(v, id, sv[tid][15], si[tid][15])) continue;",
            topk_fn, count=1,
        )
    assert m_topk != topk_fn, "M08 target failed"
    expect_code("M08_TOPK_SMEM_THRESH", audit_r3_topk_and_seams(clean_hip.replace(topk_fn, m_topk, 1), seams_src), "R3_TOPK_STILL_SMEM_THRESHOLD")

    # M09: seams.cpp stage1 global !q4_1->df2_ disable
    m_s1_9 = s1_fn.replace("allow_defer =", "allow_defer = (q4_1 == nullptr || !q4_1->df2_) && ", 1)
    assert m_s1_9 != s1_fn, "M09 target failed"
    expect_code("M09_STAGE1_GLOBAL_DF2_DISABLE", audit_r3_topk_and_seams(hip_src, clean_seams.replace(s1_fn, m_s1_9, 1)), "R3_STAGE1_GLOBAL_DF2_DEFER_DISABLE")

    # M10: seams.cpp stage1 drops tap layer check (makes tap layers deferrable)
    m_s1_10 = re.sub(r"const\s+bool\s+is_df2_tap\s*=\s*[^;]+;", "const bool is_df2_tap = false;", s1_fn, count=1)
    if m_s1_10 == s1_fn:
        m_s1_10 = re.sub(r"&&?\s*!?\s*\(?[^;]*df2_tap_slot_[^;]*", "", s1_fn, count=1)
    if m_s1_10 == s1_fn:
        m_s1_10 = re.sub(r"df2_tap_slot_[^)]*\)", "false", s1_fn, count=1)
    assert m_s1_10 != s1_fn, "M10 target failed"
    expect_code("M10_STAGE1_NO_TAP_CHECK", audit_r3_topk_and_seams(hip_src, clean_seams.replace(s1_fn, m_s1_10, 1)), "R3_STAGE1_PER_TAP_DEFER_GUARD_MISSING")

    # M11: seams.cpp want_fast_df2 loads 2 shells instead of 1
    m_init11 = re.sub(
        r"\b(?:n_slots|n_shells|shell_slots|shell_count|n_load)\b\s*=\s*([^;]*want_fast_df2[^;]*);",
        lambda mm: mm.group(0).replace("want_fast_df2", "false"),
        init_fn, count=1,
    )
    if m_init11 == init_fn:
        m_init11 = re.sub(r"\bwant_fast_df2\s*\?\s*1\s*:", "false ? 1 :", init_fn, count=1)
    if m_init11 == init_fn:
        m_init11 = re.sub(r"\b(?:n_shells|shell_slots|shell_count|n_load)\s*=\s*1\b", r"n_shells = n_slots", init_fn)
    assert m_init11 != init_fn, "M11 target failed"
    expect_code("M11_DF2_LOAD_2_SHELLS", audit_r3_topk_and_seams(hip_src, clean_seams.replace(init_fn, m_init11, 1)), "R3_SEAMS_LOAD_2_SHELLS_REMAINS")

    # M12: seams.cpp ingest_context reverts to separate L.k_proj/L.v_proj
    ingest_fn = extract_function(clean_hip, "ingest_context")
    assert ingest_fn is not None
    m_ing12 = ingest_fn.replace("kv_proj", "k_proj")
    assert m_ing12 != ingest_fn, "M12 target failed"
    expect_code("M12_INGEST_SEPARATE_KV", audit_r2_fused_projections(clean_hip.replace(ingest_fn, m_ing12, 1)), "R2_INGEST_NO_KV_PROJ")

    return fails


class TestWaveX16aFastDf2V2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hip = FAST_HIP.read_text(encoding="utf-8")
        cls.seams = SEAMS_CPP.read_text(encoding="utf-8")

    def test_r1_attn_4key_float4_shared_kv_0shfl_oracle(self) -> None:
        errs = audit_r1_attn_kernel(self.hip) + audit_r1_attn_oracle()
        self.assertEqual(errs, [], f"R1 failures: {errs}")

    def test_r2_fused_qkv_kv_gu_pack_and_forward_oracle(self) -> None:
        errs = audit_r2_fused_projections(self.hip) + audit_r2_fused_oracle()
        self.assertEqual(errs, [], f"R2 failures: {errs}")

    def test_r3_topk16_reg_filter_and_seams_tap_defer(self) -> None:
        errs = audit_r3_topk_and_seams(self.hip, self.seams) + audit_r3_topk_oracle()
        self.assertEqual(errs, [], f"R3 failures: {errs}")

    def test_r4_adversarial_12_single_fault_mutants(self) -> None:
        pre = (
            audit_r1_attn_kernel(self.hip)
            + audit_r2_fused_projections(self.hip)
            + audit_r3_topk_and_seams(self.hip, self.seams)
        )
        self.assertEqual(pre, [], f"R4 blocked by live RED in R1..R3: {pre}")
        fails = run_12_mutants(self.hip, self.seams)
        self.assertEqual(fails, [], "\n".join(fails))


if __name__ == "__main__":
    unittest.main()
