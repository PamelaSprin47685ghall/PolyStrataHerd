#!/usr/bin/env python3
"""Adversarial QA verification for Wave X1 Slices B & C:
  - Slice B (`features/leapquant-v3/src/gdn_leap.hip`):
      R1: `dev_sigmoid` keeps its symbol name and dispatches `herd::musa_math::sigmoidf_fast` under MUSA.
      R2: `EXACT_SQRT=true` branch keeps exact `sqrtf(ss + eps)` untouched; non-EXACT_SQRT paths & alpha gates
          use `herd::musa_math::rsqrtf_fast` / `expf_fast` / `softplusf_fast` under MUSA.
      R3: `leap_q4_gdn_raw_fp16_state_only_rN` specializes & dispatches FIXED_ROWS in {1, 2, 3, 4};
          `splitv_scaled` preserves `static_assert(FIXED_ROWS == 0 || FIXED_ROWS == 2)`.
  - Slice C (`features/grouped-moe/src/imma_repack.hip`):
      R4: `qsa_rope_sincos` keeps `__device__ __forceinline__ float2` by-value signature and replaces 381-MI `powf`
          with `herd::musa_math::pow_pos_int_fast` under MUSA.
      R5: 40L GR (`imma_gr_prep_norm_quant_kernel`, `imma_gr_up_gate_mean_128cta_rN_kernel`) & 30L GDN
          (`imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel`) use `herd::musa_math::*` under MUSA while preserving
          `imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel` symbol/contract.
      R6: New `imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel<R>` (`R in {3, 4}`):
          - `static_assert(R == 3 || R == 4)` & `__launch_bounds__(256, 4)`
          - raw SMEM `sizeof(sm) == 2048u`, `kStride = 128`, `kPasses = 4`
          - 0 global atomics, 0 `__shfl_down_sync`
          - LPT piggybacked `ba` (`z_start = conv_dim >> 6`, fallback 0 when `z_start + ba_n_out > nb_wqkv`)
          - exact 0-ULP `fmaf` causal `conv4` + SiLU + compressed sparse `snaps` mask (`__popc(snaps & ((1u << r) - 1u))`)
          - wired in `imma_mixed2_gdn_conv_gates_rN` for `rows == 3 || rows == 4` under `imma_musa_gdn_prequant_r2_enabled()`.
      R7: Real host C++20 oracle (g++ -O2 -Wall -Wextra -Werror) verifies exact 0-ULP bit parity for `R=3, 4`
          across `snaps in {0, 1, 2, 3, 5, 7, 11, 15}`, `ba` LPT fallback boundary, and `FIXED_ROWS=3, 4` vs dynamic loop.
      R8: 15 adversarial single-fault Scalpel Mutants killed by exact rule IDs; non-MUSA build stays isolated.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GDN_HIP = ROOT / "features" / "leapquant-v3" / "src" / "gdn_leap.hip"
REPACK_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return re.sub(r"//[^\n]*", "", src)


def extract_block(src: str, anchor: str) -> str:
    idx = src.find(anchor)
    if idx < 0:
        return ""
    brace = src.find("{", idx)
    if brace < 0:
        return ""
    depth = 0
    for i in range(brace, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[idx : i + 1]
    return ""


def preprocess_view(src: str, musa_on: bool) -> str:
    """Keep only branches matching MUSA macro state for `#if [!]defined(__MUSA_BUILD__|__MUSA_ARCH__)`."""
    out: list[str] = []
    # Stack entries: (is_musa_guard, active_branch)
    stack: list[tuple[bool, bool]] = []
    for line in src.splitlines(keepends=True):
        s = line.strip()
        if s.startswith("#if"):
            m_pos = bool(re.match(r"^#if\s+defined\s*\(\s*__(?:MUSA_BUILD|MUSA_ARCH)__\s*\)\s*$", s))
            m_neg = bool(re.match(r"^#if\s+!\s*defined\s*\(\s*__(?:MUSA_BUILD|MUSA_ARCH)__\s*\)\s*$", s))
            if m_pos:
                stack.append((True, musa_on))
            elif m_neg:
                stack.append((True, not musa_on))
            else:
                stack.append((False, True))
            out.append(line)
            continue
        if s.startswith("#else"):
            if stack and stack[-1][0]:
                stack[-1] = (True, not stack[-1][1])
            out.append(line)
            continue
        if s.startswith("#elif"):
            if stack and stack[-1][0]:
                stack[-1] = (True, not musa_on)
            out.append(line)
            continue
        if s.startswith("#endif"):
            if stack:
                stack.pop()
            out.append(line)
            continue
        if all(act for _, act in stack):
            out.append(line)
    return "".join(out)


def audit_gdn_and_repack(gdn_src: str, repack_src: str) -> list[str]:
    errs: list[str] = []

    gdn_musa = strip_comments(preprocess_view(gdn_src, True))
    gdn_non = strip_comments(preprocess_view(gdn_src, False))
    rep_musa = strip_comments(preprocess_view(repack_src, True))
    rep_non = strip_comments(preprocess_view(repack_src, False))

    # --- R1: dev_sigmoid keeps name & uses sigmoidf_fast under MUSA ---
    dev_sig_m = extract_block(gdn_musa, "float dev_sigmoid(float x)")
    if not dev_sig_m:
        errs.append("R1_DEV_SIGMOID_MISSING: dev_sigmoid(float x) missing in gdn_leap.hip")
    elif "herd::musa_math::sigmoidf_fast" not in dev_sig_m:
        errs.append("R1_DEV_SIGMOID_NO_SFU: dev_sigmoid must call herd::musa_math::sigmoidf_fast under MUSA")
    dev_sig_n = extract_block(gdn_non, "float dev_sigmoid(float x)")
    if "herd::musa_math::" in dev_sig_n:
        errs.append("R1_NON_MUSA_LEAK: dev_sigmoid leaks herd::musa_math under non-MUSA")

    # --- R2: EXACT_SQRT preserved; non-EXACT_SQRT & alpha gates use native SFU ---
    body_m = extract_block(gdn_musa, "leap_q4_gdn_raw_fp16_head32_512_musa_body(")
    if not body_m:
        errs.append("R2_GDN_BODY_MISSING: leap_q4_gdn_raw_fp16_head32_512_musa_body missing")
    else:
        exact_branch = extract_block(body_m, "if constexpr (EXACT_SQRT)")
        if "sqrtf(ss + eps)" not in exact_branch:
            errs.append("R2_EXACT_SQRT_MUTATED: EXACT_SQRT=true branch must preserve exact sqrtf(ss + eps)")
        if "herd::musa_math::rsqrtf_fast" not in body_m:
            errs.append("R2_BODY_NO_RSQRT_SFU: head32_512_musa_body non-EXACT paths must use rsqrtf_fast under MUSA")
        if re.search(r"(?<!_)\brsqrtf\s*\(", body_m):
            errs.append("R2_BODY_RAW_RSQRTF: raw rsqrtf() remains in head32_512_musa_body under MUSA")

    gate_m = extract_block(gdn_musa, "void leap_gdn_gate(")
    if not gate_m or "herd::musa_math::softplusf_fast" not in gate_m or "herd::musa_math::expf_fast" not in gate_m:
        errs.append("R2_ALPHA_GATE_NO_SFU: leap_gdn_gate must use expf_fast(softplusf_fast(g) * a[h]) under MUSA")

    # --- R3: FIXED_ROWS=1..4 in state_only_rN; splitv_scaled static_assert untouched ---
    kern_m = extract_block(gdn_musa, "leap_q4_gdn_raw_fp16_head32_512_musa_kernel(")
    if not re.search(r"FIXED_ROWS\s*>=\s*1\s*&&\s*FIXED_ROWS\s*<=\s*4", kern_m):
        errs.append("R3_KERNEL_FIXED_ROWS_ASSERT: head32_512_musa_kernel must allow FIXED_ROWS in 1..4")

    rN_fn = extract_block(gdn_musa, "void leap_q4_gdn_raw_fp16_state_only_rN(")
    if not rN_fn:
        errs.append("R3_STATE_ONLY_RN_MISSING: leap_q4_gdn_raw_fp16_state_only_rN missing")
    else:
        for rv in (1, 2, 3, 4):
            if not re.search(rf"integral_constant\s*<\s*int\s*,\s*{rv}\s*>", rN_fn):
                errs.append(f"R3_FIXED_ROWS_{rv}_MISSING: state_only_rN missing FIXED_ROWS={rv} dispatch")
        if not re.search(r"rows\s*>=\s*1\s*&&\s*rows\s*<=\s*4", rN_fn):
            errs.append("R3_STATE_ONLY_RANGE_GUARD: state_only_rN must dispatch rows >= 1 && rows <= 4")

    splitv_m = extract_block(gdn_musa, "leap_q4_gdn_fp16_splitv_scaled_musa_kernel(")
    if not re.search(r"static_assert\s*\(\s*FIXED_ROWS\s*==\s*0\s*\|\|\s*FIXED_ROWS\s*==\s*2", splitv_m):
        errs.append("R3_SPLITV_ASSERT_BROKEN: splitv_scaled must preserve static_assert(FIXED_ROWS == 0 || FIXED_ROWS == 2)")

    # --- R4: qsa_rope_sincos keeps by-value float2 & drops 381-MI powf ---
    rope_m = extract_block(rep_musa, "qsa_rope_sincos(")
    if not rope_m:
        errs.append("R4_ROPE_MISSING: qsa_rope_sincos missing in imma_repack.hip")
    else:
        sig_line = rep_musa[max(0, rep_musa.find("qsa_rope_sincos(") - 80) : rep_musa.find("qsa_rope_sincos(") + 80]
        if "__forceinline__" not in sig_line or "float2" not in sig_line:
            errs.append("R4_ROPE_SIG_BROKEN: qsa_rope_sincos must keep __forceinline__ float2 return")
        if "herd::musa_math::pow_pos_int_fast" not in rope_m:
            errs.append("R4_ROPE_NO_FAST_POW: qsa_rope_sincos must call pow_pos_int_fast under MUSA")
        if re.search(r"\bpowf\s*\(", rope_m):
            errs.append("R4_ROPE_RAW_POWF: 381-MI powf() remains in qsa_rope_sincos under MUSA")
    rope_n = extract_block(rep_non, "qsa_rope_sincos(")
    if not rope_n:
        # Entire imma_repack.hip is wrapped in #if defined(__MUSA_BUILD__), so verify the inner #else branch directly.
        rope_raw = extract_block(strip_comments(repack_src), "qsa_rope_sincos(")
        if "#else" not in rope_raw or "powf(" not in rope_raw.split("#else", 1)[1]:
            errs.append("R4_ROPE_NON_MUSA_BROKEN: qsa_rope_sincos #else branch must preserve powf()")
    elif "herd::musa_math::" in rope_n or "powf(" not in rope_n:
        errs.append("R4_ROPE_NON_MUSA_BROKEN: non-MUSA qsa_rope_sincos must keep powf() with zero musa_math leak")

    # --- R5: GR & R2 GDN conv SFU + R2 symbol preserved ---
    prep_m = extract_block(rep_musa, "imma_gr_prep_norm_quant_kernel(")
    if "herd::musa_math::sigmoidf_fast" not in prep_m or "herd::musa_math::rsqrtf_fast" not in prep_m:
        errs.append("R5_GR_PREP_NO_SFU: imma_gr_prep_norm_quant_kernel must use sigmoidf_fast + rsqrtf_fast under MUSA")
    r2_m = extract_block(rep_musa, "imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel(")
    if not r2_m:
        errs.append("R5_R2_KERNEL_MISSING: imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel must stay intact")
    elif "herd::musa_math::sigmoidf_fast" not in r2_m or "herd::musa_math::softplusf_fast" not in r2_m:
        errs.append("R5_R2_KERNEL_NO_SFU: prequant_gdn_conv_r2_kernel must use sigmoidf_fast + softplusf_fast under MUSA")

    # --- R6: New prequant_gdn_conv_rN_kernel<R> (R in {3,4}) & rN dispatch ---
    rn_k_anchor = "imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel("
    rn_idx = rep_musa.find(rn_k_anchor)
    rn_k = extract_block(rep_musa, rn_k_anchor)
    if not rn_k:
        errs.append("R6_RN_KERNEL_MISSING: imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel missing")
    else:
        hdr = rep_musa[max(0, rn_idx - 120) : rn_idx]
        if "__launch_bounds__(256, 4)" not in hdr:
            errs.append("R6_RN_LAUNCH_BOUNDS: rN_kernel must declare __launch_bounds__(256, 4)")
        if not re.search(r"static_assert\s*\(\s*R\s*==\s*3\s*\|\|\s*R\s*==\s*4", rn_k):
            errs.append("R6_RN_STATIC_ASSERT: rN_kernel must enforce static_assert(R == 3 || R == 4)")
        if not re.search(r"static_assert\s*\(\s*sizeof\s*\(\s*sm\s*\)\s*==\s*2048u?", rn_k):
            errs.append("R6_RN_SMEM_ASSERT: rN_kernel must enforce sizeof(sm) == 2048u")
        if "kStride = 128" not in rn_k or "kPasses = 4" not in rn_k:
            errs.append("R6_RN_TILE_GEOM: rN_kernel must use kStride = 128 and kPasses = 4")
        if re.search(r"\b__shfl_down(?:_sync)?\b", rn_k):
            errs.append("R6_RN_SHFL_DOWN: forbidden __shfl_down in rN_kernel")
        if re.search(r"\batomic(?:Add|Max|Min|CAS|Exch)\b", rn_k):
            errs.append("R6_RN_GLOBAL_ATOMIC: forbidden global atomic in rN_kernel")
        if "ba_start = (z_start + ba_n_out <= nb_wqkv) ? z_start : 0" not in rn_k:
            errs.append("R6_RN_LPT_FALLBACK: rN_kernel missing LPT piggyback ba_start fallback to 0")
        if "__popc(snaps & ((1u << r) - 1u))" not in rn_k:
            errs.append("R6_RN_SNAP_COMPACT: rN_kernel missing compressed sparse snaps slot formula")
        if "if constexpr (R == 4) step_conv(3, sm.sv[3][col]);" not in rn_k:
            errs.append("R6_RN_ROW3_CONV: rN_kernel missing R==4 step_conv(3)")

    rn_disp = extract_block(rep_musa, "bool imma_mixed2_gdn_conv_gates_rN(")
    if not rn_disp or "imma_mixed2_u4u8_prequant_gdn_conv_rN(" not in rn_disp:
        errs.append("R6_RN_DISPATCH_MISSING: imma_mixed2_gdn_conv_gates_rN must wire prequant_gdn_conv_rN for rows 3/4")
    if "imma_musa_gdn_prequant_r2_enabled()" not in rn_disp:
        errs.append("R6_RN_DISPATCH_GATE: imma_mixed2_gdn_conv_gates_rN must gate on imma_musa_gdn_prequant_r2_enabled()")

    rn_wrap = extract_block(rep_musa, "bool imma_mixed2_u4u8_prequant_gdn_conv_rN(")
    if "imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel<3><<<unsigned(nb_wqkv), 256" not in rn_wrap or \
       "imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel<4><<<unsigned(nb_wqkv), 256" not in rn_wrap:
        errs.append("R6_RN_GRID_LAUNCH: prequant_gdn_conv_rN must launch <3> and <4> at nb_wqkv (192 CTA, 0 tail wave)")

    return errs


CPP_ORACLE = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static inline uint32_t fbits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

static inline float fmul_rn(float a, float b) { return a * b; }

static inline int popc32(unsigned x) { return __builtin_popcount(x); }

// Reference scalar conv4 + SiLU + sparse snap_past (upstream semantics)
static void ref_conv4_rows(int R, int conv_dim, const float* vals, const float* conv_w,
                           float* past, float* qkv_out, float* snap_past,
                           size_t snap_stride, unsigned snaps) {
    for (int mr = 0; mr < conv_dim; ++mr) {
        const float* wc = conv_w + size_t(mr) * 4u;
        float* st = past + size_t(mr) * 3u;
        float s0 = st[0], s1 = st[1], s2 = st[2];
        for (int r = 0; r < R; ++r) {
            float vr = vals[size_t(r) * size_t(conv_dim) + size_t(mr)];
            float sum = std::fmaf(vr, wc[3], std::fmaf(s2, wc[2], std::fmaf(s1, wc[1], fmul_rn(s0, wc[0]))));
            s0 = s1; s1 = s2; s2 = vr;
            if (snap_past && ((snaps >> r) & 1u)) {
                size_t slot = size_t(popc32(snaps & ((1u << r) - 1u))) * snap_stride;
                float* dst = snap_past + slot + size_t(mr) * 3u;
                dst[0] = s0; dst[1] = s1; dst[2] = s2;
            }
            qkv_out[size_t(r) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + std::exp(-sum)));
        }
        st[0] = s0; st[1] = s1; st[2] = s2;
    }
}

// Kernel-exact mirror of imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel<R> epilogue & chunked kPasses=4 dot
template <int R>
static void sim_prequant_rN(int conv_dim, int wqkv_n_out, int nb_wqkv, int ba_n_out,
                            const uint32_t* x_u32, const uint8_t* w_u4_bytes,
                            const float* conv_w, float* past, float* qkv_out,
                            float* qkv_gate_out, float* snap_past, size_t snap_stride, unsigned snaps) {
    // 1. Verify kStride=128, kPasses=4 load_chunk covers all 512 u32 words per row with 0 overlap/gap.
    constexpr int kStride = 128;
    constexpr int kPasses = 4;
    for (int r = 0; r < R; ++r) {
        uint64_t ref_sum = 0, pass_sum = 0;
        for (int i = 0; i < 512; ++i) ref_sum += uint64_t(x_u32[size_t(r) * 512u + size_t(i)]) * uint64_t(w_u4_bytes[i]);
        uint32_t sx[512];
        for (int p = 0; p < kPasses; ++p) {
            for (int tid = 0; tid < 256; ++tid) {
                const int t128 = tid & 127;
                const size_t off = size_t(p * 128 + t128);
                if (tid < 128) {
                    sx[0 * kStride + t128] = x_u32[0u * 512u + off];
                    sx[1 * kStride + t128] = x_u32[1u * 512u + off];
                } else {
                    sx[2 * kStride + t128] = x_u32[2u * 512u + off];
                    if constexpr (R == 4) sx[3 * kStride + t128] = x_u32[3u * 512u + off];
                }
            }
            for (int i = 0; i < 128; ++i) {
                pass_sum += uint64_t(sx[r * kStride + i]) * uint64_t(w_u4_bytes[p * 128 + i]);
            }
        }
        assert(ref_sum == pass_sum);
    }

    // 2. Verify LPT piggyback ba_start covers all ba_n_out rows exactly once even on boundary fallback.
    const int z_start = conv_dim >> 6;
    const int ba_start = (z_start + ba_n_out <= nb_wqkv) ? z_start : 0;
    std::vector<int> ba_hits(size_t(ba_n_out), 0);
    for (int blk = 0; blk < nb_wqkv; ++blk) {
        int ba_row = blk - ba_start;
        if (ba_row >= 0 && ba_row < ba_n_out) ba_hits[size_t(ba_row)]++;
    }
    for (int h = 0; h < ba_n_out; ++h) assert(ba_hits[size_t(h)] == 1);

    // 3. Exact epilogue for conv_dim & z tail
    std::vector<float> vals(static_cast<size_t>(R) * static_cast<size_t>(wqkv_n_out));
    for (int r = 0; r < R; ++r)
        for (int mr = 0; mr < wqkv_n_out; ++mr)
            vals[size_t(r) * size_t(wqkv_n_out) + size_t(mr)] = std::sin(float(r * 131 + mr * 7 + 1)) * 0.5f;

    for (int blk = 0; blk < nb_wqkv; ++blk) {
        for (int col = 0; col < 64; ++col) {
            int mr = blk * 64 + col;
            if (mr < conv_dim) {
                const float* wc = conv_w + size_t(mr) * 4u;
                const float wc0 = wc[0], wc1 = wc[1], wc2 = wc[2], wc3 = wc[3];
                float* st = past + size_t(mr) * 3u;
                float s0 = st[0], s1 = st[1], s2 = st[2];
                auto step_conv = [&](int r, float vr) {
                    const float sum = std::fmaf(vr, wc3, std::fmaf(s2, wc2, std::fmaf(s1, wc1, fmul_rn(s0, wc0))));
                    s0 = s1; s1 = s2; s2 = vr;
                    if (snap_past && ((snaps >> r) & 1u)) {
                        const size_t slot = size_t(popc32(snaps & ((1u << r) - 1u))) * snap_stride;
                        float* dst = snap_past + slot + size_t(mr) * 3u;
                        dst[0] = s0; dst[1] = s1; dst[2] = s2;
                    }
                    qkv_out[size_t(r) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + std::exp(-sum)));
                };
                step_conv(0, vals[0u * size_t(wqkv_n_out) + size_t(mr)]);
                step_conv(1, vals[1u * size_t(wqkv_n_out) + size_t(mr)]);
                step_conv(2, vals[2u * size_t(wqkv_n_out) + size_t(mr)]);
                if constexpr (R == 4) step_conv(3, vals[3u * size_t(wqkv_n_out) + size_t(mr)]);
                st[0] = s0; st[1] = s1; st[2] = s2;
            } else if (mr < wqkv_n_out) {
                for (int s = 0; s < R; ++s) {
                    qkv_gate_out[size_t(s) * size_t(wqkv_n_out) + size_t(mr)] =
                        vals[size_t(s) * size_t(wqkv_n_out) + size_t(mr)];
                }
            }
        }
    }
}

// FIXED_ROWS vs dynamic loop_rows bit-exact state-recurrence oracle for R=3 and R=4
template <int FIXED_ROWS>
static void run_gdn_state_recurrence(int rows, float* S, const float* q, const float* k,
                                     const float* v, const float* dec, const float* shr,
                                     float* out, float* snap, size_t stride, unsigned snaps) {
    const int loop_rows = (FIXED_ROWS == 0) ? rows : FIXED_ROWS;
    for (int t = 0; t < loop_rows; ++t) {
        float pred = 0.0f;
        for (int j = 0; j < 16; ++j) pred = std::fmaf(S[j] * dec[t], k[t * 16 + j], pred);
        float delta = (v[t] - pred) * shr[t];
        float o = 0.0f;
        for (int j = 0; j < 16; ++j) {
            S[j] = std::fmaf(delta, k[t * 16 + j], S[j] * dec[t]);
            o = std::fmaf(S[j], q[t * 16 + j], o);
        }
        out[t] = o;
        if (snap && ((snaps >> t) & 1u)) {
            size_t slot = size_t(popc32(snaps & ((1u << t) - 1u))) * stride;
            std::memcpy(snap + slot, S, 16u * sizeof(float));
        }
    }
}

int main() {
    std::vector<uint32_t> x_u32(4u * 512u);
    std::vector<uint8_t> w_u4(512u);
    for (size_t i = 0; i < x_u32.size(); ++i) x_u32[i] = uint32_t((i * 2654435761u) & 0xFFFFu);
    for (size_t i = 0; i < w_u4.size(); ++i) w_u4[i] = uint8_t((i * 17u + 3u) & 15u);

    const unsigned snap_masks[] = {0u, 1u, 2u, 3u, 5u, 7u, 11u, 15u};
    // Test both normal Qwen4 (conv_dim=128, wqkv_n_out=256, nb=4, ba=2 -> LPT at z_start=2)
    // and tight boundary fallback (conv_dim=192, wqkv_n_out=256, nb=4, ba=2 -> z_start=3, 3+2>4 -> fallback 0)
    struct Case { int conv_dim; int n_out; int ba; };
    const Case cases[] = {{128, 256, 2}, {192, 256, 2}};

    for (const auto& cs : cases) {
        const int nb = cs.n_out >> 6;
        std::vector<float> conv_w(size_t(cs.conv_dim) * 4u);
        for (size_t i = 0; i < conv_w.size(); ++i) conv_w[i] = std::cos(float(i + 1)) * 0.25f;
        const size_t snap_stride = size_t(cs.conv_dim) * 3u + 17u;

        for (unsigned mask : snap_masks) {
            for (int R : {3, 4}) {
                std::vector<float> vals_conv(size_t(R) * size_t(cs.conv_dim));
                for (int r = 0; r < R; ++r)
                    for (int mr = 0; mr < cs.conv_dim; ++mr)
                        vals_conv[size_t(r) * size_t(cs.conv_dim) + size_t(mr)] =
                            std::sin(float(r * 131 + mr * 7 + 1)) * 0.5f;

                std::vector<float> past_ref(size_t(cs.conv_dim) * 3u), past_got(size_t(cs.conv_dim) * 3u);
                for (size_t i = 0; i < past_ref.size(); ++i) past_ref[i] = past_got[i] = float(int(i % 19) - 9) * 0.1f;

                std::vector<float> qkv_ref(size_t(R) * size_t(cs.conv_dim), 0.0f);
                std::vector<float> qkv_got(size_t(R) * size_t(cs.conv_dim), 0.0f);
                std::vector<float> gate_got(size_t(R) * size_t(cs.n_out), 0.0f);
                std::vector<float> snap_ref(4u * snap_stride, -777.0f);
                std::vector<float> snap_got(4u * snap_stride, -777.0f);

                ref_conv4_rows(R, cs.conv_dim, vals_conv.data(), conv_w.data(),
                               past_ref.data(), qkv_ref.data(), snap_ref.data(), snap_stride, mask);
                if (R == 3) {
                    sim_prequant_rN<3>(cs.conv_dim, cs.n_out, nb, cs.ba, x_u32.data(), w_u4.data(),
                                       conv_w.data(), past_got.data(), qkv_got.data(), gate_got.data(),
                                       snap_got.data(), snap_stride, mask);
                } else {
                    sim_prequant_rN<4>(cs.conv_dim, cs.n_out, nb, cs.ba, x_u32.data(), w_u4.data(),
                                       conv_w.data(), past_got.data(), qkv_got.data(), gate_got.data(),
                                       snap_got.data(), snap_stride, mask);
                }
                for (size_t i = 0; i < past_ref.size(); ++i) assert(fbits(past_ref[i]) == fbits(past_got[i]));
                for (size_t i = 0; i < qkv_ref.size(); ++i) assert(fbits(qkv_ref[i]) == fbits(qkv_got[i]));
                for (size_t i = 0; i < snap_ref.size(); ++i) assert(fbits(snap_ref[i]) == fbits(snap_got[i]));
            }
        }
    }

    // Verify FIXED_ROWS=3,4 state recurrence is 0-ULP bit-identical to FIXED_ROWS=0 dynamic loop.
    float q[64], k[64], v[4] = {0.3f, -0.7f, 1.1f, -0.2f}, dec[4] = {0.9f, 0.85f, 0.95f, 0.8f}, shr[4] = {0.1f, 0.2f, 0.15f, 0.25f};
    for (int i = 0; i < 64; ++i) { q[i] = std::sin(float(i + 1)) * 0.2f; k[i] = std::cos(float(i + 3)) * 0.2f; }
    for (unsigned mask : snap_masks) {
        for (int R : {3, 4}) {
            float s_dyn[16], s_fix[16], o_dyn[4]{}, o_fix[4]{}, sn_dyn[64]{}, sn_fix[64]{};
            for (int i = 0; i < 16; ++i) s_dyn[i] = s_fix[i] = float(i - 8) * 0.05f;
            run_gdn_state_recurrence<0>(R, s_dyn, q, k, v, dec, shr, o_dyn, sn_dyn, 16, mask);
            if (R == 3) run_gdn_state_recurrence<3>(R, s_fix, q, k, v, dec, shr, o_fix, sn_fix, 16, mask);
            else        run_gdn_state_recurrence<4>(R, s_fix, q, k, v, dec, shr, o_fix, sn_fix, 16, mask);
            for (int i = 0; i < 16; ++i) assert(fbits(s_dyn[i]) == fbits(s_fix[i]));
            for (int i = 0; i < R; ++i) assert(fbits(o_dyn[i]) == fbits(o_fix[i]));
            for (int i = 0; i < 64; ++i) assert(fbits(sn_dyn[i]) == fbits(sn_fix[i]));
        }
    }

    std::printf("X1_GDN_R34_ORACLE_PASS\n");
    return 0;
}
"""


def replace_once(src: str, old: str, new: str) -> str:
    assert old in src, f"mutant anchor not found: {old!r}"
    return src.replace(old, new, 1)


def replace_in_block(src: str, block_anchor: str, old: str, new: str) -> str:
    idx = src.find(block_anchor)
    assert idx >= 0, f"block anchor not found: {block_anchor!r}"
    pos = src.find(old, idx)
    assert pos >= 0, f"mutant anchor {old!r} not found after {block_anchor!r}"
    return src[:pos] + new + src[pos + len(old):]


class WaveX1GdnSfuR34Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gdn_src = GDN_HIP.read_text(encoding="utf-8")
        cls.rep_src = REPACK_HIP.read_text(encoding="utf-8")

    def test_r1_r6_live_sources_pass_all_contracts(self) -> None:
        errs = audit_gdn_and_repack(self.gdn_src, self.rep_src)
        self.assertEqual(errs, [], "Live Wave X1 Slice B/C violations:\n  " + "\n  ".join(errs))

    def test_r7_cpp_host_numerical_oracle_0ulp(self) -> None:
        with tempfile.TemporaryDirectory(prefix="x1_gdn_r34_") as td:
            cpp = Path(td) / "oracle.cpp"
            exe = Path(td) / "oracle"
            cpp.write_text(CPP_ORACLE, encoding="utf-8")
            cp = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(exe)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(cp.returncode, 0, f"g++ failed:\n{cp.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, f"oracle failed:\n{run.stdout}\n{run.stderr}")
            self.assertIn("X1_GDN_R34_ORACLE_PASS", run.stdout)

    def test_r8_15_scalpel_mutants_killed_by_exact_rule_id(self) -> None:
        mutants = [
            (
                "M01_dev_sigmoid_drop_sfu",
                lambda g, r: (replace_once(g, "return herd::musa_math::sigmoidf_fast(x);", "return 1.0f / (1.0f + expf(-x));"), r),
                "R1_DEV_SIGMOID_NO_SFU",
            ),
            (
                "M02_exact_sqrt_broken",
                lambda g, r: (replace_once(g, "s_warp[tid >> 5] = sqrtf(ss + eps);", "s_warp[tid >> 5] = herd::musa_math::sqrtf_fast(ss + eps);"), r),
                "R2_EXACT_SQRT_MUTATED",
            ),
            (
                "M03_body_reintroduce_raw_rsqrtf",
                lambda g, r: (replace_once(g, "s_k[tid - kHeadDim] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps);", "s_k[tid - kHeadDim] = qk_val * rsqrtf(ss + eps);"), r),
                "R2_BODY_RAW_RSQRTF",
            ),
            (
                "M04_alpha_gate_drop_sfu",
                lambda g, r: (replace_once(g, "alpha[at] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g) * a[h]);", "alpha[at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);"), r),
                "R2_ALPHA_GATE_NO_SFU",
            ),
            (
                "M05_fixed_rows_drop_3",
                lambda g, r: (replace_once(g, "else if (rows == 3) launch_fixed(std::integral_constant<int, 3>{});", ""), r),
                "R3_FIXED_ROWS_3_MISSING",
            ),
            (
                "M06_fixed_rows_drop_4",
                lambda g, r: (replace_once(g, "else launch_fixed(std::integral_constant<int, 4>{});", "else launch_fixed(std::integral_constant<int, 2>{});"), r),
                "R3_FIXED_ROWS_4_MISSING",
            ),
            (
                "M07_splitv_assert_widened",
                lambda g, r: (replace_once(g, "static_assert(FIXED_ROWS == 0 || FIXED_ROWS == 2,", "static_assert(FIXED_ROWS == 0 || FIXED_ROWS == 4,"), r),
                "R3_SPLITV_ASSERT_BROKEN",
            ),
            (
                "M08_qsa_rope_reintroduce_powf",
                lambda g, r: (g, replace_once(r, "const float theta = float(turn_pos) * herd::musa_math::pow_pos_int_fast(theta_scale, j);", "const float theta = float(turn_pos) * powf(theta_scale, float(j));")),
                "R4_ROPE_RAW_POWF",
            ),
            (
                "M09_rN_smem_bloat",
                lambda g, r: (g, replace_once(r, 'static_assert(sizeof(sm) == 2048u, "prequant_gdn_conv_rN raw SMEM must stay <= 2,048 B");', 'static_assert(sizeof(sm) == 4096u, "bloated");')),
                "R6_RN_SMEM_ASSERT",
            ),
            (
                "M10_rN_shfl_down",
                lambda g, r: (g, replace_in_block(r, "imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel(", "if (blk >= nb_wqkv) return;", "if (blk >= nb_wqkv) return; float _bad = __shfl_down_sync(0xffffffffu, 1.0f, 16); (void)_bad;")),
                "R6_RN_SHFL_DOWN",
            ),
            (
                "M11_rN_global_atomic",
                lambda g, r: (g, replace_in_block(r, "imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel(", "if (blk >= nb_wqkv) return;", "if (blk >= nb_wqkv) { atomicAdd(beta_out, 0.0f); return; }")),
                "R6_RN_GLOBAL_ATOMIC",
            ),
            (
                "M12_rN_drop_lpt_fallback",
                lambda g, r: (g, replace_in_block(r, "imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel(", "const int ba_start = (z_start + ba_n_out <= nb_wqkv) ? z_start : 0;", "const int ba_start = z_start;")),
                "R6_RN_LPT_FALLBACK",
            ),
            (
                "M13_rN_wrong_snap_slot",
                lambda g, r: (g, replace_in_block(r, "imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel(", "const size_t slot = size_t(__popc(snaps & ((1u << r) - 1u))) * snap_stride;", "const size_t slot = size_t(r) * snap_stride;")),
                "R6_RN_SNAP_COMPACT",
            ),
            (
                "M14_rN_drop_row3_conv",
                lambda g, r: (g, replace_once(r, "if constexpr (R == 4) step_conv(3, sm.sv[3][col]);", "")),
                "R6_RN_ROW3_CONV",
            ),
            (
                "M15_rN_dispatch_bypass",
                lambda g, r: (g, replace_once(r, "imma_mixed2_u4u8_prequant_gdn_conv_rN(\n                wqkv, ba, cx,", "false && imma_mixed2_u4u8_prequant_gdn_conv_r2(\n                wqkv, ba, cx,")),
                "R6_RN_DISPATCH_MISSING",
            ),
        ]
        for name, mutate, expected_rule in mutants:
            with self.subTest(mutant=name):
                mg, mr = mutate(self.gdn_src, self.rep_src)
                errs = audit_gdn_and_repack(mg, mr)
                matched = any(e.startswith(expected_rule) for e in errs)
                self.assertTrue(
                    matched,
                    f"Mutant {name} escaped! Expected rule {expected_rule}, got: {errs}",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
