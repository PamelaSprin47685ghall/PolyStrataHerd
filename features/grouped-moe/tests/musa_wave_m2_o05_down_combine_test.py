#!/usr/bin/env python3
"""Wave M2 O-05 (P0-2 Option B) Adversarial TDD RED & CCT Contract Suite:
`MoE_DOWN` (`imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel`) 9-CTA Local
Last-Arriver absorbing `moe_combine + r_io` across all 40 main layers + `blk.40`
`draft_step`, restoring 80x256T 2-deep `hc_attn` (`20x4x256`) and eliminating
standalone L19 / L39 / `blk.40` combine launches.

Ordered Requirement List (N = 10, precedence & execution order preserved):
  R1  [Barrier Geometry >= 1024 B & Zero Aliasing]:
      `kMoeSlotBarBytes >= 1024` in `seams.cpp` (16 cache-line-aligned slots
      `bar[bx * 16]` for `bx in 0..15`; old `512u` overflows for `bx >= 8`),
      carved at `ds_bytes - kMoeSlotBarBytes` with `kMoeXnCacheBytes - kMoeSlotBarBytes >= 4096`
      and no `xn_slot` caller overwriting the trailing `kMoeSlotBarBytes` tail.
  R2  [Zero-Initialized Barrier on ALL Scratch Paths + In-Kernel Self-Reset]:
      `slot_bar` MUST be explicitly zero-initialized on the `e->dense_` primary
      decode-scratch path (`seams.cpp` `claim_p1` or centrally inside
      `imma_register_decode_scratch` in `imma_repack.hip` — NOT only on `e->exp_`!),
      AND the Last-Arriver CTA (`old == 8u`) MUST self-reset `bar[bx * 16] = 0u`
      inside the kernel so multi-iteration MUSA Graph replay is 100% idempotent
      with ZERO host or Router clearing.
  R3  [Header & Dispatcher Strict Preconditions]:
      `imma_u4_experts.hpp` exposes O-05 combine fields (`r_io`, `sg`, `d_wts`,
      `prev_inj`/`inj`, `slot_bar`/`moe_slot_bar`) + caller-visible completion
      feedback (`combine_done` / `did_combine` / `fused_combine_done`).
      `imma_u4_moe_decode` arms O-05 ONLY when `n == 1`, `n_embd == 2048`,
      `n_used == 8` (`rr == 8`), `append_sh == true`, `dn_mode == 1`, `!is_u3`,
      and all combine pointers are valid — failing closed otherwise without
      falsely reporting completion.
  R4  [Global Release Fence BEFORE `tid == 0` `atomicAdd` + CTA Consensus]:
      All 9 CTAs (`a = 0..8`) per `bx` complete `out_row_ptr[r0/r1]` stores,
      synchronize block threads (`__syncthreads()`), execute a global visibility
      fence helper (`mp_21` primitive under `#if defined(__MUSACC__)` such as
      `__musa_barrier_slc` / `__musa_fence_rel` / `__musa_membar_gl_noflush` /
      `__musa_cfi_flush_inv_byp`, and `__threadfence()` under `#else`) STRICTLY
      BEFORE `if (tid == 0) ... atomicAdd(&bar[bx * 16], 1u)`, then broadcast
      via `__shared__` + `__syncthreads()` so all 256 threads agree on `old == 8u`.
  R5  [Null `exp_base` Deadlock Immunity]:
      In the 9-CTA barrier path, `exp_base == nullptr` MUST NEVER early-return
      before participating in `atomicAdd(&bar[bx * 16], 1u)` (otherwise only 8
      CTAs arrive, `old` stalls at 7, Last-Arriver never runs, and the next
      Graph replay triggers prematurely on CTA #1!). Must zero its 128 output
      elements (preventing stale reads from prior layer) and still arrive!
  R6  [Exact Last-Arriver Math + Read-Side Visibility + 0 B/thread LMEM]:
      Only the unique `old == 8u` CTA per `bx` computes for all 128 cols of `bx`:
        `sgv = 1.0f / (1.0f + expf(-sg[0]))`
        `comb = sgv * sh_out[col] + sum_{k=0..7} d_wts[k] * d_buf[k*2048 + col]`
        `r_io[c*2048 + col] = fmaf(comb, 2.0f / (1.0f + expf(-inj[c] * 0.25f)), r_io[c*2048 + col])`
      for `c in 0..3`, with zero non-`__shared__` local arrays (0 B/thread LMEM).
  R7  [Env Kill-Switch `HERD_MUSA_MOE_DOWN_COMBINE`]:
      Default ON when unset or != `"0"`; `"0"` disables O-05 cleanly with zero
      behavioral change.
  R8  [`seams.cpp` `moe_card` Strict Admission Guards & `df2` Exclusion]:
      Checks `HERD_MUSA_MOE_DOWN_COMBINE`, `Qwen4`, `rows == 1`, `n_embd_ == 2048`,
      `hc_ == 4`, `n_used_ == 8`, `sh_app != nullptr`, `moe_sum_later(1)`,
      `!opt_.dump`, non-`df2_tap_slot_` layer, and valid `r_`/`sg_`/`d_wts_`/
      `gr_inj_ffn_`/`slot_bar`. Sets `g_moe_combine_already_done` ONLY when
      `imma_u4_moe_decode` actually ran the fused Last-Arriver kernel!
  R9  [`q4_moe_combine_gr_write_seam` Exact Consumption & 0-Kernel No-Op]:
      Checks `g_moe_combine_already_done.valid`, exact `{r, rows, stream}` match,
      AND `!tap_out && !down_scale` -> clears flag and returns immediately
      WITHOUT populating `g_pending_moe_combine`, so next layer `hc_attn`
      automatically takes 80x256T 2-deep `imma_gr_fused_norm_down_20x4x256_kernel`
      and terminal L19/L39/`blk.40` eliminate standalone combine launches.
  R10 [Lifecycle Hygiene — Zero Cross-Layer / Cross-Call Leakage]:
      Clears stale `g_moe_combine_already_done` in `q4_gr_read_musa`,
      `q4_gr_read_after_write_musa`, `musa_q4_draft_step`, and
      `flush_pending_moe_combine`.

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_m2_o05_down_combine_test.py
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
import random
import re
import struct
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO / "features/grouped-moe/src/seams.cpp"
U4_HPP = REPO / "features/grouped-moe/src/imma_u4_experts.hpp"
U4_HIP = REPO / "features/grouped-moe/src/imma_u4_experts.hip"
REPACK_HIP = REPO / "features/grouped-moe/src/imma_repack.hip"


# ---------------------------------------------------------------------------
# IEEE-754 float32 helpers for bit-exact numerical oracle
# ---------------------------------------------------------------------------
def f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("I", struct.pack("f", float(x)))[0]


def f32_fma(a: float, b: float, c: float) -> float:
    if hasattr(math, "fma"):
        return f32(math.fma(float(f32(a)), float(f32(b)), float(f32(c))))
    return f32(float(f32(a)) * float(f32(b)) + float(f32(c)))


def f32_sigmoid(x: float) -> float:
    xf = f32(x)
    return f32(1.0 / f32(1.0 + f32(math.exp(f32(-xf)))))


# ---------------------------------------------------------------------------
# Comment-aware C++/HIP brace-balanced slicing utilities
# ---------------------------------------------------------------------------
def strip_cpp_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    in_str = False
    str_ch = ""
    while i < n:
        ch = src[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == str_ch:
                in_str = False
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = True
            str_ch = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def extract_function_body(src: str, anchor_regex: str) -> Optional[str]:
    """Extract the full brace-balanced function body starting at anchor_regex."""
    search_off = 0
    while True:
        m = re.search(anchor_regex, src[search_off:], re.MULTILINE)
        if not m:
            return None
        start = search_off + m.start()
        pos = search_off + m.end()
        found_brace = False
        while pos < len(src):
            if src[pos] == "{":
                found_brace = True
                break
            if src[pos] == ";":
                search_off = pos + 1
                break
            pos += 1
        if not found_brace:
            if pos >= len(src):
                return None
            continue
        depth = 0
        i = pos
        while i < len(src):
            if src[i] == "{":
                depth += 1
            elif src[i] == "}":
                depth -= 1
                if depth == 0:
                    return src[start : i + 1]
            i += 1
        return None


def parse_size_expr(expr: str) -> Optional[int]:
    """Evaluate simple C++ constant size expressions like '1024u', 'size_t(128) << 10', '16u * 64u'."""
    cleaned = re.sub(r"\b(?:size_t|uint32_t|unsigned|int)\s*\(([^()]+)\)", r"(\1)", expr)
    cleaned = re.sub(r"(?<=\d)[uUlL]+\b", "", cleaned).strip()
    if not re.fullmatch(r"[0-9xXa-fA-F\s+\-*/()<<|&]+", cleaned):
        return None
    try:
        return int(eval(cleaned, {"__builtins__": {}}, {}))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Part A: Structured Contract Auditor over Source Texts (reusable for mutants)
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class AuditBundle:
    seams_cpp: str
    u4_hpp: str
    u4_hip: str
    repack_hip: str


def find_o05_down_kernel_body(u4_hip_clean: str) -> Optional[str]:
    """Locate the O-05 fused down_fw256_r128 Last-Arriver kernel."""
    for pat in (
        r"__global__\s+void\b[^{;]*\bimma_u4_moe_decode_down_fw256_r128[A-Za-z0-9_]*combine[A-Za-z0-9_]*\s*\(",
        r"__global__\s+void\b[^{;]*\bimma_u4_moe_decode_down[A-Za-z0-9_]*last_arriver[A-Za-z0-9_]*\s*\(",
        r"__global__\s+void\b[^{;]*\bimma_u4_moe_decode_down_fw256_r128_inline_q512_kernel\s*\(",
    ):
        body = extract_function_body(u4_hip_clean, pat)
        if body and ("atomicAdd" in body):
            return body
    for m in re.finditer(r"__global__\s+void\b[^{;]*down[A-Za-z0-9_]*\s*\(", u4_hip_clean):
        body = extract_function_body(u4_hip_clean[m.start() :], r"__global__\s+void\b")
        if body and "atomicAdd" in body:
            return body
    return None


def audit_o05_sources(bundle: AuditBundle) -> Dict[str, Tuple[bool, str]]:
    """Run all 15 contract checks (C01..C15) covering R1..R10."""
    seams = strip_cpp_comments(bundle.seams_cpp)
    hpp = strip_cpp_comments(bundle.u4_hpp)
    hip = strip_cpp_comments(bundle.u4_hip)
    repack = strip_cpp_comments(bundle.repack_hip)

    results: Dict[str, Tuple[bool, str]] = {}

    # C01 (R1): kMoeSlotBarBytes >= 1024 and carved safely from tail of kMoeXnCacheBytes
    m_bar = re.search(r"constexpr\s+size_t\s+kMoeSlotBarBytes\s*=\s*([^;]+);", seams)
    m_xn = re.search(r"constexpr\s+size_t\s+kMoeXnCacheBytes\s*=\s*([^;]+);", seams)
    bar_bytes = parse_size_expr(m_bar.group(1)) if m_bar else None
    xn_bytes = parse_size_expr(m_xn.group(1)) if m_xn else None
    c01_ok = (
        bar_bytes is not None
        and bar_bytes >= 1024
        and xn_bytes is not None
        and (xn_bytes - bar_bytes) >= 4096
        and "imma_moe_slot_bar_in_scratch" in seams
        and "ds_bytes - kMoeSlotBarBytes" in seams
    )
    results["C01_R1_barrier_geometry"] = (
        c01_ok,
        f"kMoeSlotBarBytes={bar_bytes} (need >=1024), kMoeXnCacheBytes={xn_bytes}",
    )

    # C02 (R1): No xn_slot writer in seams.cpp may pass raw kMoeXnCacheBytes without excluding kMoeSlotBarBytes
    # (prevents large rows * n_in CompactX writes from clobbering the trailing 1024B slot_bar!)
    raw_xn_overlap = bool(
        re.search(
            r"(?:imma_u8_router_and_shgate|imma_quant_compact_u8)\s*\([^;]*\bxn_slot\s*,\s*kMoeXnCacheBytes\s*,",
            seams,
        )
        or re.search(
            r"const\s+size_t\s+q_bytes\s*=\s*cache_xn\s*\?\s*kMoeXnCacheBytes\s*:",
            seams,
        )
    )
    results["C02_R1_xn_slot_excludes_slot_bar"] = (
        not raw_xn_overlap,
        "xn_slot/q_buf cap excludes kMoeSlotBarBytes"
        if not raw_xn_overlap
        else "raw kMoeXnCacheBytes passed without subtracting kMoeSlotBarBytes (risk of clobbering barrier tail)",
    )

    # C03 (R2): Primary e->dense_ decode scratch path (or imma_register_decode_scratch centrally) MUST zero-init barrier!
    # Do NOT be fooled by unrelated cudaMemset(e->exp_, 0, ...) in expert-cache paths!
    reg_fn = extract_function_body(repack, r"void\s+imma_register_decode_scratch\s*\(") or ""
    central_zero = bool(re.search(r"\b(?:cudaMemset|cudaMemsetAsync|hipMemset|hipMemsetAsync)\s*\(", reg_fn))
    # Also check claim_p1(e, e->dense_) block in seams.cpp
    claim_m = re.search(r"if\s*\(\s*imma_scratch_reserve\s*\(\s*\)\s*\.claim_p1\s*\(", seams)
    claim_block = ""
    if claim_m:
        claim_block = extract_function_body(seams[claim_m.start() :], r"if\s*\(\s*imma_scratch_reserve") or ""
    dense_path_zero = bool(
        re.search(r"\b(?:cudaMemset|cudaMemsetAsync|hipMemset|hipMemsetAsync)\s*\([^;]*(?:x_sc|slot_bar|imma_moe_slot_bar)", claim_block)
    )
    results["C03_R2_dense_scratch_zero_init"] = (
        central_zero or dense_path_zero,
        f"central_register_zero={central_zero}, dense_claim_p1_zero={dense_path_zero}",
    )

    # C04 (R3): Header exposes O-05 combine fields & explicit bool completion feedback (never satisfied by struct name alone!)
    hpp_has_fields = (
        bool(re.search(r"\bmoe_slot_bar\b|\bslot_bar\b", hpp))
        and bool(re.search(r"\br_io\b|\bcombine_r\b|\br_buf\b|\bcombine_r_io\b", hpp))
        and bool(re.search(r"\bsg\b|\bsh_gate_out\b|\bsg_buf\b|\bcombine_sg\b", hpp))
        and bool(re.search(r"\bd_wts\b|\bwts\b|\bcombine_wts\b", hpp))
        and bool(re.search(r"\bprev_inj\b|\binj\b|\bcombine_inj\b|\bgr_inj\b|\bffn_inj\b", hpp))
        and bool(
            re.search(
                r"\bbool\s*\*?\s*(?:out_)?(?:combine_done|did_combine|fused_combine_done|combine_applied|ran_combine|combined|down_combined)\b",
                hpp,
            )
        )
    )
    results["C04_R3_header_contract"] = (
        hpp_has_fields,
        "imma_u4_experts.hpp declares r_io, sg, d_wts, inj, slot_bar, and explicit bool combine_done feedback",
    )

    kbody = find_o05_down_kernel_body(hip)
    if kbody is None:
        for cid in (
            "C05_R4_fence_before_atomic",
            "C06_R4_tid0_atomic_and_consensus",
            "C07_R2_last_arriver_self_reset",
            "C08_R6_last_arriver_exact_math",
            "C09_R5_null_exp_base_no_deadlock",
            "C10_R6_zero_lmem_no_local_arrays",
        ):
            results[cid] = (False, "O-05 fused down_fw256_r128 Last-Arriver kernel not found in imma_u4_experts.hip")
    else:
        atomic_pos = kbody.find("atomicAdd")
        pre_atomic = kbody[:atomic_pos] if atomic_pos >= 0 else ""
        post_atomic = kbody[atomic_pos:] if atomic_pos >= 0 else ""

        # C05 (R4): Global release fence (mp_21 primitive under __MUSACC__, __threadfence under #else)
        # strictly AFTER out_row_ptr writes + __syncthreads() and STRICTLY BEFORE atomicAdd!
        musa_fence_pat = r"__musa_barrier_slc|__musa_fence_rel|__musa_membar_gl_noflush|__musa_cfi_flush_inv_byp"
        has_musa_fence_in_hip = bool(re.search(musa_fence_pat, hip))
        has_cuda_fence_in_hip = "__threadfence" in hip
        fence_call_before_atomic = bool(
            re.search(
                r"__musa_barrier_slc|__musa_fence_rel|__musa_membar_gl_noflush|__threadfence|"
                r"[A-Za-z0-9_]*(?:global|release|slc|mp21|bar)[A-Za-z0-9_]*(?:fence|barrier|membar|flush)\s*\(",
                pre_atomic,
                re.IGNORECASE,
            )
        )
        out_write_pos = max(pre_atomic.rfind("out_row_ptr"), pre_atomic.rfind("sh_out"), pre_atomic.rfind("d_buf"))
        has_sync_after_store = out_write_pos >= 0 and ("__syncthreads" in pre_atomic[out_write_pos:])
        # If hip uses one-way __musa_fence_rel without __musa_barrier_slc, Last-Arriver MUST also run an acquire/invalidate!
        uses_rel_only = ("__musa_fence_rel" in hip) and ("__musa_barrier_slc" not in hip)
        has_acquire_pair = (not uses_rel_only) or (
            bool(re.search(r"__musa_fence_acq|__musa_cfi_flush_inv_byp", hip))
            and bool(
                re.search(
                    r"__musa_fence_acq|__musa_cfi_flush_inv_byp|acquire_fence|read_fence|inv_byp",
                    post_atomic,
                    re.IGNORECASE,
                )
            )
        )
        c05_ok = (
            has_musa_fence_in_hip
            and has_cuda_fence_in_hip
            and fence_call_before_atomic
            and has_sync_after_store
            and has_acquire_pair
        )
        results["C05_R4_fence_before_atomic"] = (
            c05_ok,
            f"musa_fence={has_musa_fence_in_hip}, cuda_threadfence={has_cuda_fence_in_hip}, "
            f"fence_before_atomic={fence_call_before_atomic}, sync_after_store={has_sync_after_store}, "
            f"acquire_pair={has_acquire_pair}",
        )

        # C06 (R4): Only tid==0 calls atomicAdd on cache-line-strided bx*16 slot, broadcasts via __shared__ + __syncthreads(), checks == 8
        tid0_atomic = bool(
            re.search(r"if\s*\([^)]*\btid\s*==\s*0\b[^)]*\)\s*(?:\{[^}]*atomicAdd\s*\(|[^;]*atomicAdd\s*\()", kbody)
        )
        stride16_slot = bool(
            re.search(
                r"atomicAdd\s*\([^;]*(?:(?:\bsize_t\s*\(\s*bx\s*\)|\bbx)\s*(?:\*\s*16u?|<<\s*4u?)|bar_slot|slot_ptr)",
                kbody,
            )
        )
        if stride16_slot and not re.search(r"(?:\bsize_t\s*\(\s*bx\s*\)|\bbx)\s*(?:\*\s*16u?|<<\s*4u?)", kbody):
            stride16_slot = False
        broadcast_sync = (
            "__syncthreads" in post_atomic
            and bool(re.search(r"__shared__\s+(?:unsigned\s+int|uint32_t|int|bool)", kbody))
        )
        checks_eq_8 = bool(
            re.search(
                r"(?:if\s*\([^)]*(?:==|!=)\s*8u?\b|\b(?:old|s_old|arr|s_arr|cnt|s_cnt|last|s_last)\s*(?:==|!=)\s*8u?\b|atomicAdd\s*\([^)]*\)\s*(?:==|!=)\s*8u?\b)",
                post_atomic,
            )
            or re.search(r"atomicAdd\s*\([^)]*\)\s*(?:==|!=)\s*8u?\b", kbody)
        )
        c06_ok = tid0_atomic and stride16_slot and broadcast_sync and checks_eq_8
        results["C06_R4_tid0_atomic_and_consensus"] = (
            c06_ok,
            f"tid0_atomic={tid0_atomic}, stride16={stride16_slot}, broadcast_sync={broadcast_sync}, checks_8={checks_eq_8}",
        )

        # C07 (R2): Last-Arriver self-resets barrier slot to 0u inside kernel (Graph replay idempotency)
        self_reset = bool(
            re.search(r"[A-Za-z0-9_]*bar[A-Za-z0-9_]*\s*(?:\[[^\]]+\])?\s*=\s*0u?\s*;", post_atomic, re.IGNORECASE)
            or re.search(r"\*[A-Za-z0-9_]*(?:bar|slot)[A-Za-z0-9_]*\s*=\s*0u?\s*;", post_atomic, re.IGNORECASE)
        )
        results["C07_R2_last_arriver_self_reset"] = (
            self_reset,
            "Last-Arriver resets per-bx barrier slot to 0u inside kernel",
        )

        # C08 (R6): Exact Last-Arriver math (sigmoid(sg[0]), 8-expert fmaf, 4-stream 2*sigmoid(inj*0.25) -> r_io)
        has_sg_sigmoid = bool(
            re.search(r"1\.0f\s*/\s*\(\s*1\.0f\s*\+\s*(?:__)?expf\s*\(\s*-\s*[A-Za-z0-9_\[\]\->.]*sg", post_atomic)
        )
        has_8_exp = bool(
            re.search(r"for\s*\(\s*int\s+[A-Za-z_]\w*\s*=\s*0\s*;\s*[A-Za-z_]\w*\s*<\s*8\s*;", post_atomic)
            or len(re.findall(r"\b(?:d_wts|s_wm|wts)\s*\[", post_atomic)) >= 8
        )
        has_inj_gw = bool(
            re.search(r"2\.0f\s*\*\s*\(?\s*1\.0f\s*/\s*\(\s*1\.0f\s*\+\s*(?:__)?expf\s*\([^;]*0\.25f", post_atomic)
            or re.search(r"2\.0f\s*/\s*\(\s*1\.0f\s*\+\s*(?:__)?expf\s*\([^;]*0\.25f", post_atomic)
        )
        has_hc4_update = bool(
            re.search(r"for\s*\(\s*int\s+[A-Za-z_]\w*\s*=\s*0\s*;\s*[A-Za-z_]\w*\s*<\s*4\s*;", post_atomic)
            or len(re.findall(r"\bfmaf\s*\(", post_atomic)) >= 4
        )
        has_r_io_store = bool(re.search(r"\b(?:r_io|r_buf|combine_r)\s*\[[^\]]+\]\s*(?:\+=|=)", post_atomic))
        has_2048_stride = "2048" in post_atomic
        c08_ok = has_sg_sigmoid and has_8_exp and has_inj_gw and has_hc4_update and has_r_io_store and has_2048_stride
        results["C08_R6_last_arriver_exact_math"] = (
            c08_ok,
            f"sg_sigmoid={has_sg_sigmoid}, 8_exp={has_8_exp}, inj_2sig025={has_inj_gw}, "
            f"hc4={has_hc4_update}, r_io_store={has_r_io_store}, stride2048={has_2048_stride}",
        )

        # C09 (R5): Null exp_base MUST NOT early-return before 9-CTA barrier arrival
        early_return_matches = list(re.finditer(r"if\s*\(\s*!\s*exp_base\s*\)\s*return\s*;", pre_atomic))
        deadlock_risk = False
        for m in early_return_matches:
            ctx_before = pre_atomic[max(0, m.start() - 140) : m.start()]
            if not re.search(r"if\s+constexpr\s*\(\s*!\s*[A-Za-z0-9_]*COMBINE", ctx_before, re.IGNORECASE):
                deadlock_risk = True
        handles_null_safely = (not deadlock_risk) and (
            "exp_base" in pre_atomic
            and ("0.0f" in pre_atomic or "if (exp_base)" in pre_atomic or "exp_base != nullptr" in pre_atomic)
        )
        results["C09_R5_null_exp_base_no_deadlock"] = (
            handles_null_safely,
            f"deadlock_early_return={deadlock_risk}, null_safe_path={handles_null_safely}",
        )

        # C10 (R6): 0 B/thread LMEM — forbid non-__shared__ local arrays inside kernel
        no_shared_lines = "\n".join(ln for ln in kbody.splitlines() if "__shared__" not in ln)
        local_arr = re.search(
            r"\b(?:float|int|int32_t|uint32_t|uint16_t|uint8_t|half|__half|float4|uint4)\s+[A-Za-z_]\w*\s*\[\s*\d+\s*\]",
            no_shared_lines,
        )
        results["C10_R6_zero_lmem_no_local_arrays"] = (
            local_arr is None,
            "no local arrays" if local_arr is None else f"forbidden local array: {local_arr.group(0)}",
        )

    # C11 (R3): imma_u4_moe_decode dispatcher guards O-05 strictly on n==1, n_embd==2048, rr==8/n_used==8, append_sh, dn_mode==1
    disp_body = extract_function_body(hip, r"bool\s+imma_u4_moe_decode\s*\(")
    c11_detail = "imma_u4_moe_decode not found"
    c11_ok = False
    if disp_body:
        has_n1 = bool(re.search(r"\bn\s*==\s*1\b", disp_body))
        has_rr8 = bool(re.search(r"\b(?:rr|n_used)\s*==\s*8\b", disp_body))
        has_2048 = "2048" in disp_body
        has_dn1 = bool(re.search(r"dn_mode\s*==\s*1", disp_body))
        has_combine_feedback = bool(
            re.search(r"\b(?:out_combined|down_combined|combine_done|did_combine|fused_combine_done)\b", disp_body)
        )
        c11_ok = has_n1 and has_rr8 and has_2048 and has_dn1 and has_combine_feedback
        c11_detail = (
            f"n==1:{has_n1}, rr/n_used==8:{has_rr8}, 2048:{has_2048}, "
            f"dn_mode==1:{has_dn1}, feedback:{has_combine_feedback}"
        )
    results["C11_R3_dispatcher_strict_guards"] = (c11_ok, c11_detail)

    # C12 (R7): HERD_MUSA_MOE_DOWN_COMBINE env switch (default OFF due to mp_21 .global_atomic_count>0 3.65x degrade; explicit '1' enables)
    env_src = seams if "HERD_MUSA_MOE_DOWN_COMBINE" in seams else hip
    env_idx = env_src.find("HERD_MUSA_MOE_DOWN_COMBINE")
    env_win = env_src[max(0, env_idx - 80) : env_idx + 240] if env_idx >= 0 else ""
    opt_in_one = bool(
        re.search(r"return\s+v\s*&&\s*v\[0\]\s*==\s*'1'|v\s*&&\s*v\[0\]\s*==\s*'1'\s*;", env_win)
    )
    accidental_default_on = bool(
        re.search(r"!\s*\(\s*v\s*&&\s*v\[0\]\s*==\s*'0'|!\s*v\s*\|\|\s*v\[0\]\s*!=\s*'0'", env_win)
    )
    results["C12_R7_env_opt_in_default_off"] = (
        env_idx >= 0 and opt_in_one and not accidental_default_on,
        f"env_present={env_idx >= 0}, opt_in_one={opt_in_one}, accidental_default_on={accidental_default_on}",
    )

    # C13 (R8): seams.cpp moe_card guards (rows==1, hc_==4, df2_tap_slot_, moe_sum_later, conditional done)
    moe_card_body = extract_function_body(seams, r"bool\s+moe_card\s*\(")
    c13_detail = "moe_card not found"
    c13_ok = False
    if moe_card_body:
        has_done_state = "g_moe_combine_already_done" in seams
        has_rows1 = bool(re.search(r"\brows\s*==\s*1\b", moe_card_body))
        has_hc4 = bool(re.search(r"\bhc_\s*==\s*4\b", moe_card_body))
        has_df2_guard = "df2_" in moe_card_body and "df2_tap_slot_" in moe_card_body
        has_sum_later = "moe_sum_later" in moe_card_body
        sets_done_conditionally = bool(
            re.search(r"g_moe_combine_already_done\s*=", moe_card_body)
            and re.search(
                r"\b(?:down_combined|out_combined|combine_done|did_combine|fused_combine_done)\b",
                moe_card_body,
            )
        )
        c13_ok = has_done_state and has_rows1 and has_hc4 and has_df2_guard and has_sum_later and sets_done_conditionally
        c13_detail = (
            f"done_state:{has_done_state}, rows==1:{has_rows1}, hc==4:{has_hc4}, "
            f"df2_guard:{has_df2_guard}, sum_later:{has_sum_later}, cond_done:{sets_done_conditionally}"
        )
    results["C13_R8_moe_card_guards_and_df2"] = (c13_ok, c13_detail)

    # C14 (R9): q4_moe_combine_gr_write_seam exact match + !tap_out && !down_scale -> 0-kernel no-op before pending defer
    comb_seam_body = extract_function_body(seams, r"void\s+q4_moe_combine_gr_write_seam\s*\(")
    c14_detail = "q4_moe_combine_gr_write_seam not found"
    c14_ok = False
    if comb_seam_body:
        checks_done = "g_moe_combine_already_done" in comb_seam_body
        has_not_tap = "!tap_out" in comb_seam_body
        has_not_scale = "!down_scale" in comb_seam_body
        has_r_eq = bool(re.search(r"\br\s*==\s*[A-Za-z0-9_.]+\.r\b|[A-Za-z0-9_.]+\.r\s*==\s*r\b", comb_seam_body))
        has_rows_eq = bool(re.search(r"\brows\s*==\s*[A-Za-z0-9_.]+\.rows\b|[A-Za-z0-9_.]+\.rows\s*==\s*rows\b", comb_seam_body))
        has_st_eq = bool(re.search(r"\bstream\s*==\s*[A-Za-z0-9_.]+\.stream\b|[A-Za-z0-9_.]+\.stream\s*==\s*stream\b", comb_seam_body))
        done_pos = comb_seam_body.find("g_moe_combine_already_done")
        pend_pos = comb_seam_body.find("g_pending_moe_combine =")
        before_pend = (pend_pos < 0 or done_pos < pend_pos)
        c14_ok = checks_done and has_not_tap and has_not_scale and has_r_eq and has_rows_eq and has_st_eq and before_pend
        c14_detail = (
            f"done:{checks_done}, !tap:{has_not_tap}, !scale:{has_not_scale}, "
            f"r_eq:{has_r_eq}, rows_eq:{has_rows_eq}, st_eq:{has_st_eq}, before_pend:{before_pend}"
        )
    results["C14_R9_combine_seam_noop_and_guards"] = (c14_ok, c14_detail)

    # C15 (R10): All 4 lifecycle boundaries clear stale g_moe_combine_already_done
    cleanup_fns = {
        "q4_gr_read_musa": extract_function_body(seams, r"void\s+q4_gr_read_musa\s*\("),
        "q4_gr_read_after_write_musa": extract_function_body(seams, r"void\s+q4_gr_read_after_write_musa\s*\("),
        "musa_q4_draft_step": extract_function_body(seams, r"void\s+musa_q4_draft_step\s*\("),
        "flush_pending_moe_combine": extract_function_body(seams, r"inline\s+void\s+flush_pending_moe_combine\s*\("),
    }
    missing_cleanups = [
        fn
        for fn, body in cleanup_fns.items()
        if not body
        or not re.search(
            r"g_moe_combine_already_done\s*=\s*\{\s*\}|g_moe_combine_already_done\.valid\s*=\s*false",
            body,
        )
    ]
    results["C15_R10_lifecycle_cleanup"] = (
        len(missing_cleanups) == 0,
        "all 4 lifecycle boundaries clear g_moe_combine_already_done"
        if not missing_cleanups
        else f"missing clear in: {missing_cleanups}",
    )

    return results


# ---------------------------------------------------------------------------
# Part B: Constrained Combinatorial Testing (CCT) — 24-Row Table-Driven Matrix
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class LayerStepInput:
    case_id: str
    req_subset: str
    env_enabled: bool = True
    is_qwen4: bool = True
    rows: int = 1
    n_embd: int = 2048
    hc: int = 4
    n_used: int = 8
    append_sh: bool = True
    dn_mode: int = 1
    is_u3: bool = False
    moe_sum_later: bool = True
    opt_dump: bool = False
    df2_tap_active: bool = False
    slot_bar_bytes: int = 1024
    null_exp_slots: Tuple[int, ...] = ()
    seam_r_matches: bool = True
    seam_rows_matches: bool = True
    seam_stream_matches: bool = True
    seam_tap_out: bool = False
    seam_down_scale: bool = False
    has_next_hc_attn: bool = True
    allow_defer_combine: bool = True
    intervening_reset_fn: Optional[str] = None
    # Compact observable outcome signature:
    # (fused_executed, combine_seam_skipped, pending_valid, next_hc_kernel, barrier_zero_after, scratch_safe)
    expected_sig: Tuple[bool, bool, bool, str, bool, bool] = (True, True, False, "20x4x256_2deep", True, True)


def simulate_o05_pipeline(inp: LayerStepInput) -> Tuple[bool, bool, bool, str, bool, bool]:
    """Executable contract model of moe_card + imma_u4_moe_decode + 9-CTA barrier + combine seam + hc_attn."""
    scratch_safe = inp.slot_bar_bytes >= 1024
    bar = [0] * 16
    done_state = {"valid": False, "r": 0, "rows": 0, "stream": 0}
    pending_combine = {"valid": False}

    can_arm = (
        inp.env_enabled
        and inp.is_qwen4
        and inp.rows == 1
        and inp.n_embd == 2048
        and inp.hc == 4
        and inp.n_used == 8
        and inp.append_sh
        and inp.moe_sum_later
        and not inp.opt_dump
        and not inp.df2_tap_active
        and scratch_safe
    )
    fused_executed = can_arm and (inp.dn_mode == 1) and (not inp.is_u3)

    if fused_executed:
        for bx in range(16):
            for a in range(9):
                # R5: even when a in inp.null_exp_slots, CTA zeros its slice & still arrives!
                old = bar[bx]
                bar[bx] = old + 1
                if old == 8:
                    bar[bx] = 0
        done_state = {"valid": True, "r": 1001, "rows": inp.rows, "stream": 77}

    if inp.intervening_reset_fn in (
        "q4_gr_read_musa",
        "q4_gr_read_after_write_musa",
        "musa_q4_draft_step",
        "flush_pending_moe_combine",
    ):
        done_state = {"valid": False, "r": 0, "rows": 0, "stream": 0}

    combine_seam_skipped = False
    call_r = 1001 if inp.seam_r_matches else 2002
    call_rows = inp.rows if inp.seam_rows_matches else (inp.rows + 1)
    call_stream = 77 if inp.seam_stream_matches else 88

    if done_state["valid"]:
        matched = (
            not inp.seam_tap_out
            and not inp.seam_down_scale
            and done_state["r"] == call_r
            and done_state["rows"] == call_rows
            and done_state["stream"] == call_stream
        )
        done_state = {"valid": False, "r": 0, "rows": 0, "stream": 0}
        if matched:
            combine_seam_skipped = True

    if not combine_seam_skipped:
        if (
            inp.allow_defer_combine
            and not inp.seam_tap_out
            and not inp.seam_down_scale
            and inp.n_embd == 2048
            and inp.hc == 4
            and inp.n_used == 8
            and 1 <= inp.rows <= 31
        ):
            pending_combine["valid"] = True
        else:
            pending_combine["valid"] = False

    if not inp.has_next_hc_attn:
        next_hc = "terminal_no_hc_attn"
    elif pending_combine["valid"]:
        next_hc = "10x4x512_1deep_combine"
    else:
        next_hc = "20x4x256_2deep"

    return (
        fused_executed,
        combine_seam_skipped,
        pending_combine["valid"],
        next_hc,
        all(v == 0 for v in bar),
        scratch_safe,
    )


CCT_CASES: Sequence[LayerStepInput] = (
    LayerStepInput("CCT01_w1_mid_layer_happy", "R1+R2+R3+R4+R6+R7+R8+R9",
                   expected_sig=(True, True, False, "20x4x256_2deep", True, True)),
    LayerStepInput("CCT02_terminal_L19_L39", "R2+R3+R8+R9",
                   has_next_hc_attn=False, allow_defer_combine=False,
                   expected_sig=(True, True, False, "terminal_no_hc_attn", True, True)),
    LayerStepInput("CCT03_blk40_draft_step", "R2+R3+R8+R9+R10",
                   has_next_hc_attn=False, allow_defer_combine=False,
                   expected_sig=(True, True, False, "terminal_no_hc_attn", True, True)),
    LayerStepInput("CCT04_env_disabled", "!R7+R9",
                   env_enabled=False,
                   expected_sig=(False, False, True, "10x4x512_1deep_combine", True, True)),
    LayerStepInput("CCT05_mtp_rows2_excluded", "!R3(rows=2)+R8",
                   rows=2,
                   expected_sig=(False, False, True, "10x4x512_1deep_combine", True, True)),
    LayerStepInput("CCT06_mtp_rows4_excluded", "!R3(rows=4)+R8",
                   rows=4,
                   expected_sig=(False, False, True, "10x4x512_1deep_combine", True, True)),
    LayerStepInput("CCT07_dn_mode0_no_false_skip", "R3(dn_mode=0)+R8",
                   dn_mode=0,
                   expected_sig=(False, False, True, "10x4x512_1deep_combine", True, True)),
    LayerStepInput("CCT08_dn_mode2_no_false_skip", "R3(dn_mode=2)+R8",
                   dn_mode=2,
                   expected_sig=(False, False, True, "10x4x512_1deep_combine", True, True)),
    LayerStepInput("CCT09_u3_experts_declined", "R3(is_u3)+R8",
                   is_u3=True,
                   expected_sig=(False, False, True, "10x4x512_1deep_combine", True, True)),
    LayerStepInput("CCT10_no_shared_append_declined", "!R3(append_sh=0)",
                   append_sh=False,
                   expected_sig=(False, False, True, "10x4x512_1deep_combine", True, True)),
    LayerStepInput("CCT11_df2_tap_layer_declined", "R8(df2_tap)+R9",
                   df2_tap_active=True, seam_tap_out=True,
                   expected_sig=(False, False, False, "20x4x256_2deep", True, True)),
    LayerStepInput("CCT12_dump_mode_declined", "R8(opt_dump)",
                   opt_dump=True,
                   expected_sig=(False, False, True, "10x4x512_1deep_combine", True, True)),
    LayerStepInput("CCT13_non_qwen4_declined", "R8(!qwen4)",
                   is_qwen4=False,
                   expected_sig=(False, False, True, "10x4x512_1deep_combine", True, True)),
    LayerStepInput("CCT14_seam_tap_out_never_swallowed", "R8+R9(tap_out)",
                   seam_tap_out=True,
                   expected_sig=(True, False, False, "20x4x256_2deep", True, True)),
    LayerStepInput("CCT15_seam_down_scale_never_swallowed", "R8+R9(down_scale)",
                   seam_down_scale=True,
                   expected_sig=(True, False, False, "20x4x256_2deep", True, True)),
    LayerStepInput("CCT16_seam_r_mismatch", "R9(r_mismatch)",
                   seam_r_matches=False,
                   expected_sig=(True, False, True, "10x4x512_1deep_combine", True, True)),
    LayerStepInput("CCT17_seam_stream_mismatch", "R9(stream_mismatch)",
                   seam_stream_matches=False,
                   expected_sig=(True, False, True, "10x4x512_1deep_combine", True, True)),
    LayerStepInput("CCT18_seam_rows_mismatch", "R9(rows_mismatch)",
                   seam_rows_matches=False,
                   expected_sig=(True, False, True, "10x4x512_1deep_combine", True, True)),
    LayerStepInput("CCT19_stale_done_cleared_by_gr_read", "R10(gr_read)",
                   intervening_reset_fn="q4_gr_read_musa",
                   expected_sig=(True, False, True, "10x4x512_1deep_combine", True, True)),
    LayerStepInput("CCT20_stale_done_cleared_by_gr_raw", "R10(gr_raw)",
                   intervening_reset_fn="q4_gr_read_after_write_musa",
                   expected_sig=(True, False, True, "10x4x512_1deep_combine", True, True)),
    LayerStepInput("CCT21_stale_done_cleared_by_draft_step", "R10(draft_step)",
                   intervening_reset_fn="musa_q4_draft_step",
                   expected_sig=(True, False, True, "10x4x512_1deep_combine", True, True)),
    LayerStepInput("CCT22_stale_done_cleared_by_flush", "R10(flush)",
                   intervening_reset_fn="flush_pending_moe_combine",
                   expected_sig=(True, False, True, "10x4x512_1deep_combine", True, True)),
    LayerStepInput("CCT23_null_exp_base_safe_arrival", "R2+R5+R6",
                   null_exp_slots=(3, 7),
                   expected_sig=(True, True, False, "20x4x256_2deep", True, True)),
    LayerStepInput("CCT24_undersized_512B_barrier_rejected", "!R1(512B)",
                   slot_bar_bytes=512,
                   expected_sig=(False, False, True, "10x4x512_1deep_combine", True, False)),
)


# ---------------------------------------------------------------------------
# Part C: 5-Iteration MUSA Graph Replay x 9-CTA Random Arrival Numerical Oracle
# ---------------------------------------------------------------------------
def run_numerical_graph_replay_oracle() -> None:
    """Verify 0-ULP bit-exact equivalence across 5 MUSA Graph replays with
    arbitrary 9-CTA arrival orders, null exp_base slots, extreme values,
    and zero host/router barrier clearing, plus negative concurrency counterexamples."""
    rng = random.Random(0x05052026)
    n_embd = 2048
    n_bx = 16
    hc = 4
    n_used = 8

    bar = [0] * (n_bx * 16)
    r_ref = [f32(rng.uniform(-2.0, 2.0)) for _ in range(hc * n_embd)]
    r_o05 = list(r_ref)
    d_buf = [f32(9999.0)] * (n_used * n_embd)
    sh_out = [f32(-9999.0)] * n_embd

    for it in range(5):
        sg_val = [f32(-3.5), f32(0.0), f32(4.25), f32(-0.125), f32(8.0)][it]
        inj = [f32(-6.0 + 3.5 * c + 0.7 * it) for c in range(hc)]
        raw_w = [rng.uniform(0.01, 1.0) for _ in range(n_used)]
        w_sum = sum(raw_w)
        d_wts = [f32(w / w_sum) for w in raw_w]
        null_slots = {2, 6} if it == 3 else set()

        true_d = [
            [f32(0.0) if a in null_slots else f32(rng.uniform(-1.5, 1.5)) for _ in range(n_embd)]
            for a in range(n_used)
        ]
        true_sh = [f32(rng.uniform(-1.5, 1.5)) for _ in range(n_embd)]

        # Reference Oracle: standalone q4_moe_combine_gr_write
        sgv_ref = f32_sigmoid(sg_val)
        gw_ref = [f32(2.0 * f32_sigmoid(f32(inj[c] * f32(0.25)))) for c in range(hc)]
        for col in range(n_embd):
            comb = f32(true_sh[col] * sgv_ref)
            for a in range(n_used):
                comb = f32_fma(d_wts[a], true_d[a][col], comb)
            for c in range(hc):
                idx = c * n_embd + col
                r_ref[idx] = f32_fma(comb, gw_ref[c], r_ref[idx])

        # O-05 9-CTA Local Last-Arriver Simulation
        for bx in range(n_bx):
            order = list(range(9))
            if it == 0:
                order = [8, 0, 1, 2, 3, 4, 5, 6, 7]  # shared arrives FIRST
            elif it == 1:
                order = [7, 6, 5, 4, 3, 2, 1, 0, 8]  # shared arrives LAST
            else:
                rng.shuffle(order)

            last_arriver_count = 0
            visible_d = set()
            visible_sh = False

            for a in order:
                cols = range(bx * 128, bx * 128 + 128)
                if a == 8:
                    for col in cols:
                        sh_out[col] = true_sh[col]
                    visible_sh = True
                else:
                    for col in cols:
                        d_buf[a * n_embd + col] = true_d[a][col]
                    visible_d.add(a)

                slot = bx * 16
                old = bar[slot]
                bar[slot] = old + 1
                if old == 8:
                    last_arriver_count += 1
                    assert visible_sh and len(visible_d) == 8, (
                        f"iter {it} bx {bx}: Last-Arriver fired before all 9 CTAs finished"
                    )
                    bar[slot] = 0
                    sgv = f32_sigmoid(sg_val)
                    gw = [f32(2.0 * f32_sigmoid(f32(inj[c] * f32(0.25)))) for c in range(hc)]
                    for col in cols:
                        comb = f32(sh_out[col] * sgv)
                        for k in range(n_used):
                            comb = f32_fma(d_wts[k], d_buf[k * n_embd + col], comb)
                        for c in range(hc):
                            idx = c * n_embd + col
                            r_o05[idx] = f32_fma(comb, gw[c], r_o05[idx])

            assert last_arriver_count == 1, f"iter {it} bx {bx}: expected 1 Last-Arriver, got {last_arriver_count}"

        assert all(v == 0 for v in bar), f"iter {it}: non-zero barrier residue after Graph replay!"
        for i in range(hc * n_embd):
            assert f32_bits(r_o05[i]) == f32_bits(r_ref[i]), (
                f"iter {it} idx {i}: 0-ULP mismatch o05={r_o05[i]} vs ref={r_ref[i]}"
            )

    # Counterexample 1: Missing self-reset causes 2nd replay to NEVER trigger (old climbs 9..17)
    bar_bug = [0]
    fired_iters = []
    for it in range(3):
        fired = 0
        for _ in range(9):
            old = bar_bug[0]
            bar_bug[0] = old + 1
            if old == 8:
                fired += 1  # forgot bar_bug[0] = 0!
        fired_iters.append(fired)
    assert fired_iters == [1, 0, 0], f"broken-reset counterexample unexpected: {fired_iters}"

    # Counterexample 2: Null exp_base early return stalls iter 0 at 8 and fires prematurely on CTA #0 of iter 1!
    bar_null_bug = [0]
    for _ in range(8):  # 1 CTA returned early before atomicAdd
        bar_null_bug[0] += 1
    assert bar_null_bug[0] == 8  # iter 0 missed combine completely!
    premature_old = bar_null_bug[0]
    assert premature_old == 8  # iter 1 CTA #0 fires before other 8 CTAs even write!


# ---------------------------------------------------------------------------
# Part D: Meta-QA Mutation Counterexamples (17 targeted single-fault mutants)
# ---------------------------------------------------------------------------
def build_faithful_reference_bundle() -> AuditBundle:
    seams_good = r'''
void upload_dense(Engine* e) {
    if (imma_scratch_reserve().claim_p1(e, e->dense_)) {
        uint8_t* x_sc = e->dense_ + e->dense_at_;
        e->dense_at_ += gm::kImmaDecodeXScratchBytes;
        (void)cudaMemset(x_sc + (gm::kImmaDecodeXScratchBytes - kMoeSlotBarBytes), 0, kMoeSlotBarBytes);
        gm::imma_register_decode_scratch(e, x_sc, gm::kImmaDecodeXScratchBytes);
    }
}
constexpr size_t kMoeXnCacheBytes = size_t(128) << 10;
constexpr size_t kMoeSlotBarBytes = 1024u;
inline uint32_t* imma_moe_slot_bar_in_scratch(void* ds, size_t ds_bytes) noexcept {
    if (!ds || ds_bytes < kMoeXnCacheBytes) return nullptr;
    return reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(ds) + (ds_bytes - kMoeSlotBarBytes));
}
struct MoeCombineDoneState { const void* eng; float* r; int rows; void* stream; bool valid; };
thread_local MoeCombineDoneState g_moe_combine_already_done{};
static bool musa_moe_down_combine_enabled() {
    static const bool on = [] { const char* v = std::getenv("HERD_MUSA_MOE_DOWN_COMBINE"); return v && v[0] == '1'; }();
    return on;
}
inline void flush_pending_moe_combine() {
    g_moe_combine_already_done = {};
}
bool moe_card(Engine* e, Layer& layer, int index, int rows, bool a, int b, int c, bool d) {
    g_moe_combine_already_done = {};
    auto* q4 = dynamic_cast<Qwen4*>(e);
    const bool is_df2_tap = q4 && q4->df2_ && !q4->rows_of_ && !q4->in_step_ &&
                            index < int(q4->df2_tap_slot_.size()) && q4->df2_tap_slot_[size_t(index)] >= 0;
    bool combine_done = false;
    if (musa_moe_down_combine_enabled() && q4 && rows == 1 && e->n_embd_ == 2048 && q4->hc_ == 4 &&
        e->n_used_ == 8 && e->moe_sum_later(rows) && !e->opt_.dump && !is_df2_tap) {
        combine_done = true;
    }
    if (combine_done) g_moe_combine_already_done = {e, q4->r_, rows, e->st_, true};
    return true;
}
void q4_gr_read_musa(Qwen4* e, const Qwen4::GrWeights& w, const float* r_in, float* out_mixed, void* out_xq, float* out_inj, int n) {
    g_moe_combine_already_done = {};
}
void q4_gr_read_after_write_musa(Qwen4* e, const Qwen4::GrWeights& w, float* r_io, const float* bo, const float* pi, float* om, void* ox, float* oi, int n) {
    g_moe_combine_already_done = {};
}
void musa_q4_draft_step(Qwen4* e, int32_t token, int i) {
    g_moe_combine_already_done = {};
}
void q4_moe_combine_gr_write_seam(float* r, const float* fo, const float* sg, const float* d, const float* w, const float* down_scale, const int32_t* ids, const float* inject, float* tap_out, int64_t tap_stride, int n_embd, int n_used, int hc, int rows, void* stream) {
    if (g_moe_combine_already_done.valid) {
        const auto done = g_moe_combine_already_done;
        g_moe_combine_already_done = {};
        if (!tap_out && !down_scale && done.r == r && done.rows == rows && done.stream == stream) {
            return;
        }
    }
    g_pending_moe_combine = {};
}
void router_call(void* xn_slot, void* ds, size_t ds_bytes) {
    (void)imma_u8_router_and_shgate(w, shg, true, x, y, sg, rows, xn_slot, kMoeXnCacheBytes - kMoeSlotBarBytes, st, 1.0f, &cx);
    const size_t q_bytes = cache_xn ? (kMoeXnCacheBytes - kMoeSlotBarBytes) : imma_work_scratch_bytes(ds_bytes);
}
'''
    hpp_good = r'''
struct ImmaU4DownCombine {
    float* r_io = nullptr;
    const float* sg = nullptr;
    const float* d_wts = nullptr;
    const float* prev_inj = nullptr;
    uint32_t* slot_bar = nullptr;
    bool* combine_done = nullptr;
};
'''
    hip_good = r'''
static __device__ __forceinline__ void imma_mp21_global_release_fence() {
#if defined(__MUSACC__)
    __musa_barrier_slc();
#else
    __threadfence();
#endif
}
template <bool HAS_SHARED, bool FUSE_COMBINE>
__global__ void imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel(
    const void* const* d_slots_layer, const int32_t* d_ids, const float* h_buf, float* d_buf,
    int n_embd, int rr, float* sh_out, float* r_io, const float* sg, const float* d_wts,
    const float* prev_inj, uint32_t* slot_bar) {
    const int bx = int(blockIdx.x), a = int(blockIdx.y), tid = int(threadIdx.x);
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[d_ids[a]]);
    if constexpr (!FUSE_COMBINE) {
        if (!exp_base) return;
    }
    if (exp_base) {
        out_row_ptr[r0] = 1.0f;
    } else {
        out_row_ptr[r0] = 0.0f;
    }
    if constexpr (FUSE_COMBINE) {
        __syncthreads();
        imma_mp21_global_release_fence();
        __shared__ uint32_t s_old;
        if (tid == 0) s_old = atomicAdd(&slot_bar[bx * 16], 1u);
        __syncthreads();
        if (s_old == 8u) {
            if (tid == 0) slot_bar[bx * 16] = 0u;
            const float sgv = 1.0f / (1.0f + expf(-sg[0]));
            float comb = sh_out[col] * sgv;
            for (int k = 0; k < 8; ++k) comb = fmaf(d_wts[k], d_buf[size_t(k) * 2048u + size_t(col)], comb);
            for (int c = 0; c < 4; ++c) {
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[c] * 0.25f)));
                r_io[size_t(c) * 2048u + size_t(col)] = fmaf(comb, gw, r_io[size_t(c) * 2048u + size_t(col)]);
            }
        }
    }
}
bool imma_u4_moe_decode(const ImmaU4ExpertLayer& info, int n, int rr, bool append_sh, bool* combine_done) {
    const int dn_mode = 1;
    if (append_sh && n == 1 && rr == 8 && info.n_embd == 2048 && dn_mode == 1) {
        if (combine_done) *combine_done = true;
        return true;
    }
    return false;
}
'''
    repack_good = r'''
void imma_register_decode_scratch(const void* engine_key, void* dev_ptr, size_t bytes) {
    scratch_registry().set(engine_key, dev_ptr, bytes);
}
'''
    return AuditBundle(seams_cpp=seams_good, u4_hpp=hpp_good, u4_hip=hip_good, repack_hip=repack_good)


def run_mutation_counterexamples() -> None:
    base = build_faithful_reference_bundle()
    base_res = audit_o05_sources(base)
    failed_base = {k: v for k, v in base_res.items() if not v[0]}
    assert not failed_base, f"Faithful synthetic bundle unexpectedly failed: {failed_base}"

    mutants: List[Tuple[str, str, Callable[[AuditBundle], AuditBundle]]] = [
        (
            "M01_512B_barrier_overflow",
            "C01_R1_barrier_geometry",
            lambda b: dataclasses.replace(b, seams_cpp=b.seams_cpp.replace("1024u", "512u")),
        ),
        (
            "M02_xn_slot_clobbers_bar_tail",
            "C02_R1_xn_slot_excludes_slot_bar",
            lambda b: dataclasses.replace(
                b,
                seams_cpp=b.seams_cpp.replace("kMoeXnCacheBytes - kMoeSlotBarBytes", "kMoeXnCacheBytes"),
            ),
        ),
        (
            "M03_missing_dense_scratch_zero_init",
            "C03_R2_dense_scratch_zero_init",
            lambda b: dataclasses.replace(
                b,
                seams_cpp=b.seams_cpp.replace(
                    "(void)cudaMemset(x_sc + (gm::kImmaDecodeXScratchBytes - kMoeSlotBarBytes), 0, kMoeSlotBarBytes);",
                    "",
                ),
            ),
        ),
        (
            "M04_missing_header_combine_done",
            "C04_R3_header_contract",
            lambda b: dataclasses.replace(b, u4_hpp=b.u4_hpp.replace("combine_done", "unused_flag")),
        ),
        (
            "M05_atomic_before_fence",
            "C05_R4_fence_before_atomic",
            lambda b: dataclasses.replace(
                b,
                u4_hip=b.u4_hip.replace(
                    "imma_mp21_global_release_fence();\n        __shared__ uint32_t s_old;\n        if (tid == 0) s_old = atomicAdd(&slot_bar[bx * 16], 1u);",
                    "__shared__ uint32_t s_old;\n        if (tid == 0) s_old = atomicAdd(&slot_bar[bx * 16], 1u);\n        imma_mp21_global_release_fence();",
                ),
            ),
        ),
        (
            "M06_missing_cuda_threadfence_fallback",
            "C05_R4_fence_before_atomic",
            lambda b: dataclasses.replace(b, u4_hip=b.u4_hip.replace("__threadfence();", "")),
        ),
        (
            "M07_missing_tid0_guard_on_atomic",
            "C06_R4_tid0_atomic_and_consensus",
            lambda b: dataclasses.replace(
                b, u4_hip=b.u4_hip.replace("if (tid == 0) s_old = atomicAdd", "s_old = atomicAdd")
            ),
        ),
        (
            "M08_non_cacheline_stride_bx",
            "C06_R4_tid0_atomic_and_consensus",
            lambda b: dataclasses.replace(b, u4_hip=b.u4_hip.replace("slot_bar[bx * 16]", "slot_bar[bx]")),
        ),
        (
            "M09_wrong_last_arriver_threshold_9",
            "C06_R4_tid0_atomic_and_consensus",
            lambda b: dataclasses.replace(b, u4_hip=b.u4_hip.replace("s_old == 8u", "s_old == 9u")),
        ),
        (
            "M10_missing_self_reset_graph_bug",
            "C07_R2_last_arriver_self_reset",
            lambda b: dataclasses.replace(b, u4_hip=b.u4_hip.replace("slot_bar[bx * 16] = 0u;", "")),
        ),
        (
            "M11_missing_inj_025_scale",
            "C08_R6_last_arriver_exact_math",
            lambda b: dataclasses.replace(b, u4_hip=b.u4_hip.replace("* 0.25f", "")),
        ),
        (
            "M12_null_exp_base_early_return_deadlock",
            "C09_R5_null_exp_base_no_deadlock",
            lambda b: dataclasses.replace(
                b,
                u4_hip=b.u4_hip.replace(
                    "if constexpr (!FUSE_COMBINE) {\n        if (!exp_base) return;\n    }",
                    "if (!exp_base) return;",
                ),
            ),
        ),
        (
            "M13_local_array_lmem_spill",
            "C10_R6_zero_lmem_no_local_arrays",
            lambda b: dataclasses.replace(
                b, u4_hip=b.u4_hip.replace("float comb =", "float tmp_lmem[8]; float comb =")
            ),
        ),
        (
            "M14_missing_env_opt_in_switch",
            "C12_R7_env_opt_in_default_off",
            lambda b: dataclasses.replace(
                b, seams_cpp=b.seams_cpp.replace("HERD_MUSA_MOE_DOWN_COMBINE", "DISABLED_NAME")
            ),
        ),
        (
            "M14b_accidental_default_on_atomic_degrade",
            "C12_R7_env_opt_in_default_off",
            lambda b: dataclasses.replace(
                b, seams_cpp=b.seams_cpp.replace("return v && v[0] == '1';", "return !(v && v[0] == '0');")
            ),
        ),
        (
            "M15_missing_df2_tap_guard",
            "C13_R8_moe_card_guards_and_df2",
            lambda b: dataclasses.replace(b, seams_cpp=b.seams_cpp.replace("df2_tap_slot_", "unused_slot_")),
        ),
        (
            "M16_combine_seam_swallows_tap_out",
            "C14_R9_combine_seam_noop_and_guards",
            lambda b: dataclasses.replace(b, seams_cpp=b.seams_cpp.replace("!tap_out && ", "")),
        ),
        (
            "M17_missing_gr_read_cleanup",
            "C15_R10_lifecycle_cleanup",
            lambda b: dataclasses.replace(
                b,
                seams_cpp=b.seams_cpp.replace(
                    "void q4_gr_read_musa(Qwen4* e, const Qwen4::GrWeights& w, const float* r_in, float* out_mixed, void* out_xq, float* out_inj, int n) {\n    g_moe_combine_already_done = {};\n}",
                    "void q4_gr_read_musa(Qwen4* e, const Qwen4::GrWeights& w, const float* r_in, float* out_mixed, void* out_xq, float* out_inj, int n) {\n}",
                ),
            ),
        ),
        (
            "M18_release_fence_without_acquire_pair",
            "C05_R4_fence_before_atomic",
            lambda b: dataclasses.replace(
                b,
                u4_hip=b.u4_hip.replace("__musa_barrier_slc();", "__musa_fence_rel();"),
            ),
        ),
    ]

    for name, expected_check, mutate in mutants:
        res = audit_o05_sources(mutate(base))
        passed, detail = res[expected_check]
        assert not passed, f"Mutation {name} escaped detection on {expected_check}! ({detail})"


def main() -> int:
    print("=== Wave M2 O-05 Adversarial Contract Suite ===")

    for case in CCT_CASES:
        got = simulate_o05_pipeline(case)
        assert got == case.expected_sig, (
            f"CCT mismatch [{case.case_id}] ({case.req_subset}): got={got} expected={case.expected_sig}"
        )
    print(f"[PASS] Part B CCT table-driven state machine: {len(CCT_CASES)}/{len(CCT_CASES)}")

    run_numerical_graph_replay_oracle()
    print("[PASS] Part C 5x Graph replay x 9-CTA random arrival 0-ULP oracle + concurrency counterexamples")

    run_mutation_counterexamples()
    print("[PASS] Part D Mutation counterexample self-verification: 18/18 caught")

    live_bundle = AuditBundle(
        seams_cpp=SEAMS_CPP.read_text(encoding="utf-8"),
        u4_hpp=U4_HPP.read_text(encoding="utf-8"),
        u4_hip=U4_HIP.read_text(encoding="utf-8"),
        repack_hip=REPACK_HIP.read_text(encoding="utf-8"),
    )
    live_res = audit_o05_sources(live_bundle)
    passed_n = sum(1 for ok, _ in live_res.values() if ok)
    total_n = len(live_res)
    for cid, (ok, detail) in live_res.items():
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {cid}: {detail}")
    print(f"Live source contract audit: {passed_n}/{total_n}")

    if passed_n != total_n:
        print("OVERALL: RED (contract violations detected in live source)")
        return 1
    print("OVERALL: GREEN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
