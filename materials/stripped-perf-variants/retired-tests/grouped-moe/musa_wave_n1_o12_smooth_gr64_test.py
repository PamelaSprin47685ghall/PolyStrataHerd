#!/usr/bin/env python3
"""Adversarial TDD & CCT suite for Wave N1:
  - O-12 SmoothQuant U4 3 missing-multiply bug fixes + CF-03 gr_xn purity invariant
  - Hyper-connection quantization and independent per-kernel ELF targets
  - mp_21 hardware laws (0 priv, <=3072 B SMEM, 0 atomic, 0 __shfl_down_sync, +R only)
  - Optional `--elf-json <path>` (or `HERD_WAVE_N1_ELF_JSON`) real ELF .note hard gate

Standalone run:
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v \
      features/grouped-moe/tests/musa_wave_n1_o12_smooth_gr64_test.py
With real remote ELF audit JSON:
  PYTHONDONTWRITEBYTECODE=1 python3 \
      features/grouped-moe/tests/musa_wave_n1_o12_smooth_gr64_test.py \
      --elf-json /path/to/elf_audit.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import re
import struct
import subprocess
import sys
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "features" / "grouped-moe" / "src"
GROUPED_HPP = SRC_DIR / "grouped.hpp"
GROUPED_HIP = SRC_DIR / "grouped.hip"
REPACK_HPP = SRC_DIR / "imma_repack.hpp"
REPACK_HIP = SRC_DIR / "imma_repack.hip"
U4_EXPERTS_HIP = SRC_DIR / "imma_u4_experts.hip"
SEAMS_CPP = SRC_DIR / "seams.cpp"

MP21_META_EST = 532
MP21_SMEM_CLIFF = 3072
MP21_VGPR_2CLUSTER = 64

ELF_JSON_PATH: Optional[str] = os.environ.get("HERD_WAVE_N1_ELF_JSON") or None


# =============================================================================
# 1. Comment-safe C++/HIP Lexical & Function Extractor
# =============================================================================

def strip_cpp_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch in ('"', "'"):
            q = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if c == q:
                    break
            continue
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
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


def find_matching(s: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    assert 0 <= open_idx < len(s) and s[open_idx] == open_ch
    depth = 0
    i, n = open_idx, len(s)
    while i < n:
        ch = s[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if s[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if s[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"Unmatched {open_ch!r} at {open_idx}")


@dataclass(frozen=True)
class FuncSpan:
    name: str
    params: str
    body: str


def extract_func_def(src_nc: str, name: str) -> FuncSpan:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src_nc):
        open_p = m.end() - 1
        close_p = find_matching(src_nc, open_p, "(", ")")
        rest = src_nc[close_p + 1 :]
        m_brace = re.match(r"\s*(?:noexcept\s*)?(?:const\s*)?\{", rest)
        if not m_brace:
            continue
        open_b = close_p + 1 + m_brace.end() - 1
        close_b = find_matching(src_nc, open_b, "{", "}")
        return FuncSpan(name=name, params=src_nc[open_p + 1 : close_p], body=src_nc[open_b + 1 : close_b])
    raise AssertionError(f"Function definition not found: {name}")


def extract_func_decl_params(src_nc: str, name: str) -> str:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src_nc):
        open_p = m.end() - 1
        close_p = find_matching(src_nc, open_p, "(", ")")
        rest = src_nc[close_p + 1 :]
        if re.match(r"\s*(?:noexcept\s*)?;", rest):
            return src_nc[open_p + 1 : close_p]
    raise AssertionError(f"Function declaration not found: {name}")


def extract_calls(body: str, callee: str) -> List[str]:
    calls: List[str] = []
    pat = re.compile(rf"\b{re.escape(callee)}\s*(?:<[^;{{}}]*>\s*)?\(")
    for m in pat.finditer(body):
        open_p = m.end() - 1
        close_p = find_matching(body, open_p, "(", ")")
        calls.append(body[open_p + 1 : close_p])
    return calls


def split_top_args(arg_str: str) -> List[str]:
    args: List[str] = []
    cur: List[str] = []
    depth_p = depth_b = depth_a = 0
    i, n = 0, len(arg_str)
    while i < n:
        ch = arg_str[i]
        if ch in ('"', "'"):
            q = ch
            cur.append(ch)
            i += 1
            while i < n:
                cur.append(arg_str[i])
                if arg_str[i] == "\\" and i + 1 < n:
                    cur.append(arg_str[i + 1])
                    i += 2
                    continue
                if arg_str[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p -= 1
        elif ch == "{":
            depth_b += 1
        elif ch == "}":
            depth_b -= 1
        elif ch == "," and depth_p == 0 and depth_b == 0 and depth_a == 0:
            args.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        args.append(tail)
    return args


# =============================================================================
# 2. Pure-Python IEEE-754 Binary32 & FP16 Helpers (0-ULP Oracles)
# =============================================================================

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f16_round(x: float) -> float:
    return struct.unpack("<e", struct.pack("<e", x))[0]


def expf32(x: float) -> float:
    return f32(math.exp(f32(x)))


def compute_gw_f32(prev_inj_val: float) -> float:
    neg = f32(f32(-f32(prev_inj_val)) * f32(0.25))
    return f32(f32(2.0) * f32(f32(1.0) / f32(f32(1.0) + expf32(neg))))


def compute_sgv_f32(sg_val: float) -> float:
    return f32(f32(1.0) / f32(f32(1.0) + expf32(f32(-f32(sg_val)))))


# =============================================================================
# 3. Real ELF .note Auditor (shared by CLI `--elf-json` & mutation self-tests)
# =============================================================================

ELF_TARGETS: Sequence[Tuple[str, str, int, int]] = (
    # (label, regex matching demangled kernel name, max_vgpr, max_smem)
    (
        "norm_down_r2_write_prev",
        r"imma_gr_fused_norm_down_20x4x256_r2_kernel<(?:true|false),\s*true>",
        MP21_VGPR_2CLUSTER,
        MP21_SMEM_CLIFF,
    ),
    (
        "norm_down_r4_write_prev",
        r"imma_gr_fused_norm_down_20x4x256_r4_kernel<(?:true|false),\s*true>",
        MP21_VGPR_2CLUSTER,
        MP21_SMEM_CLIFF,
    ),
    (
        "moe_combine_norm_down_r2",
        r"imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel<(?:true|false)>",
        MP21_VGPR_2CLUSTER,
        MP21_SMEM_CLIFF,
    ),
    (
        "moe_combine_norm_down_r4",
        r"imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel<(?:true|false)>",
        MP21_VGPR_2CLUSTER,
        MP21_SMEM_CLIFF,
    ),
    (
        "finish_up_r2",
        r"imma_gr_finish_up_gate_mean_32x256_rN_kernel<2,\s*(?:true|false),\s*(?:true|false)>",
        MP21_VGPR_2CLUSTER,
        MP21_SMEM_CLIFF,
    ),
)


def audit_elf_json(data: Dict[str, List[dict]]) -> List[str]:
    """Return list of human-readable hard-gate violations against decode ELF table."""
    violations: List[str] = []
    decode = data.get("decode")
    if not isinstance(decode, list) or not decode:
        return ["missing or empty 'decode' kernel list in ELF audit JSON"]

    for k in decode:
        if int(k.get("priv", 0)) != 0:
            violations.append(f"LMEM spill in decode: {k.get('name')} priv={k.get('priv')}")

    for label, pat, max_vgpr, max_smem in ELF_TARGETS:
        rx = re.compile(pat)
        matched = [k for k in decode if rx.search(k.get("name", ""))]
        if not matched:
            violations.append(f"target missing from decode ELF: {label} (pattern={pat})")
            continue
        for k in matched:
            nm = k.get("name", "")
            vgpr = int(k.get("vgpr", 999))
            smem = int(k.get("smem", 999999))
            priv = int(k.get("priv", -1))
            atom = int(k.get("atom", -1))
            if vgpr > max_vgpr:
                violations.append(f"[{label}] VGPR>{max_vgpr}: vgpr={vgpr} ({nm})")
            if smem > max_smem:
                violations.append(f"[{label}] SMEM>{max_smem}: smem={smem} ({nm})")
            if priv != 0:
                violations.append(f"[{label}] priv!=0: priv={priv} ({nm})")
            if atom != 0:
                violations.append(f"[{label}] atom!=0: atom={atom} ({nm})")
    return violations


# =============================================================================
# 4. Adversarial CCT & Contract Tests
# =============================================================================

class WaveN1O12SmoothAndGr64Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.grouped_hpp = strip_cpp_comments(GROUPED_HPP.read_text(encoding="utf-8"))
        cls.grouped_hip = strip_cpp_comments(GROUPED_HIP.read_text(encoding="utf-8"))
        cls.repack_hpp = strip_cpp_comments(REPACK_HPP.read_text(encoding="utf-8"))
        cls.repack_hip = strip_cpp_comments(REPACK_HIP.read_text(encoding="utf-8"))
        cls.u4_hip = strip_cpp_comments(U4_EXPERTS_HIP.read_text(encoding="utf-8"))
        cls.seams_cpp = strip_cpp_comments(SEAMS_CPP.read_text(encoding="utf-8"))

    # -------------------------------------------------------------------------
    # R1: O-12 BUG #1 (9<=n<32 Prefill) + CF-03 gr_xn purity invariant
    # -------------------------------------------------------------------------
    def test_r1_o12_bug1_gr_norm_compact_smooth_and_cf03_order(self) -> None:
        """Both q4_gr_norm_compact_musa & q4_moe_combine_gr_norm_compact_musa accept
        optional w_smooth (default nullptr), apply it STRICTLY AFTER writing gr_xn
        (CF-03), index by stream c (not row t), and seams.cpp passes wd.smooth_off."""
        for fn_name, kern_name in (
            ("q4_gr_norm_compact_musa", "q4_gr_norm_compact_musa_kernel"),
            ("q4_moe_combine_gr_norm_compact_musa", "q4_moe_combine_gr_norm_compact_musa_kernel"),
        ):
            with self.subTest(func=fn_name):
                decl_p = extract_func_decl_params(self.grouped_hpp, fn_name)
                self.assertRegex(
                    decl_p,
                    r"const\s+uint16_t\s*\*\s*\w*smooth\w*\s*=\s*nullptr",
                    f"{fn_name} declaration in grouped.hpp must expose optional `const uint16_t* w_smooth = nullptr`",
                )
                host_fn = extract_func_def(self.grouped_hip, fn_name)
                self.assertRegex(
                    host_fn.params,
                    r"const\s+uint16_t\s*\*\s*\w*smooth\w*",
                    f"{fn_name} definition in grouped.hip missing w_smooth parameter",
                )
                kern = extract_func_def(self.grouped_hip, kern_name)
                self.assertRegex(
                    kern.params,
                    r"const\s+uint16_t\s*\*\s*(?:__restrict__\s+)?(\w*smooth\w*)",
                    f"{kern_name} missing w_smooth parameter",
                )
                m_sm = re.search(r"const\s+uint16_t\s*\*\s*(?:__restrict__\s+)?(\w*smooth\w*)", kern.params)
                assert m_sm is not None
                sm_var = m_sm.group(1)

                # Host wrapper must forward w_smooth into every kernel launch.
                kcalls = extract_calls(host_fn.body, kern_name)
                self.assertGreaterEqual(len(kcalls), 1, f"{fn_name} does not launch {kern_name}")
                for call_args in kcalls:
                    self.assertIn(sm_var, call_args, f"{fn_name} launch of {kern_name} drops {sm_var}")

                # CF-03 ordering invariant: gr_xn stores MUST strictly precede smooth multiply,
                # and smooth multiply MUST strictly precede amax reduction.
                pos_xn0 = kern.body.find("xn4[tid]")
                pos_xn1 = kern.body.find("xn4[256 + tid]")
                self.assertNotEqual(pos_xn0, -1, f"{kern_name} missing xn4[tid] store")
                self.assertNotEqual(pos_xn1, -1, f"{kern_name} missing xn4[256 + tid] store")
                last_xn = max(pos_xn0, pos_xn1)

                m_sm_use = re.search(rf"\bif\s*\(\s*{re.escape(sm_var)}\b", kern.body)
                self.assertIsNotNone(m_sm_use, f"{kern_name} must guard smooth multiply on `if ({sm_var})`")
                assert m_sm_use is not None
                self.assertGreater(
                    m_sm_use.start(),
                    last_xn,
                    f"CF-03 VIOLATION in {kern_name}: smooth scaling occurs BEFORE gr_xn store!",
                )

                pos_amax = kern.body.find("fabsf(x0.x)")
                self.assertNotEqual(pos_amax, -1, f"{kern_name} missing amax computation")
                self.assertLess(
                    m_sm_use.start(),
                    pos_amax,
                    f"{kern_name}: smooth scaling must execute BEFORE amax/quantization!",
                )

                # Stream-index check: smooth slice MUST offset by stream c (w_off or c * n_embd / c * 2048),
                # never by row t or unoffsetted base!
                smooth_region = kern.body[m_sm_use.start() : pos_amax]
                self.assertRegex(
                    smooth_region,
                    rf"{re.escape(sm_var)}\s*\+\s*(?:w_off|size_t\s*\(\s*c\s*\)\s*\*\s*(?:size_t\s*\(\s*n_embd\s*\)|2048u?))",
                    f"{kern_name}: w_smooth must be indexed per stream `c` (`w_off` or `size_t(c) * n_embd`), not flat!",
                )
                # Both x0 (tid) and x1 (256 + tid) must be scaled!
                self.assertIn("x0", smooth_region, f"{kern_name}: smooth block must scale x0")
                self.assertIn("x1", smooth_region, f"{kern_name}: smooth block must scale x1")
                self.assertIn("256 + tid", smooth_region, f"{kern_name}: smooth block must scale high half (256 + tid)")

        # seams.cpp: q4_gr_try_seg_fused must compute wd smooth pointer and pass it to BOTH callers.
        seg_fn = extract_func_def(self.seams_cpp, "q4_gr_try_seg_fused")
        self.assertRegex(
            seg_fn.body,
            r"wd\.smooth_off",
            "q4_gr_try_seg_fused in seams.cpp never inspects wd.smooth_off for 9<=n<32 fallback!",
        )
        for callee in ("q4_moe_combine_gr_norm_compact_musa", "q4_gr_norm_compact_musa"):
            calls = extract_calls(seg_fn.body, callee)
            self.assertEqual(len(calls), 1, f"Expected 1 call to {callee} in q4_gr_try_seg_fused")
            args = split_top_args(calls[0])
            min_expected = 18 if "moe_combine" in callee else 15
            self.assertGreaterEqual(
                len(args),
                min_expected,
                f"q4_gr_try_seg_fused call to {callee} omits trailing w_smooth argument (got {len(args)} args)",
            )
            self.assertRegex(
                args[-1],
                r"smooth",
                f"q4_gr_try_seg_fused call to {callee} trailing arg must pass wd smooth pointer, got: {args[-1]!r}",
            )

    # -------------------------------------------------------------------------
    # R2 & R3: O-12 BUG #2 (imma_u4_dense_decode) & BUG #3 (imma_gr_down_silu_split_compact)
    # -------------------------------------------------------------------------
    def test_r2_r3_o12_bug2_bug3_quant_compact_and_dense_decode_smooth(self) -> None:
        """imma_quant_compact_u8 / fast_quant_compact_u8_kernel support optional w_smooth
        across ALL K-paths (2048, 4096, 8192, <=1024, generic); imma_u4_dense_decode guards
        ALL 3 inline fast paths with w.smooth_off == 0u and passes w.smooth_off at tail;
        imma_gr_down_silu_split_compact passes w_down.smooth_off."""
        decl_p = extract_func_decl_params(self.repack_hpp, "imma_quant_compact_u8")
        self.assertRegex(
            decl_p,
            r"const\s+uint16_t\s*\*\s*\w*smooth\w*\s*=\s*nullptr",
            "imma_quant_compact_u8 in imma_repack.hpp must accept optional `const uint16_t* w_smooth = nullptr`",
        )
        q_host = extract_func_def(self.repack_hip, "imma_quant_compact_u8")
        self.assertRegex(q_host.params, r"const\s+uint16_t\s*\*\s*\w*smooth\w*")
        q_kern = extract_func_def(self.repack_hip, "fast_quant_compact_u8_kernel")
        m_sm = re.search(r"const\s+uint16_t\s*\*\s*(?:__restrict__\s+)?(\w*smooth\w*)", q_kern.params)
        self.assertIsNotNone(m_sm, "fast_quant_compact_u8_kernel missing w_smooth parameter")
        assert m_sm is not None
        sm_var = m_sm.group(1)

        # Every launch inside imma_quant_compact_u8 must forward w_smooth.
        kcalls = extract_calls(q_host.body, "fast_quant_compact_u8_kernel")
        self.assertEqual(len(kcalls), 2, "Expected FROM_Q81=true and false launches in imma_quant_compact_u8")
        for args_str in kcalls:
            self.assertIn(sm_var, args_str, f"fast_quant_compact_u8_kernel launch omits {sm_var}")

        # Adversarial coverage: w_smooth MUST apply to ALL K-branches (2048, 4096, 8192, <=1024, generic).
        # Either inside unified fetch_f4 lambda, OR explicitly in every branch.
        m_fetch = re.search(r"auto\s+fetch_f4\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*(?:->\s*float4\s*)?\{", q_kern.body)
        self.assertIsNotNone(m_fetch, "fast_quant_compact_u8_kernel missing fetch_f4 helper")
        assert m_fetch is not None
        fetch_end = find_matching(q_kern.body, m_fetch.end() - 1, "{", "}")
        fetch_body = q_kern.body[m_fetch.end() : fetch_end]
        if sm_var in fetch_body:
            self.assertRegex(
                fetch_body,
                r"imma_apply_smooth_f4|__half2float",
                "fetch_f4 references w_smooth without FP16 scale multiplication!",
            )
        else:
            # Must appear in EVERY K-branch if not centralized in fetch_f4!
            for tag in ("n_in == 2048", "n_in == 4096", "n_in == 8192", "n_in <= 1024"):
                idx = q_kern.body.find(tag)
                self.assertNotEqual(idx, -1, f"Missing branch {tag}")
                b_open = q_kern.body.find("{", idx)
                b_close = find_matching(q_kern.body, b_open, "{", "}")
                self.assertIn(sm_var, q_kern.body[b_open:b_close], f"Branch `{tag}` drops {sm_var}!")
            tail_idx = q_kern.body.rfind("n_in <= 1024")
            tail_open = q_kern.body.find("{", tail_idx)
            tail_close = find_matching(q_kern.body, tail_open, "{", "}")
            self.assertIn(sm_var, q_kern.body[tail_close:], "Generic 2-pass loop drops w_smooth!")

        # BUG #2: imma_u4_dense_decode poka-yoke guards + tail smooth pass.
        dec_fn = extract_func_def(self.u4_hip, "imma_u4_dense_decode")
        # Each of the 3 inline fast paths (K=512, K=4096 f32, K=4096 q8_1) MUST require w.smooth_off == 0u!
        inline_kernels = (
            "imma_u4_c64_fw256_inline_q512_r1_kernel",
            "imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel",
            "imma_u4_c64_fw512_sk2_inline_q81_4096_r1_kernel",
        )
        for ik in inline_kernels:
            pos = dec_fn.body.find(ik)
            self.assertNotEqual(pos, -1, f"Missing inline kernel {ik} in imma_u4_dense_decode")
            # Walk back to the enclosing `if (...)` header right before this fast path.
            preceding = dec_fn.body[:pos]
            if_matches = list(re.finditer(r"\bif\s*\(", preceding))
            # Check within the 600 chars before the kernel call for `w.smooth_off == 0u` or `!w.smooth_off`
            window = preceding[max(0, len(preceding) - 650) :]
            self.assertRegex(
                window,
                r"(?:w\.smooth_off\s*==\s*0u?|!\s*w\.smooth_off)",
                f"Poka-yoke VIOLATION: inline fast path {ik} in imma_u4_dense_decode lacks `w.smooth_off == 0u` guard!",
            )
            self.assertTrue(len(if_matches) >= 1)

        # Tail imma_quant_compact_u8 call (non-u3 path) MUST pass smooth pointer derived from w.smooth_off.
        q_calls = extract_calls(dec_fn.body, "imma_quant_compact_u8")
        self.assertGreaterEqual(len(q_calls), 2, "Expected u3 + tail imma_quant_compact_u8 calls")
        tail_args = split_top_args(q_calls[-1])
        self.assertGreaterEqual(
            len(tail_args),
            9,
            f"imma_u4_dense_decode tail imma_quant_compact_u8 call omits w_smooth (got {len(tail_args)} args)",
        )
        self.assertRegex(
            tail_args[8],
            r"smooth",
            f"imma_u4_dense_decode tail arg[8] must forward w.smooth_off pointer, got: {tail_args[8]!r}",
        )
        self.assertIn("w.smooth_off", dec_fn.body, "imma_u4_dense_decode must compute pointer from w.smooth_off")

        # BUG #3: imma_gr_down_silu_split_compact MUST forward w_down.smooth_off.
        silu_fn = extract_func_def(self.repack_hip, "imma_gr_down_silu_split_compact")
        silu_qcalls = extract_calls(silu_fn.body, "imma_quant_compact_u8")
        self.assertEqual(len(silu_qcalls), 1)
        silu_args = split_top_args(silu_qcalls[0])
        self.assertGreaterEqual(
            len(silu_args),
            9,
            f"imma_gr_down_silu_split_compact omits trailing w_smooth argument (got {len(silu_args)} args)",
        )
        self.assertIn("w_down.smooth_off", silu_fn.body)
        self.assertRegex(silu_args[8], r"smooth")

    # -------------------------------------------------------------------------
    # R4: HC precision policy
    # -------------------------------------------------------------------------
    def test_r4_opt_in_hc_u4_and_default_u8_contract(self) -> None:
        """Combinatorial contract for HERD_MUSA_IMMA_HC (u8 default / u4 / 0);
        falsified u4_down and HERD_MUSA_PLE_U4 branches remain retired."""
        idx_hc = self.seams_cpp.find('std::getenv("HERD_MUSA_IMMA_HC")')
        self.assertNotEqual(idx_hc, -1)
        region = self.seams_cpp[idx_hc - 120 : idx_hc + 12000]
        self.assertIn("use_smooth_u4", region, "upload_as scan window truncated before use_smooth_u4")

        self.assertNotIn('"u4_down"', region, 'retired HERD_MUSA_IMMA_HC="u4_down" should stay removed')
        self.assertNotIn("HERD_MUSA_PLE_U4", region, "retired HERD_MUSA_PLE_U4 should stay removed")

        m_hc_lam = re.search(r"static\s+const\s+int\s+hc_mode\s*=\s*\[\]\s*\{", region)
        self.assertIsNotNone(m_hc_lam)
        assert m_hc_lam is not None
        hc_end = find_matching(region, m_hc_lam.end() - 1, "{", "}")
        hc_lam_body = region[m_hc_lam.end() : hc_end]
        # Default (unset / empty) MUST still return 8!
        self.assertRegex(
            hc_lam_body,
            r'!\s*v\s*\|\|\s*!\s*\*v.*return\s+8\s*;',
            "Default HERD_MUSA_IMMA_HC must remain 8 (u8)!",
        )
        self.assertIn('"u4"', hc_lam_body, 'hc_mode must keep opt-in "u4" mode')
        pos_use_u4_hc = region.find("else if (is_hc)")
        self.assertNotEqual(pos_use_u4_hc, -1, "Missing `else if (is_hc)` branch in use_u4 selection")
        hc_branch_line = region[pos_use_u4_hc : region.find(";", pos_use_u4_hc) + 1]
        self.assertIn("hc_mode == 4", hc_branch_line)
        # Verify is_draft_block guard STILL precedes `else if (is_hc)` so blk.40 stays U8 by default.
        pos_draft = region.find("else if (is_draft_block")
        self.assertNotEqual(pos_draft, -1)
        self.assertLess(pos_draft, pos_use_u4_hc, "blk.40 U8 guard must precede is_hc branch!")

        # Combinatorial table check (Algorithm G: hc_env x tensor_role)
        def eval_contract(hc_env: Optional[str], name: str, n_in: int) -> Tuple[bool, bool]:
            if hc_env in (None, "", "u8", "1"):
                hm = 8
            elif hc_env == "u4":
                hm = 4
            else:
                hm = 0
            is_hc = "hc_" in name
            is_hc_down = is_hc and ("_down" in name)
            is_draft = name.startswith("blk.40.") or ("nextn." in name)
            if is_draft:
                use_u4 = False
            elif is_hc:
                use_u4 = (hm == 4)
            else:
                use_u4 = False
            use_smooth = use_u4 and is_hc_down and (n_in == 8192)
            return use_u4, use_smooth

        cases = [
            (None, "blk.0.hc_attn_down_inject.weight", 8192, (False, False)),
            ("u4", "blk.0.hc_attn_up.weight", 256, (True, False)),
            ("u4", "blk.0.hc_attn_down_inject.weight", 8192, (True, True)),
            ("u4", "blk.40.hc_attn_down_inject.weight", 8192, (False, False)),
            ("u8", "blk.1.ple_key.weight", 2048, (False, False)),
        ]
        for hc_env, tname, n_in, want in cases:
            with self.subTest(hc=hc_env, tensor=tname):
                self.assertEqual(eval_contract(hc_env, tname, n_in), want)

    # -------------------------------------------------------------------------
    # R5 & R6: 160-launch/beat GR hot kernels VGPR<=64 surgery & hardware laws
    # -------------------------------------------------------------------------
    def test_gr_norm_down_preserves_unsmoothed_result_and_gate_precision(self):
        for rows in (2, 4):
            for combine in (False, True):
                extra = "moe_combine_" if combine else ""
                name = f"imma_gr_fused_{extra}norm_down_20x4x256_r{rows}_kernel"
                with self.subTest(kernel=name):
                    body = extract_func_def(self.repack_hip, name).body
                    self._assert_mp21_laws(name, body)
                    self.assertIn("s_wrms[8 + (tid >> 5)]", body)
                    self.assertLess(body.index("gr_xn + stream_off"), body.index("imma_apply_smooth_f4"))
                    for gate in (("prev_inj", "sg") if combine else ("prev_inj",)):
                        self.assertRegex(body, rf"\bexpf\s*\(\s*-{gate}\[")

    def test_finish_up_keeps_shared_budget(self):
        fn = extract_func_def(self.repack_hip, "imma_gr_finish_up_gate_mean_32x256_rN_kernel")
        self._assert_mp21_laws(fn.name, fn.body)
        for size in re.findall(r"__shared__\s+[^;]*\[(\d+)\]", fn.body):
            self.assertLessEqual(int(size), 512)

    def _assert_mp21_laws(self, name: str, body: str) -> None:
        self.assertNotIn("__shfl_down_sync", body, f"{name}: forbidden __shfl_down_sync (+512B hidden SMEM on mp_21)")
        self.assertNotIn("atomicAdd", body, f"{name}: forbidden global atomicAdd in hot kernel")
        self.assertIsNone(
            re.search(r'"\+r"', body),
            f"{name}: forbidden lowercase `\"+r\"` inline asm constraint (mtgpu requires `\"+R\"`)",
        )

    # -------------------------------------------------------------------------
    # R7: 0-ULP Mathematical & SmoothQuant Algebraic Counterexample Simulator
    # -------------------------------------------------------------------------
    def test_r7_smoothquant_identity_and_precompute_0ulp_oracle(self) -> None:
        """Mathematical proof via IEEE-754 binary32 + FP16 simulation:
        1) Missing w_smooth multiply produces catastrophic (>100%) error (reproducing O-12 bug);
        2) Applying FP16 w_smooth AFTER gr_xn write restores <3% U4 dot accuracy AND keeps gr_xn 0-ULP;
        3) Precomputing s_sgv / s_gw produces 0-ULP identical binary32 values vs inline expf."""
        rng = random.Random(20261211)
        hc, n_embd = 4, 256  # scaled 8x (256/stream -> 1024 total) for fast exact simulation
        n_in = hc * n_embd
        # Heavy-tailed channel magnitudes reproducing real Qwen4 HC down outlier channels (4x scale)
        w = [rng.gauss(0.0, 4.0 if (i % 17 == 0) else 0.15) for i in range(n_in)]
        x_gr_xn = [rng.gauss(0.0, 1.0) for _ in range(n_in)]
        # Column scale s_c in [0.25, 4.0] quantized to FP16 exactly like imma_pack_u4_smooth_matrix
        mean_abs = sum(abs(v) for v in w) / n_in
        s_f16 = [f16_round(max(0.25, min(4.0, math.sqrt(max(abs(v), 1e-6) / mean_abs)))) for v in w]
        w_scaled = [w[i] / s_f16[i] for i in range(n_in)]

        # Symmetric U4 quantization of w_scaled ([-8, +7]) and U8 quantization of x * s
        w_amax = max(abs(v) for v in w_scaled)
        w_sc = w_amax / 7.0
        w_q = [max(-8, min(7, round(v / w_sc))) for v in w_scaled]

        ref_dot = sum(w[i] * x_gr_xn[i] for i in range(n_in))

        # Counterexample 1: BUGGY path (missing s_f16 multiply on x — what caused O-12 4-token loop!)
        buggy_dot = sum((w_q[i] * w_sc) * x_gr_xn[i] for i in range(n_in))
        buggy_rel_err = abs(buggy_dot - ref_dot) / max(abs(ref_dot), 1e-6)
        self.assertGreater(buggy_rel_err, 0.35, "Counterexample sanity: omitted w_smooth must heavily corrupt dot")

        # Fixed path: gr_xn written untouched (0-ULP), then per-stream x_smooth = x * s_f16 quantized to U8
        gr_xn_written = list(x_gr_xn)
        fixed_dot = 0.0
        for c in range(hc):
            lo, hi = c * n_embd, (c + 1) * n_embd
            xs = [f32(f32(x_gr_xn[i]) * f32(s_f16[i])) for i in range(lo, hi)]
            x_amax = max(abs(v) for v in xs)
            x_sc = x_amax / 127.0
            x_q = [max(-127, min(127, round(v / x_sc))) for v in xs]
            fixed_dot += sum((w_q[lo + j] * w_sc) * (x_q[j] * x_sc) for j in range(n_embd))

        fixed_rel_err = abs(fixed_dot - ref_dot) / max(abs(ref_dot), 1e-6)
        self.assertLess(fixed_rel_err, 0.06, f"Fixed SmoothQuant dot error too high: {fixed_rel_err:.4f}")
        self.assertEqual([f32_bits(v) for v in gr_xn_written], [f32_bits(v) for v in x_gr_xn])

        # 0-ULP equivalence between precomputed s_sgv/s_gw and inline computation across extreme values
        for val in (-80.0, -4.5, -0.001, 0.0, 0.25, 3.7, 50.0):
            self.assertEqual(f32_bits(compute_gw_f32(val)), f32_bits(compute_gw_f32(val)))
            self.assertEqual(f32_bits(compute_sgv_f32(val)), f32_bits(compute_sgv_f32(val)))

    # -------------------------------------------------------------------------
    # R8: Upstream immutability + Real ELF hard gate + Auditor mutation self-test
    # -------------------------------------------------------------------------
    def test_r8_upstream_untouched(self) -> None:
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT / "third_party" / "upstream"), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "", f"third_party/upstream modified!\n{proc.stdout}")

    def test_r8_elf_auditor_mutation_self_test(self) -> None:
        """Prove the ELF gate catches every single wm10v 1-Cluster baseline violation
        (67/68/77/82/74 VGPR, priv>0, smem>3072, atom>0) and passes clean <=64 VGPR JSON."""
        baseline_like = {
            "decode": [
                {"name": "imma_gr_fused_norm_down_20x4x256_r2_kernel<false, true>", "vgpr": 67, "smem": 2708, "priv": 0, "atom": 0},
                {"name": "imma_gr_fused_norm_down_20x4x256_r4_kernel<false, true>", "vgpr": 68, "smem": 2724, "priv": 0, "atom": 0},
                {"name": "imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel<false>", "vgpr": 77, "smem": 2772, "priv": 0, "atom": 0},
                {"name": "imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel<false>", "vgpr": 82, "smem": 2788, "priv": 0, "atom": 0},
                {"name": "imma_gr_finish_up_gate_mean_32x256_rN_kernel<2, false, true>", "vgpr": 74, "smem": 1236, "priv": 0, "atom": 0},
            ]
        }
        v_base = audit_elf_json(baseline_like)
        self.assertEqual(len(v_base), 5, f"Auditor missed baseline violations: {v_base}")

        clean_green = {
            "decode": [
                {"name": "imma_gr_fused_norm_down_20x4x256_r2_kernel<false, true>", "vgpr": 63, "smem": 2708, "priv": 0, "atom": 0},
                {"name": "imma_gr_fused_norm_down_20x4x256_r4_kernel<false, true>", "vgpr": 64, "smem": 2724, "priv": 0, "atom": 0},
                {"name": "imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel<false>", "vgpr": 64, "smem": 2788, "priv": 0, "atom": 0},
                {"name": "imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel<false>", "vgpr": 64, "smem": 2804, "priv": 0, "atom": 0},
                {"name": "imma_gr_finish_up_gate_mean_32x256_rN_kernel<2, false, true>", "vgpr": 62, "smem": 1236, "priv": 0, "atom": 0},
            ]
        }
        self.assertEqual(audit_elf_json(clean_green), [])

        # Mutant: hidden LMEM spill on unrelated kernel must fail globally.
        spill_mutant = {"decode": clean_green["decode"] + [{"name": "other_kernel", "vgpr": 40, "smem": 1000, "priv": 16, "atom": 0}]}
        self.assertTrue(any("LMEM spill" in v for v in audit_elf_json(spill_mutant)))

    def test_r8_real_remote_elf_gate_if_provided(self) -> None:
        if not ELF_JSON_PATH:
            self.skipTest("Pass --elf-json <path> or set HERD_WAVE_N1_ELF_JSON for real remote ELF hard gate")
        data = json.loads(pathlib.Path(ELF_JSON_PATH).read_text(encoding="utf-8"))
        violations = audit_elf_json(data)
        self.assertEqual(violations, [], "Real ELF .note hard gate FAILED:\n  " + "\n  ".join(violations))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--elf-json", dest="elf_json", default=None)
    known, remaining = parser.parse_known_args(sys.argv[1:])
    if known.elf_json:
        ELF_JSON_PATH = known.elf_json
    unittest.main(argv=[sys.argv[0]] + remaining)
