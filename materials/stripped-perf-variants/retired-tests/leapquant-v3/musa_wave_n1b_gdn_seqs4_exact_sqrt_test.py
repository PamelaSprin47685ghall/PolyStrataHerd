#!/usr/bin/env python3
"""
Wave N1-B Adversarial QA Suite:
  GDN SEQS4 INLINE_L2_QK EXACT_SQRT 0-ULP Alignment & Single-Stream Isolation

Ordered requirement list (N = 6):
  R1_BODY_TEMPLATE_PARAM         : leap_q4_gdn_raw_fp16_head32_512_musa_body declares a 3rd template
                                   parameter `bool EXACT_SQRT = false` (default false preserves 2-arg callers).
  R2_EXACT_SQRT_IEEE_DIV         : Bitwise division and reduction order are executed in the N6 host test.
  R3_DEFAULT_FALSE_RSQRT         : The N6 host test also executes the non-exact normalization path.
  R4_SEQS4_WIRES_EXACT_SQRT      : leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel passes EXACT_SQRT=true when
                                   INLINE_L2_QK=true (i.e. `<INLINE_L2_QK, WRITE_Q8, INLINE_L2_QK>` or `true`),
                                   while seqs8_musa_kernel stays EXACT_SQRT=false and step_seqs dispatch still
                                   launches seqs4_musa_kernel<{true,false}, true>.
  R5_SINGLE_STREAM_UNTOUCHED     : Single-stream g1/b2 kernel `leap_q4_gdn_raw_fp16_head32_512_musa_kernel`
                                   keeps `qk_val * rsqrtf(ss + eps)` in its INLINE_L2_QK branch so g1/b2
                                   remains 0-ULP bit-exact against golden R0_nodraft_sp22.
  R6_MP21_HYGIENE_AND_UPSTREAM   : Zero `__shfl_down_sync`, zero `"+r"` asm constraints, zero new local stack
                                   arrays / `atomicAdd` in musa_body/seqs4, and `third_party/upstream` is clean.

Algorithm G coordinate axes exercised via Constrained Combinatorial Testing (table-driven):
  Axis A (Kernel family)    : {musa_body, seqs4_kernel, seqs8_kernel, single_stream_kernel, conv_seqs4_ref}
  Axis B (INLINE_L2_QK)     : {false, true}
  Axis C (EXACT_SQRT)       : {false, true}
  Axis D (Branch / Vector)  : {Q (tid < kHeadDim), K (tid < 2*kHeadDim)}
  Axis E (Verification env) : {static_source_contract, f32_ulp_counterexample, optional_elf_json}

Usage:
  python3 features/leapquant-v3/tests/musa_wave_n1b_gdn_seqs4_exact_sqrt_test.py
  python3 features/leapquant-v3/tests/musa_wave_n1b_gdn_seqs4_exact_sqrt_test.py --elf-json <path>
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import struct
import subprocess
import sys
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
GDN_LEAP_PATH = REPO_ROOT / "features" / "leapquant-v3" / "src" / "gdn_leap.hip"
UPSTREAM_DIR = REPO_ROOT / "third_party" / "upstream"
ELF_JSON_ARG: Optional[str] = None


# ---------------------------------------------------------------------------
# Comment/string-safe C++ block extraction helpers
# ---------------------------------------------------------------------------

def strip_cpp_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            out.append("  ")
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
        elif c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n and src[i] != q:
                if src[i] == "\\" and i + 1 < n:
                    out.append(src[i : i + 2])
                    i += 2
                else:
                    out.append(src[i])
                    i += 1
            if i < n:
                out.append(src[i])
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def extract_brace_block(src: str, open_brace_pos: int) -> str:
    assert src[open_brace_pos] == "{"
    depth = 0
    for idx in range(open_brace_pos, len(src)):
        ch = src[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[open_brace_pos : idx + 1]
    raise AssertionError(f"Unmatched '{{' at offset {open_brace_pos}")


def extract_function(src: str, anchor_regex: str) -> Tuple[str, str]:
    """Return (header_including_template, body_braces) for the first function matching anchor_regex."""
    m = re.search(anchor_regex, src, re.DOTALL)
    if not m:
        raise AssertionError(f"Function anchor not found: {anchor_regex}")
    brace_pos = src.find("{", m.end() - 1)
    if brace_pos == -1:
        raise AssertionError(f"Opening '{{' not found after {anchor_regex}")
    header = src[m.start() : brace_pos]
    body = extract_brace_block(src, brace_pos)
    return header, body


def extract_if_else_branches(code: str, cond_regex: str) -> Tuple[str, Optional[str]]:
    """Extract (then_block, else_block_or_None) for an `if constexpr (...) { ... } else { ... }`."""
    m = re.search(cond_regex, code)
    if not m:
        raise AssertionError(f"Condition not found: {cond_regex}")
    then_open = code.find("{", m.end())
    if then_open == -1:
        raise AssertionError(f"Missing '{{' after condition: {cond_regex}")
    then_blk = extract_brace_block(code, then_open)
    rest_pos = then_open + len(then_blk)
    else_m = re.match(r"\s*else\s*\{", code[rest_pos:])
    if not else_m:
        return then_blk, None
    else_open = rest_pos + else_m.end() - 1
    else_blk = extract_brace_block(code, else_open)
    return then_blk, else_blk


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


# ---------------------------------------------------------------------------
# Parsed source snapshot (single read, shared across table-driven checks)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ParsedGdn:
    clean: str
    body_hdr: str
    body_code: str
    seqs4_hdr: str
    seqs4_code: str
    seqs8_hdr: str
    seqs8_code: str
    single_hdr: str
    single_code: str
    conv_seqs4_code: str


def load_parsed_gdn() -> ParsedGdn:
    raw = GDN_LEAP_PATH.read_text(encoding="utf-8")
    clean = strip_cpp_comments(raw)

    body_hdr, body_code = extract_function(
        clean,
        r"template\s*<[^>]+>\s*__device__\s+__forceinline__\s+void\s+"
        r"leap_q4_gdn_raw_fp16_head32_512_musa_body\s*\(",
    )
    seqs4_hdr, seqs4_code = extract_function(
        clean,
        r"template\s*<[^>]+>\s*__global__\s+void\s+__launch_bounds__\s*\(\s*512(?:\s*,\s*2)?\s*\)\s*"
        r"leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel\s*\(",
    )
    seqs8_hdr, seqs8_code = extract_function(
        clean,
        r"template\s*<[^>]+>\s*__global__\s+void\s+__launch_bounds__\s*\(\s*512(?:\s*,\s*2)?\s*\)\s*"
        r"leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel\s*\(",
    )
    single_hdr, single_code = extract_function(
        clean,
        r"template\s*<[^>]+>\s*__global__\s+void\s+__launch_bounds__\s*\(\s*512(?:\s*,\s*2)?\s*\)\s*"
        r"leap_q4_gdn_raw_fp16_head32_512_musa_kernel\s*\(",
    )
    _, conv_seqs4_code = extract_function(
        clean,
        r"leap_q4_conv_norm_gates_seq_body\s*\(",
    )
    _, conv_seqs4_wrapper = extract_function(
        clean,
        r"leap_q4_conv_norm_gates_seqs4_kernel\s*\(",
    )
    assert "leap_q4_conv_norm_gates_seq_body" in conv_seqs4_wrapper, (
        "Reference oracle wrapper drift: seqs4_kernel no longer calls leap_q4_conv_norm_gates_seq_body"
    )
    return ParsedGdn(
        clean=clean,
        body_hdr=body_hdr,
        body_code=body_code,
        seqs4_hdr=seqs4_hdr,
        seqs4_code=seqs4_code,
        seqs8_hdr=seqs8_hdr,
        seqs8_code=seqs8_code,
        single_hdr=single_hdr,
        single_code=single_code,
        conv_seqs4_code=conv_seqs4_code,
    )


# ---------------------------------------------------------------------------
# Compact signature extractors for table-driven CCT evaluation
# ---------------------------------------------------------------------------

def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def has_exact_inv_sqrt_128_const(code: str) -> bool:
    """Verify `kInvSqrtHeadDim` is guarded by `kHeadDim == 128` and equals bit-exact 1.0f/sqrtf(128.0f)."""
    if not re.search(r"static_assert\s*\(\s*kHeadDim\s*==\s*128\b", code):
        return False
    m = re.search(
        r"constexpr\s+float\s+kInvSqrtHeadDim\s*=\s*([^;]+);",
        code,
    )
    if not m:
        return False
    rhs = norm_ws(m.group(1))
    if re.fullmatch(r"1\.0f\s*/\s*sqrtf\s*\(\s*float\s*\(\s*kHeadDim\s*\)\s*\)", rhs):
        return True
    lit_m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)f?", rhs)
    if not lit_m:
        return False
    expected_bits = f32_bits(f32(1.0 / f32(math.sqrt(128.0))))
    return f32_bits(f32(float(lit_m.group(1)))) == expected_bits


def classify_qk_formula(block: str, inv_sqrt_const_ok: bool = False) -> Tuple[str, str]:
    """Classify (Q_mode, K_mode) inside a Q/K normalization block.
    Modes:
      'ieee_div_exact' : qk_val / (sqrtf(ss + eps) | denom) * (1.0f / sqrtf(float(kHeadDim)) | verified kInvSqrtHeadDim) [Q]
                         qk_val / (sqrtf(ss + eps) | denom)                                                               [K]
      'rsqrt_mul'      : qk_val * rsqrtf(ss + eps) * (1.0f / sqrtf(float(kHeadDim)) | verified kInvSqrtHeadDim)          [Q]
                         qk_val * rsqrtf(ss + eps)                                                                        [K]
      'other'          : anything else (folded divisor, 1/sqrtf mul, wrong expr)
    """
    b = norm_ws(block)
    q_m = re.search(r"s_q\s*\[\s*tid\s*\]\s*=\s*([^;]+);", b)
    k_m = re.search(r"s_k\s*\[\s*tid\s*-\s*kHeadDim\s*\]\s*=\s*([^;]+);", b)
    q_expr = norm_ws(q_m.group(1)) if q_m else ""
    k_expr = norm_ws(k_m.group(1)) if k_m else ""
    scale_pat = (
        r"(?:\(\s*1\.0f\s*/\s*sqrtf\s*\(\s*float\s*\(\s*kHeadDim\s*\)\s*\)\s*\)|kInvSqrtHeadDim)"
        if inv_sqrt_const_ok
        else r"\(\s*1\.0f\s*/\s*sqrtf\s*\(\s*float\s*\(\s*kHeadDim\s*\)\s*\)\s*\)"
    )

    def cls_q(e: str) -> str:
        if re.fullmatch(
            rf"(?:\(\s*qk_val\s*/\s*(?:sqrtf\s*\(\s*ss\s*\+\s*eps\s*\)|denom)\s*\)|qk_val\s*/\s*(?:sqrtf\s*\(\s*ss\s*\+\s*eps\s*\)|denom))\s*\*\s*{scale_pat}",
            e,
        ):
            return "ieee_div_exact"
        if re.fullmatch(
            rf"qk_val\s*\*\s*rsqrtf\s*\(\s*ss\s*\+\s*eps\s*\)\s*\*\s*{scale_pat}",
            e,
        ):
            return "rsqrt_mul"
        return f"other({e})"

    def cls_k(e: str) -> str:
        if re.fullmatch(r"qk_val\s*/\s*(?:sqrtf\s*\(\s*ss\s*\+\s*eps\s*\)|denom)", e):
            return "ieee_div_exact"
        if re.fullmatch(r"qk_val\s*\*\s*rsqrtf\s*\(\s*ss\s*\+\s*eps\s*\)", e):
            return "rsqrt_mul"
        return f"other({e})"

    return cls_q(q_expr), cls_k(k_expr)


def parse_body_call_args(kernel_code: str) -> List[str]:
    m = re.search(r"leap_q4_gdn_raw_fp16_head32_512_musa_body\s*<([^>]+)>\s*\(", kernel_code)
    if not m:
        raise AssertionError("No musa_body<...> call found in kernel")
    return [tok.strip() for tok in m.group(1).split(",")]


# ---------------------------------------------------------------------------
# Table-driven Constrained Combinatorial Test Suite
# ---------------------------------------------------------------------------

class WaveN1bGdnSeqs4ExactSqrtTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gdn = load_parsed_gdn()

    def test_cct_matrix_source_contracts(self) -> None:
        """
        CCT table covering physically meaningful subsets of {R1..R5} across
        Algorithm G coordinates (KernelFamily x INLINE_L2_QK x EXACT_SQRT x Vector).
        """
        g = self.gdn

        # Reference oracle: conv_seqs4_kernel MUST still use IEEE division (guards oracle drift).
        conv_norm = norm_ws(g.conv_seqs4_code)
        self.assertRegex(
            conv_norm,
            r"act\s*/\s*sqrtf\s*\(\s*sq\s*\+\s*norm_eps\s*\)\s*\*\s*\(\s*1\.0f\s*/\s*sqrtf\s*\(\s*float\s*\(\s*kHeadDim\s*\)\s*\)\s*\)",
            "Reference oracle drift: leap_q4_conv_norm_gates_seqs4_kernel Q formula changed",
        )
        self.assertRegex(
            conv_norm,
            r"qkv_tmp\s*\[[^\]]+\]\s*=\s*act\s*/\s*sqrtf\s*\(\s*sq\s*\+\s*norm_eps\s*\)\s*;",
            "Reference oracle drift: leap_q4_conv_norm_gates_seqs4_kernel K formula changed",
        )

        # R1: Check musa_body template header has 3rd param `bool EXACT_SQRT = false`
        # (and optional 4th param `int FIXED_ROWS = 0` added for single-stream delegation).
        tpl_m = re.search(r"template\s*<([^>]+)>", g.body_hdr)
        self.assertIsNotNone(tpl_m, "R1: musa_body missing template<...>")
        tpl_params = [norm_ws(p) for p in tpl_m.group(1).split(",")]
        self.assertIn(
            len(tpl_params),
            (3, 4),
            f"R1: expected 3 or 4 template params on musa_body (INLINE_L2_QK, WRITE_Q8, EXACT_SQRT=false[, FIXED_ROWS=0]), got {tpl_params}",
        )
        self.assertRegex(
            tpl_params[2],
            r"^bool\s+([A-Za-z_]\w*)\s*=\s*false$",
            f"R1: 3rd template param must default to false to protect 2-arg callers; got '{tpl_params[2]}'",
        )
        if len(tpl_params) == 4:
            self.assertRegex(
                tpl_params[3],
                r"^int\s+FIXED_ROWS\s*=\s*0$",
                f"R1: 4th template param must be `int FIXED_ROWS = 0` to protect 2/3-arg callers; got '{tpl_params[3]}'",
            )

        # Single-stream kernel delegates to musa_body<INLINE_L2_QK, WRITE_Q8, false, FIXED_ROWS>,
        # keeping EXACT_SQRT=false so g1/b2 stays on the rsqrt_mul branch.
        single_args = parse_body_call_args(g.single_code)
        body_inline_then, _ = extract_if_else_branches(
            g.body_code, r"if\s+constexpr\s*\(\s*INLINE_L2_QK\s*\)"
        )
        # Extract the post-barrier Q/K normalization blocks via brace-balanced parsing
        # (handles nested `if constexpr (EXACT_SQRT) { ... } else { ... }` inside each branch).
        q_blk = None
        k_blk = None
        for m in re.finditer(r"\bif\s*\(\s*tid\s*<\s*kHeadDim\s*\)\s*\{", body_inline_then):
            cand_q = extract_brace_block(body_inline_then, m.end() - 1)
            if "s_warp[0]" not in cand_q:
                continue
            rest_pos = (m.end() - 1) + len(cand_q)
            km = re.match(r"\s*else\s+if\s*\(\s*tid\s*<\s*2\s*\*\s*kHeadDim\s*\)\s*\{", body_inline_then[rest_pos:])
            if km:
                cand_k = extract_brace_block(body_inline_then, rest_pos + km.end() - 1)
                if "s_warp[4]" in cand_k:
                    q_blk, k_blk = cand_q, cand_k
                    break
        self.assertIsNotNone(q_blk, "R5: missing post-barrier Q normalization block (with s_warp[0]) in musa_body")
        self.assertIsNotNone(k_blk, "R5: missing post-barrier K normalization block (with s_warp[4]) in musa_body")
        inv_const_ok = has_exact_inv_sqrt_128_const(body_inline_then)
        q_exact_then, q_rsqrt_else = extract_if_else_branches(q_blk, r"if\s+constexpr\s*\(\s*EXACT_SQRT\s*\)")
        k_exact_then, k_rsqrt_else = extract_if_else_branches(k_blk, r"if\s+constexpr\s*\(\s*EXACT_SQRT\s*\)")
        self.assertIsNotNone(q_rsqrt_else, "R5: musa_body missing EXACT_SQRT==false Q rsqrt branch")
        self.assertIsNotNone(k_rsqrt_else, "R5: musa_body missing EXACT_SQRT==false K rsqrt branch")
        exact_qk_sig = classify_qk_formula(q_exact_then + "\n" + k_exact_then, inv_sqrt_const_ok=inv_const_ok)
        self.assertEqual(
            exact_qk_sig,
            ("ieee_div_exact", "ieee_div_exact"),
            f"R2: EXACT_SQRT==true branch must use IEEE division with exact Q scale, got {exact_qk_sig!r}",
        )
        single_qk_sig = classify_qk_formula(q_rsqrt_else + "\n" + k_rsqrt_else, inv_sqrt_const_ok=inv_const_ok)

        # Call-site wiring for seqs4 & seqs8
        seqs4_args = parse_body_call_args(g.seqs4_code)
        seqs8_args = parse_body_call_args(g.seqs8_code)

        def eval_wiring(args: List[str], inline_val: bool) -> bool:
            if len(args) < 3:
                return False
            a2 = args[2]
            if a2 == "true":
                return True
            if a2 == "false":
                return False
            if a2 == "INLINE_L2_QK":
                return inline_val
            raise AssertionError(f"R4: unexpected 3rd template arg to musa_body: {a2!r}")

        # Table-driven CCT cases: (case_id, req_subset, observed_sig, expected_sig)
        cct_rows = [
            # Witness 3: {R1, R2, R4} seqs4 x INLINE=true -> passes EXACT_SQRT=true
            (
                "W3_seqs4_inline_true_enables_exact",
                ("R1", "R2", "R4"),
                (len(seqs4_args) == 3, seqs4_args[:2], eval_wiring(seqs4_args, True)),
                (True, ["INLINE_L2_QK", "WRITE_Q8"], True),
            ),
            # Witness 4: {R1, R4} seqs4 x INLINE=false -> no-op / clean compilation (2nd & 3rd args valid)
            (
                "W4_seqs4_inline_false_safe",
                ("R1", "R4"),
                (seqs4_args[0] == "INLINE_L2_QK", seqs4_args[2] in ("INLINE_L2_QK", "true")),
                (True, True),
            ),
            # Witness 5: {R1, R3, R4} seqs8 -> INLINE=false & EXACT_SQRT stays false
            (
                "W5_seqs8_keeps_default_false",
                ("R1", "R3", "R4"),
                (seqs8_args[0] == "false", eval_wiring(seqs8_args, False)),
                (True, False),
            ),
            # Witness 6: {R5} single-stream g1/b2 kernel -> delegates with EXACT_SQRT=false -> rsqrt_mul
            (
                "W6_single_stream_untouched_rsqrt",
                ("R5",),
                (
                    single_args,
                    eval_wiring(single_args, True),
                    single_qk_sig,
                ),
                (
                    ["INLINE_L2_QK", "WRITE_Q8", "false", "FIXED_ROWS"],
                    False,
                    ("rsqrt_mul", "rsqrt_mul"),
                ),
            ),
            # Witness 7: {R4} host dispatch launches seqs4_musa_kernel<{true,false}, true>
            (
                "W7_host_dispatch_seqs4_inline_instantiations",
                ("R4",),
                (
                    bool(re.search(r"leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel\s*<\s*true\s*,\s*true\s*>", g.clean)),
                    bool(re.search(r"leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel\s*<\s*false\s*,\s*true\s*>", g.clean)),
                ),
                (True, True),
            ),
        ]

        for cid, subset, obs, exp in cct_rows:
            with self.subTest(case=cid, subset=subset):
                self.assertEqual(obs, exp, f"[{cid} subset={subset}] contract mismatch: got {obs!r}, expected {exp!r}")

    def test_f32_ieee_div_vs_shortcuts_ulp_counterexamples(self) -> None:
        """
        Adversarial numeric proof that lazy formula rewrites (folded divisor or 1/sqrtf mul)
        actually differ in IEEE-754 float32 ULP from `act / sqrtf(ss + eps) * (1.0f / sqrtf(128.0f))`.
        """
        eps = f32(1e-6)
        inv_sqrt128 = f32(1.0 / f32(math.sqrt(128.0)))

        # Witness A: `qk / sqrtf(ss + eps)` vs `qk * (1.0f / sqrtf(ss + eps))` differs by 1 ULP
        qk_a, ss_a = f32(1.37), f32(3.0)
        denom_a = f32(math.sqrt(f32(ss_a + eps)))
        div_exact = f32(qk_a / denom_a)
        recip_shortcut = f32(qk_a * f32(1.0 / denom_a))
        self.assertNotEqual(
            f32_bits(div_exact),
            f32_bits(recip_shortcut),
            "Witness A sanity: div vs reciprocal mul must separate by >=1 ULP",
        )

        # Witness B: `(qk / sqrtf(ss + eps)) * (1/sqrtf(128))` vs `qk / sqrtf((ss + eps) * 128)` differs by 1 ULP
        found_sep = False
        for k in range(1, 200):
            qk = f32(0.13 * k + 0.07)
            ss = f32(1.7 * k + 0.31)
            se = f32(ss + eps)
            ref = f32(f32(qk / f32(math.sqrt(se))) * inv_sqrt128)
            folded = f32(qk / f32(math.sqrt(f32(se * f32(128.0)))))
            if f32_bits(ref) != f32_bits(folded):
                found_sep = True
                break
        self.assertTrue(found_sep, "Witness B sanity: folded divisor must separate in float32 ULP")

    def test_r6_mp21_hygiene_and_upstream_clean(self) -> None:
        """R6: mp_21 hardware invariants (0 shfl_down, 0 '+r', 0 atomic, 0 local arrays) + clean upstream."""
        g = self.gdn
        targets: Dict[str, str] = {
            "musa_body": g.body_code,
            "seqs4_kernel": g.seqs4_code,
            "single_stream_kernel": g.single_code,
        }
        for name, code in targets.items():
            with self.subTest(kernel=name):
                self.assertNotIn("__shfl_down_sync", code, f"R6: forbidden __shfl_down_sync in {name}")
                self.assertNotIn('"+r"', code, f"R6: forbidden '+r' asm constraint in {name} (must use '+R')")
                self.assertNotIn("atomicAdd", code, f"R6: forbidden atomicAdd in {name}")
                # Check no non-shared local array declarations like `float buf[N];`
                for line in code.splitlines():
                    if "__shared__" in line:
                        continue
                    self.assertNotRegex(
                        line,
                        r"\b(?:float|double|int|uint32_t|int32_t|__half|__half2|uint4)\s+[A-Za-z_]\w*\s*\[\s*\d+\s*\]",
                        f"R6: potential stack/LMEM array in {name}: {line.strip()}",
                    )

        # Upstream submodule must be untouched
        res = subprocess.run(
            ["git", "-C", str(UPSTREAM_DIR), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res.stdout.strip(), "", f"R6: third_party/upstream modified:\n{res.stdout}")

    def test_optional_remote_elf_audit(self) -> None:
        """Optional integration gate: `--elf-json <path>` asserts 0 priv & 0 atomic on seqs4 kernels."""
        if not ELF_JSON_ARG:
            self.skipTest("No --elf-json supplied (run at remote MUSA ELF integration gate)")
        data = json.loads(pathlib.Path(ELF_JSON_ARG).read_text(encoding="utf-8"))
        # Support either flat list or dict keyed by elf/module name
        kernels: List[dict] = []
        if isinstance(data, list):
            kernels = data
        elif isinstance(data, dict):
            for v in data.values():
                if isinstance(v, list):
                    kernels.extend(v)
                elif isinstance(v, dict) and isinstance(v.get("kernels"), list):
                    kernels.extend(v["kernels"])
        matched = [
            k for k in kernels
            if "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel" in str(k.get("name", ""))
        ]
        self.assertGreaterEqual(len(matched), 2, f"Expected >=2 seqs4 kernel instantiations in ELF, found {len(matched)}")
        for k in matched:
            priv = int(k.get("priv", k.get("private_memory_size", 0)))
            atom = int(k.get("atom", k.get("global_atomic_count", 0)))
            with self.subTest(kernel=k.get("name")):
                self.assertEqual(priv, 0, f"ELF priv>0 on {k}")
                self.assertEqual(atom, 0, f"ELF atom>0 on {k}")


def main() -> int:
    global ELF_JSON_ARG
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--elf-json", dest="elf_json", default=None)
    args, remaining = parser.parse_known_args(sys.argv[1:])
    ELF_JSON_ARG = args.elf_json
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(WaveN1bGdnSeqs4ExactSqrtTest)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
