#!/usr/bin/env python3
"""Wave X56 Independent Adversarial QA Suite (RED Contract):
O-23 (`features/turboquant-kv/src/attention_overhaul.hip` high-CTA attention kernels).

Targets audited (read-only):
  - ov_saw_skinny_window2_hot (~L3759-4208, inside #if defined(__MUSA_BUILD__)):
      Currently contains 8 __shfl_* calls on MUSA device path:
        * 2x __shfl_xor_sync (ColdDp4a 4-lane ksum reduction)
        * 2x __shfl_xor(d, off, 16) (Cold/Hot 16-lane dot reduction)
        * 4x __shfl_xor(x, off, 32) (Cold/Hot 32-lane online softmax max/sum)
      Static SMEM raw budget is strictly guarded <= 2540 B (2504 B current, mp_21 3072 B cliff).
  - ov_saw_split (~L4568-4757):
      #if defined(__MUSA_BUILD__) branch (~L4643-4689) is already 0-shfl via s_sm[256];
      #else branch (~L4690-4709) still has 2 __shfl_xor calls.

Contract requirements:
  R1  0 __shfl_* on MUSA device path for both ov_saw_skinny_window2_hot and ov_saw_split.
  R2  0 __ballot_sync / __all_sync / __any_sync and 0 atomic* on MUSA device path for both kernels.
  R3  Static SMEM budget check: ov_saw_skinny_window2_hot <= 2540 B (and <= 3072 B cliff) with
      __launch_bounds__(256, 4); ov_saw_split keeps __launch_bounds__(256, 2) and no unbounded growth.
  R4  Standalone C++20 oracle comparing 0-shfl SMEM tree reduction (4-lane ksum, 16-lane dot,
      32-lane online softmax peak/sum merge) vs original warp-shuffle reduction on zero,
      extreme-negative (-1e4 / -INFINITY empty tile), 100x outlier, and alternating inputs
      with relative error <= 1e-5.
  R5  At least 6 single-fault adversarial mutant kill tests (8 included).
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from typing import List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
HIP_PATH = os.path.join(REPO_ROOT, "features", "turboquant-kv", "src", "attention_overhaul.hip")

KERNEL_WIN2 = "ov_saw_skinny_window2_hot"
KERNEL_SPLIT = "ov_saw_split"

SHFL_RE = re.compile(r"\b__shfl_[a-z_]*\b")
BALLOT_RE = re.compile(r"\b(?:__ballot_sync|__all_sync|__any_sync|__ballot)\b")
ATOMIC_RE = re.compile(r"\batomic[A-Z][A-Za-z0-9_]*\b")

WIN2_RAW_SMEM_GUARD = 2540
MP21_SMEM_CLIFF = 3072
WIN2_BASE_SMEM_BYTES = 2504
SPLIT_SMEM_MAX_EXTRA_BYTES = 1024  # existing s_sm[256] = 1024 B


def strip_comments_layout(src: str) -> str:
    """Strip C/C++ comments while preserving newlines and character offsets."""
    out: List[str] = []
    i, n = 0, len(src)
    quote: Optional[str] = None
    while i < n:
        ch = src[i]
        if quote:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            out.append("  ")
            i += 2
            while i < n and not (src[i] == "*" and i + 1 < n and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i < n:
                out.append("  ")
                i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def find_matching(s: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i, n = open_pos, len(s)
    quote: Optional[str] = None
    while i < n:
        ch = s[i]
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_kernel(raw_src: str, name: str) -> Optional[Tuple[int, str, str]]:
    """Return (def_start_line, header_window, body_without_comments) for kernel `name`."""
    clean = strip_comments_layout(raw_src)
    for m in re.finditer(rf"\b__global__\s+void\b[^{{;]*\b{re.escape(name)}\s*\(", clean):
        lparen = clean.find("(", m.start() + clean[m.start():].find(name))
        rparen = find_matching(clean, lparen, "(", ")")
        if rparen < 0:
            continue
        m_brace = re.match(r"^\s*\{", clean[rparen + 1 :])
        if not m_brace:
            continue
        lbrace = rparen + 1 + m_brace.end() - 1
        rbrace = find_matching(clean, lbrace, "{", "}")
        if rbrace < 0:
            continue
        line_no = raw_src.count("\n", 0, m.start()) + 1
        header_window = raw_src[max(0, m.start() - 600) : lbrace]
        return line_no, header_window, clean[lbrace + 1 : rbrace]
    return None


def extract_musa_branch(body: str) -> str:
    """Return code active under #if defined(__MUSA_BUILD__), dropping #else branches."""
    lines = body.splitlines(keepends=True)
    out: List[str] = []
    # Stack entries: (is_musa_if, in_else, parent_active)
    stack: List[Tuple[bool, bool, bool]] = []

    def active() -> bool:
        return all(is_act for _, _, is_act in stack)

    for ln in lines:
        s = ln.strip()
        if s.startswith("#if"):
            parent_act = active()
            if re.match(r"^#if\s+defined\s*\(\s*__MUSA_BUILD__\s*\)", s) or re.match(
                r"^#ifdef\s+__MUSA_BUILD__\b", s
            ):
                stack.append((True, False, parent_act))
            else:
                stack.append((False, False, parent_act))
            out.append("\n")
            continue
        if s.startswith("#else") and stack:
            is_musa, _, parent_act = stack.pop()
            if is_musa:
                # #else of __MUSA_BUILD__ is inactive on MUSA
                stack.append((True, True, False))
            else:
                stack.append((False, True, parent_act))
            out.append("\n")
            continue
        if s.startswith("#endif") and stack:
            stack.pop()
            out.append("\n")
            continue
        out.append(ln if active() else "\n")
    return "".join(out)


def find_hits_with_lines(code: str, pattern: re.Pattern[str], base_line: int) -> List[str]:
    hits: List[str] = []
    for m in pattern.finditer(code):
        ln = base_line + code.count("\n", 0, m.start())
        hits.append(f"L{ln}:{m.group(0)}")
    return hits


def check_0shfl(code: str, base_line: int = 1) -> Tuple[bool, List[str]]:
    hits = find_hits_with_lines(code, SHFL_RE, base_line)
    if hits:
        return False, [f"found {len(hits)} forbidden __shfl_* calls on MUSA path: {hits}"]
    return True, ["0 __shfl_* calls on MUSA path"]


def check_no_ballot_atomic(code: str, base_line: int = 1) -> Tuple[bool, List[str]]:
    b_hits = find_hits_with_lines(code, BALLOT_RE, base_line)
    a_hits = find_hits_with_lines(code, ATOMIC_RE, base_line)
    notes: List[str] = []
    ok = True
    if b_hits:
        ok = False
        notes.append(f"found {len(b_hits)} ballot/vote calls: {b_hits}")
    if a_hits:
        ok = False
        notes.append(f"found {len(a_hits)} atomic calls: {a_hits}")
    if ok:
        notes.append("0 ballot/vote, 0 atomic")
    return ok, notes


def estimate_extra_shared_array_bytes(code: str) -> int:
    """Sum any standalone __shared__ float/uint32_t/int32_t/uint16_t/uint8_t name[N] arrays."""
    total = 0
    type_sz = {
        "float": 4,
        "uint32_t": 4,
        "int32_t": 4,
        "unsigned": 4,
        "int": 4,
        "uint16_t": 2,
        "int16_t": 2,
        "uint8_t": 1,
        "int8_t": 1,
    }
    for m in re.finditer(
        r"\b__shared__\s+(?:alignas\([^)]+\)\s*)?(float|uint32_t|int32_t|unsigned|int|uint16_t|int16_t|uint8_t|int8_t)\s+\w+\s*\[(\d+)\](\s*\[(\d+)\])?\s*;",
        code,
    ):
        sz = type_sz[m.group(1)]
        n0 = int(m.group(2))
        n1 = int(m.group(4)) if m.group(4) else 1
        total += sz * n0 * n1
    return total


def check_win2_smem_and_bounds(header: str, musa_body: str) -> Tuple[bool, List[str]]:
    notes: List[str] = []
    ok = True
    clean_hdr = strip_comments_layout(header)
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", clean_hdr):
        ok = False
        notes.append("missing __launch_bounds__(256, 4)")
    if not re.search(r"static_assert\s*\(\s*sizeof\(smem_u\)\s*\+\s*sizeof\(shrink\)\s*\+\s*sizeof\(s_args\)\s*<=\s*2540u", musa_body):
        ok = False
        notes.append("missing 2540 B static_assert guard on smem_u+shrink+s_args")
    # Exclude existing shrink[2][8] (64 B) already accounted for in WIN2_BASE_SMEM_BYTES=2504 B.
    extra_arr = max(0, estimate_extra_shared_array_bytes(musa_body) - 64)
    est_total = WIN2_BASE_SMEM_BYTES + extra_arr
    notes.append(f"est_raw_smem={est_total}B (base={WIN2_BASE_SMEM_BYTES}B, extra={extra_arr}B)")
    if est_total > WIN2_RAW_SMEM_GUARD:
        ok = False
        notes.append(f"est_raw_smem {est_total}B exceeds {WIN2_RAW_SMEM_GUARD}B guard (cliff {MP21_SMEM_CLIFF}B)")
    if est_total > MP21_SMEM_CLIFF:
        ok = False
        notes.append(f"est_raw_smem {est_total}B breaches mp_21 {MP21_SMEM_CLIFF}B cliff")
    return ok, notes


def check_split_smem_and_bounds(header: str, musa_body: str) -> Tuple[bool, List[str]]:
    notes: List[str] = []
    ok = True
    clean_hdr = strip_comments_layout(header)
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*2\s*\)", clean_hdr):
        ok = False
        notes.append("missing __launch_bounds__(256, 2)")
    extra_arr = estimate_extra_shared_array_bytes(musa_body)
    notes.append(f"musa_extra_shared_arrays={extra_arr}B (limit={SPLIT_SMEM_MAX_EXTRA_BYTES}B)")
    if extra_arr > SPLIT_SMEM_MAX_EXTRA_BYTES:
        ok = False
        notes.append(f"extra __shared__ arrays {extra_arr}B exceed {SPLIT_SMEM_MAX_EXTRA_BYTES}B")
    return ok, notes


CPP_ORACLE_SRC = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#ifndef MUTANT_MAX_DROP_LAST
#define MUTANT_MAX_DROP_LAST 0
#endif
#ifndef MUTANT_SUM_HALF_ONLY
#define MUTANT_SUM_HALF_ONLY 0
#endif
#ifndef MUTANT_UNPROTECTED_EMPTY_EXP
#define MUTANT_UNPROTECTED_EMPTY_EXP 0
#endif

struct SoftmaxState {
    float peak;
    float sum;
    float factor;
    float z_out;
};

static uint32_t shfl_xor_u32_group4(const uint32_t in[4]) {
    uint32_t v[4];
    for (int i = 0; i < 4; ++i) v[i] = in[i];
    for (int off : {1, 2}) {
        uint32_t nxt[4];
        for (int i = 0; i < 4; ++i) nxt[i] = v[i] + v[i ^ off];
        for (int i = 0; i < 4; ++i) v[i] = nxt[i];
    }
    return v[0];
}

static uint32_t smem_tree_u32_group4(const uint32_t in[4]) {
    uint32_t s[4];
    for (int i = 0; i < 4; ++i) s[i] = in[i];
    for (int i = 0; i < 2; ++i) s[i] += s[i + 2];
    s[0] += s[1];
    return s[0];
}

static float shfl_xor_sum16(const float in[16]) {
    float v[16];
    for (int i = 0; i < 16; ++i) v[i] = in[i];
    for (int off = 8; off > 0; off >>= 1) {
        float nxt[16];
        for (int i = 0; i < 16; ++i) nxt[i] = v[i] + v[i ^ off];
        for (int i = 0; i < 16; ++i) v[i] = nxt[i];
    }
    return v[0];
}

static float smem_tree_sum16(const float in[16]) {
    float s[16];
    for (int i = 0; i < 16; ++i) s[i] = in[i];
    for (int i = 0; i < 8; ++i) s[i] += s[i + 8];
    for (int i = 0; i < 4; ++i) s[i] += s[i + 4];
    for (int i = 0; i < 2; ++i) s[i] += s[i + 2];
    return s[0] + s[1];
}

static SoftmaxState softmax_step_shfl32(float prev_top, float prev_sum, const float dots[32]) {
    float peak_l[32];
    for (int i = 0; i < 32; ++i) peak_l[i] = std::fmax(prev_top, dots[i]);
    for (int off = 16; off > 0; off >>= 1) {
        float nxt[32];
        for (int i = 0; i < 32; ++i) nxt[i] = std::fmax(peak_l[i], peak_l[i ^ off]);
        for (int i = 0; i < 32; ++i) peak_l[i] = nxt[i];
    }
    const float peak = peak_l[0];
    const float factor = (peak == -std::numeric_limits<float>::infinity()) ? 1.0f : std::exp(prev_top - peak);
    float z_l[32];
    for (int i = 0; i < 32; ++i) {
        z_l[i] = (peak == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(dots[i] - peak);
    }
    for (int off = 16; off > 0; off >>= 1) {
        float nxt[32];
        for (int i = 0; i < 32; ++i) nxt[i] = z_l[i] + z_l[i ^ off];
        for (int i = 0; i < 32; ++i) z_l[i] = nxt[i];
    }
    const float z = z_l[0];
    const float sum = std::fma(prev_sum, factor, z);
    return SoftmaxState{peak, sum, factor, z};
}

static SoftmaxState softmax_step_smem32(float prev_top, float prev_sum, const float dots[32]) {
    float s[32];
    for (int i = 0; i < 32; ++i) s[i] = std::fmax(prev_top, dots[i]);
#if MUTANT_MAX_DROP_LAST
    s[31] = -std::numeric_limits<float>::infinity();
#endif
    // Match ov_saw_split MUSA 8-lane -> 1-lane SMEM tree.
    for (int lane = 0; lane < 8; ++lane) {
        s[lane] = std::fmax(std::fmax(s[lane], s[lane + 8]),
                            std::fmax(s[lane + 16], s[lane + 24]));
    }
    const float peak = std::fmax(std::fmax(std::fmax(s[0], s[1]), std::fmax(s[2], s[3])),
                                 std::fmax(std::fmax(s[4], s[5]), std::fmax(s[6], s[7])));
#if MUTANT_UNPROTECTED_EMPTY_EXP
    const float factor = std::exp(prev_top - peak);
#else
    const float factor = (peak == -std::numeric_limits<float>::infinity()) ? 1.0f : std::exp(prev_top - peak);
#endif
    for (int i = 0; i < 32; ++i) {
#if MUTANT_UNPROTECTED_EMPTY_EXP
        s[i] = std::exp(dots[i] - peak);
#else
        s[i] = (peak == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(dots[i] - peak);
#endif
    }
#if MUTANT_SUM_HALF_ONLY
    for (int i = 16; i < 32; ++i) s[i] = 0.0f;
#endif
    for (int lane = 0; lane < 8; ++lane) {
        s[lane] = (s[lane] + s[lane + 8]) + (s[lane + 16] + s[lane + 24]);
    }
    const float z = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    const float sum = std::fma(prev_sum, factor, z);
    return SoftmaxState{peak, sum, factor, z};
}

static bool rel_close(float a, float b, float tol = 1e-5f) {
    if (std::isnan(a) || std::isnan(b)) return false;
    if (std::isinf(a) || std::isinf(b)) return a == b;
    const float diff = std::fabs(a - b);
    const float denom = std::max(1.0f, std::max(std::fabs(a), std::fabs(b)));
    return diff <= tol * denom;
}

int main() {
    // 1. 4-lane ksum exact check
    const uint32_t kcases[3][4] = {
        {0u, 0u, 0u, 0u},
        {1u, 2u, 3u, 4u},
        {255u, 1024u, 65535u, 12345u},
    };
    for (int c = 0; c < 3; ++c) {
        if (shfl_xor_u32_group4(kcases[c]) != smem_tree_u32_group4(kcases[c])) {
            std::fprintf(stderr, "ksum mismatch case %d\n", c);
            return 1;
        }
    }

    // 2. 16-lane dot check
    float d_zero[16]{};
    float d_neg[16];
    float d_out[16];
    float d_alt[16];
    for (int i = 0; i < 16; ++i) {
        d_neg[i] = -1000.0f - float(i) * 17.5f;
        d_out[i] = (i == 15) ? 1000.0f : 10.0f;
        d_alt[i] = (i & 1) ? -50.25f : 50.5f;
    }
    const float* dcases[4] = {d_zero, d_neg, d_out, d_alt};
    for (int c = 0; c < 4; ++c) {
        float r = shfl_xor_sum16(dcases[c]);
        float s = smem_tree_sum16(dcases[c]);
        if (!rel_close(r, s)) {
            std::fprintf(stderr, "dot16 mismatch case %d: ref=%g smem=%g\n", c, r, s);
            return 2;
        }
    }

    // 3. 32-lane online softmax checks
    const float inf = std::numeric_limits<float>::infinity();
    struct SmCase {
        const char* name;
        float prev_top;
        float prev_sum;
        float dots[32];
    };
    std::vector<SmCase> scases(5);
    scases[0].name = "zeros";
    scases[0].prev_top = -inf;
    scases[0].prev_sum = 0.0f;
    for (int i = 0; i < 32; ++i) scases[0].dots[i] = 0.0f;

    scases[1].name = "empty_all_neginf";
    scases[1].prev_top = -inf;
    scases[1].prev_sum = 0.0f;
    for (int i = 0; i < 32; ++i) scases[1].dots[i] = -inf;

    scases[2].name = "extreme_negative";
    scases[2].prev_top = -1.0e4f;
    scases[2].prev_sum = 2.0f;
    for (int i = 0; i < 32; ++i) scases[2].dots[i] = -1.0e4f + float(i) * 0.25f;

    scases[3].name = "outlier_100x_lane31";
    scases[3].prev_top = 1.0f;
    scases[3].prev_sum = 5.0f;
    for (int i = 0; i < 32; ++i) scases[3].dots[i] = (i == 31) ? 100.0f : 1.0f;

    scases[4].name = "alternating_tile_merge";
    scases[4].prev_top = 2.5f;
    scases[4].prev_sum = 3.75f;
    for (int i = 0; i < 32; ++i) scases[4].dots[i] = (i & 1) ? -3.0f : 2.0f + 0.05f * float(i);

    for (const auto& tc : scases) {
        SoftmaxState ref = softmax_step_shfl32(tc.prev_top, tc.prev_sum, tc.dots);
        SoftmaxState got = softmax_step_smem32(tc.prev_top, tc.prev_sum, tc.dots);
        if (!rel_close(ref.peak, got.peak) || !rel_close(ref.sum, got.sum) ||
            !rel_close(ref.factor, got.factor) || !rel_close(ref.z_out, got.z_out)) {
            std::fprintf(stderr,
                         "softmax mismatch %s: ref=(%g,%g,%g,%g) got=(%g,%g,%g,%g)\n",
                         tc.name, ref.peak, ref.sum, ref.factor, ref.z_out,
                         got.peak, got.sum, got.factor, got.z_out);
            return 3;
        }
    }
    std::puts("ORACLE_OK");
    return 0;
}
"""


def run_cpp_oracle(extra_defs: Optional[List[str]] = None) -> Tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        src_p = os.path.join(td, "oracle.cpp")
        bin_p = os.path.join(td, "oracle")
        with open(src_p, "w", encoding="utf-8") as f:
            f.write(CPP_ORACLE_SRC)
        cmd = ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror"]
        if extra_defs:
            cmd.extend(extra_defs)
        cmd.extend([src_p, "-o", bin_p])
        cp = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if cp.returncode != 0:
            return False, f"compile failed: {cp.stderr.strip()}"
        rp = subprocess.run([bin_p], capture_output=True, text=True, check=False)
        if rp.returncode != 0:
            return False, f"oracle failed rc={rp.returncode}: {rp.stderr.strip()}"
        return True, rp.stdout.strip()


class WaveX56O23AttnOverhaulTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(HIP_PATH, "r", encoding="utf-8") as f:
            cls.raw_src = f.read()
        cls.win2 = extract_kernel(cls.raw_src, KERNEL_WIN2)
        cls.split = extract_kernel(cls.raw_src, KERNEL_SPLIT)
        assert cls.win2 is not None, f"kernel {KERNEL_WIN2} not found"
        assert cls.split is not None, f"kernel {KERNEL_SPLIT} not found"
        cls.win2_musa = extract_musa_branch(cls.win2[2])
        cls.split_musa = extract_musa_branch(cls.split[2])

    def test_r1_ov_saw_split_musa_0shfl(self) -> None:
        ok, notes = check_0shfl(self.split_musa, self.split[0])
        self.assertTrue(ok, f"{KERNEL_SPLIT} MUSA path: {notes}")

    def test_r1_ov_saw_skinny_window2_hot_musa_0shfl(self) -> None:
        ok, notes = check_0shfl(self.win2_musa, self.win2[0])
        self.assertTrue(ok, f"{KERNEL_WIN2} MUSA path: {notes}")

    def test_r2_no_ballot_or_atomic_musa(self) -> None:
        ok1, n1 = check_no_ballot_atomic(self.win2_musa, self.win2[0])
        ok2, n2 = check_no_ballot_atomic(self.split_musa, self.split[0])
        self.assertTrue(ok1 and ok2, f"win2={n1} split={n2}")

    def test_r3_static_smem_and_launch_bounds(self) -> None:
        ok1, n1 = check_win2_smem_and_bounds(self.win2[1], self.win2_musa)
        ok2, n2 = check_split_smem_and_bounds(self.split[1], self.split_musa)
        self.assertTrue(ok1 and ok2, f"win2={n1} split={n2}")

    def test_r4_cpp20_oracle_parity(self) -> None:
        ok, msg = run_cpp_oracle()
        self.assertTrue(ok, msg)

    def test_r5_adversarial_mutants_killed(self) -> None:
        killed: List[str] = []

        # M1: inject __shfl_xor into win2 clean stub
        ok_m1, _ = check_0shfl("float x = __shfl_xor(d, 8, 16);", 1)
        self.assertFalse(ok_m1, "M1 not killed")
        killed.append("M1_win2_shfl_xor")

        # M2: inject __shfl_xor_sync into split MUSA branch
        ok_m2, _ = check_0shfl(self.split_musa + "\n x += __shfl_xor_sync(0xffffffffu, x, 1);\n", self.split[0])
        self.assertFalse(ok_m2, "M2 not killed")
        killed.append("M2_split_shfl_xor_sync")

        # M3: inject __ballot_sync
        ok_m3, _ = check_no_ballot_atomic(self.split_musa + "\n unsigned m = __ballot_sync(0xffffffffu, 1);\n", self.split[0])
        self.assertFalse(ok_m3, "M3 not killed")
        killed.append("M3_ballot_sync")

        # M4: inject atomicAdd
        ok_m4, _ = check_no_ballot_atomic(self.win2_musa + "\n atomicAdd(p, 1.0f);\n", self.win2[0])
        self.assertFalse(ok_m4, "M4 not killed")
        killed.append("M4_atomic_add")

        # M5: extra __shared__ float extra_red[256] breaches 2540 B & 3072 B cliff
        ok_m5, _ = check_win2_smem_and_bounds(self.win2[1], self.win2_musa + "\n __shared__ float extra_red[256];\n")
        self.assertFalse(ok_m5, "M5 not killed")
        killed.append("M5_win2_smem_cliff_breach")

        # M6: C++20 oracle drops lane 31 during SMEM max reduction
        ok_m6, _ = run_cpp_oracle(["-DMUTANT_MAX_DROP_LAST=1"])
        self.assertFalse(ok_m6, "M6 not killed")
        killed.append("M6_oracle_max_drop_lane31")

        # M7: C++20 oracle drops upper half during SMEM sum reduction
        ok_m7, _ = run_cpp_oracle(["-DMUTANT_SUM_HALF_ONLY=1"])
        self.assertFalse(ok_m7, "M7 not killed")
        killed.append("M7_oracle_sum_half_only")

        # M8: C++20 oracle leaves empty -INFINITY tile exp unprotected (NaN)
        ok_m8, _ = run_cpp_oracle(["-DMUTANT_UNPROTECTED_EMPTY_EXP=1"])
        self.assertFalse(ok_m8, "M8 not killed")
        killed.append("M8_oracle_empty_tile_nan")

        self.assertEqual(len(killed), 8)


if __name__ == "__main__":
    unittest.main()
