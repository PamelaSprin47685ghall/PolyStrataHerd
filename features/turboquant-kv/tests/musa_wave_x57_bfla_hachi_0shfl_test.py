#!/usr/bin/env python3
"""Wave X57 Independent Adversarial QA Suite (RED Contract):
Port BFLA (features/turboquant-kv/src/bfla_prefill.hip) and
HachiWare (features/turboquant-kv/src/hachi_attention.hip) hot decode paths
to MUSA mp_21 0-shfl.

Coverage:
  R1_BFLA_MUSA_0SHFL_CONTRACT:
      Verify bfla_prefill.hip under __MUSA_BUILD__ has 0 bare __shfl_*, 0 warp
      ballots, and 0 bare atomicOr in:
        - write_prototype (used by update_full / update_edge)
        - update_full / update_edge
        - score_means
        - select_rows (including atomicOr(&bad, 1))
        - score_drift_tiles
        - detect_query_drift
  R2_HACHI_DECODE_MUSA_0SHFL_CONTRACT:
      Verify hachi_attention.hip under __MUSA_BUILD__ has 0 bare __shfl_* and
      0 warp ballots in hc_sum32 and all hot decode kernels/helpers:
        - hachi_decode_group_kernel
        - hachi_decode_sage_factor
        - hachi_decode_saw_exact
        - hachi_decode_skinny_factor
        - hachi_decode_skinny_factor_wide
        - hc_decode_skinny / hachi_decode_skinny
        - hachi_decode_saw_tiles
        - hc_decode_group_merge / hachi_decode_group_merge
      Also verify mp_21 static SMEM cap (28672 B) remains guarded.
  R3_CPP20_ORACLE:
      Compile and run a C++20 oracle verifying 0-shfl SMEM reduction vs
      warp-shuffle tree reduction for max, float sum, and double sum
      (0-ULP or <= 1e-6).
  R4_ADVERSARIAL_MUTANTS:
      Positive control + 6 single-fault mutants validating the static checker.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from typing import List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
BFLA_PATH = os.path.join(REPO_ROOT, "features", "turboquant-kv", "src", "bfla_prefill.hip")
HACHI_PATH = os.path.join(REPO_ROOT, "features", "turboquant-kv", "src", "hachi_attention.hip")

SHFL_RE = re.compile(r"\b__shfl(?:_[a-z_]+)?\b")
BALLOT_RE = re.compile(r"\b(?:__ballot_sync|__all_sync|__any_sync|__ballot)\b")
ATOMIC_OR_RE = re.compile(r"\batomicOr\b")

MP21_STATIC_SMEM_CAP = 28672

BFLA_TARGETS = [
    "write_prototype",
    "update_full",
    "update_edge",
    "score_means",
    "select_rows",
    "score_drift_tiles",
    "detect_query_drift",
]

HACHI_DECODE_TARGETS = [
    "hc_sum32",
    "hachi_decode_group_kernel",
    "hachi_decode_sage_factor",
    "hachi_decode_saw_exact",
    "hachi_decode_skinny_factor",
    "hachi_decode_skinny_factor_wide",
    "hc_decode_skinny",
    "hachi_decode_skinny",
    "hachi_decode_saw_tiles",
    "hc_decode_group_merge",
    "hachi_decode_group_merge",
]


def strip_comments_layout(src: str) -> str:
    """Strip C/C++ comments while preserving newlines."""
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


def _eval_musa_cond(expr: str) -> Optional[bool]:
    """Evaluate simple preprocessor conditions with __MUSA_BUILD__=1.

    Returns True if active on MUSA, False if inactive on MUSA, or None if
    unknown (conservatively treated as active so violations are not hidden).
    """
    e = re.sub(r"\s+", "", expr)
    if e in ("defined(__MUSA_BUILD__)", "defined__MUSA_BUILD__", "__MUSA_BUILD__"):
        return True
    if e in ("!defined(__MUSA_BUILD__)", "!defined__MUSA_BUILD__", "!__MUSA_BUILD__"):
        return False
    if e in ("defined(__HIP_PLATFORM_AMD__)", "defined__HIP_PLATFORM_AMD__", "__HIP_PLATFORM_AMD__"):
        return False
    if e in ("!defined(__HIP_PLATFORM_AMD__)", "!defined__HIP_PLATFORM_AMD__", "!__HIP_PLATFORM_AMD__"):
        return True
    if "__MUSA_BUILD__" in e:
        # Conservative handling for compound expressions:
        #   A || defined(__MUSA_BUILD__) -> True
        #   A && !defined(__MUSA_BUILD__) -> False
        if "!defined(__MUSA_BUILD__)" in e and "||" not in e:
            return False
        if "defined(__MUSA_BUILD__)" in e and "&&" not in e:
            return True
    return None


def filter_musa_path(src: str) -> str:
    """Return source lines potentially active under __MUSA_BUILD__=1.

    Preserves line count by blanking out inactive lines.
    """
    lines = src.splitlines(keepends=True)
    # Stack entries: (parent_active, branch_taken, current_active, known_false_if)
    stack: List[Tuple[bool, bool, bool]] = []
    out: List[str] = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("#"):
            m = re.match(r"^#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", stripped)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent = stack[-1][2] if stack else True
                if kw == "ifdef":
                    cond = True if rest == "__MUSA_BUILD__" else None
                    cur = parent and (cond is not False)
                    stack.append((parent, cond is True, cur))
                elif kw == "ifndef":
                    cond = False if rest == "__MUSA_BUILD__" else None
                    cur = parent and (cond is not False)
                    stack.append((parent, cond is True, cur))
                elif kw == "if":
                    cond = _eval_musa_cond(rest)
                    cur = parent and (cond is not False)
                    stack.append((parent, cond is True, cur))
                elif kw == "elif" and stack:
                    p, taken, _ = stack.pop()
                    if taken:
                        stack.append((p, True, False))
                    else:
                        cond = _eval_musa_cond(rest)
                        cur = p and (cond is not False)
                        stack.append((p, cond is True, cur))
                elif kw == "else" and stack:
                    p, taken, _ = stack.pop()
                    cur = p and (not taken)
                    stack.append((p, True, cur))
                elif kw == "endif" and stack:
                    stack.pop()
                out.append("\n" if line.endswith("\n") else "")
                continue
        active = stack[-1][2] if stack else True
        out.append(line if active else ("\n" if line.endswith("\n") else ""))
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


def extract_function(raw_src: str, name: str) -> Optional[Tuple[int, str]]:
    """Return (1-based body_start_line, body_without_comments) for a HIP function."""
    clean = strip_comments_layout(raw_src)
    # Allow __launch_bounds__(...) either before or after return type.
    pat = re.compile(
        r"\b(?:__global__|__device__)\b[^;{]*?\b"
        + re.escape(name)
        + r"\s*\("
    )
    m = None
    for cand in pat.finditer(clean):
        prefix = clean[cand.start() : cand.end()]
        if re.search(r"\b(?:void|float|double|int|uint32_t|bool)\b", prefix):
            m = cand
            break
    if not m:
        return None
    paren_open = clean.find("(", m.end() - 1)
    if paren_open < 0:
        return None
    paren_close = find_matching(clean, paren_open, "(", ")")
    if paren_close < 0:
        return None
    brace_open = clean.find("{", paren_close)
    semi = clean.find(";", paren_close)
    if brace_open < 0 or (0 <= semi < brace_open):
        return None
    brace_close = find_matching(clean, brace_open, "{", "}")
    if brace_close < 0:
        return None
    body_start_line = clean.count("\n", 0, brace_open) + 1
    return body_start_line, clean[brace_open : brace_close + 1]


def scan_musa_violations(
    body: str,
    start_line: int,
    forbid_atomic_or: bool = False,
) -> List[Tuple[str, int, str]]:
    """Return list of (kind, absolute_line, token) active under __MUSA_BUILD__."""
    musa_body = filter_musa_path(body)
    violations: List[Tuple[str, int, str]] = []
    for idx, line in enumerate(musa_body.splitlines()):
        abs_line = start_line + idx
        for tok in SHFL_RE.findall(line):
            violations.append(("shfl", abs_line, tok))
        for tok in BALLOT_RE.findall(line):
            violations.append(("ballot", abs_line, tok))
        if forbid_atomic_or:
            for tok in ATOMIC_OR_RE.findall(line):
                violations.append(("atomicOr", abs_line, tok))
    return violations


def estimate_static_smem_bytes(body: str) -> int:
    """Conservatively sum literal 1D/2D __shared__ float/int/uint32_t arrays."""
    type_sizes = {
        "float": 4,
        "int": 4,
        "int32_t": 4,
        "uint32_t": 4,
        "unsigned": 4,
        "double": 8,
        "uint16_t": 2,
        "int16_t": 2,
        "uint8_t": 1,
        "int8_t": 1,
    }
    total = 0
    for m in re.finditer(
        r"__shared__\s+([A-Za-z_][A-Za-z0-9_]*)\s+([^;]+);",
        body,
    ):
        ty, decls = m.group(1), m.group(2)
        sz = type_sizes.get(ty)
        if sz is None:
            continue
        for dm in re.finditer(r"\b[A-Za-z_][A-Za-z0-9_]*((?:\s*\[\s*\d+\s*\])+)", decls):
            dims = [int(x) for x in re.findall(r"\d+", dm.group(1))]
            elems = 1
            for d in dims:
                elems *= d
            total += elems * sz
    return total


class TestR1BflaMusa0ShflContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(BFLA_PATH, "r", encoding="utf-8") as f:
            cls.src = f.read()

    def test_r1_bfla_musa_0shfl_and_no_atomic_or(self) -> None:
        missing: List[str] = []
        violations: List[str] = []
        for name in BFLA_TARGETS:
            res = extract_function(self.src, name)
            if res is None:
                missing.append(name)
                continue
            start_line, body = res
            vs = scan_musa_violations(body, start_line, forbid_atomic_or=True)
            for kind, ln, tok in vs:
                violations.append(f"{name}:L{ln} [{kind}] {tok}")
        self.assertEqual(missing, [], f"Missing BFLA target functions: {missing}")
        self.assertEqual(
            violations,
            [],
            "R1 RED: BFLA has bare __shfl_*/ballot/atomicOr on __MUSA_BUILD__ path:\n  "
            + "\n  ".join(violations),
        )


class TestR2HachiDecodeMusa0ShflContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(HACHI_PATH, "r", encoding="utf-8") as f:
            cls.src = f.read()

    def test_r2_hachi_decode_musa_0shfl(self) -> None:
        missing: List[str] = []
        violations: List[str] = []
        for name in HACHI_DECODE_TARGETS:
            res = extract_function(self.src, name)
            if res is None:
                missing.append(name)
                continue
            start_line, body = res
            vs = scan_musa_violations(body, start_line, forbid_atomic_or=False)
            for kind, ln, tok in vs:
                violations.append(f"{name}:L{ln} [{kind}] {tok}")
        self.assertEqual(missing, [], f"Missing Hachi decode targets: {missing}")
        self.assertEqual(
            violations,
            [],
            "R2 RED: HachiWare decode path has bare __shfl_*/ballot on __MUSA_BUILD__ path:\n  "
            + "\n  ".join(violations),
        )

    def test_r2_hachi_static_smem_cap_preserved(self) -> None:
        self.assertIn(
            "28672",
            self.src,
            "Expected mp_21 28672 B static SMEM cap guard to remain in hachi_attention.hip",
        )
        over_cap: List[str] = []
        for name in HACHI_DECODE_TARGETS:
            res = extract_function(self.src, name)
            if res is None:
                continue
            _, body = res
            musa_body = filter_musa_path(body)
            est = estimate_static_smem_bytes(musa_body)
            if est > MP21_STATIC_SMEM_CAP:
                over_cap.append(f"{name}: literal_smem={est}B > {MP21_STATIC_SMEM_CAP}B")
        self.assertEqual(over_cap, [], f"Static SMEM exceeds mp_21 cap: {over_cap}")


CPP20_ORACLE_SRC = r"""
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

static uint64_t ulp_diff_f32(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return 0;
    if (a == b) return 0;
    int32_t ia = 0, ib = 0;
    std::memcpy(&ia, &a, sizeof(ia));
    std::memcpy(&ib, &b, sizeof(ib));
    if (ia < 0) ia = static_cast<int32_t>(0x80000000u) - ia;
    if (ib < 0) ib = static_cast<int32_t>(0x80000000u) - ib;
    return static_cast<uint64_t>(std::llabs(static_cast<int64_t>(ia) - static_cast<int64_t>(ib)));
}

template <int N>
float shfl_max(const std::array<float, N>& vals) {
    auto v = vals;
    for (int off = N / 2; off > 0; off >>= 1) {
        auto next = v;
        for (int i = 0; i < N; ++i) next[i] = std::fmax(v[i], v[i ^ off]);
        v = next;
    }
    return v[0];
}

template <int N>
float smem_max(const std::array<float, N>& vals) {
    std::array<float, N> s = vals;
    for (int stride = N / 2; stride > 0; stride >>= 1) {
        for (int i = 0; i < stride; ++i) s[i] = std::fmax(s[i], s[i + stride]);
    }
    return s[0];
}

template <int N>
float shfl_sum_f32(const std::array<float, N>& vals) {
    auto v = vals;
    for (int off = N / 2; off > 0; off >>= 1) {
        auto next = v;
        for (int i = 0; i < N; ++i) next[i] = v[i] + v[i ^ off];
        v = next;
    }
    return v[0];
}

template <int N>
float smem_sum_f32(const std::array<float, N>& vals) {
    std::array<float, N> s = vals;
    for (int stride = N / 2; stride > 0; stride >>= 1) {
        for (int i = 0; i < stride; ++i) s[i] = s[i] + s[i + stride];
    }
    return s[0];
}

template <int N>
double shfl_sum_f64(const std::array<double, N>& vals) {
    auto v = vals;
    for (int off = N / 2; off > 0; off >>= 1) {
        auto next = v;
        for (int i = 0; i < N; ++i) next[i] = v[i] + v[i ^ off];
        v = next;
    }
    return v[0];
}

template <int N>
double smem_sum_f64(const std::array<double, N>& vals) {
    std::array<double, N> s = vals;
    for (int stride = N / 2; stride > 0; stride >>= 1) {
        for (int i = 0; i < stride; ++i) s[i] = s[i] + s[i + stride];
    }
    return s[0];
}

static bool check_case(const char* name, const std::array<float, 32>& x) {
    const float ref_max = shfl_max<32>(x);
    const float got_max = smem_max<32>(x);
    if (ulp_diff_f32(ref_max, got_max) != 0) {
        std::fprintf(stderr, "FAIL max %s: ref=%g got=%g\n", name, ref_max, got_max);
        return false;
    }
    const float ref_sum = shfl_sum_f32<32>(x);
    const float got_sum = smem_sum_f32<32>(x);
    const float abs_err = std::fabs(ref_sum - got_sum);
    const float rel_err = abs_err / std::max(1.0f, std::fabs(ref_sum));
    if (!(ulp_diff_f32(ref_sum, got_sum) == 0 || rel_err <= 1e-6f)) {
        std::fprintf(stderr, "FAIL sum_f32 %s: ref=%.8g got=%.8g rel=%.3e\n", name, ref_sum, got_sum, rel_err);
        return false;
    }
    std::array<double, 32> xd{};
    for (int i = 0; i < 32; ++i) xd[i] = static_cast<double>(x[i]);
    const double ref_dsum = shfl_sum_f64<32>(xd);
    const double got_dsum = smem_sum_f64<32>(xd);
    const double d_abs = std::fabs(ref_dsum - got_dsum);
    const double d_rel = d_abs / std::max(1.0, std::fabs(ref_dsum));
    if (!(d_abs == 0.0 || d_rel <= 1e-6)) {
        std::fprintf(stderr, "FAIL sum_f64 %s: ref=%.15g got=%.15g rel=%.3e\n", name, ref_dsum, got_dsum, d_rel);
        return false;
    }
    return true;
}

int main() {
    const float inf = std::numeric_limits<float>::infinity();
    std::array<float, 32> zeros{};
    std::array<float, 32> all_neg{};
    std::array<float, 32> with_ninf{};
    std::array<float, 32> outlier{};
    std::array<float, 32> alternating{};
    for (int i = 0; i < 32; ++i) {
        all_neg[i] = -1000.0f - static_cast<float>(i) * 3.5f;
        with_ninf[i] = (i % 3 == 0) ? -inf : -10.0f - static_cast<float>(i);
        outlier[i] = (i == 17) ? 100.0f : 0.25f * static_cast<float>(i + 1);
        alternating[i] = (i & 1) ? -1.0f / (i + 1.0f) : 1.0f / (i + 1.0f);
    }
    bool ok = true;
    ok &= check_case("zeros", zeros);
    ok &= check_case("all_neg", all_neg);
    ok &= check_case("outlier", outlier);
    ok &= check_case("alternating", alternating);
    // Max-only check for -INFINITY lanes (avoid NaN from -inf + inf).
    if (ulp_diff_f32(shfl_max<32>(with_ninf), smem_max<32>(with_ninf)) != 0) {
        std::fprintf(stderr, "FAIL max with_ninf\n");
        ok = false;
    }
    // Sub-group 8-lane & 16-lane max/sum exactness (match HachiWare decode).
    std::array<float, 8> x8{};
    std::array<float, 16> x16{};
    for (int i = 0; i < 8; ++i) x8[i] = (i == 5) ? 42.5f : -0.75f * i;
    for (int i = 0; i < 16; ++i) x16[i] = (i == 11) ? -2.25f : 0.125f * (i - 4);
    if (ulp_diff_f32(shfl_max<8>(x8), smem_max<8>(x8)) != 0) ok = false;
    if (ulp_diff_f32(shfl_sum_f32<8>(x8), smem_sum_f32<8>(x8)) != 0) ok = false;
    if (ulp_diff_f32(shfl_max<16>(x16), smem_max<16>(x16)) != 0) ok = false;
    if (ulp_diff_f32(shfl_sum_f32<16>(x16), smem_sum_f32<16>(x16)) != 0) ok = false;
    std::printf("ORACLE_OK\n");
    return ok ? 0 : 1;
}
"""


class TestR3Cpp20Oracle(unittest.TestCase):
    def test_r3_cpp20_smem_vs_shfl_oracle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_path = os.path.join(tmp, "oracle.cpp")
            bin_path = os.path.join(tmp, "oracle")
            with open(src_path, "w", encoding="utf-8") as f:
                f.write(CPP20_ORACLE_SRC)
            comp = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", src_path, "-o", bin_path],
                capture_output=True,
                text=True,
            )
            self.assertEqual(comp.returncode, 0, f"g++ compile failed:\n{comp.stderr}")
            run = subprocess.run([bin_path], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, f"oracle failed:\n{run.stderr}")
            self.assertIn("ORACLE_OK", run.stdout)


class TestR4AdversarialMutants(unittest.TestCase):
    def test_positive_control_guarded_0shfl(self) -> None:
        sample = """{
#if defined(__MUSA_BUILD__)
    __shared__ float s[256];
    s[threadIdx.x] = v;
    __syncthreads();
#else
    for (int off = 16; off; off >>= 1) v += __shfl_xor(v, off, 32);
    atomicOr(&bad, 1);
#endif
}"""
        self.assertEqual(scan_musa_violations(sample, 1, forbid_atomic_or=True), [])

    def test_mutant_bare_shfl_xor_in_musa(self) -> None:
        sample = """{
#if defined(__MUSA_BUILD__)
    v += __shfl_xor(v, 16, 32);
#endif
}"""
        vs = scan_musa_violations(sample, 1, forbid_atomic_or=True)
        self.assertTrue(any(k == "shfl" and t == "__shfl_xor" for k, _, t in vs))

    def test_mutant_bare_shfl_down_in_musa(self) -> None:
        sample = """{
    dot += __shfl_down(dot, 16, 32);
}"""
        vs = scan_musa_violations(sample, 1, forbid_atomic_or=True)
        self.assertTrue(any(k == "shfl" and t == "__shfl_down" for k, _, t in vs))

    def test_mutant_atomic_or_in_musa(self) -> None:
        sample = """{
#if defined(__MUSA_BUILD__)
    if (!lane && mass < kMinMass) atomicOr(&bad, 1);
#else
    atomicOr(&bad, 1);
#endif
}"""
        vs = scan_musa_violations(sample, 1, forbid_atomic_or=True)
        self.assertTrue(any(k == "atomicOr" for k, _, _ in vs))

    def test_mutant_ballot_in_musa(self) -> None:
        sample = """{
#ifdef __MUSA_BUILD__
    unsigned m = __ballot_sync(0xffffffffu, pred);
#endif
}"""
        vs = scan_musa_violations(sample, 1, forbid_atomic_or=False)
        self.assertTrue(any(k == "ballot" for k, _, _ in vs))

    def test_mutant_unguarded_helper(self) -> None:
        sample = """__device__ __forceinline__ float hc_sum32(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}"""
        res = extract_function(sample, "hc_sum32")
        self.assertIsNotNone(res)
        ln, body = res  # type: ignore[misc]
        vs = scan_musa_violations(body, ln, forbid_atomic_or=False)
        self.assertTrue(any(k == "shfl" for k, _, _ in vs))

    def test_mutant_ifndef_guard_ignored_properly(self) -> None:
        sample = """{
#ifndef __MUSA_BUILD__
    v += __shfl_xor(v, 16, 32);
#endif
}"""
        self.assertEqual(scan_musa_violations(sample, 1, forbid_atomic_or=True), [])


if __name__ == "__main__":
    unittest.main()
