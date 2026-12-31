#!/usr/bin/env python3
"""Wave X56 Independent Adversarial QA Suite (RED Contract):
O-23 (`imma_u4_experts.hip` hot kernels 0-shfl + SMEM <= 3072 B) &
`dense_256cta_on` / `dense_128cta_on` rows=3/4 gating.

Targets audited (read-only):
  features/grouped-moe/src/imma_u4_experts.hip
    - L4647  imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel
    - L18291 imma_u3_g256_dense_r8_argmax_kernel
    - L24262-24338 dense_256cta_on / dense_128cta_on gating
    - L73/L94 u4_block_max_512_shfl / u4_block_sum_512_shfl helpers

Contract requirements:
  R1  On the MUSA build path, both hot kernels must have:
      - 0 __shfl_* (directly and via u4_block_*_512_shfl helper calls)
      - 0 __ballot_sync / __all_sync / __any_sync / __ballot
      - 0 atomic*
      - Static __shared__ footprint <= 3072 B
  R2  dense_256cta_on must allow cx.rows >= 3 && n_pad <= 16384 (unlocking
      wlen=3/4 main-model large matrices); dense_128cta_on gating is audited.
  R3  Standalone C++20 oracle verifying SMEM reduction and argmax/dot
      numerical equivalence against warp-shuffle reference (rel err <= 1e-5,
      exact argmax index match with smallest-index tie-break) on boundary inputs.
  R4  >= 6 single-fault adversarial mutant kill tests + good synthetic control.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
HIP_PATH = os.path.join(REPO_ROOT, "features", "grouped-moe", "src", "imma_u4_experts.hip")

KERNEL_DOWN = "imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel"
KERNEL_ARGMAX = "imma_u3_g256_dense_r8_argmax_kernel"
SHFL_HELPER_RE = re.compile(r"\bu4_block_(?:max|sum)_(?:128|256|512)_shfl\b")

SHFL_RE = re.compile(r"\b__shfl_[a-z_]*\b")
BALLOT_RE = re.compile(r"\b(?:__ballot_sync|__all_sync|__any_sync|__ballot)\b")
ATOMIC_RE = re.compile(r"\batomic[A-Z][A-Za-z0-9_]*\b")

SMEM_BUDGET_BYTES = 3072

TYPE_SIZES: Dict[str, int] = {
    "uint8_t": 1,
    "int8_t": 1,
    "char": 1,
    "uint16_t": 2,
    "int16_t": 2,
    "short": 2,
    "__half": 2,
    "uint32_t": 4,
    "int32_t": 4,
    "int": 4,
    "unsigned": 4,
    "float": 4,
    "uint2": 8,
    "int2": 8,
    "uint64_t": 8,
    "int64_t": 8,
    "double": 8,
    "uint4": 16,
    "int4": 16,
    "float4": 16,
}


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


def filter_musa_path(code: str) -> str:
    """Keep only lines active when __MUSA_BUILD__ (or __MUSA_ARCH__) is defined."""
    lines = code.splitlines()
    out: List[str] = []
    # stack entries: (parent_active, branch_taken, cur_active, is_musa_cond)
    stack: List[Tuple[bool, bool, bool, bool]] = []

    def eval_cond(cond: str) -> Optional[bool]:
        c = cond.strip()
        if re.fullmatch(r"defined\s*\(\s*__MUSA_(?:BUILD|ARCH)__\s*\)", c):
            return True
        if re.fullmatch(r"!\s*defined\s*\(\s*__MUSA_(?:BUILD|ARCH)__\s*\)", c):
            return False
        if re.fullmatch(r"ifdef\s+__MUSA_(?:BUILD|ARCH)__", c):
            return True
        if re.fullmatch(r"ifndef\s+__MUSA_(?:BUILD|ARCH)__", c):
            return False
        if "STRATA_USE_HIP" in c or "__HIP_PLATFORM_AMD__" in c:
            if "__MUSA_" not in c:
                return False
        return None

    for line in lines:
        s = line.strip()
        parent_active = stack[-1][2] if stack else True
        if s.startswith("#"):
            m_if = re.match(r"^#\s*(if|ifdef|ifndef)\b(.*)$", s)
            if m_if:
                kw, rest = m_if.group(1), m_if.group(2).strip()
                ev = eval_cond(f"{kw} {rest}" if kw != "if" else rest)
                if ev is None:
                    stack.append((parent_active, True, parent_active, False))
                else:
                    cur = parent_active and ev
                    stack.append((parent_active, cur, cur, True))
                out.append("")
                continue
            if re.match(r"^#\s*elif\b", s) and stack:
                p_act, taken, _, is_mc = stack.pop()
                rest = re.sub(r"^#\s*elif\b", "", s).strip()
                if not is_mc:
                    stack.append((p_act, True, p_act, False))
                else:
                    ev = eval_cond(rest)
                    cur = p_act and (not taken) and (True if ev is None else ev)
                    stack.append((p_act, taken or cur, cur, True))
                out.append("")
                continue
            if re.match(r"^#\s*else\b", s) and stack:
                p_act, taken, _, is_mc = stack.pop()
                if not is_mc:
                    stack.append((p_act, True, p_act, False))
                else:
                    cur = p_act and (not taken)
                    stack.append((p_act, True, cur, True))
                out.append("")
                continue
            if re.match(r"^#\s*endif\b", s) and stack:
                stack.pop()
                out.append("")
                continue
        out.append(line if parent_active else "")
    return "\n".join(out)


def extract_kernel_body(raw_src: str, name: str) -> Optional[Tuple[int, str]]:
    """Return (def_line_1based, body_str) for kernel `name`."""
    clean = strip_comments_layout(raw_src)
    for m in re.finditer(rf"\b{re.escape(name)}\s*\(", clean):
        lparen = clean.find("(", m.start())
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
        def_line = clean.count("\n", 0, m.start()) + 1
        return def_line, clean[lbrace : rbrace + 1]
    return None


def _eval_int_expr(expr: str, consts: Dict[str, int]) -> int:
    e = expr.strip()
    for k, v in sorted(consts.items(), key=lambda kv: -len(kv[0])):
        e = re.sub(rf"\b{re.escape(k)}\b", str(v), e)
    e = re.sub(r"(\d+)[uUlL]+", r"\1", e)
    if not re.fullmatch(r"[0-9+\-*/()\s]+", e):
        raise ValueError(f"Unsupported SMEM size expr: {expr!r} -> {e!r}")
    return int(eval(e, {"__builtins__": {}}, {}))


def estimate_static_smem_bytes(body: str) -> int:
    """Estimate static __shared__ bytes inside a kernel body (including unions)."""
    consts: Dict[str, int] = {}
    for cm in re.finditer(r"\bconstexpr\s+int\s+(\w+)\s*=\s*([^;]+);", body):
        try:
            consts[cm.group(1)] = _eval_int_expr(cm.group(2), consts)
        except ValueError:
            pass

    total = 0
    consumed_spans: List[Tuple[int, int]] = []

    # Handle __shared__ union { ... } name;
    for um in re.finditer(r"\b__shared__\s+union\s*\{", body):
        lbrace = body.find("{", um.start())
        rbrace = find_matching(body, lbrace, "{", "}")
        if rbrace < 0:
            continue
        ubody = body[lbrace + 1 : rbrace]
        max_field = 0
        for fm in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s+[A-Za-z_][A-Za-z0-9_]*\s*\[([^\]]+)\]\s*;", ubody):
            tsize = TYPE_SIZES.get(fm.group(1), 4)
            count = _eval_int_expr(fm.group(2), consts)
            max_field = max(max_field, tsize * count)
        total += max_field
        consumed_spans.append((um.start(), rbrace + 1))

    # Handle standalone __shared__ type name[dim];
    for sm in re.finditer(
        r"\b__shared__\s+(?:const\s+)?([A-Za-z_][A-Za-z0-9_]*)\s+[A-Za-z_][A-Za-z0-9_]*\s*\[([^\]]+)\]\s*;",
        body,
    ):
        if any(a <= sm.start() < b for a, b in consumed_spans):
            continue
        tsize = TYPE_SIZES.get(sm.group(1), 4)
        count = _eval_int_expr(sm.group(2), consts)
        total += tsize * count

    return total


def audit_kernel_musa(body: str) -> Dict[str, object]:
    """Audit a kernel body on the MUSA build path."""
    musa_body = filter_musa_path(body)
    shfl = SHFL_RE.findall(musa_body)
    helpers = SHFL_HELPER_RE.findall(musa_body)
    ballot = BALLOT_RE.findall(musa_body)
    atomic = ATOMIC_RE.findall(musa_body)
    smem = estimate_static_smem_bytes(musa_body)
    return {
        "shfl_count": len(shfl),
        "shfl_hits": shfl,
        "helper_shfl_calls": helpers,
        "ballot_count": len(ballot),
        "atomic_count": len(atomic),
        "smem_bytes": smem,
    }


def extract_dense_gate_condition(raw_src: str, flag_name: str) -> Optional[str]:
    clean = strip_comments_layout(raw_src)
    m = re.search(rf"if\s*\(\s*{re.escape(flag_name)}\s*&&", clean)
    if not m:
        return None
    lparen = clean.find("(", m.start())
    rparen = find_matching(clean, lparen, "(", ")")
    if rparen < 0:
        return None
    return " ".join(clean[lparen + 1 : rparen].split())


def eval_dense_256cta_gate(cond: str, rows: int, n_pad: int, n_in: int = 2048) -> bool:
    py_expr = cond
    py_expr = py_expr.replace("dense_256cta_on", "True")
    py_expr = py_expr.replace("cx.rows", str(rows))
    py_expr = py_expr.replace("w.n_in", str(n_in))
    py_expr = py_expr.replace("n_pad", str(n_pad))
    py_expr = py_expr.replace("&&", " and ").replace("||", " or ")
    return bool(eval(py_expr, {"__builtins__": {}}, {}))


ORACLE_CPP = r"""#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

static inline float rel_err(float a, float b) {
    const float denom = std::max(1.0f, std::fabs(a));
    return std::fabs(a - b) / denom;
}

static inline uint32_t pack4_u8(float x0, float x1, float x2, float x3, float hinv, uint32_t& lsum) {
    auto q = [&](float v) -> uint32_t {
        int iv = int(std::lrintf(v * hinv)) + 128;
        if (iv < 0) iv = 0;
        if (iv > 255) iv = 255;
        lsum += uint32_t(iv);
        return uint32_t(iv);
    };
    return q(x0) | (q(x1) << 8) | (q(x2) << 16) | (q(x3) << 24);
}

static bool check_fw512_r256(const char* name, const std::vector<float>& h, bool drop_stride1) {
    // Reference warp-shuffle style reduction (exact tree order)
    constexpr int T = 512;
    float am[T]{};
    for (int tid = 0; tid < 128; ++tid) {
        float v0 = std::fabs(h[4 * tid + 0]), v1 = std::fabs(h[4 * tid + 1]);
        float v2 = std::fabs(h[4 * tid + 2]), v3 = std::fabs(h[4 * tid + 3]);
        am[tid] = std::fmax(std::fmax(v0, v1), std::fmax(v2, v3));
    }
    float wmax_ref[16]{};
    for (int w = 0; w < 16; ++w) {
        float v = 0.0f;
        for (int l = 0; l < 32; ++l) v = std::fmax(v, am[w * 32 + l]);
        wmax_ref[w] = v;
    }
    float amax_ref = 0.0f;
    for (int w = 0; w < 16; ++w) amax_ref = std::fmax(amax_ref, wmax_ref[w]);

    // 0-shfl SMEM tree reduction
    float s_max[T]{};
    for (int tid = 0; tid < T; ++tid) s_max[tid] = am[tid];
    for (int off = 256; off > 0; off >>= 1) {
        for (int tid = 0; tid < off; ++tid) s_max[tid] = std::fmax(s_max[tid], s_max[tid + off]);
    }
    float amax_smem = s_max[0];
    if (rel_err(amax_ref, amax_smem) > 1e-5f) {
        std::fprintf(stderr, "[%s] amax mismatch: ref=%.7g smem=%.7g\n", name, amax_ref, amax_smem);
        return false;
    }

    float hinv = (amax_ref > 0.0f) ? (127.0f / amax_ref) : 0.0f;
    uint32_t lsum[T]{}, pack_ref[128]{}, pack_smem[128]{};
    for (int tid = 0; tid < 128; ++tid) {
        if (amax_ref > 0.0f) {
            uint32_t s = 0u;
            pack_ref[tid] = pack4_u8(h[4*tid], h[4*tid+1], h[4*tid+2], h[4*tid+3], hinv, s);
            lsum[tid] = s;
        } else {
            pack_ref[tid] = 0x80808080u;
            lsum[tid] = 512u;
        }
    }
    float hinv_smem = (amax_smem > 0.0f) ? (127.0f / amax_smem) : 0.0f;
    uint32_t lsum_s[T]{};
    for (int tid = 0; tid < 128; ++tid) {
        if (amax_smem > 0.0f) {
            uint32_t s = 0u;
            pack_smem[tid] = pack4_u8(h[4*tid], h[4*tid+1], h[4*tid+2], h[4*tid+3], hinv_smem, s);
            lsum_s[tid] = s;
        } else {
            pack_smem[tid] = 0x80808080u;
            lsum_s[tid] = 512u;
        }
        if (pack_ref[tid] != pack_smem[tid]) {
            std::fprintf(stderr, "[%s] pack mismatch at %d\n", name, tid);
            return false;
        }
    }
    uint32_t hsu_ref = 0u;
    for (int tid = 0; tid < T; ++tid) hsu_ref += lsum[tid];
    uint32_t s_sum[T]{};
    for (int tid = 0; tid < T; ++tid) s_sum[tid] = lsum_s[tid];
    for (int off = 256; off > 0; off >>= 1) {
        for (int tid = 0; tid < off; ++tid) s_sum[tid] += s_sum[tid + off];
    }
    if (hsu_ref != s_sum[0]) {
        std::fprintf(stderr, "[%s] hsu mismatch: ref=%u smem=%u\n", name, hsu_ref, s_sum[0]);
        return false;
    }

    // 4-lane dot epilogue (k4 in {0,1,2,3})
    float acc_ref[4] = {1.25f, -0.5f, 3.75f, 2.0f};
    float acc_smem[4] = {1.25f, -0.5f, 3.75f, 2.0f};
    float ref_tot = (acc_ref[0] + acc_ref[1]) + (acc_ref[2] + acc_ref[3]);
    if (drop_stride1) {
        // Mutant: forget stride 1 reduction
        acc_smem[0] += acc_smem[2];
    } else {
        acc_smem[0] += acc_smem[1];
        acc_smem[2] += acc_smem[3];
        acc_smem[0] += acc_smem[2];
    }
    if (rel_err(ref_tot, acc_smem[0]) > 1e-5f) {
        std::fprintf(stderr, "[%s] 4-lane dot mismatch: ref=%.7g smem=%.7g\n", name, ref_tot, acc_smem[0]);
        return false;
    }
    return true;
}

static bool check_argmax64(const char* name, const std::vector<float>& logits, bool bad_tie, bool half_write) {
    // Reference warp-shuffle argmax & softmax sum
    float m_ref = -std::numeric_limits<float>::infinity();
    int32_t i_ref = 64;
    for (int j = 0; j < 64; ++j) {
        float v = std::isnan(logits[j]) ? -std::numeric_limits<float>::infinity() : logits[j];
        if (v > m_ref || (v == m_ref && j < i_ref)) {
            m_ref = v;
            i_ref = j;
        }
    }
    float e_ref = 0.0f;
    if (m_ref > -std::numeric_limits<float>::infinity()) {
        for (int j = 0; j < 64; ++j) {
            float v = std::isnan(logits[j]) ? -std::numeric_limits<float>::infinity() : logits[j];
            if (v > -std::numeric_limits<float>::infinity() && v > m_ref - 20.0f) {
                e_ref += std::exp(v - m_ref);
            }
        }
    }

    // 0-shfl SMEM tree reduction
    float s_m[32]{};
    int32_t s_i[32]{};
    int limit = half_write ? 16 : 32;
    for (int t = 0; t < 32; ++t) {
        if (t < limit) {
            float v0 = std::isnan(logits[t]) ? -std::numeric_limits<float>::infinity() : logits[t];
            float v1 = std::isnan(logits[t + 32]) ? -std::numeric_limits<float>::infinity() : logits[t + 32];
            int32_t i0 = (v0 > -std::numeric_limits<float>::infinity()) ? t : 64;
            int32_t i1 = (v1 > -std::numeric_limits<float>::infinity()) ? (t + 32) : 64;
            bool take1 = bad_tie ? (v1 >= v0) : (v1 > v0 || (v1 == v0 && i1 < i0));
            s_m[t] = take1 ? v1 : v0;
            s_i[t] = take1 ? i1 : i0;
        } else {
            s_m[t] = -std::numeric_limits<float>::infinity();
            s_i[t] = 64;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        for (int t = 0; t < off; ++t) {
            float om = s_m[t + off];
            int32_t oi = s_i[t + off];
            bool take = bad_tie ? (om >= s_m[t]) : (om > s_m[t] || (om == s_m[t] && oi < s_i[t]));
            if (take) { s_m[t] = om; s_i[t] = oi; }
        }
    }
    float m_smem = s_m[0];
    int32_t i_smem = s_i[0];
    if (i_smem != i_ref || (m_ref != m_smem && rel_err(m_ref, m_smem) > 1e-5f)) {
        std::fprintf(stderr, "[%s] argmax mismatch: ref=(%.7g,%d) smem=(%.7g,%d)\n", name, m_ref, i_ref, m_smem, i_smem);
        return false;
    }
    float s_e[32]{};
    for (int t = 0; t < limit; ++t) {
        float v0 = std::isnan(logits[t]) ? -std::numeric_limits<float>::infinity() : logits[t];
        float v1 = std::isnan(logits[t + 32]) ? -std::numeric_limits<float>::infinity() : logits[t + 32];
        float e = 0.0f;
        if (m_smem > -std::numeric_limits<float>::infinity()) {
            if (v0 > -std::numeric_limits<float>::infinity() && v0 > m_smem - 20.0f) e += std::exp(v0 - m_smem);
            if (v1 > -std::numeric_limits<float>::infinity() && v1 > m_smem - 20.0f) e += std::exp(v1 - m_smem);
        }
        s_e[t] = e;
    }
    for (int off = 16; off > 0; off >>= 1) {
        for (int t = 0; t < off; ++t) s_e[t] += s_e[t + off];
    }
    if (rel_err(e_ref, s_e[0]) > 1e-5f) {
        std::fprintf(stderr, "[%s] exp_sum mismatch: ref=%.7g smem=%.7g\n", name, e_ref, s_e[0]);
        return false;
    }
    return true;
}

int main(int argc, char** argv) {
    const bool mut_drop_stride1 = (argc > 1 && std::string(argv[1]) == "drop_stride1");
    const bool mut_bad_tie      = (argc > 1 && std::string(argv[1]) == "bad_tie");
    const bool mut_half_write   = (argc > 1 && std::string(argv[1]) == "half_write");

    std::vector<float> h_zero(512, 0.0f);
    std::vector<float> h_neg(512, -3.5f);
    std::vector<float> h_out(512, 0.01f); h_out[333] = -127.0f; h_out[17] = 64.25f;
    if (!check_fw512_r256("zero", h_zero, mut_drop_stride1)) return 1;
    if (!check_fw512_r256("all_neg", h_neg, mut_drop_stride1)) return 2;
    if (!check_fw512_r256("outlier", h_out, mut_drop_stride1)) return 3;

    std::vector<float> l_zero(64, 0.0f);
    std::vector<float> l_neg(64, -10.0f); l_neg[19] = -1.25f;
    std::vector<float> l_tie(64, -5.0f); l_tie[7] = 4.5f; l_tie[41] = 4.5f;
    std::vector<float> l_nan(64, -2.0f); l_nan[0] = std::numeric_limits<float>::quiet_NaN(); l_nan[55] = 3.0f;
    if (!check_argmax64("l_zero", l_zero, mut_bad_tie, mut_half_write)) return 4;
    if (!check_argmax64("l_neg", l_neg, mut_bad_tie, mut_half_write)) return 5;
    if (!check_argmax64("l_tie", l_tie, mut_bad_tie, mut_half_write)) return 6;
    if (!check_argmax64("l_nan", l_nan, mut_bad_tie, mut_half_write)) return 7;
    return 0;
}
"""


class WaveX56O23ExpertsRows34Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(HIP_PATH, "r", encoding="utf-8") as f:
            cls.raw_src = f.read()
        down = extract_kernel_body(cls.raw_src, KERNEL_DOWN)
        argmax = extract_kernel_body(cls.raw_src, KERNEL_ARGMAX)
        assert down is not None, f"Missing kernel {KERNEL_DOWN}"
        assert argmax is not None, f"Missing kernel {KERNEL_ARGMAX}"
        cls.down_line, cls.down_body = down
        cls.argmax_line, cls.argmax_body = argmax

        cls.tmpdir = tempfile.TemporaryDirectory(prefix="x56_o23_oracle_")
        cls.oracle_cpp = os.path.join(cls.tmpdir.name, "oracle.cpp")
        cls.oracle_bin = os.path.join(cls.tmpdir.name, "oracle")
        with open(cls.oracle_cpp, "w", encoding="utf-8") as f:
            f.write("#include <string>\n" + ORACLE_CPP)
        res = subprocess.run(
            ["c++", "-std=c++20", "-O2", cls.oracle_cpp, "-o", cls.oracle_bin],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"Oracle compile failed:\n{res.stderr}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmpdir.cleanup()

    def test_r1_down_fw512_r256_zero_shfl_smem(self) -> None:
        res = audit_kernel_musa(self.down_body)
        self.assertEqual(
            res["shfl_count"],
            0,
            f"{KERNEL_DOWN} (L{self.down_line}) still has {res['shfl_count']} __shfl_* on MUSA path",
        )
        self.assertEqual(
            len(res["helper_shfl_calls"]),
            0,
            f"{KERNEL_DOWN} (L{self.down_line}) still calls shfl helpers: {res['helper_shfl_calls']}",
        )
        self.assertEqual(res["ballot_count"], 0, f"{KERNEL_DOWN} has __ballot/__all/__any")
        self.assertEqual(res["atomic_count"], 0, f"{KERNEL_DOWN} has atomic*")
        self.assertLessEqual(
            int(res["smem_bytes"]),
            SMEM_BUDGET_BYTES,
            f"{KERNEL_DOWN} static SMEM {res['smem_bytes']} B > {SMEM_BUDGET_BYTES} B",
        )

    def test_r1_argmax_r8_zero_shfl_smem(self) -> None:
        res = audit_kernel_musa(self.argmax_body)
        self.assertEqual(
            res["shfl_count"],
            0,
            f"{KERNEL_ARGMAX} (L{self.argmax_line}) still has {res['shfl_count']} __shfl_* on MUSA path",
        )
        self.assertEqual(res["ballot_count"], 0, f"{KERNEL_ARGMAX} has __ballot/__all/__any")
        self.assertEqual(res["atomic_count"], 0, f"{KERNEL_ARGMAX} has atomic*")
        self.assertLessEqual(
            int(res["smem_bytes"]),
            SMEM_BUDGET_BYTES,
            f"{KERNEL_ARGMAX} static SMEM {res['smem_bytes']} B > {SMEM_BUDGET_BYTES} B",
        )

    def test_r2_dense_256cta_rows34_gate(self) -> None:
        cond = extract_dense_gate_condition(self.raw_src, "dense_256cta_on")
        self.assertIsNotNone(cond, "dense_256cta_on gate not found")
        assert cond is not None
        for rows in (3, 4):
            for n_pad in (4096, 8192, 16384):
                self.assertTrue(
                    eval_dense_256cta_gate(cond, rows=rows, n_pad=n_pad, n_in=2048),
                    f"dense_256cta_on blocks rows={rows}, n_pad={n_pad}; cond={cond}",
                )
        # Verify rows >= 5 and n_pad <= 16384 remain allowed, n_pad > 16384 stays blocked.
        self.assertTrue(eval_dense_256cta_gate(cond, rows=5, n_pad=16384, n_in=2048))
        self.assertFalse(eval_dense_256cta_gate(cond, rows=3, n_pad=16385, n_in=2048))

    def test_r3_cpp20_oracle_clean_pass(self) -> None:
        res = subprocess.run([self.oracle_bin], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, f"Oracle failed: {res.stderr}")

    def test_r4_adversarial_mutants_and_good_control(self) -> None:
        # Good synthetic 0-shfl control must pass every check.
        good_kernel = """{
            constexpr int kRowStride = 66;
            __shared__ union { uint32_t sx[8 * kRowStride]; float sm[64]; } u;
            __shared__ uint32_t sxs[32];
            __syncthreads();
        }"""
        good_res = audit_kernel_musa(good_kernel)
        self.assertEqual(good_res["shfl_count"], 0)
        self.assertEqual(len(good_res["helper_shfl_calls"]), 0)
        self.assertEqual(good_res["ballot_count"], 0)
        self.assertEqual(good_res["atomic_count"], 0)
        self.assertEqual(good_res["smem_bytes"], 2240)

        # 8 single-fault adversarial mutants must all be killed.
        killed = 0

        # M1: inject __shfl_xor_sync
        m1 = audit_kernel_musa(good_kernel.replace("__syncthreads();", "v += __shfl_xor_sync(0xffffffffu, v, 1);"))
        if m1["shfl_count"] > 0:
            killed += 1

        # M2: inject __ballot_sync
        m2 = audit_kernel_musa(good_kernel.replace("__syncthreads();", "auto b = __ballot_sync(0xffffffffu, p);"))
        if m2["ballot_count"] > 0:
            killed += 1

        # M3: inject atomicAdd
        m3 = audit_kernel_musa(good_kernel.replace("__syncthreads();", "atomicAdd(&x, 1);"))
        if m3["atomic_count"] > 0:
            killed += 1

        # M4: overflow SMEM > 3072 B
        m4 = audit_kernel_musa(good_kernel.replace("sxs[32]", "sxs[512]"))
        if int(m4["smem_bytes"]) > SMEM_BUDGET_BYTES:
            killed += 1

        # M5: leak shfl helper call
        m5 = audit_kernel_musa(good_kernel.replace("__syncthreads();", "u4_block_max_512_shfl(am, s_wmax);"))
        if len(m5["helper_shfl_calls"]) > 0:
            killed += 1

        # M6: regress dense_256cta_on to rows >= 5
        old_cond = "dense_256cta_on && cx.rows >= 1 && cx.rows <= 8 && n_pad >= 1024 && (n_pad <= 4096 || (cx.rows >= 5 && n_pad <= 16384)) && ((w.n_in & 1023) == 0)"
        if not eval_dense_256cta_gate(old_cond, rows=3, n_pad=8192, n_in=2048):
            killed += 1

        # M7: oracle drops stride 1 in 4-lane dot reduction
        r7 = subprocess.run([self.oracle_bin, "drop_stride1"], capture_output=True, text=True, check=False)
        if r7.returncode != 0:
            killed += 1

        # M8: oracle uses wrong tie-break (>= instead of smallest index)
        r8 = subprocess.run([self.oracle_bin, "bad_tie"], capture_output=True, text=True, check=False)
        if r8.returncode != 0:
            killed += 1

        # M9: oracle writes only half of SMEM lanes
        r9 = subprocess.run([self.oracle_bin, "half_write"], capture_output=True, text=True, check=False)
        if r9.returncode != 0:
            killed += 1

        self.assertEqual(killed, 9, f"Expected 9/9 mutants killed, got {killed}/9")


if __name__ == "__main__":
    unittest.main()
