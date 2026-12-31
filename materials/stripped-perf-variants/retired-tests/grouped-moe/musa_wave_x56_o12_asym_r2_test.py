#!/usr/bin/env python3
"""Adversarial QA TDD RED suite for O-12 (`imma_gr_u4_asym.hip` R=2 path).

Targets audited (read-only):
  features/grouped-moe/src/imma_gr_u4_asym.hip
    - imma_gr_finish_up_gate_mean_u4_asym_128cta_rN_kernel (line ~1719; 9 __shfl_xor_sync at ~1848-1879)
    - imma_gr_finish_up_gate_mean_u4_asym_64cta_rN_kernel  (line ~2144; 9 __shfl_xor_sync at ~2259-2290)

Contract requirements:
  R1  0 __shfl_* in both finish_up kernels (the 9 shuffle sites replaced by SMEM reduction).
  R2  0 __ballot_sync / __all_sync / __any_sync and 0 atomic* in both finish_up kernels.
  R3  R=2 finish_up SMEM budget <= 3072 B and __launch_bounds__(256, 4) + <= 48 VGPR target.
  R4  C++20 standalone numerical oracle comparing reference warp-shuffle reduction
      vs 0-shfl SMEM reduction on boundary inputs (rel err <= 1e-5 for lo_sc/gsum/out_inj,
      exact match for packed u8 s_lo) for both G=64 and G=128.
  R5  At least 6 single-fault adversarial mutants are killed by the contract/oracle checks.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from typing import List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
HIP_PATH = os.path.join(REPO_ROOT, "features", "grouped-moe", "src", "imma_gr_u4_asym.hip")

KERNEL_128 = "imma_gr_finish_up_gate_mean_u4_asym_128cta_rN_kernel"
KERNEL_64 = "imma_gr_finish_up_gate_mean_u4_asym_64cta_rN_kernel"

SHFL_RE = re.compile(r"\b__shfl_[a-z_]*\b")
BALLOT_RE = re.compile(r"\b(?:__ballot_sync|__all_sync|__any_sync|__ballot)\b")
ATOMIC_RE = re.compile(r"\batomic[A-Z][A-Za-z0-9_]*\b")

SMEM_BUDGET_BYTES = 3072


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
    """Return (def_start, header_window, body) for kernel `name`."""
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
        header_window = raw_src[max(0, m.start() - 1200) : lbrace]
        return m.start(), header_window, clean[lbrace + 1 : rbrace]
    return None


def estimate_r2_smem_bytes(body: str, g: int = 128, r: int = 2, update_r: bool = True) -> int:
    """Conservatively estimate static __shared__ bytes for R=2 specialization."""
    k_up_groups = 256 // g
    total = 0

    def eval_len(expr: str) -> int:
        e = expr.strip()
        e = e.replace("UPDATE_R ? (R * 4) : 1", str(r * 4 if update_r else 1))
        e = e.replace("kUpGroups", str(k_up_groups))
        e = re.sub(r"\bR\b", str(r), e)
        e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
        if re.search(r"[A-Za-z_]", e):
            raise ValueError(f"unparsed SMEM array expression: {expr!r}")
        return int(eval(e, {"__builtins__": {}}, {}))

    # Handle __shared__ union { ... } name;
    i = 0
    masked = list(body)
    for m in re.finditer(r"__shared__\s+union\s*\{", body):
        lbrace = body.find("{", m.start())
        rbrace = find_matching(body, lbrace, "{", "}")
        if rbrace < 0:
            continue
        ubody = body[lbrace + 1 : rbrace]
        umax = 0
        for dm in re.finditer(r"\b(uint32_t|int32_t|float|uint16_t|int16_t|uint8_t|int8_t)\s+\w+\s*\[([^\]]+)\]\s*;", ubody):
            ty, len_expr = dm.group(1), dm.group(2)
            sz = 4 if ty in ("uint32_t", "int32_t", "float") else (2 if "16" in ty else 1)
            umax = max(umax, sz * eval_len(len_expr))
        total += umax
        for k in range(m.start(), rbrace + 1):
            masked[k] = " "
    rest = "".join(masked)
    for dm in re.finditer(r"__shared__\s+(?:alignas\([^)]+\)\s*)?(uint32_t|int32_t|float|uint16_t|int16_t|uint8_t|int8_t)\s+\w+\s*\[([^\]]+)\]\s*;", rest):
        ty, len_expr = dm.group(1), dm.group(2)
        sz = 4 if ty in ("uint32_t", "int32_t", "float") else (2 if "16" in ty else 1)
        total += sz * eval_len(len_expr)
    return total


def check_kernel_0shfl(body: str) -> Tuple[bool, List[str]]:
    shfls = SHFL_RE.findall(body)
    notes: List[str] = []
    if shfls:
        notes.append(f"found {len(shfls)} forbidden __shfl_* calls: {sorted(set(shfls))}")
        return False, notes
    notes.append("0 __shfl_* calls")
    return True, notes


def check_kernel_no_ballot_atomic(body: str) -> Tuple[bool, List[str]]:
    ballots = BALLOT_RE.findall(body)
    atomics = ATOMIC_RE.findall(body)
    notes: List[str] = []
    ok = True
    if ballots:
        ok = False
        notes.append(f"found {len(ballots)} ballot/vote calls: {sorted(set(ballots))}")
    if atomics:
        ok = False
        notes.append(f"found {len(atomics)} atomic calls: {sorted(set(atomics))}")
    if ok:
        notes.append("0 ballot/vote, 0 atomic")
    return ok, notes


def check_kernel_smem_and_vgpr(header_window: str, body: str) -> Tuple[bool, List[str]]:
    notes: List[str] = []
    ok = True
    clean_hdr = strip_comments_layout(header_window)
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", clean_hdr):
        ok = False
        notes.append("missing __launch_bounds__(256, 4)")
    if not re.search(r"<=\s*48\s*VGPR", header_window):
        ok = False
        notes.append("missing <= 48 VGPR target comment/contract")
    try:
        smem_bytes = estimate_r2_smem_bytes(body, g=128, r=2, update_r=True)
        notes.append(f"R=2_G128_smem={smem_bytes}B")
        if smem_bytes <= 0 or smem_bytes > SMEM_BUDGET_BYTES:
            ok = False
            notes.append(f"SMEM {smem_bytes}B outside (0, {SMEM_BUDGET_BYTES}]")
    except ValueError as exc:
        ok = False
        notes.append(str(exc))
    if not re.search(r"__syncthreads\s*\(", body):
        ok = False
        notes.append("missing __syncthreads() barrier")
    return ok, notes


CPP_ORACLE_SRC = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static inline float siluf(float x) {
    return x / (1.0f + std::exp(-x));
}

struct FinishOut {
    float lo_sc = 0.0f;
    uint32_t s_lo[64]{};
    float s_lo_gsum[4]{};
    float out_inj[4]{};
};

template <int G>
static FinishOut run_finish_row_ref_shfl(
    const float* pbase, int part_stride, int hc_lr,
    float down_out_scale, float up_out_scale, bool fused_inj) {
    FinishOut out{};
    constexpr int kUpGroups = 256 / G;
    const size_t ps = static_cast<size_t>(part_stride);
    float y[32][8]{};
    float am_lane[32]{};

    for (int lane = 0; lane < 32; ++lane) {
        const int col0 = lane * 8;
        if (fused_inj && lane < 4) {
            const int col = hc_lr + lane;
            const float sum4 = pbase[0u * ps + static_cast<size_t>(col)]
                             + pbase[1u * ps + static_cast<size_t>(col)]
                             + pbase[2u * ps + static_cast<size_t>(col)]
                             + pbase[3u * ps + static_cast<size_t>(col)];
            out.out_inj[lane] = sum4 * down_out_scale;
        }
        float am = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const int col = col0 + j;
            if (col < hc_lr) {
                const float s = ((pbase[0u * ps + static_cast<size_t>(col)] + pbase[1u * ps + static_cast<size_t>(col)])
                               + pbase[2u * ps + static_cast<size_t>(col)]) + pbase[3u * ps + static_cast<size_t>(col)];
                y[lane][j] = siluf((s * down_out_scale) * 0.25f);
                am = std::fmax(am, std::fabs(y[lane][j]));
            }
        }
        am_lane[lane] = am;
    }
    // Reference butterfly xor-shuffle reduction (offsets 16, 8, 4, 2, 1)
    for (int off : {16, 8, 4, 2, 1}) {
        float tmp[32]{};
        for (int lane = 0; lane < 32; ++lane) {
            tmp[lane] = std::fmax(am_lane[lane], am_lane[lane ^ off]);
        }
        for (int lane = 0; lane < 32; ++lane) am_lane[lane] = tmp[lane];
    }
    const float am = am_lane[0];
    const float lo_sc = ((am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
    const float lo_inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    out.lo_sc = lo_sc;

    int qs_lane[32]{};
    for (int lane = 0; lane < 32; ++lane) {
        const int col0 = lane * 8;
        if (col0 < hc_lr && am > 0.0f) {
            auto q1 = [&](float yv) -> int {
                return std::max(-127, std::min(127, static_cast<int>(std::nearbyint(yv * lo_inv))));
            };
            const int q0 = q1(y[lane][0]), q1v = q1(y[lane][1]), q2 = q1(y[lane][2]), q3 = q1(y[lane][3]);
            const int q4 = q1(y[lane][4]), q5 = q1(y[lane][5]), q6 = q1(y[lane][6]), q7 = q1(y[lane][7]);
            out.s_lo[lane * 2 + 0] = static_cast<uint32_t>(q0 + 128) | (static_cast<uint32_t>(q1v + 128) << 8)
                                   | (static_cast<uint32_t>(q2 + 128) << 16) | (static_cast<uint32_t>(q3 + 128) << 24);
            out.s_lo[lane * 2 + 1] = static_cast<uint32_t>(q4 + 128) | (static_cast<uint32_t>(q5 + 128) << 8)
                                   | (static_cast<uint32_t>(q6 + 128) << 16) | (static_cast<uint32_t>(q7 + 128) << 24);
            qs_lane[lane] = (q0 + q1v + q2 + q3) + (q4 + q5 + q6 + q7);
        } else {
            out.s_lo[lane * 2 + 0] = 0x80808080u;
            out.s_lo[lane * 2 + 1] = 0x80808080u;
        }
    }
    for (int off : {1, 2, 4}) {
        int tmp[32]{};
        for (int lane = 0; lane < 32; ++lane) tmp[lane] = qs_lane[lane] + qs_lane[lane ^ off];
        for (int lane = 0; lane < 32; ++lane) qs_lane[lane] = tmp[lane];
    }
    if constexpr (G == 64) {
        for (int lane = 0; lane < 32; ++lane) {
            if ((lane & 7) == 0) out.s_lo_gsum[lane >> 3] = static_cast<float>(qs_lane[lane]) * 0.25f;
        }
    } else {
        int tmp[32]{};
        for (int lane = 0; lane < 32; ++lane) tmp[lane] = qs_lane[lane] + qs_lane[lane ^ 8];
        for (int lane = 0; lane < 32; ++lane) qs_lane[lane] = tmp[lane];
        for (int lane = 0; lane < 32; ++lane) {
            if ((lane & 15) == 0) out.s_lo_gsum[lane >> 4] = static_cast<float>(qs_lane[lane]) * 0.25f;
        }
    }
    (void)kUpGroups;
    return out;
}

template <int G>
static FinishOut run_finish_row_smem_0shfl(
    const float* pbase, int part_stride, int hc_lr,
    float down_out_scale, float up_out_scale, bool fused_inj, int idx_bug, float scale_bug) {
    FinishOut out{};
    const size_t ps = static_cast<size_t>(part_stride);
    float y[32][8]{};
    float s_red[33]{};
    int s_qs[32]{};

    for (int lane = 0; lane < 32; ++lane) {
        const int col0 = lane * 8;
        if (fused_inj && lane < 4) {
            const int col = hc_lr + lane;
            const float sum4 = pbase[0u * ps + static_cast<size_t>(col)]
                             + pbase[1u * ps + static_cast<size_t>(col)]
                             + pbase[2u * ps + static_cast<size_t>(col)]
                             + pbase[3u * ps + static_cast<size_t>(col)];
            out.out_inj[lane] = sum4 * down_out_scale;
        }
        float am = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const int col = col0 + j;
            if (col < hc_lr) {
                const float s = ((pbase[0u * ps + static_cast<size_t>(col)] + pbase[1u * ps + static_cast<size_t>(col)])
                               + pbase[2u * ps + static_cast<size_t>(col)]) + pbase[3u * ps + static_cast<size_t>(col)];
                y[lane][j] = siluf((s * down_out_scale) * 0.25f);
                am = std::fmax(am, std::fabs(y[lane][j]));
            }
        }
        s_red[lane] = am;
    }
    // 0-shfl SMEM tree reduction (offsets 16, 8, 4, 2, 1)
    for (int stride = 16; stride >= 1; stride >>= 1) {
        for (int lane = 0; lane < stride; ++lane) {
            s_red[lane] = std::fmax(s_red[lane], s_red[lane + stride + idx_bug]);
        }
    }
    const float am = s_red[0];
    const float qmax = 127.0f * scale_bug;
    const float lo_sc = ((am > 0.0f) ? (am * (1.0f / qmax)) : 0.0f) * up_out_scale;
    const float lo_inv = (am > 0.0f) ? (qmax / am) : 0.0f;
    out.lo_sc = lo_sc;

    for (int lane = 0; lane < 32; ++lane) {
        const int col0 = lane * 8;
        if (col0 < hc_lr && am > 0.0f) {
            auto q1 = [&](float yv) -> int {
                return std::max(-127, std::min(127, static_cast<int>(std::nearbyint(yv * lo_inv))));
            };
            const int q0 = q1(y[lane][0]), q1v = q1(y[lane][1]), q2 = q1(y[lane][2]), q3 = q1(y[lane][3]);
            const int q4 = q1(y[lane][4]), q5 = q1(y[lane][5]), q6 = q1(y[lane][6]), q7 = q1(y[lane][7]);
            out.s_lo[lane * 2 + 0] = static_cast<uint32_t>(q0 + 128) | (static_cast<uint32_t>(q1v + 128) << 8)
                                   | (static_cast<uint32_t>(q2 + 128) << 16) | (static_cast<uint32_t>(q3 + 128) << 24);
            out.s_lo[lane * 2 + 1] = static_cast<uint32_t>(q4 + 128) | (static_cast<uint32_t>(q5 + 128) << 8)
                                   | (static_cast<uint32_t>(q6 + 128) << 16) | (static_cast<uint32_t>(q7 + 128) << 24);
            s_qs[lane] = (q0 + q1v + q2 + q3) + (q4 + q5 + q6 + q7);
        } else {
            out.s_lo[lane * 2 + 0] = 0x80808080u;
            out.s_lo[lane * 2 + 1] = 0x80808080u;
            s_qs[lane] = 0;
        }
    }
    constexpr int kGroupLanes = (G == 64) ? 8 : 16;
    constexpr int kGroups = 32 / kGroupLanes;
    for (int g = 0; g < kGroups; ++g) {
        int sum = 0;
        for (int k = 0; k < kGroupLanes; ++k) sum += s_qs[g * kGroupLanes + k];
        out.s_lo_gsum[g] = static_cast<float>(sum) * 0.25f;
    }
    return out;
}

static float rel_err(float a, float b) {
    const float denom = std::fmax(1.0f, std::fabs(a));
    return std::fabs(a - b) / denom;
}

static int verify_case(const char* name, const std::vector<float>& p, int part_stride, int hc_lr,
                       float down_sc, float up_sc, int idx_bug, float scale_bug) {
    auto check = [&](auto tag) -> int {
        constexpr int G = decltype(tag)::value;
        const FinishOut ref = run_finish_row_ref_shfl<G>(p.data(), part_stride, hc_lr, down_sc, up_sc, true);
        const FinishOut got = run_finish_row_smem_0shfl<G>(p.data(), part_stride, hc_lr, down_sc, up_sc, true, idx_bug, scale_bug);
        if (rel_err(ref.lo_sc, got.lo_sc) > 1e-5f) {
            std::fprintf(stderr, "FAIL %s G=%d lo_sc ref=%g got=%g\n", name, G, ref.lo_sc, got.lo_sc);
            return 1;
        }
        for (int i = 0; i < 64; ++i) {
            if (ref.s_lo[i] != got.s_lo[i]) {
                std::fprintf(stderr, "FAIL %s G=%d s_lo[%d] ref=0x%08x got=0x%08x\n", name, G, i, ref.s_lo[i], got.s_lo[i]);
                return 1;
            }
        }
        for (int g = 0; g < 256 / G; ++g) {
            if (rel_err(ref.s_lo_gsum[g], got.s_lo_gsum[g]) > 1e-5f) {
                std::fprintf(stderr, "FAIL %s G=%d gsum[%d] ref=%g got=%g\n", name, G, g, ref.s_lo_gsum[g], got.s_lo_gsum[g]);
                return 1;
            }
        }
        for (int i = 0; i < 4; ++i) {
            if (rel_err(ref.out_inj[i], got.out_inj[i]) > 1e-5f) {
                std::fprintf(stderr, "FAIL %s G=%d out_inj[%d] ref=%g got=%g\n", name, G, i, ref.out_inj[i], got.out_inj[i]);
                return 1;
            }
        }
        return 0;
    };
    if (check(std::integral_constant<int, 64>{})) return 1;
    if (check(std::integral_constant<int, 128>{})) return 1;
    return 0;
}

int main(int argc, char** argv) {
    const int idx_bug = (argc > 1) ? std::atoi(argv[1]) : 0;
    const float scale_bug = (argc > 2) ? static_cast<float>(std::atof(argv[2])) : 1.0f;
    const int hc_lr = 256;
    const int ps = 260;

    std::vector<float> zero(static_cast<size_t>(4 * ps), 0.0f);
    if (verify_case("zero", zero, ps, hc_lr, 1.0f, 1.0f, idx_bug, scale_bug)) return 1;

    std::vector<float> neg(static_cast<size_t>(4 * ps), -0.75f);
    if (verify_case("all_neg", neg, ps, hc_lr, 0.5f, 1.25f, idx_bug, scale_bug)) return 1;

    std::vector<float> outlier(static_cast<size_t>(4 * ps), 0.1f);
    outlier[static_cast<size_t>(2 * ps + 254)] = 100.0f;
    outlier[static_cast<size_t>(3 * ps + 255)] = -50.0f;
    if (verify_case("outlier_100x", outlier, ps, hc_lr, 0.125f, 2.0f, idx_bug, scale_bug)) return 1;

    std::vector<float> extreme(static_cast<size_t>(4 * ps), 0.0f);
    for (int s = 0; s < 4; ++s) {
        for (int c = 0; c < ps; ++c) {
            const float sign = ((s + c) & 1) ? -1.0f : 1.0f;
            extreme[static_cast<size_t>(s * ps + c)] = sign * (0.01f * static_cast<float>(c + 1));
        }
    }
    if (verify_case("extreme_scale", extreme, ps, hc_lr, 1e-3f, 1e3f, idx_bug, scale_bug)) return 1;

    std::printf("ORACLE_PASS\n");
    return 0;
}
"""


GOOD_SYNTHETIC_KERNEL = r"""
// 0-shfl SMEM finish_up reduction target: <= 48 VGPR, raw SMEM <= 3072 B
template <int G, int R, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_gate_mean_u4_asym_128cta_rN_kernel(float* partials) {
    __shared__ union {
        uint32_t s_lo[R * 64];
        float s_mix[R * 64];
        float s_red[512];
    } buf;
    __shared__ float s_lo_sc[R];
    __shared__ float s_lo_gsum[R * kUpGroups];
    __shared__ float s_gw[UPDATE_R ? (R * 4) : 1];
    __syncthreads();
    buf.s_red[threadIdx.x] = partials[threadIdx.x];
    __syncthreads();
}
"""


class TestO12AsymR2LiveContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(HIP_PATH, "r", encoding="utf-8") as f:
            cls.hip = f.read()

    def test_r1_128cta_zero_shfl(self) -> None:
        found = extract_kernel(self.hip, KERNEL_128)
        self.assertIsNotNone(found, f"{KERNEL_128} not found")
        _, _, body = found
        ok, notes = check_kernel_0shfl(body)
        print(f"[O12 128cta R1] {' | '.join(notes)}", flush=True)
        self.assertTrue(ok, f"RED {KERNEL_128}: {'; '.join(notes)}")

    def test_r1_64cta_zero_shfl(self) -> None:
        found = extract_kernel(self.hip, KERNEL_64)
        self.assertIsNotNone(found, f"{KERNEL_64} not found")
        _, _, body = found
        ok, notes = check_kernel_0shfl(body)
        print(f"[O12 64cta R1] {' | '.join(notes)}", flush=True)
        self.assertTrue(ok, f"RED {KERNEL_64}: {'; '.join(notes)}")

    def test_r2_no_ballot_or_atomic(self) -> None:
        for name in (KERNEL_128, KERNEL_64):
            with self.subTest(kernel=name):
                found = extract_kernel(self.hip, name)
                self.assertIsNotNone(found, f"{name} not found")
                _, _, body = found
                ok, notes = check_kernel_no_ballot_atomic(body)
                self.assertTrue(ok, f"RED {name}: {'; '.join(notes)}")

    def test_r3_128cta_smem_and_vgpr48_target(self) -> None:
        found = extract_kernel(self.hip, KERNEL_128)
        self.assertIsNotNone(found, f"{KERNEL_128} not found")
        _, hdr, body = found
        ok, notes = check_kernel_smem_and_vgpr(hdr, body)
        print(f"[O12 128cta R3] {' | '.join(notes)}", flush=True)
        self.assertTrue(ok, f"RED {KERNEL_128}: {'; '.join(notes)}")

    def test_r3_64cta_smem_and_vgpr48_target(self) -> None:
        found = extract_kernel(self.hip, KERNEL_64)
        self.assertIsNotNone(found, f"{KERNEL_64} not found")
        _, hdr, body = found
        ok, notes = check_kernel_smem_and_vgpr(hdr, body)
        print(f"[O12 64cta R3] {' | '.join(notes)}", flush=True)
        self.assertTrue(ok, f"RED {KERNEL_64}: {'; '.join(notes)}")


class TestO12AsymR2OracleAndMutants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.src_path = os.path.join(cls.tmpdir.name, "oracle.cpp")
        cls.bin_path = os.path.join(cls.tmpdir.name, "oracle")
        with open(cls.src_path, "w", encoding="utf-8") as f:
            f.write(CPP_ORACLE_SRC)
        res = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", cls.src_path, "-o", cls.bin_path],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"g++ compile failed:\n{res.stderr}")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmpdir.cleanup()

    def test_r4_cpp20_oracle_rel_err_le_1e5(self) -> None:
        res = subprocess.run([self.bin_path, "0", "1.0"], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"oracle failed:\n{res.stderr}")
        self.assertIn("ORACLE_PASS", res.stdout)

    def test_r5_good_synthetic_control(self) -> None:
        found = extract_kernel(GOOD_SYNTHETIC_KERNEL, KERNEL_128)
        self.assertIsNotNone(found)
        _, hdr, body = found
        self.assertTrue(check_kernel_0shfl(body)[0])
        self.assertTrue(check_kernel_no_ballot_atomic(body)[0])
        self.assertTrue(check_kernel_smem_and_vgpr(hdr, body)[0])

    def test_r5_mutants_killed(self) -> None:
        # Mutant 1: reintroduce __shfl_xor_sync
        m1 = GOOD_SYNTHETIC_KERNEL.replace(
            "buf.s_red[threadIdx.x] = partials[threadIdx.x];",
            "float v = __shfl_xor_sync(0xffffffffu, partials[threadIdx.x], 16); buf.s_red[threadIdx.x] = v;",
        )
        _, _, b1 = extract_kernel(m1, KERNEL_128)
        self.assertFalse(check_kernel_0shfl(b1)[0], "mutant 1 (__shfl_xor_sync) escaped")

        # Mutant 2: reintroduce __ballot_sync
        m2 = GOOD_SYNTHETIC_KERNEL.replace(
            "buf.s_red[threadIdx.x] = partials[threadIdx.x];",
            "unsigned mask = __ballot_sync(0xffffffffu, threadIdx.x < 16); buf.s_red[threadIdx.x] = float(mask);",
        )
        _, _, b2 = extract_kernel(m2, KERNEL_128)
        self.assertFalse(check_kernel_no_ballot_atomic(b2)[0], "mutant 2 (__ballot_sync) escaped")

        # Mutant 3: inject atomicAdd
        m3 = GOOD_SYNTHETIC_KERNEL.replace(
            "buf.s_red[threadIdx.x] = partials[threadIdx.x];",
            "atomicAdd(&buf.s_red[0], partials[threadIdx.x]);",
        )
        _, _, b3 = extract_kernel(m3, KERNEL_128)
        self.assertFalse(check_kernel_no_ballot_atomic(b3)[0], "mutant 3 (atomicAdd) escaped")

        # Mutant 4: bloat SMEM > 3072 B
        m4 = GOOD_SYNTHETIC_KERNEL.replace("float s_red[512];", "float s_red[1024];")
        _, h4, b4 = extract_kernel(m4, KERNEL_128)
        self.assertFalse(check_kernel_smem_and_vgpr(h4, b4)[0], "mutant 4 (SMEM bloat) escaped")

        # Mutant 5: remove <= 48 VGPR / launch_bounds(256, 4) target
        m5 = GOOD_SYNTHETIC_KERNEL.replace("__launch_bounds__(256, 4)", "__launch_bounds__(256, 2)")
        _, h5, b5 = extract_kernel(m5, KERNEL_128)
        self.assertFalse(check_kernel_smem_and_vgpr(h5, b5)[0], "mutant 5 (VGPR launch_bounds) escaped")

        # Mutant 6: corrupt SMEM reduction index offset in C++20 oracle
        r6 = subprocess.run([self.bin_path, "-1", "1.0"], capture_output=True, text=True)
        self.assertNotEqual(r6.returncode, 0, "mutant 6 (SMEM reduction index bug) escaped oracle")

        # Mutant 7: corrupt quantization scale factor in C++20 oracle
        r7 = subprocess.run([self.bin_path, "0", "0.98"], capture_output=True, text=True)
        self.assertNotEqual(r7.returncode, 0, "mutant 7 (quant scale bug) escaped oracle")


if __name__ == "__main__":
    unittest.main(verbosity=2)
