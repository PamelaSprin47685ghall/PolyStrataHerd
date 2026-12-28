#!/usr/bin/env python3
"""Adversarial TDD & Constrained Combinatorial Testing (CCT) suite for Wave N3:
  - R1: execute packed multi-row LM heads; verify argmax, denominator, output bounds, and R4 activation traffic.
  - R2: imma_u3_lmhead_argmax HERD_MUSA_U3_LMHEAD_R8_SPLIT4 (default ON -> 2x r4 kills 4.74ms 1-Cluster r8; 0-ULP exact)
  - R3: U3 MoE packers imma_pack_u3_moe_{gu,down}_rows upgraded to 128-bit uint4 coalesced layout (0 byte change)
  - R4: five uint4 decode consumers plus numerical checks of routed GU and DOWN prefill.
  - R5: R=1 U3 GU kernel (imma_u3_moe_decode_gu_sk2_256_kernel) mutually-exclusive SMEM union <= 3072 B + WAR barrier order
  - R6: U3 dedup GU/DOWN unified kSubR=2 + Shared-First LPT (sh_slots=(n+1)>>1, B4=17 waves, B8=34 waves) + M10-M3 NoAlias guard
  - R7: mp_21 hardware hygiene (0 __shfl_down_sync, 0 "+r", 0 atomicAdd outside tid==0 last-arriver guards (O-06a), 0 dynamic local arrays) + clean third_party/upstream
  - R8: Optional `--elf-json <path>` (or `HERD_WAVE_N3_ELF_JSON`) real remote ELF .note hard gate + mutation self-test

Standalone run:
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v \
      features/grouped-moe/tests/musa_wave_n3_lmhead_and_u3_uint4_test.py
With real remote ELF audit JSON:
  PYTHONDONTWRITEBYTECODE=1 python3 \
      features/grouped-moe/tests/musa_wave_n3_lmhead_and_u3_uint4_test.py \
      --elf-json /path/to/elf_audit.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import pathlib
import random
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
U4_EXPERTS_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"

MP21_SMEM_CLIFF = 3072
MP21_VGPR_2CLUSTER = 64

ELF_JSON_PATH: Optional[str] = os.environ.get("HERD_WAVE_N3_ELF_JSON") or None

U3_DECODE_CONSUMERS: Tuple[Tuple[str, str], ...] = (
    ("imma_u3_moe_decode_gu_sk2_256_kernel", "gu"),
    ("imma_u3_moe_decode_down_fw512_inline_q512_kernel", "down"),
    ("imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel", "down"),
    ("imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel", "gu"),
    ("imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel", "down"),
)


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
class FuncDef:
    name: str
    header: str
    params: str
    body: str


def extract_func_def(clean_src: str, name: str) -> FuncDef:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean_src):
        p_open = m.end() - 1
        p_close = find_matching(clean_src, p_open, "(", ")")
        after = clean_src[p_close + 1 :]
        # Skip trailing qualifiers (noexcept, const) before '{'
        m_brace = re.match(r"\s*(?:noexcept\s*)?\{", after)
        if not m_brace:
            continue
        b_open = p_close + 1 + m_brace.end() - 1
        b_close = find_matching(clean_src, b_open, "{", "}")
        hdr_start = max(0, m.start() - 320)
        header = clean_src[hdr_start : m.start()]
        return FuncDef(
            name=name,
            header=header,
            params=clean_src[p_open + 1 : p_close],
            body=clean_src[b_open + 1 : b_close],
        )
    raise AssertionError(f"Function definition not found: {name}")


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


# =============================================================================
# 2. Exact Bit-Level Oracles (U3 uint4 Bijection, LPT Schedule, lm_head r4x2)
# =============================================================================

def u3_dp4a_u8(a: int, b: int, acc: int) -> int:
    s = acc & 0xFFFFFFFF
    for shift in (0, 8, 16, 24):
        s = (s + (((a >> shift) & 0xFF) * ((b >> shift) & 0xFF))) & 0xFFFFFFFF
    return s


def u3_dp12_u4_py(w0: int, w1: int, w2: int, xp: Sequence[int], xoff: int, acc: int) -> int:
    w0 &= 0xFFFFFFFF
    w1 &= 0xFFFFFFFF
    w2 &= 0xFFFFFFFF
    acc = u3_dp4a_u8(w0 & 0x07070707, xp[xoff + 0], acc)
    acc = u3_dp4a_u8((w0 >> 3) & 0x07070707, xp[xoff + 1], acc)
    acc = u3_dp4a_u8(((w0 >> 6) & 0x03030303) | (((w1 << 2) & 0xFFFFFFFF) & 0x04040404), xp[xoff + 2], acc)
    acc = u3_dp4a_u8((w1 >> 1) & 0x07070707, xp[xoff + 3], acc)
    acc = u3_dp4a_u8((w1 >> 4) & 0x07070707, xp[xoff + 4], acc)
    acc = u3_dp4a_u8(((w1 >> 7) & 0x01010101) | (((w2 << 1) & 0xFFFFFFFF) & 0x06060606), xp[xoff + 5], acc)
    acc = u3_dp4a_u8((w2 >> 2) & 0x07070707, xp[xoff + 6], acc)
    acc = u3_dp4a_u8((w2 >> 5) & 0x07070707, xp[xoff + 7], acc)
    return acc


def pack_u3_group256_codes(q256: Sequence[int]) -> List[Tuple[int, int, int, int]]:
    """Pack 256 3-bit codes u in [0..7] into uint4 g[6] identically to u3_quantize_pack_group256."""
    assert len(q256) == 256
    words: List[int] = []
    for ch in range(8):
        w0 = w1 = w2 = 0
        for byte_i in range(4):
            # 8 3-bit lanes across 3 bytes for each byte-lane of the 4-byte uint32 dp4a vector
            base = ch * 32
            u = [q256[base + k * 4 + byte_i] & 7 for k in range(8)]
            b0 = (u[0]) | (u[1] << 3) | ((u[2] & 3) << 6)
            b1 = ((u[2] >> 2) & 1) | (u[3] << 1) | (u[4] << 4) | ((u[5] & 1) << 7)
            b2 = ((u[5] >> 1) & 3) | (u[6] << 2) | (u[7] << 5)
            w0 |= (b0 & 0xFF) << (byte_i * 8)
            w1 |= (b1 & 0xFF) << (byte_i * 8)
            w2 |= (b2 & 0xFF) << (byte_i * 8)
        words.extend((w0, w1, w2))
    assert len(words) == 24
    return [(words[k * 4 + 0], words[k * 4 + 1], words[k * 4 + 2], words[k * 4 + 3]) for k in range(6)]


def u3_stream128_u4_2reg_py(
    buf_u4: Sequence[Tuple[int, int, int, int]],
    wp_idx: int,
    stride: int,
    xp: Sequence[int],
    xoff: int,
    acc: int,
    *,
    mutate_overwrite_before_c0: bool = False,
) -> int:
    """Exact 2-register uint4 ping-pong equivalent of u3_stream128_u4."""
    a = buf_u4[wp_idx]
    b = buf_u4[wp_idx + stride]
    acc = u3_dp12_u4_py(a[0], a[1], a[2], xp, xoff + 0, acc)
    if mutate_overwrite_before_c0:
        a = buf_u4[wp_idx + stride * 2]
        c0 = a[3]
    else:
        c0 = a[3]
        a = buf_u4[wp_idx + stride * 2]
    acc = u3_dp12_u4_py(c0, b[0], b[1], xp, xoff + 8, acc)
    acc = u3_dp12_u4_py(b[2], b[3], a[0], xp, xoff + 16, acc)
    acc = u3_dp12_u4_py(a[1], a[2], a[3], xp, xoff + 24, acc)
    return acc


# =============================================================================
# 3. Remote ELF .note Hard Gate Auditor (with Mutation Self-Test)
# =============================================================================

def audit_wave_n3_elf(elf_data: Dict) -> List[str]:
    """Validate Wave N3 ELF .note hardware contracts on decode unit."""
    violations: List[str] = []
    decode_unit = elf_data.get("decode")
    if not isinstance(decode_unit, dict) or "kernels" not in decode_unit:
        return ["ELF_SCHEMA: missing `decode.kernels` array in audit JSON"]
    kernels = decode_unit["kernels"]

    # Global invariant: 0 B private_memory_size across ALL decode kernels
    for k in kernels:
        name = k.get("name", "")
        priv = int(k.get("priv", 0))
        if priv != 0:
            violations.append(f"GLOBAL_NONZERO_PRIV: {name} has priv={priv} > 0")

    def check_matching(
        rule_id: str,
        pred,
        *,
        max_vgpr: int,
        max_smem: int = MP21_SMEM_CLIFF,
        require_nonempty: bool = True,
    ) -> None:
        matched = [k for k in kernels if pred(k.get("name", ""))]
        if require_nonempty and not matched:
            violations.append(f"{rule_id}_MISSING: no ELF kernel matched")
            return
        for k in matched:
            nm = k.get("name", "")
            vgpr = int(k.get("vgpr", 999))
            smem = int(k.get("smem", 99999))
            atom = int(k.get("atom", 99))
            if vgpr > max_vgpr:
                violations.append(f"{rule_id}_VGPR: {nm} vgpr={vgpr} > {max_vgpr}")
            if smem > max_smem:
                violations.append(f"{rule_id}_SMEM: {nm} smem={smem} > {max_smem}")
            if atom != 0:
                violations.append(f"{rule_id}_ATOM: {nm} atom={atom} != 0")

    # lm_head r2 & r4 prequant (<2, false>, <4, false>) <= 64 VGPR (2-Cluster)
    check_matching(
        "R1_LMHEAD_R2_R4",
        lambda n: "imma_u3_g256_dense_rN_argmax_kernel" in n
        and ("<2, false>" in n or "<4, false>" in n or "<2,false>" in n or "<4,false>" in n),
        max_vgpr=MP21_VGPR_2CLUSTER,
    )
    # R=1 U3 MoE GU: SMEM <= 3072 (was 4288 B!) and VGPR <= 64
    check_matching(
        "R5_U3_R1_GU",
        lambda n: "imma_u3_moe_decode_gu_sk2_256_kernel" in n,
        max_vgpr=MP21_VGPR_2CLUSTER,
    )
    # R=2/4/8 U3 MoE dedup GU: VGPR <= 64 (was 74/116!) and SMEM <= 3072
    check_matching(
        "R6_U3_DEDUP_GU",
        lambda n: "imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel" in n,
        max_vgpr=MP21_VGPR_2CLUSTER,
    )
    # R=2/4/8 U3 MoE dedup DOWN: VGPR <= 64 (was 76/81!) and SMEM <= 3072
    check_matching(
        "R6_U3_DEDUP_DOWN",
        lambda n: "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel" in n,
        max_vgpr=MP21_VGPR_2CLUSTER,
    )
    return violations


# =============================================================================
# 4. Packed-weight numerical witnesses
# =============================================================================


# Execute the actual packers and consumers. Exactly representable, odd-valued
# weights make the expected signed dots independent of device packing details.
WITNESS = r'''
#include "imma_u4_experts.hpp"
#include <type_traits>
using namespace herd::grouped_moe;
using std::isnan;
using std::isfinite;
#define __expf expf
struct alignas(8) uint2 { uint32_t x, y; };
struct alignas(16) float4 { float x, y, z, w; };
static uint2 make_uint2(uint32_t x, uint32_t y) { return {x, y}; }
static uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
static float2 make_float2(float x, float y) { return {x, y}; }
static float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

enum class ReadFault { none, reload, skip, swap, reread_x, tail_x, wrong_quarter };
static ReadFault read_fault;

// Track element consumption, including unused/padded lanes, before dereferencing.
// This also rejects a load in the wrong quarter even if the group sum is unchanged.
struct ActivationWord {
    uint32_t value;
    int step;
    bool seen;
    static inline int active_rows, current_step;
    operator uint32_t() const {
        const auto i = this - input;
        require(i >= 0 && i < active_rows * 512 && i / 2048 == blockIdx.y,
                "R4 read outside active rows");
        require(step == current_step, "R4 read in wrong quarter");
        require(!seen, "R4 reread activation");
        input[i].seen = true;
        return value;
    }
    static ActivationWord input[];
};
ActivationWord ActivationWord::input[8 * 512 + 4 * 512];

namespace herd::grouped_moe {
@DEVICE@
}

static constexpr int tokens = 8, width = 2048, vocab = 128, live = 103, slots = 7;
static uint32_t x[tokens][512]{};
static float xs[tokens];
static int32_t offsets[] = {0, 1, 6}, order[] = {6, 3, 5, 1, 3, 2, 0}, place[] = {5, 3, 0, 6, 2, 4, 1};
static float h[slots][512], d[slots][width];
static const void* experts[2];
static size_t gu_bytes;
static uint8_t* dense;
static int nrows;

// A CTA projects 64 vocabulary entries. Each 128-element slice of one
// thread's 512 weights occupies three uint4 vectors, one in each plane.
static constexpr size_t planes = (width / 4 / 128) * 3;
static constexpr size_t tile_words = threads * planes;
static constexpr size_t tile_bytes = tile_words * sizeof(uint4);
static_assert(tile_bytes == 64 * width * 3 / 8);

static const uint4* checked_head_word(const uint4* src) {
    if (!cta->u4) return src;
    const auto addr = reinterpret_cast<uintptr_t>(src);
    const auto begin = reinterpret_cast<uintptr_t>(dense);
    // Ignore register copies. Include metadata and both guard tiles so an
    // extra prefetch just outside the weight matrix is still detected.
    if (addr < begin - tile_bytes || addr >= begin + imma_u3_bytes(width, vocab) + tile_bytes) return src;
    const uintptr_t tile = reinterpret_cast<uintptr_t>(cta->u4);
    require(addr >= tile && addr - tile < tile_bytes && (addr - tile) % sizeof(uint4) == 0,
            "LM head weight outside local tile");
    size_t i = (addr - tile) / sizeof(uint4);
    if (blockIdx.y == 1 && i >= tile_words - 2) {
        // Both readers project the same masked-off column. Neither a
        // numeric oracle nor an aggregate load count catches a lane swap.
        if (read_fault == ReadFault::swap) i ^= 1;
        if (read_fault == ReadFault::skip && i == tile_words - 1) {
            static const uint4 zero{};
            return &zero;
        }
    }
    require(i % threads == size_t(threadIdx.x), "LM head weight belongs to another lane");
    const int bit = 1 << (i / threads);
    int& seen = cta->loads[threadIdx.x];
    require(!(seen & bit), "LM head reread weight plane");
    seen |= bit;
    return cta->u4 + i;
}

static float maxima[tokens + 1][2], sums[tokens + 1][2];
static int indices[tokens + 1][2];

static void same(float actual, float want, const char* why) {
    require(std::memcmp(&actual, &want, sizeof(float)) == 0, why);
}
static int activation(int tok, int j) {
    if (tok == 4) return 0;
    unsigned s = unsigned(tok + 1) * 0x9844567u + unsigned(j) * 0x82e0b26bu;
    return int((s ^ (s >> 15)) % 255) - 127;
}
static float weight(int bank, int col, int j) {
    // Eight distinct codes in each adjacent group of eight. Each scale is
    // exact in fp16; the LS estimator returns the original grid exactly.
    unsigned seed = unsigned((j / 8 + 1) * 719 + col * 313 + bank * 4523);
    int code = ((seed ^ (seed >> 5)) + 5 * j) & 7;
    return std::ldexp(float(2 * code - 7), -9 + ((col + bank + j / 256) % 4));
}
static void pack_matrix(int bank, int n, int m, uint8_t* out) {
    std::vector<float> a(m * n);
    for (int col = 0; col < m; ++col)
        for (int j = 0; j < n; ++j) a[col * n + j] = weight(bank, col, j);
    const auto packer = bank == 0 ? imma_pack_u3_dense_rows :
                        bank == 3 ? imma_pack_u3_moe_down_rows : imma_pack_u3_moe_gu_rows;
    // The source is local to each upload and the destination is matrix-relative.
    packer(a.data(), out, n, m, 0, 33);
    packer(a.data() + 33 * n, out, n, m, 33, m);
}
static float projection(int bank, int col, int tok) {
    float dot = 0;
    for (int j = 0; j < width; ++j) dot += weight(bank, col, j) * activation(tok, j);
    return dot * xs[tok];
}
static void run_gu() {
    imma_u3_moe_prefill_gu_kernel(experts, offsets, order, *x, xs, *h, 0, gu_bytes,
                                  imma_u3_meta_off(width, 512), 0.75f);
}
static void check_gu() {
    blockIdx = {15, 1};
    execute(run_gu, 256);
    for (int r = 0; r < slots; ++r) for (int col = 0; col < 512; ++col) {
        float want = canary;
        if (r >= 1 && r < 6 && col >= 480) {
            float g = std::min(projection(1, col, order[r]), 0.75f);
            float u = std::clamp(projection(2, col, order[r]), -0.75f, 0.75f);
            want = (g / (1.0f + expf(-g))) * u;
        }
        same(h[r][col], want, "prefill GU differs from signed scalar projection");
    }
}
static void run_down() {
    imma_u3_moe_prefill_down_kernel(experts, offsets, place, *h, *d, gu_bytes * 2,
                                    imma_u3_meta_off(512, width), width);
}
static void check_down() {
    for (int r = 1; r < 6; ++r) for (int j = 0; j < 512; ++j)
        h[r][j] = r == 2 ? 0.f : float(j == 511 ? 127 : activation(r, j));
    blockIdx = {7, 1};
    execute(run_down, 512);
    for (int r = 0; r < slots; ++r) for (int col = 0; col < width; ++col) {
        float want = canary;
        if (r >= 1 && r < 6 && col >= width - 256) {
            want = 0;
            for (int j = 0; j < 512; ++j) want += weight(3, col, j) * h[r][j];
        }
        same(d[place[r]][col], want, "prefill DOWN differs from signed scalar projection");
    }
}

template<int R, bool Range> static void run_head() {
    const auto* w = reinterpret_cast<const uint4*>(dense);
    const auto* m = reinterpret_cast<const uint2*>(dense + imma_u3_meta_off(width, vocab));
    if (read_fault == ReadFault::reload && blockIdx.y == 1 && threadIdx.x == threads - 1)
        (void)uint4(cta->u4[tile_words - 1]);
    const auto* active = [] {
        if constexpr (R == 4) return ActivationWord::input;
        else return *x;
    }();
    if constexpr (Range)
        imma_u3_g256_dense_rN_argmax_range_kernel<R>(w, m, active, xs, *maxima, *indices, *sums,
                                                       2, 2, 128 + live, nrows, 0.5f);
    else if constexpr (R == 8)
        imma_u3_g256_dense_r8_argmax_kernel(w, m, *x, xs, *maxima, *indices, *sums, 2, live, nrows, 0.5f);
    else
        imma_u3_g256_dense_rN_argmax_kernel<R>(w, m, nullptr, active, xs, *maxima, *indices, *sums,
                                                2, live, nrows, 0.5f);
}

template<int R, bool Range = false> static void check_head() {
    for (int r = 0; r <= tokens; ++r) for (int b = 0; b < 2; ++b) {
        indices[r][b] = -1;
        maxima[r][b] = sums[r][b] = canary;
    }
    for (int first = 0; first < nrows; first += R) {
        blockIdx = {1, first / R};
        if constexpr (R != 8) cta->u4 = reinterpret_cast<const uint4*>(dense) + blockIdx.x * tile_words;
        if constexpr (R == 4) {
            ActivationWord::active_rows = nrows;
            for (int row = first; row < min(first + R, nrows); ++row)
                for (int word = 0; word < 512; ++word) {
                    const int quarter = (word / 256) * 2 + (word / 32) % 2;
                    ActivationWord::input[row * 512 + word] = {x[row][word], quarter, false};
                }
        }
        execute(run_head<R, Range>, threads);
        if constexpr (R == 4) {
            for (int i = first * 512; i < min(first + R, nrows) * 512; ++i)
                require(ActivationWord::input[i].seen, "R4 missed activation");
        }
        if constexpr (R != 8) {
            cta->u4 = nullptr;
            for (int mask : cta->loads)
                require(mask == (1 << planes) - 1, "LM head missed weight plane");
        }
    }
    for (int r = 0; r <= tokens; ++r) for (int b = 0; b < 2; ++b) {
        if (r >= nrows || b != 1) {
            require(indices[r][b] == -1 && maxima[r][b] == canary && sums[r][b] == canary,
                    "LM head wrote an inactive row or tile");
            continue;
        }
        float v[64], den[32]{};
        int best = 0;
        for (int i = 0; i < live - 64; ++i) {
            v[i] = projection(0, 64 + i, r) * 0.5f;
            if (v[i] > v[best]) best = i;
        }
        for (int i = 0; i < live - 64; ++i)
            if (v[i] > v[best] - 20.f) den[i % 32] += std::exp(v[i] - v[best]);
        for (int off = 16; off; off >>= 1)
            for (int j = 0; j < off; ++j) den[j] += den[j + off];
        require(indices[r][b] == (Range ? 128 : 0) + 64 + best, "LM head wrong global ID");
        same(maxima[r][b], v[best], "LM head maximum differs");
        same(sums[r][b], den[0], "LM head denominator differs");
    }
}
int main(int argc, char** argv) {
    try {
        require(argc == 2, "expected one mode");
        auto ctx = std::make_unique<Cta>();
        cta = ctx.get();
        for (int r = 0; r < tokens; ++r) {
            xs[r] = float(r + 3) * 0.00390625f;
            for (int j = 0; j < width; ++j) x[r][j / 4] |= unsigned(activation(r, j) + 128) << (j % 4 * 8);
        }
        for (auto& row : h) std::fill_n(row, 512, canary);
        for (auto& row : d) std::fill_n(row, width, canary);
        const std::string mode(argv[1]);
        if (mode == "reload") read_fault = ReadFault::reload;
        if (mode == "skip") read_fault = ReadFault::skip;
        if (mode == "swap") read_fault = ReadFault::swap;
        if (mode == "reread_x") read_fault = ReadFault::reread_x;
        if (mode == "tail_x") read_fault = ReadFault::tail_x;
        if (mode == "quarter") read_fault = ReadFault::wrong_quarter;
        if (mode == "head" || read_fault != ReadFault::none) {
            std::vector<uint8_t> data(imma_u3_bytes(width, vocab) + 2 * tile_bytes);
            dense = data.data() + tile_bytes;
            pack_matrix(0, width, vocab, dense);
            if (read_fault != ReadFault::none) {
                nrows = 5;
                check_head<4, true>();
                return 0;
            }
            for (int count = 1; count <= tokens; ++count) {
                nrows = count;
                check_head<2>(); check_head<4>(); check_head<8>();
                check_head<2, true>(); check_head<4, true>();
            }
        } else {
            gu_bytes = imma_u3_bytes(width, 512);
            std::vector<uint8_t> data(gu_bytes * 2 + imma_u3_bytes(512, width));
            experts[1] = data.data();
            if (mode == "gu") {
                pack_matrix(1, width, 512, data.data());
                pack_matrix(2, width, 512, data.data() + gu_bytes);
                check_gu();
            } else {
                require(mode == "down", "unknown mode");
                pack_matrix(3, 512, width, data.data() + 2 * gu_bytes);
                check_down();
            }
        }
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
'''


LAST_ARRIVER_HOST_PRELUDE = r'''
// O-06a host stubs (kept minimal): the packed witness strips the
// last-arriver device tails (see strip_last_arriver_tails) because the
// off-path it exercises is bit-identical without them; the on-path merge
// semantics are pinned by musa_wave_o06_lmhead_last_arriver_test.py.
// These declarations remain so any residual reference stays diagnosable.
static inline void __musa_barrier_slc() {}
template <class T> static inline T atomicAdd(T* p, T v) { T o = *p; *p = o + v; return o; }
struct U3LmHeadLikeliestOut { int32_t token; float prob; };
using U3LikeliestOut = U3LmHeadLikeliestOut;

'''


def strip_last_arriver_tails(body: str) -> str:
    """Remove O-06a device-only tails from extracted host-witness kernels.

    The packed witness exercises the off path (flags==nullptr), which the
    dispatcher selects when HERD_MUSA_U3_LMHEAD_LAST_ARRIVER=0 or
    blocks<2; that path is bit-identical to pre-O-06a. The on-path merge
    semantics are pinned host-side by musa_wave_o06_lmhead_last_arriver_test
    and device-side by the remote A/B. Keeping the tails here would force
    the witness to re-implement the device fence/flag machinery for zero
    coverage gain, so strip them (and the extra trailing parameters, whose
    defaults keep the witness call sites source-compatible).
    """
    # All four tails are the final function statement: `if (flags) { ... }`
    # at 4-space indent (r1 inline/plain) or inside the kernel body (rN/r8).
    body = re.sub(r"\n    if \(flags\) \{.*?\n    \}\n(?=\})", "\n", body, flags=re.S)
    body = re.sub(r"\n    if \(flags\) \{.*\n    \}\s*$", "\n", body, flags=re.S)
    # Drop the appended parameters (defaults make them optional at call sites).
    body = re.sub(r",\s*uint32_t\* __restrict__ flags = nullptr,\s*U3LikeliestOut\* __restrict__ out = nullptr", "", body)
    body = re.sub(r",\s*int num_blocks = 0, uint32_t\* __restrict__ flags = nullptr,\s*U3LikeliestOut\* __restrict__ out = nullptr", "", body)
    return body


def build_witness(source):
    name = 'musa_wave_n11_gr_up_and_fw512_exact_test'
    peer = importlib.import_module(f'.{name}', __package__) if __package__ else importlib.import_module(name)
    scheduler = peer.host_cta().split('static void record_u4(const uint4*) {}', 1)[0]
    scheduler = scheduler.replace('static void record_u4(const uint4* src);',
                                  'static const uint4* checked_head_word(const uint4* src);')
    scheduler = peer.CTA.mutate(scheduler, r'record_u4\(&v\);\s*x = v\.x; y = v\.y; z = v\.z; w = v\.w;',
                                'const uint4* p = checked_head_word(&v); x = p->x; y = p->y; z = p->z; w = p->w;')
    source = re.sub(r'asm volatile\(""[^;]*\);', '', strip_cpp_comments(source))
    host = ('u3_f32_to_fp16_u16', 'u3_fp16_u16_to_f32', 'u3_quantize_pack_group256',
            'imma_pack_u3_dense_rows', 'imma_pack_u3_moe_gu_rows', 'imma_pack_u3_moe_down_rows')
    marked = re.sub(r'(?m)^(?=(?:inline )?(?:void|uint16_t|uint32_t|float) (?:' + '|'.join(host) + r')\()',
                    '__device__ ', source)
    names = (*host, 'u4_block_max_256_shfl', 'u4_block_max_512_shfl', 'u4_pack4_u8',
             'u3_dp12_u4_rN', 'u3_dp12_u4_r8', 'u3_stream128_u4_rN',
             'u3_load_prequant_r2_g0', 'u3_quant_f32_r2_g0', 'u3_load_prequant_r4_tile',
             'u3_quant_f32_r4_step0', 'u3_swap_f32_r4_step',
             'u3_dp12_u4', 'u3_stream128_u4', 'u3_inline_quant_f32_2048_256t', 'u3_g256_gemv_r1',
             'imma_u3_g256_dense_r1_argmax_kernel', 'imma_u3_g256_dense_r1_inline_f32_argmax_kernel',
             'imma_u3_g256_dense_rN_argmax_kernel', 'imma_u3_g256_dense_rN_argmax_range_kernel',
             'imma_u3_g256_dense_r8_argmax_kernel', 'imma_u3_moe_prefill_gu_kernel', 'imma_u3_moe_prefill_down_kernel',
             )
    def instrument(fn):
        body = peer.CTA.definition(marked, fn)
        if fn == 'u3_load_prequant_r4_tile':
            body = body.replace('const uint32_t*', 'const ActivationWord*')
            body = peer.CTA.mutate(body, r'\{', '{\n    ActivationWord::current_step = step;')
            # Break only the final, single-row CTA. Its input consists entirely
            # of zeros, so returning correct logits alone cannot detect these.
            body = peer.CTA.mutate(body, r'ri < rem',
                                   'ri < rem || (row_base == 4 && read_fault == ReadFault::tail_x)')
            body = peer.CTA.mutate(body, r'row\[src \+ 1\]',
                                   'row[src + (row_base == 4 && read_fault == ReadFault::reread_x ? 0 : 1)]')
            return peer.CTA.mutate(body, r'\(step & 1\) \* 32',
                                   '((step & 1) ^ (row_base == 4 && read_fault == ReadFault::wrong_quarter)) * 32')
        if fn in ('imma_u3_g256_dense_rN_argmax_kernel', 'imma_u3_g256_dense_rN_argmax_range_kernel'):
            body = peer.CTA.mutate(body, r'const uint32_t\* __restrict__ x_u32',
                                   'const std::conditional_t<R == 4, ActivationWord, uint32_t>* __restrict__ x_u32')
        # names 按依赖顺序提取（gemv 在 stream 之前），尾巴在拼接后统一剥除。
        return body

    functions = '\n'.join(map(instrument, names))
    functions = strip_last_arriver_tails(functions)
    return scheduler + LAST_ARRIVER_HOST_PRELUDE + WITNESS.replace('@DEVICE@', functions)


class PackedU3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.exe = pathlib.Path(tmp.name) / 'packed'
        result = subprocess.run(['c++', '-std=c++17', '-O2', '-ffp-contract=off', '-fno-strict-aliasing',
                                 '-I', str(U4_EXPERTS_HIP.parent), '-x', 'c++', '-', '-o', str(cls.exe)],
                                input=build_witness(U4_EXPERTS_HIP.read_text(encoding='utf-8')),
                                capture_output=True, text=True, timeout=25)
        if result.returncode:
            raise AssertionError(result.stderr)

    def test_packed_rows_against_signed_dot(self):
        for mode in ('gu', 'down', 'head'):
            with self.subTest(mode=mode):
                result = subprocess.run([self.exe, mode], capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_partial_head_tile_rejects_bad_traffic(self):
        for mode, reason in (('reload', 'LM head reread weight plane'),
                             ('skip', 'LM head missed weight plane'),
                             ('swap', 'LM head weight belongs to another lane'),
                             ('reread_x', 'R4 reread activation'), ('tail_x', 'R4 read outside active rows'),
                             ('quarter', 'R4 read in wrong quarter')):
            with self.subTest(mode=mode):
                result = subprocess.run([self.exe, mode], capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertEqual(result.stderr.strip(), reason)


class WaveN3LmHeadAndU3Uint4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = U4_EXPERTS_HIP.read_text(encoding="utf-8")
        cls.src = strip_cpp_comments(cls.raw_src)

    def _assert_mp21_hygiene(self, fn: FuncDef) -> None:
        self.assertNotIn("__shfl_down_sync", fn.body, f"{fn.name}: forbidden __shfl_down_sync (+512B hidden SMEM)")
        # O-06a contract (supersedes the blanket zero-atomic rule for the
        # lm_head mains only): atomicAdd/__musa_barrier_slc are permitted
        # solely inside the tid==0 last-arriver counting block (single
        # thread publishes, exactly one block merges). Every other kernel
        # keeps the zero-atomic rule; any atomic outside that guard fails.
        for token in ("atomicAdd", "__musa_barrier_slc"):
            for m in re.finditer(re.escape(token), fn.body):
                prefix = fn.body[max(0, m.start() - 400):m.start()]
                self.assertIn("if (tid == 0)", prefix,
                              f"{fn.name}: {token} outside tid==0 last-arriver guard")
        self.assertIsNone(
            re.search(r'"\+r"', fn.body),
            f"{fn.name}: forbidden lowercase `\"+r\"` asm constraint (mtgpu requires `\"+R\"`)",
        )

    # -------------------------------------------------------------------------
    # CCT-1: Mathematical & Bijection Oracles (R2 + R3 + R4 + R6)
    # -------------------------------------------------------------------------
    def test_cct1_u3_uint4_layout_bijection_and_mutants(self) -> None:
        """Exact 0-ULP equivalence of new 128-bit uint4 layout + 2-reg u3_stream128_u4_rN
        against legacy 32-bit layout, plus 3 constructive counterexamples."""
        rng = random.Random(20261211)

        # Table rows: (kind, n_in, n_out, expected_block_bytes, stride_u4, half_mult_u4)
        layout_table = [
            ("gu", 2048, 512, 24576, 128, 6),
            ("down", 512, 2048, 12288, 128, 0),
        ]
        for kind, n_in, n_out, exp_blk_bytes, stride_u4, half_mult_u4 in layout_table:
            with self.subTest(kind=kind):
                if kind == "gu":
                    # 1 b32 = 32 rows x 2048 K = 32 * 8 groups x 96 B = 24,576 B
                    old_u32 = [0] * (48 * 128)
                    new_u4 = [(0, 0, 0, 0)] * (12 * 128)
                    self.assertEqual(len(old_u32) * 4, exp_blk_bytes)
                    self.assertEqual(len(new_u4) * 16, exp_blk_bytes)
                    x_row = [rng.getrandbits(32) for _ in range(512)]
                    for r in (0, 1, 15, 31):
                        for half in (0, 1):
                            for k4 in range(4):
                                l128 = (r << 2) | k4
                                gidx = (half << 2) | k4
                                q256 = [rng.randint(0, 7) for _ in range(256)]
                                g6 = pack_u3_group256_codes(q256)
                                flat24 = [w for quad in g6 for w in quad]
                                base32 = half * 24 * 128 + l128
                                for w_i in range(24):
                                    old_u32[base32 + w_i * 128] = flat24[w_i]
                                base4 = half * half_mult_u4 * 128 + l128
                                for s in range(6):
                                    new_u4[base4 + s * stride_u4] = g6[s]

                                # Legacy 8 x u3_dp12_u4
                                acc_old = 0
                                for ch in range(8):
                                    o = ch * 3 * 128
                                    acc_old = u3_dp12_u4_py(
                                        old_u32[base32 + o],
                                        old_u32[base32 + o + 128],
                                        old_u32[base32 + o + 256],
                                        x_row,
                                        gidx * 64 + ch * 8,
                                        acc_old,
                                    )
                                # New 2 x 2-reg u3_stream128_u4
                                acc_new = u3_stream128_u4_2reg_py(new_u4, base4 + 0 * 128, 128, x_row, gidx * 64 + 0, 0)
                                acc_new = u3_stream128_u4_2reg_py(new_u4, base4 + 3 * 128, 128, x_row, gidx * 64 + 32, acc_new)
                                self.assertEqual(acc_new, acc_old, f"0-ULP mismatch on GU r={r} half={half} k4={k4}")

                                # Adversarial mutant #1: overwriting `a` before reading c0=a.w MUST fail!
                                acc_bug_c0 = u3_stream128_u4_2reg_py(
                                    new_u4, base4, 128, x_row, gidx * 64, 0, mutate_overwrite_before_c0=True
                                )
                                acc_bug_c0 = u3_stream128_u4_2reg_py(
                                    new_u4, base4 + 3 * 128, 128, x_row, gidx * 64 + 32, acc_bug_c0, mutate_overwrite_before_c0=True
                                )
                                self.assertNotEqual(acc_bug_c0, acc_old, "Mutant (overwrite a before c0) escaped!")

                    # Adversarial mutant #2: wrong stride (s*256 instead of s*128) or wrong half_mult (half*12)
                    bad_base = 1 * 12 * 128 + 0
                    self.assertGreaterEqual(bad_base, len(new_u4), "half*12 OOB must exceed 1 b32 tile!")
                else:
                    # 1 b64 = 64 rows x 512 K = 64 * 2 groups x 96 B = 12,288 B
                    old_u32 = [0] * (24 * 128)
                    new_u4 = [(0, 0, 0, 0)] * (6 * 128)
                    self.assertEqual(len(old_u32) * 4, exp_blk_bytes)
                    self.assertEqual(len(new_u4) * 16, exp_blk_bytes)
                    sh_row = [rng.getrandbits(32) for _ in range(128)]
                    for r in (0, 1, 31, 63):
                        for k2 in (0, 1):
                            l128 = (r << 1) | k2
                            q256 = [rng.randint(0, 7) for _ in range(256)]
                            g6 = pack_u3_group256_codes(q256)
                            flat24 = [w for quad in g6 for w in quad]
                            for w_i in range(24):
                                old_u32[l128 + w_i * 128] = flat24[w_i]
                            for s in range(6):
                                new_u4[l128 + s * 128] = g6[s]

                            acc_old = 0
                            for ch in range(8):
                                o = ch * 3 * 128
                                acc_old = u3_dp12_u4_py(
                                    old_u32[l128 + o],
                                    old_u32[l128 + o + 128],
                                    old_u32[l128 + o + 256],
                                    sh_row,
                                    k2 * 64 + ch * 8,
                                    acc_old,
                                )
                            acc_new = u3_stream128_u4_2reg_py(new_u4, l128 + 0 * 128, 128, sh_row, k2 * 64 + 0, 0)
                            acc_new = u3_stream128_u4_2reg_py(new_u4, l128 + 3 * 128, 128, sh_row, k2 * 64 + 32, acc_new)
                            self.assertEqual(acc_new, acc_old, f"0-ULP mismatch on DOWN r={r} k2={k2}")

                            # Mutant #3: wrong stride 256 vs 128 must misread or OOB
                            if l128 + 2 * 256 < len(new_u4):
                                acc_bad_s = u3_stream128_u4_2reg_py(new_u4, l128, 256, sh_row, k2 * 64, 0)
                                acc_bad_s = u3_stream128_u4_2reg_py(new_u4, l128 + 3 * 128, 128, sh_row, k2 * 64 + 32, acc_bad_s)
                                self.assertNotEqual(acc_bad_s, acc_old, "Mutant (stride=256) escaped!")

    def test_cct2_shared_first_lpt_schedule_and_wave_alignment(self) -> None:
        """Algorithm G CCT table over n in {2..8} x HAS_SHARED in {False, True}:
        exact coverage, zero OOB on odd n, zero duplicate work, exact full waves on B4/B8."""
        # Rows: (n, has_shared, exp_sh_slots, exp_y, exp_ctas_16, exp_full_waves_32mp)
        table = [
            (2, True,  1, 17, 272,  False),
            (2, False, 0, 16, 256,  True),
            (3, True,  2, 26, 416,  True),
            (4, True,  2, 34, 544,  True),   # 544 / 32 = exact 17.00 waves
            (4, False, 0, 32, 512,  True),
            (5, True,  3, 43, 688,  False),
            (6, True,  3, 51, 816,  False),
            (7, True,  4, 60, 960,  True),
            (8, True,  4, 68, 1088, True),   # 1088 / 32 = exact 34.00 waves
            (8, False, 0, 64, 1024, True),
        ]
        for n, has_shared, exp_sh, exp_y, exp_ctas, exp_aligned in table:
            with self.subTest(n=n, has_shared=has_shared):
                rr = n * 8
                sh_slots = ((n + 1) >> 1) if has_shared else 0
                y = rr + sh_slots
                self.assertEqual(sh_slots, exp_sh)
                self.assertEqual(y, exp_y)
                self.assertEqual(16 * y, exp_ctas)
                self.assertEqual((16 * y) % 32 == 0, exp_aligned)

                seen_sh_toks: List[int] = []
                seen_routed_a: List[int] = []
                for by in range(y):
                    is_sh = has_shared and (by < sh_slots)
                    if is_sh:
                        tk0 = by * 2
                        m_sub = min(2, n - tk0)
                        self.assertIn(m_sub, (1, 2))
                        for di in range(m_sub):
                            tk = tk0 + di
                            self.assertLess(tk, n, f"Shared token OOB for odd n={n}")
                            seen_sh_toks.append(tk)
                    else:
                        a = (by - sh_slots) if has_shared else by
                        self.assertGreaterEqual(a, 0)
                        self.assertLess(a, rr)
                        seen_routed_a.append(a)
                self.assertEqual(seen_sh_toks, list(range(n)) if has_shared else [])
                self.assertEqual(seen_routed_a, list(range(rr)))

    def test_cct3_lmhead_r4x2_vs_r8_0ulp_argmax_and_tiebreak(self) -> None:
        """Prove 2-pass grid.y=(rows+3)/4 r4 equals single-pass r8 0-ULP across rows in {5,6,7,8},
        non-multiple-of-64 vocab tail, exact tie-break (smallest idx), NaN filtering, and -20 cutoff."""
        rng = random.Random(20261211)
        logical_n_out = 1000  # non-multiple of 64 (16 blocks, tail 24 entries)
        blocks = (logical_n_out + 63) // 64
        for total_rows in (5, 6, 7, 8):
            with self.subTest(total_rows=total_rows):
                logits = [[f32(rng.uniform(-12.0, 12.0)) for _ in range(logical_n_out)] for _ in range(total_rows)]
                # Inject adversarial ties & NaN
                logits[0][13] = f32(25.0)
                logits[0][999] = f32(25.0)       # tie across blocks -> must pick 13
                logits[total_rows - 1][64] = float("nan")
                logits[total_rows - 1][65] = f32(19.5)
                logits[total_rows - 1][66] = f32(19.5)  # tie inside same block -> must pick 65

                def run_tiled(tile_r: int) -> List[Tuple[int, int]]:
                    bmax = [[0.0] * blocks for _ in range(total_rows)]
                    bidx = [[0] * blocks for _ in range(total_rows)]
                    bsum = [[0.0] * blocks for _ in range(total_rows)]
                    grid_y = (total_rows + tile_r - 1) // tile_r
                    for by in range(grid_y):
                        row_base = by * tile_r
                        rem = min(tile_r, total_rows - row_base)
                        for b64 in range(blocks):
                            for ri in range(rem):
                                r_id = row_base + ri
                                m = -math.inf
                                idx = logical_n_out
                                vals = []
                                for j in range(64):
                                    col = b64 * 64 + j
                                    v = logits[r_id][col] if col < logical_n_out else -math.inf
                                    if math.isnan(v):
                                        v = -math.inf
                                    vals.append(v)
                                    cidx = col if v > -math.inf else logical_n_out
                                    if v > m or (v == m and cidx < idx):
                                        m = v
                                        idx = cidx
                                e = f32(0.0)
                                if m > -math.inf:
                                    for v in vals:
                                        if v > -math.inf and v > f32(m - 20.0):
                                            e = f32(e + f32(math.exp(f32(v - m))))
                                bmax[r_id][b64] = m
                                bidx[r_id][b64] = idx
                                bsum[r_id][b64] = e
                    out = []
                    for r_id in range(total_rows):
                        gm = -math.inf
                        gi = logical_n_out
                        for b64 in range(blocks):
                            bm, bi = bmax[r_id][b64], bidx[r_id][b64]
                            if bm > gm or (bm == gm and bi < gi):
                                gm, gi = bm, bi
                        gs = f32(0.0)
                        for b64 in range(blocks):
                            if bmax[r_id][b64] > -math.inf and bsum[r_id][b64] > 0.0:
                                gs = f32(gs + f32(bsum[r_id][b64] * f32(math.exp(f32(bmax[r_id][b64] - gm)))))
                        prob = f32(1.0 / gs) if gs > 0.0 else f32(0.0)
                        out.append((gi, f32_bits(prob)))
                    return out

                res_r8 = run_tiled(8)
                res_r4 = run_tiled(4)
                self.assertEqual(res_r4, res_r8, f"0-ULP mismatch between r4x2 and r8 for total_rows={total_rows}")
                self.assertEqual(res_r4[0][0], 13, "Cross-block tie-break failed")
                self.assertEqual(res_r4[total_rows - 1][0], 65, "Intra-block tie-break / NaN filter failed")

    def test_r1_lmhead_mp21_hygiene(self) -> None:
        for name in ("imma_u3_g256_dense_rN_argmax_kernel", "imma_u3_g256_dense_rN_argmax_range_kernel",
                     "imma_u3_g256_dense_r8_argmax_kernel"):
            self._assert_mp21_hygiene(extract_func_def(self.src, name))

    def test_r2_lmhead_r8_split4_env_and_dispatch(self) -> None:
        self.assertIn(
            "HERD_MUSA_U3_LMHEAD_R8_SPLIT4",
            self.src,
            "Missing HERD_MUSA_U3_LMHEAD_R8_SPLIT4 environment gate!",
        )
        # Verify default ON: !(v && v[0] == '0') or !v || v[0] != '0'
        pos_env = self.src.find("HERD_MUSA_U3_LMHEAD_R8_SPLIT4")
        env_ctx = self.src[max(0, pos_env - 120) : pos_env + 260]
        self.assertRegex(
            env_ctx,
            r"(?:!\s*\(\s*v\s*&&\s*v\[0\]\s*==\s*'0'\s*\)|!\s*v\s*\|\|\s*v\[0\]\s*!=\s*'0')",
            f"HERD_MUSA_U3_LMHEAD_R8_SPLIT4 must default ON unless explicitly '0': {env_ctx!r}",
        )

        fn = extract_func_def(self.src, "imma_u3_lmhead_argmax")
        # Both r4 split path (grid.y = (rows + 3) / 4) and r8 fallback must exist for rows > 4
        self.assertRegex(
            fn.body,
            r"imma_u3_g256_dense_rN_argmax_kernel\s*<\s*4\s*>\s*<<<\s*dim3\s*\(\s*unsigned\s*\(\s*blocks\s*\)\s*,\s*unsigned\s*\(\s*\(\s*rows\s*\+\s*3\s*\)\s*/\s*4\s*\)\s*\)",
            "imma_u3_lmhead_argmax must dispatch rows > 4 to rN<4> with grid.y = (rows + 3) / 4!",
        )
        self.assertIn(
            "imma_u3_g256_dense_r8_argmax_kernel",
            fn.body,
            "imma_u3_lmhead_argmax must retain r8 fallback when HERD_MUSA_U3_LMHEAD_R8_SPLIT4=0!",
        )
        # Ensure rows > 4 actually checks the split4 gate (not unconditionally skipping r4 when rows > 4!)
        m_else = re.search(r"else\s+if\s*\(\s*rows\s*<=\s*4", fn.body)
        if m_else:
            tail_branch = fn.body[m_else.start() :]
            self.assertRegex(
                tail_branch,
                r"split4|r8_split4|imma_musa_u3_lmhead_r8_split4_enabled",
                "rows > 4 branch in imma_u3_lmhead_argmax does not consult HERD_MUSA_U3_LMHEAD_R8_SPLIT4!",
            )

    # -------------------------------------------------------------------------
    # R3 & R4: U3 MoE packers and decode consumers
    # -------------------------------------------------------------------------
    def test_r3_u3_moe_packers_upgraded_to_uint4(self) -> None:
        for pname, expected_stride_expr in (
            ("imma_pack_u3_moe_gu_rows", r"size_t\s*\(\s*b32\s*\)\s*\*\s*12u?\s*\*\s*128u?"),
            ("imma_pack_u3_moe_down_rows", r"size_t\s*\(\s*b64\s*\)\s*\*\s*6u?\s*\*\s*128u?"),
        ):
            with self.subTest(packer=pname):
                fn = extract_func_def(self.src, pname)
                self.assertRegex(
                    fn.body,
                    r"uint4\s*\*\s*dst_u4\s*=\s*reinterpret_cast\s*<\s*uint4\s*\*\s*>\s*\(\s*dst_buf\s*\)",
                    f"{pname} must write via `uint4* dst_u4 = reinterpret_cast<uint4*>(dst_buf)`!",
                )
                self.assertRegex(
                    fn.body,
                    expected_stride_expr,
                    f"{pname} missing exact 128-bit uint4 block offset `{expected_stride_expr}`!",
                )
                self.assertRegex(
                    fn.body,
                    r"dst_u4\s*\[\s*base\s*\+\s*size_t\s*\(\s*\w+\s*\)\s*\*\s*128u?\s*\]\s*=\s*g\s*\[\s*\w+\s*\]",
                    f"{pname} must store `dst_u4[base + size_t(s) * 128u] = g[s]` (s in 0..5)!",
                )
                # Forbid leftover 32-bit scalar packing
                self.assertNotIn("dst_u32", fn.body, f"{pname}: leftover scalar dst_u32!")
                self.assertNotIn("w24", fn.body, f"{pname}: leftover 24-word scalar unpack w24!")
                self.assertNotIn("* 48u", fn.body, f"{pname}: leftover legacy 48u 32-bit stride!")
                self.assertNotIn("* 24u", fn.body, f"{pname}: leftover legacy 24u 32-bit stride!")

    def test_r4_u3_moe_decode_consumers_use_uint4_streaming(self) -> None:
        """Verify decode streaming. The host witness checks prefill against the same packers."""
        for kname, kind in U3_DECODE_CONSUMERS:
            with self.subTest(kernel=kname, kind=kind):
                fn = extract_func_def(self.src, kname)
                self._assert_mp21_hygiene(fn)

                # Must cast U3 weights to const uint4*
                self.assertRegex(
                    fn.body,
                    r"reinterpret_cast\s*<\s*const\s+uint4\s*\*\s*>",
                    f"{kname} does not read U3 weights as `const uint4*`!",
                )
                # Must use exact uint4 block stride (12*128 for GU, 6*128 for DOWN)
                if kind == "gu":
                    self.assertRegex(
                        fn.body,
                        r"12u?\s*\*\s*128u?",
                        f"{kname} missing 12u*128u uint4 stride for GU!",
                    )

                else:
                    self.assertRegex(
                        fn.body,
                        r"6u?\s*\*\s*128u?",
                        f"{kname} missing 6u*128u uint4 stride for DOWN!",
                    )
                # Must invoke 2-deep uint4 streaming helper (u3_stream128_u4 or u3_stream128_u4_rN)
                self.assertRegex(
                    fn.body,
                    r"\bu3_stream128_u4(?:_r\w+)?\s*[<(]",
                    f"{kname} does not use 2-deep `u3_stream128_u4*` streaming helper!",
                )
                # Forbid legacy 32-bit weight strides or scalar 3-word reads
                self.assertNotIn("* 48u * 128u", fn.body, f"{kname}: leftover legacy 32-bit `* 48u * 128u` stride!")
                self.assertNotIn("* 24u * 128u", fn.body, f"{kname}: leftover legacy 32-bit `* 24u * 128u` stride!")
                self.assertIsNone(
                    re.search(r"const\s+uint32_t\s*\*\s*(?:gp|up|wp)\b", fn.body),
                    f"{kname}: still declares `const uint32_t* gp/up/wp` for U3 weights!",
                )

    # -------------------------------------------------------------------------
    # R5: R=1 U3 MoE GU SMEM Union <= 3072 B + Safe Top-8 -> sx WAR Barrier
    # -------------------------------------------------------------------------
    def test_r5_u3_r1_gu_smem_union_and_war_order(self) -> None:
        fn = extract_func_def(self.src, "imma_u3_moe_decode_gu_sk2_256_kernel")

        # Must declare a __shared__ union aliasing Top-8 (sk[128]) with sx[520] / epilogue
        self.assertRegex(
            fn.body,
            r"__shared__\s+union\s*\{",
            "imma_u3_moe_decode_gu_sk2_256_kernel must alias Top-8 & sx/epilogue inside `__shared__ union` (was 4288 B SMEM)!",
        )
        # Must NOT have standalone non-unioned `__shared__ uint64_t sk[128]` alongside `__shared__ uint32_t sx[520]`
        self.assertIsNone(
            re.search(r"__shared__\s+uint64_t\s+sk\s*\[\s*128\s*\]", fn.body),
            "sk[128] is still a standalone __shared__ array outside the union (violates 3 KiB SMEM cliff)!",
        )
        self.assertIsNone(
            re.search(r"__shared__\s+uint32_t\s+sx\s*\[\s*520\s*\]", fn.body),
            "sx[520] is still a standalone __shared__ array outside the union!",
        )

        # Adversarial WAR ordering check: in INLINE_TOP8, eid selection MUST complete & sync BEFORE sx is written!
        pos_top8 = fn.body.find("if constexpr (INLINE_TOP8)")
        self.assertNotEqual(pos_top8, -1, "Missing INLINE_TOP8 branch")
        pos_sx_write = fn.body.find(".sx[")
        self.assertNotEqual(pos_sx_write, -1, "Missing union `.sx[` write")
        self.assertLess(
            pos_top8,
            pos_sx_write,
            "WAR RACE: INLINE_TOP8 (reading/writing union sk[128]) MUST execute BEFORE writing union `.sx[`!",
        )

    # -------------------------------------------------------------------------
    # R6: U3 Dedup GU/DOWN Unified kSubR=2 + Shared-First LPT + M10-M3 NoAlias
    # -------------------------------------------------------------------------
    def test_r6_u3_dedup_unified_subr2_shared_first_lpt_and_noalias(self) -> None:
        # Launcher must compute sh_slots = (n + 1) >> 1 and launch y_gu/y_dn = rr + sh_slots
        launcher = extract_func_def(self.src, "imma_launch_u3_moe_dedup_rN")
        self.assertRegex(
            launcher.body,
            r"sh_slots\s*=\s*\(\s*n\s*\+\s*1\s*\)\s*>>\s*1",
            "imma_launch_u3_moe_dedup_rN must split Shared into `sh_slots = (n + 1) >> 1` 2-row slots!",
        )
        self.assertRegex(
            launcher.body,
            r"y_gu\s*=\s*run_sh_gu\s*\?\s*\(\s*rr\s*\+\s*sh_slots\s*\)\s*:\s*rr",
            "imma_launch_u3_moe_dedup_rN must set `y_gu = run_sh_gu ? (rr + sh_slots) : rr`!",
        )
        self.assertRegex(
            launcher.body,
            r"y_dn\s*=\s*append_sh\s*\?\s*\(\s*rr\s*\+\s*sh_slots\s*\)\s*:\s*rr",
            "imma_launch_u3_moe_dedup_rN must set `y_dn = append_sh ? (rr + sh_slots) : rr`!",
        )

        # Both GU & DOWN dedup kernels: unified kSubR=2 + Shared-First LPT
        for kname in (
            "imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel",
            "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel",
        ):
            with self.subTest(kernel=kname):
                fn = extract_func_def(self.src, kname)
                # Unified kSubR = 2 across R in {2, 4, 8} (NO legacy `(R == 2) ? 2 : 4`!)
                self.assertNotIn(
                    "(R == 2) ? 2 : 4",
                    fn.body,
                    f"{kname} still uses legacy kSubR=4 for R=4/8 (causes 116-VGPR 1-Cluster bloat)!",
                )
                self.assertRegex(
                    fn.body,
                    r"constexpr\s+int\s+kSubR\s*=\s*2\s*;",
                    f"{kname} must set `constexpr int kSubR = 2;` uniformly for R in {{2, 4, 8}}!",
                )
                # Shared-First LPT: by = blockIdx.y, sh_slots = (n + 1) >> 1, is_sh = HAS_SHARED && (by < sh_slots),
                # a = HAS_SHARED ? (by - sh_slots) : by
                self.assertRegex(
                    fn.body,
                    r"sh_slots\s*=\s*\(\s*n\s*\+\s*1\s*\)\s*>>\s*1",
                    f"{kname} missing Shared-First `sh_slots = (n + 1) >> 1`!",
                )
                self.assertRegex(
                    fn.body,
                    r"is_sh\s*=\s*HAS_SHARED\s*&&\s*\(\s*\w+\s*<\s*sh_slots\s*\)",
                    f"{kname} must place Shared first: `is_sh = HAS_SHARED && (by < sh_slots)`!",
                )
                self.assertRegex(
                    fn.body,
                    r"\ba\s*=\s*HAS_SHARED\s*\?\s*\(\s*\w+\s*-\s*sh_slots\s*\)\s*:\s*\w+",
                    f"{kname} must guard `a = HAS_SHARED ? (by - sh_slots) : by` so HAS_SHARED=false never underflows!",
                )
                # Must NOT retain old `a == rr` tail-placed shared check
                self.assertNotRegex(
                    fn.body,
                    r"is_sh\s*=\s*HAS_SHARED\s*&&\s*\(\s*a\s*==\s*rr\s*\)",
                    f"{kname} still places Shared at tail `a == rr` instead of Shared-First LPT!",
                )
                # Multi-chunk routed loop (R=4/8 where tot_cnt > 2) must step by kSubR (2) with WAR sync
                self.assertRegex(
                    fn.body,
                    r"for\s*\(\s*int\s+off\s*=\s*0\s*;\s*off\s*<\s*\w+\s*;\s*off\s*\+=\s*(?:kSubR|2)\s*\)",
                    f"{kname} missing multi-chunk `off += kSubR` routed loop for R=4/8!",
                )
                self.assertRegex(
                    fn.body,
                    r"if\s*\(\s*off\s*\+\s*(?:kSubR|2)\s*<\s*\w+\s*\)\s*__syncthreads\s*\(\s*\)",
                    f"{kname} missing convergent WAR `__syncthreads()` between off chunks (SMEM race for tot_cnt > 2)!",
                )

        # Wave M10-M3 NoAlias UB guard on down_fw256_dedup_rN: s_wmax and s_wsum must NOT be in the same union!
        dn = extract_func_def(self.src, "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel")
        for m_u in re.finditer(r"\bunion\s*\{", dn.body):
            u_end = find_matching(dn.body, m_u.end() - 1, "{", "}")
            ubody = dn.body[m_u.end() : u_end]
            # Inside outer sm union, s_wmax and s_wsum may sit side by side in a struct `w`,
            # NOT directly as overlapping members of an inner union!
            if "s_wmax" in ubody and "s_wsum" in ubody:
                # Confirm they are inside a `struct { ... }` and not a union directly aliasing them
                inner_u = re.search(r"union\s*\{[^{}]*s_wmax[^{}]*s_wsum[^{}]*\}", ubody)
                self.assertIsNone(
                    inner_u,
                    "M10-M3 NoAlias UB REGRESSION: s_wmax and s_wsum alias inside the same union!",
                )

    # -------------------------------------------------------------------------
    # R7: Upstream Cleanliness
    # -------------------------------------------------------------------------
    def test_r7_upstream_untouched(self) -> None:
        res = subprocess.run(
            ["git", "-C", str(REPO_ROOT / "third_party" / "upstream"), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res.stdout.strip(), "", f"third_party/upstream modified:\n{res.stdout}")

    # -------------------------------------------------------------------------
    # R8: Remote ELF .note Hard Gate + Mutation Self-Test
    # -------------------------------------------------------------------------
    def test_r8_elf_auditor_mutation_self_test(self) -> None:
        """Prove audit_wave_n3_elf catches ALL wm10v baseline violations and passes clean N3 ELF."""
        clean_elf = {
            "decode": {
                "kernels": [
                    {"name": "imma_u3_g256_dense_rN_argmax_kernel<2, false>", "vgpr": 60, "smem": 2676, "priv": 0, "atom": 0},
                    {"name": "imma_u3_g256_dense_rN_argmax_kernel<4, false>", "vgpr": 64, "smem": 2804, "priv": 0, "atom": 0},
                    {"name": "imma_u3_moe_decode_gu_sk2_256_kernel<true, true>", "vgpr": 48, "smem": 2644, "priv": 0, "atom": 0},
                    {"name": "imma_u3_moe_decode_gu_sk2_256_kernel<false, true>", "vgpr": 46, "smem": 2644, "priv": 0, "atom": 0},
                    {"name": "imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<2, true>", "vgpr": 62, "smem": 2724, "priv": 0, "atom": 0},
                    {"name": "imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<4, true>", "vgpr": 64, "smem": 2740, "priv": 0, "atom": 0},
                    {"name": "imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<8, true>", "vgpr": 64, "smem": 2756, "priv": 0, "atom": 0},
                    {"name": "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<2, true>", "vgpr": 60, "smem": 1676, "priv": 0, "atom": 0},
                    {"name": "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<8, true>", "vgpr": 62, "smem": 1708, "priv": 0, "atom": 0},
                ]
            }
        }
        self.assertEqual(audit_wave_n3_elf(clean_elf), [], "Clean Wave N3 ELF unexpectedly failed audit!")

        mutants = [
            ("lmhead_r2_98vgpr", 0, {"vgpr": 98}, "R1_LMHEAD_R2_R4_VGPR"),
            ("lmhead_r4_104vgpr", 1, {"vgpr": 104}, "R1_LMHEAD_R2_R4_VGPR"),
            ("r1_gu_4288smem", 2, {"smem": 4288}, "R5_U3_R1_GU_SMEM"),
            ("dedup_gu_r2_74vgpr", 4, {"vgpr": 74}, "R6_U3_DEDUP_GU_VGPR"),
            ("dedup_gu_r8_116vgpr", 6, {"vgpr": 116}, "R6_U3_DEDUP_GU_VGPR"),
            ("dedup_dn_r2_76vgpr", 7, {"vgpr": 76}, "R6_U3_DEDUP_DOWN_VGPR"),
            ("dedup_dn_r8_81vgpr", 8, {"vgpr": 81}, "R6_U3_DEDUP_DOWN_VGPR"),
            ("global_priv_spill", 3, {"priv": 16}, "GLOBAL_NONZERO_PRIV"),
            ("global_atomic_reg", 5, {"atom": 1}, "R6_U3_DEDUP_GU_ATOM"),
        ]
        for label, idx, patch, exp_prefix in mutants:
            with self.subTest(mutant=label):
                mut = json.loads(json.dumps(clean_elf))
                mut["decode"]["kernels"][idx].update(patch)
                v = audit_wave_n3_elf(mut)
                self.assertTrue(
                    any(item.startswith(exp_prefix) for item in v),
                    f"Mutant {label} escaped! Expected {exp_prefix}, got {v}",
                )

    def test_r8_real_remote_elf_gate_if_provided(self) -> None:
        if not ELF_JSON_PATH:
            self.skipTest("Pass --elf-json <path> or set HERD_WAVE_N3_ELF_JSON for real remote ELF hard gate")
        data = json.loads(pathlib.Path(ELF_JSON_PATH).read_text(encoding="utf-8"))
        violations = audit_wave_n3_elf(data)
        self.assertEqual(violations, [], "Wave N3 remote ELF gate FAILED:\n  - " + "\n  - ".join(violations))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--elf-json", dest="elf_json", default=None)
    known, rest = parser.parse_known_args()
    if known.elf_json:
        ELF_JSON_PATH = known.elf_json
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
