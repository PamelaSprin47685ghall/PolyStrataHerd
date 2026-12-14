#!/usr/bin/env python3
"""Adversarial TDD RED & CCT Test Suite for Wave CDM-9C2:
GDN 30-Layer Prequantized Fused Conv4+SiLU+Gates Projection (b4 & b8).

Ordered requirement contract (precedence preserved; N = 5):
  R1 [Kernel & Header Contract in imma_repack.{hpp,hip}]:
     - `imma_repack.hpp` declares `imma_mixed2_u4u8_prequant_gdn_conv_seqs4(...)`
       consuming `ImmaCompactX` and `ImmaGdnSeqConv4`.
     - `imma_repack.hip` defines `imma_mixed2_u4u8_prequant_gdn_conv_seqs4` and
       `template <int R> imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel`
       supporting `R in {4, 8}`, launching `nb_wqkv + 1` (193) CTAs x 256T:
       CTAs `0..nb_wqkv-1` compute U4 `wqkv_gate` + conv4/SiLU/past/snap (or z),
       CTA `nb_wqkv` computes U8 `beta_alpha` + alpha/beta gates.
     - Reuses prequantized `ImmaCompactX` (zero inline FP32 quant, zero duplicate
       `ba`, zero serpentine `G`), cuts register live-ranges via union-aliased
       `__shared__` `sx[512]` / `sv[R][64]` (total raw static SMEM <= 2,048 B,
       WAR `__syncthreads()` between `sx` reads and `sv` writes), 0 local stack
       arrays (0 B LMEM), 0 global atomics, no `__shfl_down_sync`.

  R2 [0-ULP Conv4 Arithmetic & Gate Parity vs gdn_leap.hip]:
     - Epilogue conv4 MUST use non-fused multiply-add chain
       `s0 * wc0 + s1 * wc1 + s2 * wc2 + vr * wc3` (matching
       `gdn_leap.hip:leap_q4_conv_norm_gates_seq_body` bit-for-bit); `fmaf`
       chaining is forbidden because it introduces 1-ULP divergence on b4/b8.
     - `snap` written ONLY at `r == 0` (post-step `(s1, s2, vr0)`); `r == 1`
       MUST NOT overwrite `snap`. `mr >= conv_dim` writes `qkv_gate_out` only.
     - `beta_alpha` CTA uses `expf((g > 20 ? g : logf(1 + expf(g))) * a[h])`
       and `1 / (1 + expf(-raw_b))`, guarding `mr < 2 * v_heads` against OOB.

  R3 [Entry Gates & Disjoint Partition Fail-Closed in seams_qwen4.cpp / seams.cpp / imma_repack.hip]:
     - `seams_qwen4.cpp` widens fused `seqs4` gate to `n >= 2 && n <= 8` (`conv.n in 1..4`).
     - `seams.cpp:herd_imma_gdn_mixed2_conv_gates_seqs4` widens to `rows in 2..8`,
       `n_seq in 1..4`, enforces `seq_rows[i] in 1..2`, and routes to
       `imma_mixed2_u4u8_prequant_gdn_conv_seqs4`.
     - Exact disjoint full-coverage partition check on `[0..rows)`: rejects
       overlap, gaps, `rows < 2` or `rows > 8`, `n_seq < 1` or `n_seq > 4`,
       `cnt < 1` or `cnt > 2`, null `past`, wrong `n_in`/`n_out`/quant flags.

  R4 [Strict Switch Contract for HERD_MUSA_GDN_FUSE_CONV_SEQS4]:
     - Compiled runtime probe of the live `seams.cpp` parser: unset / `"0"` / `"1"`
       are valid (`"0" -> false`, `"1" -> true`); any junk value (`""`, `"2"`,
       `"10"`, `"01"`, `"true"`, `"yes"`) MUST print a named diagnostic mentioning
       `HERD_MUSA_GDN_FUSE_CONV_SEQS4` and terminate via `std::abort()` (SIGABRT).

  R5 [Host C++ 256-Lane CTA 0-ULP Witness + 3 Adversarial Mutants]:
     - Self-verified 256-lane `ucontext` CTA simulator (`-O2 -ffp-contract=off`)
       exercising both an independent reference kernel (harness meta-QA) and the
       live extracted `imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<4/8>` +
       host launcher across a 7-row CCT matrix:
         rows {2, 3, 4, 6, 8} x n_seq {1, 2, 3, 4} x snap {none, partial, full}
         x non-monotonic sequence start offsets x padding/tail guards x
         1-ULP cancellation inputs x `g > 20` / `g <= 20` / zero-scale rows.
     - Verifies 3 adversarial single-fault mutants (`mut_fmaf_conv`, `mut_snap_r1`,
       `mut_ba_gate_idx`) are caught loudly with bit-level diagnostics.

Standalone run:
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v \
      features/leapquant-v3/tests/musa_wave_cdm9c_gdn_preq_conv_test.py
"""

from __future__ import annotations

import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
REPACK_HPP = ROOT / "features/grouped-moe/src/imma_repack.hpp"
REPACK_HIP = ROOT / "features/grouped-moe/src/imma_repack.hip"
SEAMS_CPP = ROOT / "features/grouped-moe/src/seams.cpp"
SEAMS_QWEN4_CPP = ROOT / "features/leapquant-v3/src/seams_qwen4.cpp"
GDN_LEAP_HIP = ROOT / "features/leapquant-v3/src/gdn_leap.hip"

KERNEL_NAME = "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel"
HOST_NAME = "imma_mixed2_u4u8_prequant_gdn_conv_seqs4"
WEAK_ABI_NAME = "herd_imma_gdn_mixed2_conv_gates_seqs4"
SWITCH_ENV = "HERD_MUSA_GDN_FUSE_CONV_SEQS4"


# ---------------------------------------------------------------------------
# Lexical & C++ extraction helpers (comment/string aware, zero external deps)
# ---------------------------------------------------------------------------

def strip_comments(src: str) -> str:
    out: list[str] = []
    i, n = 0, len(src)
    in_str = in_chr = False
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        elif in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
        else:
            if c == "/" and nxt == "/":
                i += 2
                while i < n and src[i] != "\n":
                    i += 1
            elif c == "/" and nxt == "*":
                i += 2
                while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
                i += 2
            else:
                if c == '"':
                    in_str = True
                elif c == "'":
                    in_chr = True
                out.append(c)
                i += 1
    return "".join(out)


def find_closing_brace(src: str, open_idx: int) -> int:
    depth = 0
    i, n = open_idx, len(src)
    in_str = in_chr = False
    while i < n:
        c = src[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == '"':
                in_str = False
        elif in_chr:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == "'":
                in_chr = False
        else:
            if c == '"':
                in_str = True
            elif c == "'":
                in_chr = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return i + 1
        i += 1
    raise ValueError("Unbalanced brace in source")


def extract_function_def(src: str, name: str, *, template: bool = False) -> str | None:
    if template:
        pat = rf"template\s*<[^>]+>\s*(?:__global__|__device__\s+__forceinline__|static\s+inline)[^{{;]*\b{re.escape(name)}\s*\("
    else:
        pat = rf"(?:extern\s+\"C\"[^{{;]*|static\s+inline\s+|bool\s+|void\s+|__global__\s+void[^{{;]*)\b{re.escape(name)}\s*\("
    for m in re.finditer(pat, src):
        # Reject forward declarations (semicolon before opening brace)
        pos_paren = m.end() - 1
        depth = 0
        i = pos_paren
        while i < len(src):
            if src[i] == "(":
                depth += 1
            elif src[i] == ")":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
        tail = src[i:i + 120]
        semi = tail.find(";")
        brace = tail.find("{")
        if brace == -1 or (semi != -1 and semi < brace):
            continue
        open_idx = i + brace
        end_idx = find_closing_brace(src, open_idx)
        return src[m.start():end_idx]
    return None


def find_local_arrays(fn_src: str) -> list[str]:
    """Detect non-__shared__ stack arrays inside a GPU kernel body (LMEM hazard on mp_21)."""
    body = fn_src[fn_src.index("{"):]
    # Strip `__shared__ union/struct { ... } name;` blocks so shared union members are never misflagged.
    cleaned_parts: list[str] = []
    i = 0
    while True:
        m = re.search(r"__shared__\s+(?:union|struct)\b[^{;]*\{", body[i:])
        if not m:
            cleaned_parts.append(body[i:])
            break
        cleaned_parts.append(body[i:i + m.start()])
        end_b = find_closing_brace(body, i + m.end() - 1)
        semi = body.find(";", end_b)
        i = (semi + 1) if semi != -1 else end_b
    cleaned = "".join(cleaned_parts)

    hits: list[str] = []
    pat = re.compile(
        r"(?m)^[ \t]*(?!.*__shared__)(?!.*constexpr\b)(?:const\s+)?"
        r"(?:float|double|int|unsigned(?:\s+int)?|uint8_t|uint16_t|uint32_t|uint64_t|"
        r"int8_t|int16_t|int32_t|int64_t|uint2|uint4|float2|float4|__half|__half2)"
        r"\s+([A-Za-z_]\w*)\s*\x5b[^\x5d]+\x5d"
    )
    for m in pat.finditer(cleaned):
        hits.append(m.group(0).strip())
    return hits


def estimate_raw_smem_bytes(fn_src: str, R: int) -> tuple[int, list[str]]:
    """Conservatively compute static raw __shared__ bytes (respecting union aliasing)."""
    body = fn_src[fn_src.index("{"):]
    type_sizes = {
        "uint8_t": 1, "int8_t": 1, "char": 1, "bool": 1,
        "uint16_t": 2, "int16_t": 2, "__half": 2,
        "float": 4, "int": 4, "unsigned": 4, "unsigned int": 4,
        "uint32_t": 4, "int32_t": 4, "__half2": 4,
        "double": 8, "uint64_t": 8, "int64_t": 8, "uint2": 8, "float2": 8, "size_t": 8,
        "uint4": 16, "float4": 16,
    }

    def eval_dim(expr: str) -> int:
        expr = expr.replace("R", str(R)).strip()
        if not re.fullmatch(r"[0-9+\-*/() \t]+", expr):
            raise ValueError(f"Non-constant SMEM dim expression: {expr!r}")
        return int(eval(expr, {"__builtins__": {}}, {}))

    def decl_bytes(segment: str) -> list[tuple[str, int]]:
        out: list[tuple[str, int]] = []
        dpat = re.compile(
            r"\b(unsigned\s+int|uint8_t|int8_t|uint16_t|int16_t|uint32_t|int32_t|"
            r"uint64_t|int64_t|float4|float2|uint4|uint2|__half2|__half|float|double|int|unsigned|size_t)\s+"
            r"([A-Za-z_]\w*)\s*((?:\x5b[^\x5d]+\x5d)+)\s*;"
        )
        for m in dpat.finditer(segment):
            tname = re.sub(r"\s+", " ", m.group(1))
            elems = 1
            for d in re.findall(r"\x5b([^\x5d]+)\x5d", m.group(3)):
                elems *= eval_dim(d)
            out.append((m.group(0).strip(), type_sizes[tname] * elems))
        return out

    total = 0
    details: list[str] = []
    i = 0
    while True:
        m = re.search(r"__shared__\s+", body[i:])
        if not m:
            break
        start = i + m.start()
        after = i + m.end()
        if body[after:].startswith("union"):
            open_b = body.index("{", after)
            end_b = find_closing_brace(body, open_b)
            union_body = body[open_b + 1:end_b - 1]
            # Handle structs inside union as sum of fields, standalone decls as individual members
            member_sizes: list[int] = []
            masked = union_body
            for sm in list(re.finditer(r"struct\s*[A-Za-z_0-9]*\s*\{", union_body)):
                sb = sm.end() - 1
                se = find_closing_brace(union_body, sb)
                s_sum = sum(sz for _, sz in decl_bytes(union_body[sb + 1:se - 1]))
                member_sizes.append(s_sum)
                masked = masked.replace(union_body[sm.start():se], "")
            for _, sz in decl_bytes(masked):
                member_sizes.append(sz)
            u_sz = max(member_sizes) if member_sizes else 0
            total += u_sz
            details.append(f"union({member_sizes}) -> {u_sz} B")
            semi = body.find(";", end_b)
            i = (semi + 1) if semi != -1 else end_b
        else:
            semi = body.find(";", after)
            stmt = body[start:semi + 1]
            items = decl_bytes(stmt)
            for desc, sz in items:
                total += sz
                details.append(f"{desc} -> {sz} B")
            i = semi + 1
    return total, details


# ---------------------------------------------------------------------------
# Host C++ 256-lane CTA Simulator & CCT Witness (self-contained, -ffp-contract=off)
# ---------------------------------------------------------------------------

CTA_SIM_HEADER = r'''
#include <ucontext.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__
#define __shared__ static
#define __launch_bounds__(...)

using cudaStream_t = void*;

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct uint3 { unsigned x, y, z; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct alignas(16) float4 { float x, y, z, w; };

static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    return uint4{x, y, z, w};
}

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t acc = c;
    for (int i = 0; i < 4; ++i) {
        acc += ((a >> (i * 8)) & 0xFFu) * ((b >> (i * 8)) & 0xFFu);
    }
    return acc;
}

static inline uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

static inline float __fmul_rn(float a, float b) { return a * b; }

static dim3 blockIdx{0, 0, 0};
static dim3 blockDim{256, 1, 1};
static dim3 gridDim{1, 1, 1};
static uint3 threadIdx{0, 0, 0};

struct CtaSim {
    static constexpr int kThreads = 256;
    static constexpr size_t kStackBytes = 32768;
    enum class State { Ready, Sync, Shfl, Done };

    struct Lane {
        ucontext_t ctx{};
        std::vector<char> stack;
        State state = State::Ready;
        uint32_t shfl_val = 0;
        int shfl_mask = 0;
        uint32_t shfl_out = 0;
    };

    std::array<Lane, kThreads> lanes;
    ucontext_t sched{};
    void (*fn)() = nullptr;
    int cur = -1;
    int barrier_count = 0;

    static CtaSim* active;

    static void trampoline() {
        CtaSim* self = active;
        self->fn();
        self->lanes[self->cur].state = State::Done;
        swapcontext(&self->lanes[self->cur].ctx, &self->sched);
    }

    void run(void (*kernel_thunk)()) {
        fn = kernel_thunk;
        barrier_count = 0;
        for (int t = 0; t < kThreads; ++t) {
            lanes[t].stack.assign(kStackBytes, 0);
            lanes[t].state = State::Ready;
            getcontext(&lanes[t].ctx);
            lanes[t].ctx.uc_stack.ss_sp = lanes[t].stack.data();
            lanes[t].ctx.uc_stack.ss_size = lanes[t].stack.size();
            lanes[t].ctx.uc_link = nullptr;
            makecontext(&lanes[t].ctx, trampoline, 0);
        }
        active = this;
        while (true) {
            bool any_ready = false;
            int done_cnt = 0;
            int sync_cnt = 0;
            int shfl_cnt = 0;
            for (int t = 0; t < kThreads; ++t) {
                if (lanes[t].state == State::Ready) {
                    any_ready = true;
                    cur = t;
                    threadIdx = {unsigned(t), 0u, 0u};
                    swapcontext(&sched, &lanes[t].ctx);
                }
                if (lanes[t].state == State::Done) ++done_cnt;
                else if (lanes[t].state == State::Sync) ++sync_cnt;
                else if (lanes[t].state == State::Shfl) ++shfl_cnt;
            }
            if (done_cnt == kThreads) break;
            if (shfl_cnt > 0) {
                // Resolve per-warp shfl_xor_sync: every lane in an active warp must participate.
                for (int w = 0; w < kThreads / 32; ++w) {
                    int in_shfl = 0;
                    for (int l = 0; l < 32; ++l) {
                        if (lanes[w * 32 + l].state == State::Shfl) ++in_shfl;
                    }
                    if (in_shfl == 0) continue;
                    if (in_shfl != 32) {
                        throw std::runtime_error("divergent __shfl_xor_sync within warp " + std::to_string(w));
                    }
                    for (int l = 0; l < 32; ++l) {
                        const int src_l = l ^ lanes[w * 32 + l].shfl_mask;
                        lanes[w * 32 + l].shfl_out = lanes[w * 32 + src_l].shfl_val;
                    }
                    for (int l = 0; l < 32; ++l) lanes[w * 32 + l].state = State::Ready;
                }
                continue;
            }
            if (sync_cnt == kThreads) {
                ++barrier_count;
                for (int t = 0; t < kThreads; ++t) lanes[t].state = State::Ready;
                continue;
            }
            if (!any_ready) {
                throw std::runtime_error(
                    "divergent __syncthreads deadlock: sync=" + std::to_string(sync_cnt) +
                    " done=" + std::to_string(done_cnt) + " shfl=" + std::to_string(shfl_cnt));
            }
        }
        active = nullptr;
    }
};
CtaSim* CtaSim::active = nullptr;

static inline void __syncthreads() {
    CtaSim* self = CtaSim::active;
    self->lanes[self->cur].state = CtaSim::State::Sync;
    swapcontext(&self->lanes[self->cur].ctx, &self->sched);
}

static inline uint32_t __shfl_xor_sync(uint32_t /*mask*/, uint32_t val, int lane_mask) {
    CtaSim* self = CtaSim::active;
    auto& ln = self->lanes[self->cur];
    ln.shfl_val = val;
    ln.shfl_mask = lane_mask;
    ln.state = CtaSim::State::Shfl;
    swapcontext(&ln.ctx, &self->sched);
    return ln.shfl_out;
}

static inline float __shfl_xor_sync(uint32_t mask, float val, int lane_mask) {
    uint32_t u = f32_bits(val);
    uint32_t out = __shfl_xor_sync(mask, u, lane_mask);
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

namespace herd::grouped_moe {

struct ImmaGrMatDesc {
    const void* base = nullptr;
    size_t scales_off = 0;
    size_t wsums_off = 0;
    int n_in = 0;
    int n_out = 0;
    int n_out_padded = 0;
    bool is_u4 = false;
    float out_scale = 1.0f;
    bool is_u3 = false;
    size_t smooth_off = 0;
};

struct ImmaCompactX {
    const uint32_t* x_u32 = nullptr;
    const float* x_scales = nullptr;
    const uint32_t* x_sums = nullptr;
    int n_in = 0;
    int rows = 0;
};

struct ImmaGdnSeqConv4 {
    int n_seq = 0;
    int first0 = 0, rows0 = 0;
    int first1 = 0, rows1 = 0;
    int first2 = 0, rows2 = 0;
    int first3 = 0, rows3 = 0;
    float* past0 = nullptr; float* snap0 = nullptr;
    float* past1 = nullptr; float* snap1 = nullptr;
    float* past2 = nullptr; float* snap2 = nullptr;
    float* past3 = nullptr; float* snap3 = nullptr;
};

static inline size_t imma_align16(size_t n) noexcept { return (n + 15u) & ~size_t(15u); }

struct LaunchRecord {
    int count = 0;
    unsigned grid_x = 0;
    unsigned block_x = 0;
    int R_val = 0;
};
static LaunchRecord g_launch_rec{};
static bool g_dry_run_only = false;

template <int R, class Fn>
static void run_grid_kernel(unsigned grid_x, unsigned block_x, Fn&& body) {
    g_launch_rec.count++;
    g_launch_rec.grid_x = grid_x;
    g_launch_rec.block_x = block_x;
    g_launch_rec.R_val = R;
    if (g_dry_run_only) return;
    if (block_x != 256u) throw std::runtime_error("expected 256 threads per CTA");
    static Fn* s_fn = nullptr;
    s_fn = &body;
    gridDim = dim3(grid_x, 1, 1);
    blockDim = dim3(block_x, 1, 1);
    auto thunk = []() { (*s_fn)(); };
    auto sim = std::make_unique<CtaSim>();
    for (unsigned bx = 0; bx < grid_x; ++bx) {
        blockIdx = dim3(bx, 0, 0);
        sim->run(thunk);
    }
}

'''

# Minimal reference kernel mirroring the exact CDM-9C2 contract (used ONLY for harness meta-QA self-check)
REF_KERNEL_FOR_SELFCHECK = r'''
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel(
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums, int rows,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w,
    ImmaGdnSeqConv4 sc,
    float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads) {
    static_assert(R == 4 || R == 8);
    __shared__ union {
        uint32_t sx[512];
        float sv[R][64];
    } sm;

    const int blk = int(blockIdx.x);
    if (blk > nb_wqkv) return;
    const bool is_ba = (blk == nb_wqkv);
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    constexpr int kStride = (R == 4) ? 128 : 64;
    constexpr int kPasses = (R == 4) ? 4 : 8;

    auto load_chunk = [&](int p) {
        if constexpr (R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? x_u32[size_t(ri + 2) * 512u + size_t(off)] : 0x80808080u;
        } else {
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? x_u32[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
        }
    };
    load_chunk(0);
    __syncthreads();

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;

    if (!is_ba) {
        constexpr int k128 = 16;
        constexpr int k_p = k128 / kPasses;
        const uint4* wp = reinterpret_cast<const uint4*>(wqkv_base) + size_t(blk) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, sm.sx[0 * kStride + ko_off], acc0); acc0 = __dp4a(hi, sm.sx[0 * kStride + ko_off + 4], acc0);
            acc1 = __dp4a(lo, sm.sx[1 * kStride + ko_off], acc1); acc1 = __dp4a(hi, sm.sx[1 * kStride + ko_off + 4], acc1);
            acc2 = __dp4a(lo, sm.sx[2 * kStride + ko_off], acc2); acc2 = __dp4a(hi, sm.sx[2 * kStride + ko_off + 4], acc2);
            acc3 = __dp4a(lo, sm.sx[3 * kStride + ko_off], acc3); acc3 = __dp4a(hi, sm.sx[3 * kStride + ko_off + 4], acc3);
            if constexpr (R == 8) {
                acc4 = __dp4a(lo, sm.sx[4 * kStride + ko_off], acc4); acc4 = __dp4a(hi, sm.sx[4 * kStride + ko_off + 4], acc4);
                acc5 = __dp4a(lo, sm.sx[5 * kStride + ko_off], acc5); acc5 = __dp4a(hi, sm.sx[5 * kStride + ko_off + 4], acc5);
                acc6 = __dp4a(lo, sm.sx[6 * kStride + ko_off], acc6); acc6 = __dp4a(hi, sm.sx[6 * kStride + ko_off + 4], acc6);
                acc7 = __dp4a(lo, sm.sx[7 * kStride + ko_off], acc7); acc7 = __dp4a(hi, sm.sx[7 * kStride + ko_off + 4], acc7);
            }
        };
        for (int p = 0; p < kPasses; ++p) {
            for (int kt = 0; kt < k_p; ++kt) {
                const int kt_nxt = p * k_p + kt + 1;
                const uint4 w_nxt = (kt_nxt < k128) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 32 + k4;
                dp_word(w_cur.x, ko + 0); dp_word(w_cur.y, ko + 8);
                dp_word(w_cur.z, ko + 16); dp_word(w_cur.w, ko + 24);
                w_cur = w_nxt;
            }
            if (p + 1 < kPasses) { __syncthreads(); load_chunk(p + 1); __syncthreads(); }
        }
    } else {
        constexpr int k64 = 32;
        constexpr int k_p = k64 / kPasses;
        const uint4* wp = reinterpret_cast<const uint4*>(ba_base) + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_u8_word = [&](uint32_t ww, int ko_off) {
            acc0 = __dp4a(ww, sm.sx[0 * kStride + ko_off], acc0);
            acc1 = __dp4a(ww, sm.sx[1 * kStride + ko_off], acc1);
            acc2 = __dp4a(ww, sm.sx[2 * kStride + ko_off], acc2);
            acc3 = __dp4a(ww, sm.sx[3 * kStride + ko_off], acc3);
            if constexpr (R == 8) {
                acc4 = __dp4a(ww, sm.sx[4 * kStride + ko_off], acc4);
                acc5 = __dp4a(ww, sm.sx[5 * kStride + ko_off], acc5);
                acc6 = __dp4a(ww, sm.sx[6 * kStride + ko_off], acc6);
                acc7 = __dp4a(ww, sm.sx[7 * kStride + ko_off], acc7);
            }
        };
        for (int p = 0; p < kPasses; ++p) {
            for (int kt = 0; kt < k_p; ++kt) {
                const int kt_nxt = p * k_p + kt + 1;
                const uint4 w_nxt = (kt_nxt < k64) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 16 + k4;
                dp_u8_word(w_cur.x, ko + 0); dp_u8_word(w_cur.y, ko + 4);
                dp_u8_word(w_cur.z, ko + 8); dp_u8_word(w_cur.w, ko + 12);
                w_cur = w_nxt;
            }
            if (p + 1 < kPasses) { __syncthreads(); load_chunk(p + 1); __syncthreads(); }
        }
    }

    auto shfl4 = [](unsigned int& v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
    };
    shfl4(acc0); shfl4(acc1); shfl4(acc2); shfl4(acc3);
    if constexpr (R == 8) { shfl4(acc4); shfl4(acc5); shfl4(acc6); shfl4(acc7); }

    __syncthreads(); // WAR barrier before union-aliased sm.sv write!

    if (k4 == 0) {
        const int mr_local = r64;
        const int mr = is_ba ? mr_local : (blk * 64 + mr_local);
        const int lim = is_ba ? ba_n_out : wqkv_n_out;
        if (mr < lim) {
            const auto* wb = static_cast<const uint8_t*>(is_ba ? ba_base : wqkv_base);
            const float ws = reinterpret_cast<const float*>(wb + (is_ba ? ba_sc_off : wqkv_sc_off))[mr]
                           * (is_ba ? ba_os : wqkv_os);
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + (is_ba ? ba_ws_off : wqkv_ws_off))[mr];
            auto to_f = [&](uint32_t dot_u, int r) -> float {
                if (r >= rows) return 0.0f;
                const uint32_t xsu = x_sums[r];
                const int32_t sd = !is_ba
                    ? int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10))
                    : int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                return float(sd) * (ws * x_scales[r]);
            };
            sm.sv[0][mr_local] = to_f(acc0, 0);
            sm.sv[1][mr_local] = to_f(acc1, 1);
            sm.sv[2][mr_local] = to_f(acc2, 2);
            sm.sv[3][mr_local] = to_f(acc3, 3);
            if constexpr (R == 8) {
                sm.sv[4][mr_local] = to_f(acc4, 4);
                sm.sv[5][mr_local] = to_f(acc5, 5);
                sm.sv[6][mr_local] = to_f(acc6, 6);
                sm.sv[7][mr_local] = to_f(acc7, 7);
            }
        }
    }
    __syncthreads();

    if (tid < 64) {
        if (is_ba) {
            if (tid < ba_n_out) {
                if (tid < v_heads) {
                    for (int r = 0; r < rows; ++r) {
                        const float vb = sm.sv[r][tid];
                        beta_out[size_t(r) * size_t(v_heads) + size_t(tid)] = 1.0f / (1.0f + expf(-vb));
                    }
                } else {
                    const int h = tid - v_heads;
                    if (h < v_heads) {
                        const float dt_h = dt[h];
                        const float a_h = a[h];
                        for (int r = 0; r < rows; ++r) {
                            const float g = sm.sv[r][tid] + dt_h;
                            alpha_out[size_t(r) * size_t(v_heads) + size_t(h)] =
                                expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a_h);
                        }
                    }
                }
            }
        } else {
            const int mr = blk * 64 + tid;
            if (mr < conv_dim) {
                const float* wc = conv_w + size_t(mr) * 4u;
                const float wc0 = wc[0], wc1 = wc[1], wc2 = wc[2], wc3 = wc[3];
                for (int s = 0; s < sc.n_seq; ++s) {
                    const int first = (s == 0) ? sc.first0 : (s == 1) ? sc.first1 : (s == 2) ? sc.first2 : sc.first3;
                    const int cnt   = (s == 0) ? sc.rows0  : (s == 1) ? sc.rows1  : (s == 2) ? sc.rows2  : sc.rows3;
                    float* past_s   = (s == 0) ? sc.past0  : (s == 1) ? sc.past1  : (s == 2) ? sc.past2  : sc.past3;
                    float* snap_s   = (s == 0) ? sc.snap0  : (s == 1) ? sc.snap1  : (s == 2) ? sc.snap2  : sc.snap3;
                    float* p = past_s + size_t(mr) * 3u;
                    float s0 = p[0], s1 = p[1], s2 = p[2];
                    for (int r = 0; r < cnt; ++r) {
                        const int row = first + r;
                        const float vr = sm.sv[row][tid];
                        const float sum = s0 * wc0 + s1 * wc1 + s2 * wc2 + vr * wc3;
                        s0 = s1; s1 = s2; s2 = vr;
                        if (r == 0 && snap_s) {
                            float* ps = snap_s + size_t(mr) * 3u;
                            ps[0] = s0; ps[1] = s1; ps[2] = s2;
                        }
                        qkv_out[size_t(row) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
                    }
                    p[0] = s0; p[1] = s1; p[2] = s2;
                }
            } else if (mr < wqkv_n_out) {
                for (int r = 0; r < rows; ++r) {
                    qkv_gate_out[size_t(r) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[r][tid];
                }
            }
        }
    }
}

static bool imma_mixed2_u4u8_prequant_gdn_conv_seqs4(
    const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
    const ImmaCompactX& cx, float* qkv_gate_out,
    const float* conv_w, const ImmaGdnSeqConv4& sc,
    float* qkv_out, const float* dt, const float* a,
    float* alpha_out, float* beta_out,
    int k_heads, int v_heads, void* stream) {
    if (!wqkv.base || !ba.base || !cx.x_u32 || !cx.x_scales || !cx.x_sums ||
        !qkv_gate_out || !conv_w || !qkv_out || !dt || !a || !alpha_out || !beta_out || !stream) return false;
    const int rows = cx.rows;
    if (rows < 2 || rows > 8 || cx.n_in != 2048 || sc.n_seq < 1 || sc.n_seq > 4) return false;
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0) return false;
    unsigned covered = 0u;
    for (int i = 0; i < sc.n_seq; ++i) {
        const int f = (i == 0) ? sc.first0 : (i == 1) ? sc.first1 : (i == 2) ? sc.first2 : sc.first3;
        const int c = (i == 0) ? sc.rows0  : (i == 1) ? sc.rows1  : (i == 2) ? sc.rows2  : sc.rows3;
        float* p    = (i == 0) ? sc.past0  : (i == 1) ? sc.past1  : (i == 2) ? sc.past2  : sc.past3;
        if (f < 0 || c < 1 || c > 2 || f + c > rows || !p) return false;
        for (int j = 0; j < c; ++j) {
            const unsigned bit = 1u << unsigned(f + j);
            if (covered & bit) return false;
            covered |= bit;
        }
    }
    if (covered != ((1u << unsigned(rows)) - 1u)) return false;
    if (rows <= 4) {
        imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<4><<<unsigned(nb_wqkv + 1), 256, 0, stream>>>(
            cx.x_u32, cx.x_scales, cx.x_sums, rows,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    } else {
        imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<8><<<unsigned(nb_wqkv + 1), 256, 0, stream>>>(
            cx.x_u32, cx.x_scales, cx.x_sums, rows,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    }
    return true;
}
'''

CTA_SIM_DRIVER = r'''
} // namespace herd::grouped_moe

using namespace herd::grouped_moe;

// Deterministic U4/U8 Contig64 weight packing directly matching imma_repack.hip layout.
struct PackedU4 {
    std::vector<uint8_t> buf;
    size_t sc_off = 0;
    size_t ws_off = 0;
    int n_out = 0;
    int n_pad = 0;
    std::vector<int8_t> signed_w; // [n_out * 2048] in [-8..7]
    std::vector<float> scales;    // [n_out]
};

static PackedU4 make_u4_matrix(int n_out, uint32_t seed) {
    constexpr int K = 2048;
    const int n_pad = ((n_out + 63) / 64) * 64;
    const size_t code_bytes = size_t(n_pad) * (K / 2);
    const size_t sc_off = imma_align16(code_bytes);
    const size_t ws_off = imma_align16(sc_off + size_t(n_pad) * sizeof(float));
    const size_t total = imma_align16(ws_off + size_t(n_pad) * sizeof(uint32_t));
    PackedU4 m;
    m.buf.assign(total, 0u);
    m.sc_off = sc_off;
    m.ws_off = ws_off;
    m.n_out = n_out;
    m.n_pad = n_pad;
    m.signed_w.assign(size_t(n_out) * K, 0);
    m.scales.assign(size_t(n_out), 0.0f);

    auto* w_u4 = reinterpret_cast<uint4*>(m.buf.data());
    auto* w_sc = reinterpret_cast<float*>(m.buf.data() + sc_off);
    auto* w_su = reinterpret_cast<uint32_t*>(m.buf.data() + ws_off);

    for (int r = 0; r < n_out; ++r) {
        const float sc = 0.0017f * (1.0f + float((r * 13 + seed) % 19) * 0.11f);
        m.scales[r] = sc;
        w_sc[r] = sc;
        uint32_t sum = 0u;
        const int b64 = r >> 6;
        const int r64 = r & 63;
        for (int kt = 0; kt < 16; ++kt) {
            for (int k4 = 0; k4 < 4; ++k4) {
                uint32_t words[4] = {0u, 0u, 0u, 0u};
                for (int sub = 0; sub < 4; ++sub) {
                    const int word_lo = kt * 32 + sub * 8 + k4;
                    const int word_hi = kt * 32 + sub * 8 + 4 + k4;
                    uint32_t packed = 0u;
                    for (int b = 0; b < 4; ++b) {
                        auto h = [&](int col) -> int {
                            uint32_t x = seed ^ (uint32_t(r + 1) * 0x9e3779b1u) ^ (uint32_t(col + 7) * 0x85ebca77u);
                            x ^= x >> 15; x *= 0x2c1b3c6du; x ^= x >> 12;
                            return int(x & 15u); // 0..15 => signed [-8..7]
                        };
                        const int q_lo = h(word_lo * 4 + b);
                        const int q_hi = h(word_hi * 4 + b);
                        m.signed_w[size_t(r) * K + size_t(word_lo * 4 + b)] = int8_t(q_lo - 8);
                        m.signed_w[size_t(r) * K + size_t(word_hi * 4 + b)] = int8_t(q_hi - 8);
                        sum += uint32_t(q_lo + q_hi);
                        const uint32_t byte_v = uint32_t(q_lo) | (uint32_t(q_hi) << 4);
                        packed |= (byte_v << (b * 8));
                    }
                    words[sub] = packed;
                }
                const int tid = (r64 << 2) | k4;
                w_u4[(size_t(b64) * 16u + size_t(kt)) * 256u + size_t(tid)] =
                    make_uint4(words[0], words[1], words[2], words[3]);
            }
        }
        w_su[r] = sum;
    }
    return m;
}

struct PackedU8 {
    std::vector<uint8_t> buf;
    size_t sc_off = 0;
    size_t ws_off = 0;
    int n_out = 0;
    int n_pad = 0;
    std::vector<int8_t> signed_w; // [n_out * 2048] in [-127..127]
    std::vector<float> scales;    // [n_out]
};

static PackedU8 make_u8_matrix(int n_out, uint32_t seed) {
    constexpr int K = 2048;
    const int n_pad = ((n_out + 63) / 64) * 64;
    const size_t code_bytes = size_t(n_pad) * K;
    const size_t sc_off = imma_align16(code_bytes);
    const size_t ws_off = imma_align16(sc_off + size_t(n_pad) * sizeof(float));
    const size_t total = imma_align16(ws_off + size_t(n_pad) * sizeof(uint32_t));
    PackedU8 m;
    m.buf.assign(total, 0u);
    m.sc_off = sc_off;
    m.ws_off = ws_off;
    m.n_out = n_out;
    m.n_pad = n_pad;
    m.signed_w.assign(size_t(n_out) * K, 0);
    m.scales.assign(size_t(n_out), 0.0f);

    auto* w_u4 = reinterpret_cast<uint4*>(m.buf.data());
    auto* w_sc = reinterpret_cast<float*>(m.buf.data() + sc_off);
    auto* w_su = reinterpret_cast<uint32_t*>(m.buf.data() + ws_off);

    for (int r = 0; r < n_out; ++r) {
        // Make one alpha row produce large g > 20.0f and another produce g <= 20.0f.
        const float sc = (r == n_out - 1) ? 0.065f : (0.00041f * (1.0f + float((r * 7 + seed) % 11) * 0.19f));
        m.scales[r] = sc;
        w_sc[r] = sc;
        uint32_t sum = 0u;
        const int b64 = r >> 6;
        const int r64 = r & 63;
        for (int kt = 0; kt < 32; ++kt) {
            for (int k4 = 0; k4 < 4; ++k4) {
                uint32_t words[4] = {0u, 0u, 0u, 0u};
                for (int sub = 0; sub < 4; ++sub) {
                    const int word_idx = kt * 16 + sub * 4 + k4;
                    uint32_t packed = 0u;
                    for (int b = 0; b < 4; ++b) {
                        const int col = word_idx * 4 + b;
                        uint32_t x = seed ^ (uint32_t(r + 3) * 0x7feb352du) ^ (uint32_t(col + 11) * 0x846ca68bu);
                        x ^= x >> 16; x *= 0x85ebca6bu; x ^= x >> 13;
                        int sv = (r == n_out - 1) ? int(40 + (x % 40u)) : (int(x % 255u) - 127);
                        const uint32_t q = uint32_t(sv + 128);
                        m.signed_w[size_t(r) * K + size_t(col)] = int8_t(sv);
                        sum += q;
                        packed |= (q << (b * 8));
                    }
                    words[sub] = packed;
                }
                const int tid = (r64 << 2) | k4;
                w_u4[(size_t(b64) * 32u + size_t(kt)) * 256u + size_t(tid)] =
                    make_uint4(words[0], words[1], words[2], words[3]);
            }
        }
        w_su[r] = sum;
    }
    return m;
}

struct CompactInput {
    std::vector<uint32_t> x_u32;
    std::vector<float> x_scales;
    std::vector<uint32_t> x_sums;
    std::vector<int8_t> signed_x;
};

static CompactInput make_compact_x(int rows, uint32_t seed) {
    constexpr int K = 2048;
    CompactInput ci;
    ci.x_u32.assign(size_t(rows) * 512u, 0x80808080u);
    ci.x_scales.assign(size_t(rows), 0.0f);
    ci.x_sums.assign(size_t(rows), 0u);
    ci.signed_x.assign(size_t(rows) * K, 0);
    for (int r = 0; r < rows; ++r) {
        // Include an exact all-zero row on row==2 when rows>=4 to test zero-scale boundary.
        const bool zero_row = (rows >= 4 && r == 2);
        ci.x_scales[r] = zero_row ? 0.0f : (0.0083f * (1.0f + float(r) * 0.23f));
        uint32_t sum = 0u;
        for (int w = 0; w < 512; ++w) {
            uint32_t packed = 0u;
            for (int b = 0; b < 4; ++b) {
                const int col = w * 4 + b;
                int sv = 0;
                if (!zero_row) {
                    uint32_t h = seed ^ (uint32_t(r + 5) * 0x27d4eb2du) ^ (uint32_t(col + 1) * 0x165667b1u);
                    h ^= h >> 15; h *= 0x85ebca6bu; h ^= h >> 13;
                    sv = int(h % 255u) - 127;
                }
                const uint32_t q = uint32_t(sv + 128);
                ci.signed_x[size_t(r) * K + size_t(col)] = int8_t(sv);
                sum += q;
                packed |= (q << (b * 8));
            }
            ci.x_u32[size_t(r) * 512u + size_t(w)] = packed;
        }
        ci.x_sums[r] = sum;
    }
    return ci;
}

struct SeqSpec {
    int first;
    int cnt;
    bool has_snap;
};

struct CctCase {
    const char* name;
    int rows;
    int expected_R;
    int n_seq;
    SeqSpec seqs[4];
};

static void verify_cct_case(const CctCase& tc, const PackedU4& wqkv_m, const PackedU8& ba_m,
                            int k_heads, int v_heads) {
    constexpr int K = 2048;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    const int wqkv_n_out = conv_dim + d_inner;
    const int nb_wqkv = wqkv_m.n_pad >> 6;
    const float wqkv_os = 1.125f;
    const float ba_os = 0.875f;
    const float kSentinel = -9999.25f;

    const CompactInput ci = make_compact_x(tc.rows, 0x13579bdfu + uint32_t(tc.rows * 17 + tc.n_seq));

    std::vector<float> conv_w(size_t(conv_dim) * 4u);
    for (int c = 0; c < conv_dim; ++c) {
        // Explicit cancellation-prone weights on channel 0..15 so fmaf vs mul+add diverges by >= 1 ULP!
        if (c < 16) {
            conv_w[c * 4 + 0] = 1.0000001192092896f;
            conv_w[c * 4 + 1] = -1.0000002384185791f;
            conv_w[c * 4 + 2] = 0.3333333432674408f;
            conv_w[c * 4 + 3] = 0.6666666865348816f;
        } else {
            for (int t = 0; t < 4; ++t) {
                uint32_t h = uint32_t(c * 31 + t * 97 + 13) * 0x9e3779b1u;
                conv_w[c * 4 + t] = float(int(h % 2001u) - 1000) * 0.00113f;
            }
        }
    }

    std::vector<float> dt(static_cast<size_t>(v_heads));
    std::vector<float> a_vec(static_cast<size_t>(v_heads));
    for (int h = 0; h < v_heads; ++h) {
        dt[h] = (h == v_heads - 1) ? 18.5f : (-0.35f + 0.41f * float(h));
        a_vec[h] = -0.17f - 0.09f * float(h);
    }

    // Allocate per-sequence past & snap buffers with sentinel padding.
    std::array<std::vector<float>, 4> past_got, past_ref, snap_got, snap_ref;
    for (int s = 0; s < tc.n_seq; ++s) {
        past_got[s].assign(size_t(conv_dim) * 3u, 0.0f);
        for (int c = 0; c < conv_dim; ++c) {
            if (c < 16) {
                past_got[s][c * 3 + 0] = 1.0000001192092896f + float(s) * 1e-7f;
                past_got[s][c * 3 + 1] = 1.0000001192092896f;
                past_got[s][c * 3 + 2] = -0.7142857313156128f;
            } else {
                for (int k = 0; k < 3; ++k) {
                    uint32_t h = uint32_t((s + 1) * 131 + c * 17 + k * 53) * 0x85ebca6bu;
                    past_got[s][c * 3 + k] = float(int(h % 1001u) - 500) * 0.0037f;
                }
            }
        }
        past_ref[s] = past_got[s];
        snap_got[s].assign(size_t(conv_dim) * 3u, kSentinel);
        snap_ref[s] = snap_got[s];
    }

    // Allocate outputs with extra tail guard rows (8 + 1 rows) initialized to kSentinel.
    std::vector<float> qg_got(size_t(9) * size_t(wqkv_n_out), kSentinel);
    std::vector<float> qg_ref = qg_got;
    std::vector<float> qkv_got(size_t(9) * size_t(conv_dim), kSentinel);
    std::vector<float> qkv_ref = qkv_got;
    std::vector<float> alpha_got(size_t(9) * size_t(v_heads) + 64u, kSentinel);
    std::vector<float> alpha_ref = alpha_got;
    std::vector<float> beta_got(size_t(9) * size_t(v_heads) + 64u, kSentinel);
    std::vector<float> beta_ref = beta_got;

    ImmaGdnSeqConv4 sc{};
    sc.n_seq = tc.n_seq;
    for (int s = 0; s < tc.n_seq; ++s) {
        if (s == 0) { sc.first0 = tc.seqs[0].first; sc.rows0 = tc.seqs[0].cnt; sc.past0 = past_got[0].data(); sc.snap0 = tc.seqs[0].has_snap ? snap_got[0].data() : nullptr; }
        if (s == 1) { sc.first1 = tc.seqs[1].first; sc.rows1 = tc.seqs[1].cnt; sc.past1 = past_got[1].data(); sc.snap1 = tc.seqs[1].has_snap ? snap_got[1].data() : nullptr; }
        if (s == 2) { sc.first2 = tc.seqs[2].first; sc.rows2 = tc.seqs[2].cnt; sc.past2 = past_got[2].data(); sc.snap2 = tc.seqs[2].has_snap ? snap_got[2].data() : nullptr; }
        if (s == 3) { sc.first3 = tc.seqs[3].first; sc.rows3 = tc.seqs[3].cnt; sc.past3 = past_got[3].data(); sc.snap3 = tc.seqs[3].has_snap ? snap_got[3].data() : nullptr; }
    }

    // Independent mathematical reference (signed integer dot + gdn_leap exact non-fmaf conv4 + leap_gdn_gate_from).
    std::vector<float> raw_wqkv(size_t(tc.rows) * size_t(wqkv_n_out), 0.0f);
    for (int r = 0; r < tc.rows; ++r) {
        for (int mr = 0; mr < wqkv_n_out; ++mr) {
            int32_t dot = 0;
            const int8_t* wr = wqkv_m.signed_w.data() + size_t(mr) * K;
            const int8_t* xr = ci.signed_x.data() + size_t(r) * K;
            for (int k = 0; k < K; ++k) dot += int32_t(wr[k]) * int32_t(xr[k]);
            raw_wqkv[size_t(r) * size_t(wqkv_n_out) + size_t(mr)] =
                float(dot) * ((wqkv_m.scales[mr] * wqkv_os) * ci.x_scales[r]);
            if (mr >= conv_dim) {
                qg_ref[size_t(r) * size_t(wqkv_n_out) + size_t(mr)] =
                    raw_wqkv[size_t(r) * size_t(wqkv_n_out) + size_t(mr)];
            }
        }
    }
    for (int s = 0; s < tc.n_seq; ++s) {
        const int first = tc.seqs[s].first;
        const int cnt = tc.seqs[s].cnt;
        for (int c = 0; c < conv_dim; ++c) {
            const float wc0 = conv_w[c * 4 + 0], wc1 = conv_w[c * 4 + 1];
            const float wc2 = conv_w[c * 4 + 2], wc3 = conv_w[c * 4 + 3];
            float s0 = past_ref[s][c * 3 + 0], s1 = past_ref[s][c * 3 + 1], s2 = past_ref[s][c * 3 + 2];
            for (int r = 0; r < cnt; ++r) {
                const int row = first + r;
                const float vr = raw_wqkv[size_t(row) * size_t(wqkv_n_out) + size_t(c)];
                const float y = s0 * wc0 + s1 * wc1 + s2 * wc2 + vr * wc3;
                s0 = s1; s1 = s2; s2 = vr;
                if (r == 0 && tc.seqs[s].has_snap) {
                    snap_ref[s][c * 3 + 0] = s0;
                    snap_ref[s][c * 3 + 1] = s1;
                    snap_ref[s][c * 3 + 2] = s2;
                }
                qkv_ref[size_t(row) * size_t(conv_dim) + size_t(c)] = y * (1.0f / (1.0f + expf(-y)));
            }
            past_ref[s][c * 3 + 0] = s0;
            past_ref[s][c * 3 + 1] = s1;
            past_ref[s][c * 3 + 2] = s2;
        }
    }
    for (int r = 0; r < tc.rows; ++r) {
        for (int mr = 0; mr < 2 * v_heads; ++mr) {
            int32_t dot = 0;
            const int8_t* wr = ba_m.signed_w.data() + size_t(mr) * K;
            const int8_t* xr = ci.signed_x.data() + size_t(r) * K;
            for (int k = 0; k < K; ++k) dot += int32_t(wr[k]) * int32_t(xr[k]);
            const float v = float(dot) * ((ba_m.scales[mr] * ba_os) * ci.x_scales[r]);
            if (mr < v_heads) {
                beta_ref[size_t(r) * size_t(v_heads) + size_t(mr)] = 1.0f / (1.0f + expf(-v));
            } else {
                const int h = mr - v_heads;
                const float g = v + dt[h];
                alpha_ref[size_t(r) * size_t(v_heads) + size_t(h)] =
                    expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a_vec[h]);
            }
        }
    }

    ImmaGrMatDesc d_wqkv{wqkv_m.buf.data(), wqkv_m.sc_off, wqkv_m.ws_off, K, wqkv_n_out, wqkv_m.n_pad, true, wqkv_os, false, 0};
    ImmaGrMatDesc d_ba{ba_m.buf.data(), ba_m.sc_off, ba_m.ws_off, K, 2 * v_heads, ba_m.n_pad, false, ba_os, false, 0};
    ImmaCompactX cx{ci.x_u32.data(), ci.x_scales.data(), ci.x_sums.data(), K, tc.rows};

    g_launch_rec = {};
    g_dry_run_only = false;
    int dummy_stream = 1;
    const bool ok = @HOST_CALL@;
    if (!ok) {
        throw std::runtime_error(std::string(tc.name) + ": launcher returned false on valid CCT case");
    }
    if (g_launch_rec.count != 1 || g_launch_rec.grid_x != unsigned(nb_wqkv + 1) ||
        g_launch_rec.block_x != 256u || g_launch_rec.R_val != tc.expected_R) {
        throw std::runtime_error(
            std::string(tc.name) + ": wrong launch geometry count=" + std::to_string(g_launch_rec.count) +
            " grid=" + std::to_string(g_launch_rec.grid_x) + " (want " + std::to_string(nb_wqkv + 1) +
            ") block=" + std::to_string(g_launch_rec.block_x) + " R=" + std::to_string(g_launch_rec.R_val));
    }

    auto cmp_vec = [&](const char* tag, const std::vector<float>& got, const std::vector<float>& ref) {
        for (size_t i = 0; i < got.size(); ++i) {
            if (f32_bits(got[i]) != f32_bits(ref[i])) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "%s: %s bit mismatch at idx=%zu (got=%.9g [0x%08x], ref=%.9g [0x%08x])",
                              tc.name, tag, i, got[i], f32_bits(got[i]), ref[i], f32_bits(ref[i]));
                throw std::runtime_error(buf);
            }
        }
    };
    cmp_vec("qkv_out", qkv_got, qkv_ref);
    cmp_vec("qkv_gate_out(z)", qg_got, qg_ref);
    cmp_vec("alpha_out", alpha_got, alpha_ref);
    cmp_vec("beta_out", beta_got, beta_ref);
    for (int s = 0; s < tc.n_seq; ++s) {
        cmp_vec("past", past_got[s], past_ref[s]);
        cmp_vec("snap", snap_got[s], snap_ref[s]);
    }
}

static void verify_partition_rejects(const PackedU4& wqkv_m, const PackedU8& ba_m, int k_heads, int v_heads) {
    constexpr int K = 2048;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int wqkv_n_out = conv_dim + v_heads * 128;
    const CompactInput ci = make_compact_x(8, 0x55aa55aau);
    std::vector<float> qg(8 * wqkv_n_out, 0.0f), cw(conv_dim * 4, 0.0f), qkv(8 * conv_dim, 0.0f);
    std::vector<float> dt(v_heads, 0.0f), av(v_heads, 0.0f), ao(8 * v_heads, 0.0f), bo(8 * v_heads, 0.0f);
    std::vector<float> p0(conv_dim * 3, 0.0f), p1(conv_dim * 3, 0.0f), p2(conv_dim * 3, 0.0f), p3(conv_dim * 3, 0.0f);
    ImmaGrMatDesc d_wqkv{wqkv_m.buf.data(), wqkv_m.sc_off, wqkv_m.ws_off, K, wqkv_n_out, wqkv_m.n_pad, true, 1.0f, false, 0};
    ImmaGrMatDesc d_ba{ba_m.buf.data(), ba_m.sc_off, ba_m.ws_off, K, 2 * v_heads, ba_m.n_pad, false, 1.0f, false, 0};
    int dummy_stream = 1;
    g_dry_run_only = true;

    struct NegCase {
        const char* name;
        int rows;
        ImmaGdnSeqConv4 sc;
        bool bad_ba_u4 = false;
        bool bad_wqkv_u3 = false;
        int bad_n_in = 2048;
    };
    const NegCase negs[] = {
        {"rows_1_too_small", 1, {1, 0, 1, 0, 0, 0, 0, 0, 0, p0.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}},
        {"rows_9_too_large", 9, {4, 0, 2, 2, 2, 4, 2, 6, 2, p0.data(), nullptr, p1.data(), nullptr, p2.data(), nullptr, p3.data(), nullptr}},
        {"n_seq_0",          4, {0, 0, 0, 0, 0, 0, 0, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}},
        {"n_seq_5",          6, {5, 0, 1, 1, 1, 2, 1, 3, 1, p0.data(), nullptr, p1.data(), nullptr, p2.data(), nullptr, p3.data(), nullptr}},
        {"overlap_rows",     4, {2, 0, 2, 1, 2, 0, 0, 0, 0, p0.data(), nullptr, p1.data(), nullptr, nullptr, nullptr, nullptr, nullptr}},
        {"gap_missing_row",  4, {2, 0, 1, 2, 2, 0, 0, 0, 0, p0.data(), nullptr, p1.data(), nullptr, nullptr, nullptr, nullptr, nullptr}},
        {"cnt_gt_2",         4, {2, 0, 3, 3, 1, 0, 0, 0, 0, p0.data(), nullptr, p1.data(), nullptr, nullptr, nullptr, nullptr, nullptr}},
        {"cnt_eq_0",         2, {2, 0, 2, 0, 0, 0, 0, 0, 0, p0.data(), nullptr, p1.data(), nullptr, nullptr, nullptr, nullptr, nullptr}},
        {"neg_first",        2, {1, -1, 2, 0, 0, 0, 0, 0, 0, p0.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}},
        {"oob_first_plus_c", 3, {2, 0, 2, 2, 2, 0, 0, 0, 0, p0.data(), nullptr, p1.data(), nullptr, nullptr, nullptr, nullptr, nullptr}},
        {"null_past_ptr",    4, {2, 0, 2, 2, 2, 0, 0, 0, 0, p0.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}},
        {"ba_wrong_u4",      4, {2, 0, 2, 2, 2, 0, 0, 0, 0, p0.data(), nullptr, p1.data(), nullptr, nullptr, nullptr, nullptr, nullptr}, true, false, 2048},
        {"wqkv_wrong_u3",    4, {2, 0, 2, 2, 2, 0, 0, 0, 0, p0.data(), nullptr, p1.data(), nullptr, nullptr, nullptr, nullptr, nullptr}, false, true, 2048},
        {"wrong_n_in",       4, {2, 0, 2, 2, 2, 0, 0, 0, 0, p0.data(), nullptr, p1.data(), nullptr, nullptr, nullptr, nullptr, nullptr}, false, false, 1024},
    };
    for (const auto& nc : negs) {
        ImmaGrMatDesc wq = d_wqkv;
        ImmaGrMatDesc ba = d_ba;
        if (nc.bad_ba_u4) ba.is_u4 = true;
        if (nc.bad_wqkv_u3) wq.is_u3 = true;
        ImmaCompactX cx{ci.x_u32.data(), ci.x_scales.data(), ci.x_sums.data(), nc.bad_n_in, nc.rows};
        g_launch_rec = {};
        const ImmaGdnSeqConv4& sc = nc.sc;
        const bool ok = @HOST_CALL_NEG@;
        if (ok || g_launch_rec.count != 0) {
            throw std::runtime_error(std::string("Partition fail-closed violated for ") + nc.name);
        }
    }
    // Also verify real Qwen4 geometry (k_heads=16, v_heads=32 => nb_wqkv=192 => 193 CTAs) dry-run!
    {
        ImmaGrMatDesc wq_q4 = d_wqkv;
        wq_q4.n_out = 12288; wq_q4.n_out_padded = 12288;
        ImmaGrMatDesc ba_q4 = d_ba;
        ba_q4.n_out = 64; ba_q4.n_out_padded = 64;
        ImmaCompactX cx8{ci.x_u32.data(), ci.x_scales.data(), ci.x_sums.data(), 2048, 8};
        ImmaGdnSeqConv4 sc{4, 0, 2, 2, 2, 4, 2, 6, 2, p0.data(), nullptr, p1.data(), nullptr, p2.data(), nullptr, p3.data(), nullptr};
        g_launch_rec = {};
        const bool ok = @HOST_CALL_Q4@;
        if (!ok || g_launch_rec.count != 1 || g_launch_rec.grid_x != 193u || g_launch_rec.R_val != 8) {
            throw std::runtime_error("Qwen4 193-CTA (nb_wqkv=192 + 1) dry-run launch contract failed");
        }
    }
}

int main() {
    const int k_heads = 1;
    const int v_heads = 2; // conv_dim=512 (8 CTAs), d_inner=256 (4 CTAs), nb_wqkv=12 -> 13 CTAs total; ba_n_out=4 (<64 tail!)
    const int wqkv_n_out = (2 * k_heads + v_heads) * 128 + v_heads * 128;
    const PackedU4 wqkv_m = make_u4_matrix(wqkv_n_out, 0x11223344u);
    const PackedU8 ba_m = make_u8_matrix(2 * v_heads, 0x55667788u);

    const CctCase cases[] = {
        {"R4_rows2_seq1_snap",     2, 4, 1, {{0, 2, true}}},
        {"R4_rows3_seq2_mixed",    3, 4, 2, {{0, 1, false}, {1, 2, true}}},
        {"R4_rows4_b4hit_2x2",     4, 4, 2, {{0, 2, true},  {2, 2, true}}},
        {"R4_rows4_seq4_1x4",      4, 4, 4, {{0, 1, false}, {1, 1, true}, {2, 1, false}, {3, 1, true}}},
        {"R8_rows6_seq4_1212",     6, 8, 4, {{0, 1, false}, {1, 2, true}, {3, 1, true},  {4, 2, false}}},
        {"R8_rows8_b8hit_4x2",     8, 8, 4, {{0, 2, true},  {2, 2, true}, {4, 2, true},  {6, 2, true}}},
        {"R8_rows6_nonmonotonic",  6, 8, 4, {{4, 2, true},  {0, 1, true}, {3, 1, false}, {1, 2, true}}},
    };
    try {
        verify_partition_rejects(wqkv_m, ba_m, k_heads, v_heads);
        for (const auto& tc : cases) {
            verify_cct_case(tc, wqkv_m, ba_m, k_heads, v_heads);
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "WITNESS_FAIL: %s\n", ex.what());
        return 1;
    }
    std::printf("GDN_PREQ_CONV_WITNESS_OK\n");
    return 0;
}
'''


def rewrite_kernel_launches_for_host(src: str) -> str:
    """Rewrite CUDA triple-chevron kernel launches of KERNEL_NAME into run_grid_kernel<R>(...)."""
    pat = re.compile(
        rf"\b{re.escape(KERNEL_NAME)}\s*<\s*([^>]+?)\s*>\s*<<<\s*([^,>]+?)\s*,\s*([^,>]+?)(?:,[^>]+)?>>>\s*\("
    )
    out = src
    while True:
        m = pat.search(out)
        if not m:
            break
        r_arg = m.group(1).strip()
        grid_arg = m.group(2).strip()
        block_arg = m.group(3).strip()
        arg_open = m.end() - 1
        depth = 0
        i = arg_open
        while i < len(out):
            if out[i] == "(":
                depth += 1
            elif out[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        call_args = out[arg_open + 1:i]
        repl = (
            f"run_grid_kernel<{r_arg}>(unsigned({grid_arg}), unsigned({block_arg}), [&]() {{ "
            f"{KERNEL_NAME}<{r_arg}>({call_args}); }})"
        )
        out = out[:m.start()] + repl + out[i + 1:]
    return out


def build_host_call_expr(host_fn_src: str, *, wq: str, ba: str, cx: str, qg: str, cw: str,
                         sc: str, qkv: str, dt: str, av: str, ao: str, bo: str,
                         kh: str, vh: str, st: str) -> str:
    """Construct the host launcher call expression matching either `(cx)` or `(cx, rows)` signatures."""
    header = host_fn_src[:host_fn_src.index("{")]
    params_str = header[header.index("(") + 1:header.rindex(")")]
    params = [p.strip() for p in params_str.split(",") if p.strip()]
    # Standard expected order: wqkv, ba, cx, [rows?], qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, k_heads, v_heads, stream
    if len(params) == 14:
        return (f"{HOST_NAME}({wq}, {ba}, {cx}, {qg}, {cw}, {sc}, {qkv}, "
                f"{dt}, {av}, {ao}, {bo}, {kh}, {vh}, {st})")
    if len(params) == 15 and "rows" in params[3]:
        return (f"{HOST_NAME}({wq}, {ba}, {cx}, {cx}.rows, {qg}, {cw}, {sc}, {qkv}, "
                f"{dt}, {av}, {ao}, {bo}, {kh}, {vh}, {st})")
    raise AssertionError(f"Unexpected {HOST_NAME} parameter list ({len(params)} params): {params}")


def compile_and_run_cpp(cpp_src: str, name: str, *, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as work:
        exe = pathlib.Path(work) / name
        build = subprocess.run(
            [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-ffp-contract=off",
             "-fno-strict-aliasing", "-x", "c++", "-", "-o", str(exe)],
            input=cpp_src,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        if build.returncode != 0:
            raise AssertionError(f"{name} compile failed:\n{build.stderr}")
        return subprocess.run([str(exe)], text=True, capture_output=True, timeout=timeout)


def assemble_witness_cpp(code_block: str, host_fn_src: str) -> str:
    call_main = build_host_call_expr(
        host_fn_src, wq="d_wqkv", ba="d_ba", cx="cx", qg="qg_got.data()", cw="conv_w.data()",
        sc="sc", qkv="qkv_got.data()", dt="dt.data()", av="a_vec.data()",
        ao="alpha_got.data()", bo="beta_got.data()", kh="k_heads", vh="v_heads", st="&dummy_stream",
    )
    call_neg = build_host_call_expr(
        host_fn_src, wq="wq", ba="ba", cx="cx", qg="qg.data()", cw="cw.data()",
        sc="sc", qkv="qkv.data()", dt="dt.data()", av="av.data()",
        ao="ao.data()", bo="bo.data()", kh="k_heads", vh="v_heads", st="&dummy_stream",
    )
    call_q4 = build_host_call_expr(
        host_fn_src, wq="wq_q4", ba="ba_q4", cx="cx8", qg="qg.data()", cw="cw.data()",
        sc="sc", qkv="qkv.data()", dt="dt.data()", av="av.data()",
        ao="ao.data()", bo="bo.data()", kh="16", vh="32", st="&dummy_stream",
    )
    driver = (
        CTA_SIM_DRIVER
        .replace("@HOST_CALL@", call_main)
        .replace("@HOST_CALL_NEG@", call_neg)
        .replace("@HOST_CALL_Q4@", call_q4)
    )
    return CTA_SIM_HEADER + "\n" + rewrite_kernel_launches_for_host(code_block) + "\n" + driver


SWITCH_PROBE_TEMPLATE = r'''
#include <cstdio>
#include <cstdlib>
#include <cstring>

@SWITCH_FN@

int main() {
    const bool on = @SWITCH_CALL@;
    std::printf("%d\n", on ? 1 : 0);
    return 0;
}
'''


class TestWaveCdm9CGdnPreqConv(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp_clean = strip_comments(REPACK_HPP.read_text(encoding="utf-8"))
        cls.hip_clean = strip_comments(REPACK_HIP.read_text(encoding="utf-8"))
        cls.seams_clean = strip_comments(SEAMS_CPP.read_text(encoding="utf-8"))
        cls.qwen4_clean = strip_comments(SEAMS_QWEN4_CPP.read_text(encoding="utf-8"))
        cls.gdn_clean = strip_comments(GDN_LEAP_HIP.read_text(encoding="utf-8"))

        cls.kernel_src = extract_function_def(cls.hip_clean, KERNEL_NAME, template=True)
        cls.host_src = extract_function_def(cls.hip_clean, HOST_NAME, template=False)
        cls.weak_abi_src = extract_function_def(cls.seams_clean, WEAK_ABI_NAME, template=False)

    # ------------------------------------------------------------------
    # R1: Interface declaration, 193-CTA topology, SMEM/LMEM/atomic laws
    # ------------------------------------------------------------------
    def test_r1_header_kernel_and_resource_fences(self) -> None:
        # Header declaration in imma_repack.hpp
        m_decl = re.search(
            rf"bool\s+{re.escape(HOST_NAME)}\s*\([^;]*ImmaCompactX[^;]*ImmaGdnSeqConv4[^;]*\)\s*;",
            self.hpp_clean,
            flags=re.S,
        )
        self.assertIsNotNone(
            m_decl,
            f"R1 RED: {REPACK_HPP.name} missing declaration of {HOST_NAME}(... ImmaCompactX ... ImmaGdnSeqConv4 ...)",
        )

        # Kernel & host implementation in imma_repack.hip
        self.assertIsNotNone(self.kernel_src, f"R1 RED: {KERNEL_NAME} not defined in {REPACK_HIP.name}")
        self.assertIsNotNone(self.host_src, f"R1 RED: {HOST_NAME} not defined in {REPACK_HIP.name}")
        ksrc = self.kernel_src
        hsrc = self.host_src

        # Template R in {4, 8} + launch_bounds(256, 4|2)
        self.assertRegex(ksrc, r"template\s*<\s*int\s+R\s*>")
        self.assertRegex(ksrc, r"static_assert\s*\(\s*R\s*==\s*4\s*\|\|\s*R\s*==\s*8")
        self.assertRegex(ksrc, r"__launch_bounds__\s*\(\s*256\s*,\s*[24]\s*\)")

        # 193-CTA topology (nb_wqkv + 1): 0..nb_wqkv-1 = wqkv_gate, nb_wqkv = beta_alpha
        self.assertRegex(hsrc, r"nb_wqkv\s*\+\s*1")
        self.assertRegex(ksrc, r"blockIdx\.x")
        self.assertRegex(ksrc, r"==\s*nb_wqkv")

        # Zero inline FP32 quantization, zero serpentine G, zero atomics, zero shfl_down_sync
        for forbidden in ("inline_quant_fp32_", "atomicAdd", "atomicCAS", "atomicExch", "__shfl_down_sync"):
            self.assertNotIn(forbidden, ksrc, f"R1 RED: {KERNEL_NAME} must not use forbidden `{forbidden}`")

        # Union-aliased SMEM (sx[512] <-> sv[R][64]) <= 2,048 B raw for BOTH R=4 and R=8
        self.assertRegex(ksrc, r"__shared__\s+union\s*\{", f"R1 RED: {KERNEL_NAME} must alias sx and sv in a __shared__ union")
        self.assertRegex(ksrc, r"\bsv\s*\x5b\s*R\s*\x5d\s*\x5b\s*64\s*\x5d", f"R1 RED: {KERNEL_NAME} missing float sv[R][64] inside SMEM union")
        for r_val in (4, 8):
            raw_smem, details = estimate_raw_smem_bytes(ksrc, r_val)
            self.assertGreater(raw_smem, 0, f"R1 RED: failed to detect __shared__ storage for R={r_val}")
            self.assertLessEqual(
                raw_smem,
                2048,
                f"R1 RED: {KERNEL_NAME}<{r_val}> raw SMEM {raw_smem} B > 2,048 B budget ({details}); risks 3 KiB S80 cliff",
            )

        # Zero non-shared stack arrays (0 B LMEM)
        lmem_arrays = find_local_arrays(ksrc)
        self.assertEqual(lmem_arrays, [], f"R1 RED: {KERNEL_NAME} declares stack arrays (LMEM spill): {lmem_arrays}")

    # ------------------------------------------------------------------
    # R2: 0-ULP non-fmaf conv4 parity vs gdn_leap.hip + exact gate/snap rules
    # ------------------------------------------------------------------
    def test_r2_exact_non_fmaf_conv4_and_gate_parity(self) -> None:
        # Confirm gdn_leap.hip reference itself uses non-fmaf s0*w[0] + s1*w[1] + s2*w[2] + x*w[3]
        gdn_ref = extract_function_def(self.gdn_clean, "leap_q4_conv_norm_gates_seq_body", template=True)
        self.assertIsNotNone(gdn_ref, "Reference leap_q4_conv_norm_gates_seq_body missing in gdn_leap.hip")
        self.assertRegex(
            gdn_ref,
            r"s0\s*\*\s*w\x5b0\x5d\s*\+\s*s1\s*\*\s*w\x5b1\x5d\s*\+\s*s2\s*\*\s*w\x5b2\x5d\s*\+\s*x\s*\*\s*w\x5b3\x5d",
        )

        self.assertIsNotNone(self.kernel_src, f"R2 RED: {KERNEL_NAME} not defined in {REPACK_HIP.name}")
        ksrc = self.kernel_src

        # Strictly forbid fmaf in conv4 epilogue (causes 1-ULP drift vs gdn_leap.hip on b4/b8!)
        self.assertNotIn("fmaf(", ksrc, f"R2 RED: {KERNEL_NAME} uses fmaf() which breaks 0-ULP conv4 parity vs gdn_leap.hip")
        self.assertRegex(
            ksrc,
            r"s0\s*\*\s*\w+\s*\+\s*s1\s*\*\s*\w+\s*\+\s*s2\s*\*\s*\w+\s*\+\s*\w+\s*\*\s*\w+",
            f"R2 RED: {KERNEL_NAME} must compute conv4 as `s0 * wc0 + s1 * wc1 + s2 * wc2 + vr * wc3`",
        )
        # Snap write must be gated strictly on r == 0
        self.assertRegex(ksrc, r"if\s*\(\s*r\s*==\s*0\s*&&\s*\w*snap\w*\s*\)")
        # Softplus threshold > 20.0f matching leap_gdn_gate_from
        self.assertRegex(ksrc, r">\s*20\.0f\s*\?")

    # ------------------------------------------------------------------
    # R3: Entry gates widened to rows in [2..8], n_seq in [1..4] + fail-closed
    # ------------------------------------------------------------------
    def test_r3_entry_gates_widened_to_8_rows_and_prequant_wired(self) -> None:
        # 1. features/leapquant-v3/src/seams_qwen4.cpp must allow n in [2..8]
        m_q4 = re.search(
            r"if\s*\([^)]*raw_fp16[^)]*fused_seqs[^)]*packed_proj[^)]*\)",
            self.qwen4_clean,
            flags=re.S,
        )
        self.assertIsNotNone(m_q4, "R3 RED: seqs4 fusion gate missing in seams_qwen4.cpp")
        q4_cond = m_q4.group(0)
        self.assertRegex(
            q4_cond,
            r"\bn\s*>=\s*2\s*&&\s*n\s*<=\s*8\b",
            f"R3 RED: seams_qwen4.cpp still caps seqs4 gate below 8 rows: {q4_cond!r}",
        )

        # 2. features/grouped-moe/src/seams.cpp weak ABI must allow rows in [2..8], enforce seq_rows <= 2,
        #    and invoke imma_mixed2_u4u8_prequant_gdn_conv_seqs4
        self.assertIsNotNone(self.weak_abi_src, f"R3 RED: {WEAK_ABI_NAME} missing in seams.cpp")
        wsrc = self.weak_abi_src
        self.assertRegex(
            wsrc,
            r"rows\s*<\s*2\s*\|\|\s*rows\s*>\s*8",
            f"R3 RED: {WEAK_ABI_NAME} in seams.cpp still caps rows at 4 instead of 8",
        )
        self.assertRegex(
            wsrc,
            r"seq_rows\x5bi\x5d\s*>\s*2",
            f"R3 RED: {WEAK_ABI_NAME} in seams.cpp must reject seq_rows[i] > 2 fail-closed",
        )
        self.assertIn(
            HOST_NAME,
            wsrc,
            f"R3 RED: {WEAK_ABI_NAME} in seams.cpp does not dispatch to prequantized {HOST_NAME}",
        )

    # ------------------------------------------------------------------
    # R4: Strict runtime verification of HERD_MUSA_GDN_FUSE_CONV_SEQS4 parser
    # ------------------------------------------------------------------
    def test_r4_switch_strictness_compiled_runtime(self) -> None:
        # Locate either a dedicated helper musa_gdn_fuse_conv_seqs4_enabled() or the inline lambda
        # inside herd_imma_gdn_mixed2_conv_gates_seqs4.
        helper = extract_function_def(self.seams_clean, "musa_gdn_fuse_conv_seqs4_enabled", template=False)
        if helper is not None:
            switch_fn = helper
            switch_call = "musa_gdn_fuse_conv_seqs4_enabled()"
        else:
            self.assertIsNotNone(self.weak_abi_src, f"R4 RED: {WEAK_ABI_NAME} missing in seams.cpp")
            m_lam = re.search(
                r"static\s+const\s+bool\s+enabled\s*=\s*\x5b\s*\x5d\s*(?:noexcept\s*)?(?:->\s*bool\s*)?\{",
                self.weak_abi_src,
            )
            self.assertIsNotNone(m_lam, f"R4 RED: {SWITCH_ENV} parser missing in {WEAK_ABI_NAME}")
            end_b = find_closing_brace(self.weak_abi_src, m_lam.end() - 1)
            body = self.weak_abi_src[m_lam.end() - 1:end_b]
            switch_fn = f"static bool probe_switch() {body}"
            switch_call = "probe_switch()"

        cpp = SWITCH_PROBE_TEMPLATE.replace("@SWITCH_FN@", switch_fn).replace("@SWITCH_CALL@", switch_call)
        with tempfile.TemporaryDirectory() as work:
            exe = pathlib.Path(work) / "switch_probe"
            build = subprocess.run(
                [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-x", "c++", "-", "-o", str(exe)],
                input=cpp,
                text=True,
                capture_output=True,
                timeout=20,
            )
            self.assertEqual(build.returncode, 0, f"Switch probe compile failed:\n{build.stderr}")

            # Table: (env_value_or_None, expect_abort, expected_stdout_or_None)
            table = [
                (None,   False, None),  # unset must return cleanly ("0" or "1")
                ("0",    False, "0"),
                ("1",    False, "1"),
                ("",     True,  None),
                ("2",    True,  None),
                ("10",   True,  None),  # classic v[0]=='1' bug caught red-handed!
                ("01",   True,  None),
                ("true", True,  None),
                ("yes",  True,  None),
            ]
            for val, expect_abort, expect_out in table:
                with self.subTest(env_val=val):
                    env = {k: v for k, v in os.environ.items() if k != SWITCH_ENV}
                    if val is not None:
                        env[SWITCH_ENV] = val
                    run = subprocess.run([str(exe)], env=env, text=True, capture_output=True, timeout=10)
                    if expect_abort:
                        self.assertEqual(
                            run.returncode,
                            -int(signal.SIGABRT),
                            f"R4 RED: {SWITCH_ENV}={val!r} did not abort! rc={run.returncode}, "
                            f"stdout={run.stdout!r}, stderr={run.stderr!r}",
                        )
                        self.assertIn(
                            SWITCH_ENV,
                            run.stderr,
                            f"R4 RED: abort diagnostic for {SWITCH_ENV}={val!r} missing env name: {run.stderr!r}",
                        )
                    else:
                        self.assertEqual(run.returncode, 0, f"{SWITCH_ENV}={val!r} aborted unexpectedly: {run.stderr}")
                        got = run.stdout.strip()
                        if expect_out is not None:
                            self.assertEqual(got, expect_out, f"{SWITCH_ENV}={val!r}: got {got!r}, want {expect_out!r}")
                        else:
                            self.assertIn(got, ("0", "1"))

    # ------------------------------------------------------------------
    # R5a: Meta-QA self-verification of the 256-lane CTA harness + 3 mutants
    #      (proves our simulator, 1-ULP fmaf trap, and snap/ba mutants work!)
    # ------------------------------------------------------------------
    def test_r5a_harness_and_adversarial_mutants_self_check(self) -> None:
        ref_kernel = extract_function_def(REF_KERNEL_FOR_SELFCHECK, KERNEL_NAME, template=True)
        ref_host = extract_function_def(REF_KERNEL_FOR_SELFCHECK, HOST_NAME, template=False)
        assert ref_kernel is not None and ref_host is not None
        # 0. Self-verify static SMEM & LMEM detectors against reference kernel
        self.assertEqual(estimate_raw_smem_bytes(ref_kernel, 4)[0], 2048)
        self.assertEqual(estimate_raw_smem_bytes(ref_kernel, 8)[0], 2048)
        self.assertEqual(find_local_arrays(ref_kernel), [])
        self.assertEqual(len(find_local_arrays(ref_kernel.replace("int blk =", "float bad_arr[4];\n    int blk ="))), 1)
        # 1. Golden contract reference MUST pass all 7 CCT rows + 15 fail-closed checks
        cpp_ok = assemble_witness_cpp(REF_KERNEL_FOR_SELFCHECK, ref_host)
        res = compile_and_run_cpp(cpp_ok, "cdm9c_ref_ok")
        self.assertEqual(res.returncode, 0, f"Meta-QA ref failed:\n{res.stderr}\n{res.stdout}")
        self.assertIn("GDN_PREQ_CONV_WITNESS_OK", res.stdout)

        # 2. Three adversarial single-fault mutants MUST each fail with the expected bit mismatch!
        mutants = [
            (
                "mut_fmaf_conv",
                "const float sum = s0 * wc0 + s1 * wc1 + s2 * wc2 + vr * wc3;",
                "const float sum = fmaf(vr, wc3, fmaf(s2, wc2, fmaf(s1, wc1, s0 * wc0)));",
                "qkv_out bit mismatch",
            ),
            (
                "mut_snap_r1",
                "if (r == 0 && snap_s)",
                "if (snap_s)",
                "snap bit mismatch",
            ),
            (
                "mut_ba_gate_idx",
                "const float g = sm.sv[r][tid] + dt_h;",
                "const float g = sm.sv[r][tid] + dt[0];",
                "alpha_out bit mismatch",
            ),
        ]
        for tag, old, new, expect_err in mutants:
            with self.subTest(mutant=tag):
                self.assertIn(old, REF_KERNEL_FOR_SELFCHECK, f"mutant anchor missing: {tag}")
                mut_code = REF_KERNEL_FOR_SELFCHECK.replace(old, new, 1)
                cpp_mut = assemble_witness_cpp(mut_code, ref_host)
                mres = compile_and_run_cpp(cpp_mut, f"cdm9c_{tag}")
                self.assertNotEqual(mres.returncode, 0, f"Meta-QA mutant {tag} was NOT caught!")
                self.assertIn(expect_err, mres.stderr, f"Mutant {tag} failed for wrong reason: {mres.stderr}")

    # ------------------------------------------------------------------
    # R5b: Live extracted kernel + host launcher 256-lane CTA 0-ULP CCT + mutants
    # ------------------------------------------------------------------
    def test_r5b_live_kernel_and_host_cct_0ulp_and_mutants(self) -> None:
        self.assertIsNotNone(self.kernel_src, f"R5 RED: {KERNEL_NAME} not implemented in {REPACK_HIP.name}")
        self.assertIsNotNone(self.host_src, f"R5 RED: {HOST_NAME} not implemented in {REPACK_HIP.name}")

        # Collect any device helper in imma_repack.hip invoked directly by the kernel
        helpers: list[str] = []
        for helper_name in ("exec_c64_fw256_tile_2048_prequant_rN",):
            if helper_name in self.kernel_src:
                h_def = extract_function_def(self.hip_clean, helper_name, template=True)
                if h_def:
                    helpers.append(h_def)

        live_code = "\n".join([*helpers, self.kernel_src, self.host_src])
        cpp_live = assemble_witness_cpp(live_code, self.host_src)
        res = compile_and_run_cpp(cpp_live, "cdm9c_live_witness")
        self.assertEqual(res.returncode, 0, f"Live 0-ULP CCT witness failed:\n{res.stderr}\n{res.stdout}")
        self.assertIn("GDN_PREQ_CONV_WITNESS_OK", res.stdout)

        # Apply adversarial mutations directly to the LIVE kernel source and verify capture!
        m_conv = re.search(
            r"(s0)\s*\*\s*(\w+)\s*\+\s*(s1)\s*\*\s*(\w+)\s*\+\s*(s2)\s*\*\s*(\w+)\s*\+\s*(\w+)\s*\*\s*(\w+)",
            self.kernel_src,
        )
        self.assertIsNotNone(m_conv, "Live kernel conv4 non-fmaf expression not found for mutation test")
        s0, w0, s1, w1, s2, w2, vr, w3 = m_conv.groups()
        fmaf_expr = f"fmaf({vr}, {w3}, fmaf({s2}, {w2}, fmaf({s1}, {w1}, {s0} * {w0})))"
        mut_conv_kernel = self.kernel_src[:m_conv.start()] + fmaf_expr + self.kernel_src[m_conv.end():]
        cpp_mut1 = assemble_witness_cpp("\n".join([*helpers, mut_conv_kernel, self.host_src]), self.host_src)
        r1 = compile_and_run_cpp(cpp_mut1, "cdm9c_live_mut_fmaf")
        self.assertNotEqual(r1.returncode, 0, "Live fmaf mutant was NOT caught!")
        self.assertIn("qkv_out bit mismatch", r1.stderr)

        m_snap = re.search(r"if\s*\(\s*r\s*==\s*0\s*&&\s*(\w*snap\w*)\s*\)", self.kernel_src)
        self.assertIsNotNone(m_snap, "Live kernel r==0 snap guard not found for mutation test")
        mut_snap_kernel = (
            self.kernel_src[:m_snap.start()]
            + f"if ({m_snap.group(1)})"
            + self.kernel_src[m_snap.end():]
        )
        cpp_mut2 = assemble_witness_cpp("\n".join([*helpers, mut_snap_kernel, self.host_src]), self.host_src)
        r2 = compile_and_run_cpp(cpp_mut2, "cdm9c_live_mut_snap")
        self.assertNotEqual(r2.returncode, 0, "Live snap-at-r1 mutant was NOT caught!")
        self.assertIn("snap bit mismatch", r2.stderr)


if __name__ == "__main__":
    unittest.main()
