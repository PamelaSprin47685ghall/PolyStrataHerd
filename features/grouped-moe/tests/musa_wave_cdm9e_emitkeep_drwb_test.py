#!/usr/bin/env python3
"""Wave CDM-9E (E3) adversarial Constrained Combinatorial Testing (CCT) suite.

Covers the 7 ordered requirements of E3 (compact table-driven witnesses + live C++ compilation):
  R1: ImmaEhHPtrs4 + imma_u8_eh_concat_compact_4096_ptrs API, resource fences & 15-row guard table
      (+ active-pointer null-check fault mutant).
  R2: imma_u8_eh_concat_compact_4096_ptrs_kernel 256-lane ucontext CTA 0-ULP witness across
      rows in {1,2,3,4} x hc in {1,4} x non-contiguous/reversed h_ptrs x zero/tiny/outlier/tie edges
      (+ 2 single-fault kernel mutants).
  R3: MusaDraftRowsHrRing ev_armed[4] / ev_wide_armed[2] static symmetry across both call sites
      (musa_q4_draft_rows & sym_pp_draft_rows_batch).
  R4: MusaDraftRowsHrRing C++ state-machine witness with simulated GPU in-flight DMA race detector
      (pure alternating DRWB = 0 narrow syncs & 0 races, interleaved m==1 -> DRWB wide=0 exact armed
      syncs + clear, cudaEventRecord/cudaMemcpyAsync fault injection, + 2 single-fault mutants).
  R5: Transparent sequence accessors in seams.cpp (seq_pos_ref .. seq_room_for) live-extracted C++
      equivalence witness vs upstream Engine::Seq/image_at/room_key/room (+ 2 single-fault mutants).
  R6: emit_keep / cur_can_continue / draft_group_and_maybe_launch_nxt / preload_group_row0 hold-free
      hot paths + Chesterton safety fallbacks (basinkv_on, df2_, multimodal images / embed vs input).
  R7: DRWB & DRBT hold-free + zero-heap (Engine::Row rows[4], thread_local wkey) + DRWB d_proj_
      imma_u8_eh_concat_compact_4096_ptrs + imma_u8_decode_prequant fusion + fallback preservation.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
IMMA_HPP = ROOT / "features/grouped-moe/src/imma_repack.hpp"
IMMA_HIP = ROOT / "features/grouped-moe/src/imma_repack.hip"
SEAMS_CPP = ROOT / "features/grouped-moe/src/seams.cpp"

CXX = os.environ.get("CXX", "c++")
CXX_FLAGS = ["-std=c++17", "-O2", "-ffp-contract=off", "-fno-strict-aliasing"]


def strip_cpp_comments(text: str) -> str:
    """Remove C/C++ line and block comments while preserving string literals and newlines."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ('"', "'"):
            q = ch
            out.append(ch)
            i += 1
            while i < n:
                c = text[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(text[i])
                    i += 1
                elif c == q:
                    break
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def extract_brace_block(src: str, start_idx: int) -> str:
    """Extract from start_idx through the matching closing '}' of its first '{' block."""
    i = src.find("{", start_idx)
    if i < 0:
        raise ValueError(f"No '{{' found after index {start_idx}")
    depth = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                elif src[i] == q:
                    i += 1
                    break
                else:
                    i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            nl = src.find("\n", i + 2)
            i = n if nl < 0 else nl + 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            end = src.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start_idx : i + 1]
        i += 1
    raise ValueError(f"Unbalanced '{{' starting near index {start_idx}")


def extract_by_pattern(src: str, pattern: str, *, include_trailing_semi: bool = False) -> str:
    m = re.search(pattern, src, re.MULTILINE)
    if not m:
        raise AssertionError(f"Pattern not found: {pattern}")
    blk = extract_brace_block(src, m.start())
    if include_trailing_semi:
        end = m.start() + len(blk)
        if end < len(src) and src[end] == ";":
            blk += ";"
    return blk


def compile_and_run_cpp(
    cpp_src: str,
    *,
    tag: str,
    extra_env: dict[str, str] | None = None,
    expect_ok: bool = True,
) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory(prefix=f"cdm9e_{tag}_") as td:
        src_path = Path(td) / f"{tag}.cpp"
        bin_path = Path(td) / tag
        src_path.write_text(cpp_src, encoding="utf-8")
        cproc = subprocess.run(
            [CXX, *CXX_FLAGS, str(src_path), "-o", str(bin_path), "-lm"],
            capture_output=True,
            text=True,
        )
        if cproc.returncode != 0:
            raise AssertionError(
                f"C++ compile failed for {tag} (rc={cproc.returncode}):\n"
                f"STDOUT:\n{cproc.stdout}\nSTDERR:\n{cproc.stderr}"
            )
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        rproc = subprocess.run([str(bin_path)], capture_output=True, text=True, env=env)
        if expect_ok and rproc.returncode != 0:
            raise AssertionError(
                f"C++ witness {tag} failed (rc={rproc.returncode}):\n"
                f"STDOUT:\n{rproc.stdout}\nSTDERR:\n{rproc.stderr}"
            )
        return rproc


# ---------------------------------------------------------------------------
# R1 host guard harness (live-extracts imma_u8_eh_concat_compact_4096_ptrs)
# ---------------------------------------------------------------------------
R1_GUARD_HARNESS_TMPL = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

struct ImmaCompactX {
    const uint32_t* x_u32 = nullptr;
    const float* x_scales = nullptr;
    const uint32_t* x_sums = nullptr;
    int n_in = 0;
    int rows = 0;
};

struct ImmaEhHPtrs4 {
    const float* p[4];
};

using cudaStream_t = void*;

static inline size_t imma_align16(size_t n) noexcept {
    return (n + 15u) & ~size_t(15u);
}

static inline size_t imma_compact_x_bytes(int n_in, int rows) noexcept {
    if (n_in <= 0 || (n_in & 63) != 0 || rows <= 0) return 0;
    return imma_align16(size_t(rows) * size_t(n_in))
         + imma_align16(size_t(rows) * sizeof(float))
         + imma_align16(size_t(rows) * sizeof(uint32_t));
}

static int g_launch_count = 0;
static unsigned g_last_grid = 0;
static int g_last_block = 0;
static int g_last_hc = 0;
static ImmaEhHPtrs4 g_last_hptrs{{nullptr, nullptr, nullptr, nullptr}};

static void imma_u8_eh_concat_compact_4096_ptrs_kernel_stub(
    unsigned grid, int block, int /*smem*/, cudaStream_t /*st*/,
    const float* /*e*/, ImmaEhHPtrs4 h_ptrs,
    const float* /*w_enorm*/, const float* /*w_hnorm*/,
    uint32_t* /*x_u32*/, float* /*x_scales*/, uint32_t* /*x_sums*/,
    int hc, float /*eps*/) {
    ++g_launch_count;
    g_last_grid = grid;
    g_last_block = block;
    g_last_hc = hc;
    g_last_hptrs = h_ptrs;
}

@ENABLE_FN@
@HOST_LAUNCHER@

int main() {
    alignas(16) static float buf_e[4] = {1.f, 2.f, 3.f, 4.f};
    alignas(16) static float buf_h0[4] = {1.f, 0.f, 0.f, 0.f};
    alignas(16) static float buf_h1[4] = {2.f, 0.f, 0.f, 0.f};
    alignas(16) static float buf_h2[4] = {3.f, 0.f, 0.f, 0.f};
    alignas(16) static float buf_h3[4] = {4.f, 0.f, 0.f, 0.f};
    alignas(16) static float buf_we[4] = {1.f, 1.f, 1.f, 1.f};
    alignas(16) static float buf_wh[4] = {1.f, 1.f, 1.f, 1.f};
    alignas(16) static uint8_t scratch[256 * 1024];
    int fake_stream_obj = 1;
    void* st = &fake_stream_obj;

    const bool env_disabled = (std::getenv("HERD_MUSA_U8_EH_COMPACT") != nullptr &&
                               std::getenv("HERD_MUSA_U8_EH_COMPACT")[0] == '0');

    struct GuardRow {
        const char* name;
        const float* e;
        ImmaEhHPtrs4 hp;
        const float* we;
        const float* wh;
        int n_embd;
        int hc;
        int rows;
        size_t scratch_bytes;
        void* stream;
        bool pass_out_cx;
        bool expect_ok;
    };

    const size_t need_r1_h4 = imma_compact_x_bytes(4096, 4);
    const size_t need_r3_h4 = imma_compact_x_bytes(4096, 12);
    const size_t need_r4_h8 = imma_compact_x_bytes(4096, 32);

    const GuardRow table[] = {
        {"null_e",         nullptr, {{buf_h0, nullptr, nullptr, nullptr}}, buf_we, buf_wh, 2048, 4, 1, need_r1_h4, st, true,  false},
        {"null_w_enorm",   buf_e,   {{buf_h0, nullptr, nullptr, nullptr}}, nullptr, buf_wh, 2048, 4, 1, need_r1_h4, st, true, false},
        {"null_w_hnorm",   buf_e,   {{buf_h0, nullptr, nullptr, nullptr}}, buf_we, nullptr, 2048, 4, 1, need_r1_h4, st, true, false},
        {"null_stream",    buf_e,   {{buf_h0, nullptr, nullptr, nullptr}}, buf_we, buf_wh, 2048, 4, 1, need_r1_h4, nullptr, true, false},
        {"null_out_cx",    buf_e,   {{buf_h0, nullptr, nullptr, nullptr}}, buf_we, buf_wh, 2048, 4, 1, need_r1_h4, st, false, false},
        {"null_hp_r1_p0",  buf_e,   {{nullptr, buf_h1, buf_h2, buf_h3}},   buf_we, buf_wh, 2048, 4, 1, need_r1_h4, st, true,  false},
        {"null_hp_r2_p1",  buf_e,   {{buf_h0, nullptr, buf_h2, buf_h3}},   buf_we, buf_wh, 2048, 4, 2, need_r3_h4, st, true,  false},
        {"null_hp_r3_p2",  buf_e,   {{buf_h0, buf_h1, nullptr, buf_h3}},   buf_we, buf_wh, 2048, 4, 3, need_r3_h4, st, true,  false},
        {"null_hp_r4_p3",  buf_e,   {{buf_h0, buf_h1, buf_h2, nullptr}},   buf_we, buf_wh, 2048, 4, 4, need_r4_h8, st, true,  false},
        {"bad_n_embd",     buf_e,   {{buf_h0, nullptr, nullptr, nullptr}}, buf_we, buf_wh, 1024, 4, 1, need_r1_h4, st, true,  false},
        {"bad_hc0",        buf_e,   {{buf_h0, nullptr, nullptr, nullptr}}, buf_we, buf_wh, 2048, 0, 1, need_r1_h4, st, true,  false},
        {"bad_rows0",      buf_e,   {{buf_h0, nullptr, nullptr, nullptr}}, buf_we, buf_wh, 2048, 4, 0, need_r1_h4, st, true,  false},
        {"bad_rows5",      buf_e,   {{buf_h0, buf_h1, buf_h2, buf_h3}},    buf_we, buf_wh, 2048, 4, 5, need_r4_h8, st, true,  false},
        {"bad_tot36",      buf_e,   {{buf_h0, buf_h1, buf_h2, buf_h3}},    buf_we, buf_wh, 2048, 9, 4, sizeof(scratch), st, true, false},
        {"short_scratch",  buf_e,   {{buf_h0, buf_h1, buf_h2, nullptr}},   buf_we, buf_wh, 2048, 4, 3, need_r3_h4 - 1, st, true, false},
        {"ok_r1_tailnull", buf_e,   {{buf_h0, nullptr, nullptr, nullptr}}, buf_we, buf_wh, 2048, 4, 1, need_r1_h4, st, true,  true},
        {"ok_r3_tailnull", buf_e,   {{buf_h0, buf_h1, buf_h2, nullptr}},   buf_we, buf_wh, 2048, 4, 3, need_r3_h4, st, true,  true},
        {"ok_r4_tot32",    buf_e,   {{buf_h0, buf_h1, buf_h2, buf_h3}},    buf_we, buf_wh, 2048, 8, 4, need_r4_h8, st, true,  true},
    };

    for (const auto& row : table) {
        g_launch_count = 0;
        g_last_grid = 0;
        g_last_block = 0;
        ImmaCompactX cx{};
        const bool expected = env_disabled ? false : row.expect_ok;
        const bool got = imma_u8_eh_concat_compact_4096_ptrs(
            row.e, row.hp, row.we, row.wh, row.n_embd, row.hc, row.rows, 1e-6f,
            scratch, row.scratch_bytes, row.stream, row.pass_out_cx ? &cx : nullptr);
        if (got != expected) {
            std::fprintf(stderr, "FAIL guard row=%s got=%d expected=%d\n", row.name, int(got), int(expected));
            return 1;
        }
        if (!expected) {
            if (g_launch_count != 0) {
                std::fprintf(stderr, "FAIL guard row=%s unexpected launch=%d\n", row.name, g_launch_count);
                return 2;
            }
        } else {
            const int tot = row.rows * row.hc;
            const size_t codes_b = imma_align16(size_t(tot) * 4096u);
            const size_t scales_b = imma_align16(size_t(tot) * sizeof(float));
            if (g_launch_count != 1 || g_last_grid != unsigned(tot) || g_last_block != 256 || g_last_hc != row.hc) {
                std::fprintf(stderr, "FAIL launch meta row=%s cnt=%d grid=%u blk=%d hc=%d\n",
                             row.name, g_launch_count, g_last_grid, g_last_block, g_last_hc);
                return 3;
            }
            if (cx.n_in != 4096 || cx.rows != tot ||
                reinterpret_cast<const uint8_t*>(cx.x_u32) != scratch ||
                reinterpret_cast<const uint8_t*>(cx.x_scales) != scratch + codes_b ||
                reinterpret_cast<const uint8_t*>(cx.x_sums) != scratch + codes_b + scales_b) {
                std::fprintf(stderr, "FAIL out_cx layout row=%s\n", row.name);
                return 4;
            }
            for (int k = 0; k < row.rows; ++k) {
                if (g_last_hptrs.p[k] != row.hp.p[k]) {
                    std::fprintf(stderr, "FAIL h_ptrs forwarding row=%s k=%d\n", row.name, k);
                    return 5;
                }
            }
        }
    }

    // Explicit null scratch test
    {
        g_launch_count = 0;
        ImmaCompactX cx{};
        const bool got = imma_u8_eh_concat_compact_4096_ptrs(
            buf_e, ImmaEhHPtrs4{{buf_h0, nullptr, nullptr, nullptr}}, buf_we, buf_wh,
            2048, 4, 1, 1e-6f, nullptr, need_r1_h4, st, &cx);
        if (got || g_launch_count != 0) {
            std::fprintf(stderr, "FAIL null_scratch accepted\n");
            return 6;
        }
    }
    std::printf("R1_GUARD_OK env_disabled=%d rows=19\n", int(env_disabled));
    return 0;
}
"""


# ---------------------------------------------------------------------------
# R2 256-lane ucontext CTA simulator harness (live-extracts ptrs kernel & body)
# ---------------------------------------------------------------------------
R2_CTA_HARNESS_TMPL = r"""
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ucontext.h>
#include <vector>

#define __device__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(a, b)
#define __shared__ static
#define __restrict__ __restrict

struct Dim3 { unsigned int x = 0, y = 0, z = 0; };
static Dim3 threadIdx{0, 0, 0};
static Dim3 blockIdx{0, 0, 0};
static Dim3 blockDim{256, 1, 1};

struct ImmaEhHPtrs4 {
    const float* p[4];
};

static inline int __float2int_rn(float x) {
    return static_cast<int>(std::nearbyintf(x));
}
#define rsqrtf(x) (1.0f / std::sqrt(static_cast<float>(x)))
template<typename T>
static inline T max(T a, T b) { return a > b ? a : b; }
template<typename T>
static inline T min(T a, T b) { return a < b ? a : b; }

static constexpr int kThreads = 256;
static constexpr size_t kStackBytes = 64 * 1024;
static ucontext_t g_sched_ctx;
static ucontext_t g_lane_ctx[kThreads];
static std::vector<uint8_t> g_stacks[kThreads];
static int g_cur_lane = 0;
static int g_sync_epoch = 0;
static bool g_lane_done[kThreads];
static uint32_t g_shfl_in[kThreads];
static uint32_t g_shfl_out[kThreads];
static int g_shfl_xor[kThreads];
static int g_wait_kind[kThreads]; // 0=run, 1=barrier, 2=shfl, 3=done

static void yield_lane(int kind) {
    g_wait_kind[g_cur_lane] = kind;
    swapcontext(&g_lane_ctx[g_cur_lane], &g_sched_ctx);
}

static inline void __syncthreads() {
    yield_lane(1);
}

template<typename T>
static inline T __shfl_xor_sync(unsigned int /*mask*/, T val, int lane_mask) {
    static_assert(sizeof(T) == 4, "32-bit shuffle only");
    uint32_t bits = 0;
    std::memcpy(&bits, &val, 4);
    g_shfl_in[g_cur_lane] = bits;
    g_shfl_xor[g_cur_lane] = lane_mask;
    yield_lane(2);
    T out{};
    std::memcpy(&out, &g_shfl_out[g_cur_lane], 4);
    return out;
}

@SHFL_HELPERS@
@EH_BODY@
@EH_PTRS_KERNEL@

struct KernelArgs {
    const float* e;
    ImmaEhHPtrs4 h_ptrs;
    const float* w_enorm;
    const float* w_hnorm;
    uint32_t* x_u32_out;
    float* x_scales;
    uint32_t* x_sums;
    int hc;
    float eps;
};
static KernelArgs g_kargs;

static void lane_trampoline() {
    imma_u8_eh_concat_compact_4096_ptrs_kernel(
        g_kargs.e, g_kargs.h_ptrs, g_kargs.w_enorm, g_kargs.w_hnorm,
        g_kargs.x_u32_out, g_kargs.x_scales, g_kargs.x_sums,
        g_kargs.hc, g_kargs.eps);
    g_lane_done[g_cur_lane] = true;
    g_wait_kind[g_cur_lane] = 3;
    setcontext(&g_sched_ctx);
}

static void launch_cta(int bx, const KernelArgs& args) {
    g_kargs = args;
    blockIdx = {unsigned(bx), 0u, 0u};
    for (int t = 0; t < kThreads; ++t) {
        if (g_stacks[t].empty()) g_stacks[t].resize(kStackBytes);
        getcontext(&g_lane_ctx[t]);
        g_lane_ctx[t].uc_stack.ss_sp = g_stacks[t].data();
        g_lane_ctx[t].uc_stack.ss_size = kStackBytes;
        g_lane_ctx[t].uc_link = nullptr;
        makecontext(&g_lane_ctx[t], lane_trampoline, 0);
        g_lane_done[t] = false;
        g_wait_kind[t] = 0;
    }

    int round = 0;
    while (true) {
        int done = 0, bar = 0, shfl = 0;
        for (int idx = 0; idx < kThreads; ++idx) {
            // Rotate warp scheduling every round to expose barrier/race bugs.
            const int t = ((idx + round * 37) % kThreads);
            if (g_wait_kind[t] == 0) {
                g_cur_lane = t;
                threadIdx = {unsigned(t), 0u, 0u};
                swapcontext(&g_sched_ctx, &g_lane_ctx[t]);
            }
            if (g_wait_kind[t] == 3) ++done;
            else if (g_wait_kind[t] == 1) ++bar;
            else if (g_wait_kind[t] == 2) ++shfl;
        }
        ++round;
        if (done == kThreads) break;
        if (bar == kThreads) {
            ++g_sync_epoch;
            for (int t = 0; t < kThreads; ++t) g_wait_kind[t] = 0;
            continue;
        }
        if (shfl > 0) {
            // Every warp participating in shfl must have all 32 lanes aligned on identical xor mask.
            bool progressed = false;
            for (int w = 0; w < 8; ++w) {
                int wshfl = 0;
                int mask0 = g_shfl_xor[w * 32];
                for (int l = 0; l < 32; ++l) {
                    const int t = w * 32 + l;
                    if (g_wait_kind[t] == 2) {
                        ++wshfl;
                        if (g_shfl_xor[t] != mask0) {
                            std::fprintf(stderr, "FATAL shfl mask divergence warp=%d lane=%d\n", w, l);
                            std::abort();
                        }
                    }
                }
                if (wshfl == 32) {
                    for (int l = 0; l < 32; ++l) {
                        const int t = w * 32 + l;
                        const int src = w * 32 + (l ^ mask0);
                        g_shfl_out[t] = g_shfl_in[src];
                    }
                    for (int l = 0; l < 32; ++l) g_wait_kind[w * 32 + l] = 0;
                    progressed = true;
                } else if (wshfl > 0) {
                    std::fprintf(stderr, "FATAL partial warp shfl divergence warp=%d cnt=%d\n", w, wshfl);
                    std::abort();
                }
            }
            if (progressed) continue;
        }
        std::fprintf(stderr, "FATAL CTA deadlock/divergence done=%d bar=%d shfl=%d\n", done, bar, shfl);
        std::abort();
    }
}

// Independent mathematical oracle mirroring 256-lane butterfly fsum/max/u8-quant.
static float ref_block_fsum_256(const float lane_val[256]) {
    float wsum[8]{};
    for (int w = 0; w < 8; ++w) {
        float a[32];
        for (int l = 0; l < 32; ++l) a[l] = lane_val[w * 32 + l];
        for (int off = 16; off > 0; off >>= 1) {
            float b[32];
            for (int l = 0; l < 32; ++l) b[l] = a[l] + a[l ^ off];
            for (int l = 0; l < 32; ++l) a[l] = b[l];
        }
        wsum[w] = a[0];
    }
    float b[8];
    for (int l = 0; l < 8; ++l) b[l] = wsum[l];
    for (int off = 4; off > 0; off >>= 1) {
        float c[8];
        for (int l = 0; l < 8; ++l) c[l] = b[l] + b[l ^ off];
        for (int l = 0; l < 8; ++l) b[l] = c[l];
    }
    return b[0];
}

static void ref_eh_concat_row(
    const float* er, const float* hr, const float* w_enorm, const float* wh, float eps,
    uint32_t* out_u32, float& out_scale, uint32_t& out_sum) {
    float lane_sse[256]{}, lane_ssh[256]{};
    for (int tid = 0; tid < 256; ++tid) {
        float sse = 0.f, ssh = 0.f;
        for (int d = tid; d < 2048; d += 256) {
            sse = std::fma(er[d], er[d], sse);
            ssh = std::fma(hr[d], hr[d], ssh);
        }
        lane_sse[tid] = sse;
        lane_ssh[tid] = ssh;
    }
    const float inv_e = 1.0f / std::sqrt(ref_block_fsum_256(lane_sse) / 2048.0f + eps);
    const float inv_h = 1.0f / std::sqrt(ref_block_fsum_256(lane_ssh) / 2048.0f + eps);

    float row_amax = 0.f;
    for (int d = 0; d < 2048; ++d) {
        const float ve = er[d] * inv_e * w_enorm[d];
        const float vh = hr[d] * inv_h * wh[d];
        row_amax = std::fmax(row_amax, std::fmax(std::fabs(ve), std::fabs(vh)));
    }
    out_scale = (row_amax > 0.f) ? (row_amax * (1.0f / 127.0f)) : 0.f;
    const float inv = (row_amax > 0.f) ? (127.0f / row_amax) : 0.f;
    uint32_t total_sum = 0;
    auto quant_half = [&](const float* src, float inv_rms, const float* w, uint32_t* dst_base) {
        for (int d = 0; d < 2048; d += 4) {
            uint32_t packed = 0;
            for (int k = 0; k < 4; ++k) {
                uint32_t ub = 128u;
                if (row_amax > 0.f) {
                    const float v = src[d + k] * inv_rms * w[d + k];
                    int q = static_cast<int>(std::nearbyintf(v * inv));
                    if (q < -127) q = -127;
                    if (q > 127) q = 127;
                    ub = uint32_t(q + 128);
                }
                total_sum += ub;
                packed |= (ub << (8 * k));
            }
            dst_base[d >> 2] = packed;
        }
    };
    quant_half(er, inv_e, w_enorm, out_u32);
    quant_half(hr, inv_h, wh, out_u32 + 512);
    out_sum = total_sum;
}

static float deterministic_val(uint32_t seed, int i) {
    uint32_t x = seed * 0x9e3779b1u ^ uint32_t(i + 17) * 0x85ebca77u;
    x ^= x >> 15; x *= 0x7fd1e99du; x ^= x >> 13;
    return (float(int32_t(x & 0xFFFFu) - 32768) / 16384.0f);
}

enum class EdgeKind { Ordinary, ZeroRow, TinySubnormal, Outlier, TieToEven };

struct CctCase {
    const char* name;
    int rows;
    int hc;
    EdgeKind edge;
    bool reverse_ptrs;
};

int main() {
    std::fesetround(FE_TONEAREST);
    constexpr int kCanary = 16;
    constexpr uint32_t kCanaryU32 = 0xDEADC0DEu;
    constexpr float kCanaryF = -777123.5f;

    const CctCase cases[] = {
        {"r1_hc1_ordinary",       1, 1, EdgeKind::Ordinary,      false},
        {"r1_hc4_zero_row",       1, 4, EdgeKind::ZeroRow,       false},
        {"r2_hc4_rev_outlier",    2, 4, EdgeKind::Outlier,       true},
        {"r3_hc4_noncontig_tiny", 3, 4, EdgeKind::TinySubnormal, true},
        {"r4_hc1_tie_even",       4, 1, EdgeKind::TieToEven,     false},
        {"r4_hc4_full_rev",       4, 4, EdgeKind::Ordinary,      true},
    };

    for (const auto& tc : cases) {
        const int tot = tc.rows * tc.hc;
        std::vector<float> e(size_t(tc.rows) * 2048u);
        std::vector<float> w_enorm(2048u);
        std::vector<float> w_hnorm(size_t(tc.hc) * 2048u);

        // Distinct non-contiguous slab per row t with guard gaps between slabs!
        std::vector<float> h_slabs[4];
        for (int t = 0; t < tc.rows; ++t) {
            const size_t gap = size_t(137 + t * 53);
            h_slabs[t].assign(gap + size_t(tc.hc) * 2048u + 64u, 9999.0f);
        }

        for (int d = 0; d < 2048; ++d) {
            w_enorm[d] = 0.7f + 0.35f * deterministic_val(11u, d);
            for (int c = 0; c < tc.hc; ++c) {
                // Strongly distinct w_hnorm per hc stream so dropping + c*2048 fails loudly.
                w_hnorm[size_t(c) * 2048u + d] = (0.4f + 0.5f * float(c)) + 0.45f * deterministic_val(uint32_t(31 + c * 19), d);
            }
        }

        ImmaEhHPtrs4 h_ptrs{{nullptr, nullptr, nullptr, nullptr}};
        for (int t = 0; t < tc.rows; ++t) {
            const int src_slot = tc.reverse_ptrs ? (tc.rows - 1 - t) : t;
            const size_t gap = size_t(137 + src_slot * 53);
            float* hp = h_slabs[src_slot].data() + gap;
            h_ptrs.p[t] = hp;

            for (int d = 0; d < 2048; ++d) {
                float ev = deterministic_val(uint32_t(101 + t * 23), d);
                if (tc.edge == EdgeKind::ZeroRow && t == 0) ev = 0.0f;
                else if (tc.edge == EdgeKind::TinySubnormal && t == tc.rows - 1) ev *= 1e-18f;
                else if (tc.edge == EdgeKind::Outlier && d == 17) ev = (t & 1) ? -12500.0f : 14000.0f;
                else if (tc.edge == EdgeKind::TieToEven) ev = float((d % 9) - 4) * 0.5f;
                e[size_t(t) * 2048u + d] = ev;
            }
            for (int c = 0; c < tc.hc; ++c) {
                for (int d = 0; d < 2048; ++d) {
                    float hv = (0.5f + 0.4f * float(t + 1) + 0.25f * float(c)) *
                               deterministic_val(uint32_t(307 + t * 41 + c * 7), d);
                    if (tc.edge == EdgeKind::ZeroRow && t == 0 && c == 0) hv = 0.0f;
                    else if (tc.edge == EdgeKind::TinySubnormal && t == tc.rows - 1) hv *= 1e-18f;
                    else if (tc.edge == EdgeKind::Outlier && d == 1029 && c == tc.hc - 1) hv = -18000.0f;
                    else if (tc.edge == EdgeKind::TieToEven) hv = float(((d + c + t) % 7) - 3) * 0.5f;
                    hp[size_t(c) * 2048u + d] = hv;
                }
            }
        }
        // Explicitly leave unused tail pointers nullptr to verify kernel never dereferences p[rows..3].
        for (int t = tc.rows; t < 4; ++t) h_ptrs.p[t] = nullptr;

        std::vector<uint32_t> got_u32(size_t(tot) * 1024u + 2u * kCanary, kCanaryU32);
        std::vector<float> got_scales(size_t(tot) + 2u * kCanary, kCanaryF);
        std::vector<uint32_t> got_sums(size_t(tot) + 2u * kCanary, kCanaryU32);

        KernelArgs args{
            e.data(), h_ptrs, w_enorm.data(), w_hnorm.data(),
            got_u32.data() + kCanary, got_scales.data() + kCanary, got_sums.data() + kCanary,
            tc.hc, 1e-6f
        };

        for (int b = 0; b < tot; ++b) launch_cta(b, args);

        // Verify head/tail canaries untouched.
        for (int i = 0; i < kCanary; ++i) {
            if (got_u32[i] != kCanaryU32 || got_u32[got_u32.size() - 1 - i] != kCanaryU32 ||
                got_scales[i] != kCanaryF || got_scales[got_scales.size() - 1 - i] != kCanaryF ||
                got_sums[i] != kCanaryU32 || got_sums[got_sums.size() - 1 - i] != kCanaryU32) {
                std::fprintf(stderr, "FAIL canary clobbered in case=%s\n", tc.name);
                return 10;
            }
        }

        // Bit-exact 0-ULP comparison against independent oracle.
        std::vector<uint32_t> ref_u32(1024u);
        for (int b = 0; b < tot; ++b) {
            const int t = b / tc.hc;
            const int c = b - t * tc.hc;
            float ref_sc = 0.f;
            uint32_t ref_su = 0u;
            ref_eh_concat_row(
                e.data() + size_t(t) * 2048u,
                h_ptrs.p[t] + size_t(c) * 2048u,
                w_enorm.data(),
                w_hnorm.data() + size_t(c) * 2048u,
                1e-6f, ref_u32.data(), ref_sc, ref_su);

            uint32_t got_sc_bits = 0, ref_sc_bits = 0;
            std::memcpy(&got_sc_bits, &got_scales[kCanary + b], 4);
            std::memcpy(&ref_sc_bits, &ref_sc, 4);
            if (got_sc_bits != ref_sc_bits) {
                std::fprintf(stderr, "FAIL scale 0-ULP case=%s b=%d got=%g (0x%08x) ref=%g (0x%08x)\n",
                             tc.name, b, got_scales[kCanary + b], got_sc_bits, ref_sc, ref_sc_bits);
                return 11;
            }
            if (got_sums[kCanary + b] != ref_su) {
                std::fprintf(stderr, "FAIL x_sums case=%s b=%d got=%u ref=%u\n",
                             tc.name, b, got_sums[kCanary + b], ref_su);
                return 12;
            }
            if (tc.edge == EdgeKind::ZeroRow && t == 0 && c == 0) {
                if (got_sc_bits != 0u || ref_su != 4096u * 128u) {
                    std::fprintf(stderr, "FAIL zero-row invariant case=%s\n", tc.name);
                    return 13;
                }
            }
            for (int w = 0; w < 1024; ++w) {
                const uint32_t gv = got_u32[kCanary + size_t(b) * 1024u + w];
                if (gv != ref_u32[w]) {
                    std::fprintf(stderr, "FAIL x_u32 case=%s b=%d w=%d got=0x%08x ref=0x%08x\n",
                                 tc.name, b, w, gv, ref_u32[w]);
                    return 14;
                }
            }
        }
    }
    std::printf("R2_CTA_0ULP_OK cases=6\n");
    return 0;
}
"""


# ---------------------------------------------------------------------------
# R4 MusaDraftRowsHrRing state-machine + GPU DMA race detector harness
# ---------------------------------------------------------------------------
R4_RING_STATE_MACHINE_TMPL = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

struct FakeEvent {
    int id = 0;
    int kind = 0; // 1=narrow, 2=wide
    int slot = 0;
    uint64_t recorded_gen = 0;
    int sync_count = 0;
};
using cudaEvent_t = FakeEvent*;
using cudaStream_t = void*;

constexpr int cudaSuccess = 0;
constexpr int cudaErrorUnknown = 1;
constexpr unsigned cudaEventDisableTiming = 2u;
constexpr int cudaMemcpyHostToDevice = 1;

static int g_next_ev_id = 1;
static int g_fail_record_once = 0;
static int g_fail_memcpy_once = 0;
static int g_narrow_syncs = 0;
static int g_wide_syncs = 0;
static int g_redundant_idle_syncs = 0;

// Track GPU in-flight DMA ranges on h_r_[4..11] (indices 0..7 relative to base=4).
struct SlotFlight {
    bool in_flight = false;
    FakeEvent* owner_ev = nullptr;
};
static SlotFlight g_hr_flight[8];

static int cudaEventCreateWithFlags(cudaEvent_t* ev, unsigned /*flags*/) {
    *ev = new FakeEvent{};
    (*ev)->id = g_next_ev_id++;
    return cudaSuccess;
}

static int cudaEventSynchronize(cudaEvent_t ev) {
    if (!ev) return cudaSuccess;
    ++ev->sync_count;
    if (ev->kind == 1) ++g_narrow_syncs;
    else if (ev->kind == 2) ++g_wide_syncs;

    bool released_any = false;
    for (int i = 0; i < 8; ++i) {
        if (g_hr_flight[i].in_flight && g_hr_flight[i].owner_ev == ev) {
            g_hr_flight[i].in_flight = false;
            g_hr_flight[i].owner_ev = nullptr;
            released_any = true;
        }
    }
    if (!released_any && ev->recorded_gen == 0) {
        ++g_redundant_idle_syncs;
    }
    return cudaSuccess;
}

static int g_last_dma_base = -1;
static int g_last_dma_len = 0;

static int cudaMemcpyAsync(void* /*dst*/, const void* src, size_t bytes, int /*kind*/, cudaStream_t /*st*/) {
    if (g_fail_memcpy_once > 0) {
        --g_fail_memcpy_once;
        return cudaErrorUnknown;
    }
    const auto off = static_cast<int>(reinterpret_cast<uintptr_t>(src) / sizeof(float));
    const int len = static_cast<int>(bytes / sizeof(float));
    g_last_dma_base = off - 4;
    g_last_dma_len = len;
    return cudaSuccess;
}

static int cudaEventRecord(cudaEvent_t ev, cudaStream_t /*st*/) {
    if (g_fail_record_once > 0) {
        --g_fail_record_once;
        return cudaErrorUnknown;
    }
    ev->recorded_gen++;
    for (int i = 0; i < g_last_dma_len; ++i) {
        const int idx = g_last_dma_base + i;
        if (idx >= 0 && idx < 8) {
            g_hr_flight[idx].in_flight = true;
            g_hr_flight[idx].owner_ev = ev;
        }
    }
    return cudaSuccess;
}

static void check_host_write_no_race(const char* op, int hr_row_off, int m) {
    for (int j = 0; j < m; ++j) {
        const int idx = (hr_row_off - 4) + j;
        if (idx >= 0 && idx < 8 && g_hr_flight[idx].in_flight) {
            std::fprintf(stderr, "FATAL_DATA_RACE op=%s h_r_[%d] still in-flight (owner_ev=%d)!\n",
                         op, hr_row_off + j, g_hr_flight[idx].owner_ev ? g_hr_flight[idx].owner_ev->id : -1);
            std::exit(42);
        }
    }
}

@LIVE_RING_STRUCT@

static void tag_events(MusaDraftRowsHrRing& ring) {
    for (int s = 0; s < 4; ++s) {
        if (ring.ev[s]) { ring.ev[s]->kind = 1; ring.ev[s]->slot = s; }
    }
    for (int w = 0; w < 2; ++w) {
        if (ring.ev_wide[w]) { ring.ev_wide[w]->kind = 2; ring.ev_wide[w]->slot = w; }
    }
}

static bool run_narrow_m1(MusaDraftRowsHrRing& ring) {
    const int hr_slot = ring.next_slot & 3;
    if (!ring.ev[hr_slot]) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) {
            ev->kind = 1; ev->slot = hr_slot;
            ring.ev[hr_slot] = ev;
        }
    } else if (ring.ev_armed[hr_slot]) {
        (void)cudaEventSynchronize(ring.ev[hr_slot]);
        @CLEAR_NARROW_SELF@
    }
    if (ring.ev_wide[0] && ring.ev_wide_armed[0]) {
        (void)cudaEventSynchronize(ring.ev_wide[0]);
        @CLEAR_WIDE0_IN_M1@
    }
    tag_events(ring);
    const int hr_row_off = 4 + hr_slot;
    check_host_write_no_race("m1", hr_row_off, 1);
    if (cudaMemcpyAsync(nullptr, reinterpret_cast<const void*>(size_t(hr_row_off) * sizeof(float)),
                        sizeof(float), cudaMemcpyHostToDevice, nullptr) != cudaSuccess) {
        return false;
    }
    if (ring.ev[hr_slot] && cudaEventRecord(ring.ev[hr_slot], nullptr) == cudaSuccess) {
        ring.ev_armed[hr_slot] = true;
    }
    ring.next_slot = (ring.next_slot + 1) & 3;
    return true;
}

static bool run_drwb(MusaDraftRowsHrRing& ring, int m) {
    const int wide_slot = ring.next_wide & 1;
    if (!ring.ev_wide[wide_slot]) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) {
            ev->kind = 2; ev->slot = wide_slot;
            ring.ev_wide[wide_slot] = ev;
        }
    } else if (ring.ev_wide_armed[wide_slot]) {
        (void)cudaEventSynchronize(ring.ev_wide[wide_slot]);
        @CLEAR_WIDE_SELF@
    }
    if (wide_slot == 0) {
        @DRWB_WIDE0_NARROW_GUARD@
    }
    tag_events(ring);
    const int hr_row_off = 4 + wide_slot * 4;
    check_host_write_no_race("drwb", hr_row_off, m);
    if (cudaMemcpyAsync(nullptr, reinterpret_cast<const void*>(size_t(hr_row_off) * sizeof(float)),
                        size_t(m) * sizeof(float), cudaMemcpyHostToDevice, nullptr) != cudaSuccess) {
        return false;
    }
    if (ring.ev_wide[wide_slot] && cudaEventRecord(ring.ev_wide[wide_slot], nullptr) == cudaSuccess) {
        ring.ev_wide_armed[wide_slot] = true;
    }
    ring.next_wide ^= 1;
    return true;
}

int main() {
    // 0) Verify live MusaDraftRowsHrRing default-initializes all armed flags to false.
    static_assert(sizeof(MusaDraftRowsHrRing::ev_armed) == 4 * sizeof(bool), "ev_armed[4] required");
    static_assert(sizeof(MusaDraftRowsHrRing::ev_wide_armed) == 2 * sizeof(bool), "ev_wide_armed[2] required");
    MusaDraftRowsHrRing ring{};
    for (int s = 0; s < 4; ++s) {
        if (ring.ev_armed[s] || ring.ev[s] != nullptr) {
            std::fprintf(stderr, "FAIL default ev_armed[%d] not false\n", s);
            return 1;
        }
    }
    for (int w = 0; w < 2; ++w) {
        if (ring.ev_wide_armed[w] || ring.ev_wide[w] != nullptr) {
            std::fprintf(stderr, "FAIL default ev_wide_armed[%d] not false\n", w);
            return 2;
        }
    }

    // 1) Pure alternating DRWB (12 beats) -> 0 narrow syncs, 0 races, wide syncs == 10 (after first 2 prime).
    for (int i = 0; i < 12; ++i) {
        if (!run_drwb(ring, (i % 3) + 2)) return 3;
    }
    if (g_narrow_syncs != 0 || g_wide_syncs != 10) {
        std::fprintf(stderr, "FAIL pure DRWB narrow=%d (exp 0) wide=%d (exp 10)\n", g_narrow_syncs, g_wide_syncs);
        return 4;
    }

    // 2) Interleave 3x m==1 (narrow slots 0,1,2) after DRWB(wide=1) where wide=0 is still armed!
    const int wide_before = g_wide_syncs;
    for (int k = 0; k < 3; ++k) {
        if (!run_narrow_m1(ring)) return 5;
    }
    // Only the FIRST m==1 should sync ev_wide[0] and disarm it; 2nd & 3rd m==1 must do 0 wide syncs!
    if (g_wide_syncs - wide_before != 1 || ring.ev_wide_armed[0] != false) {
        std::fprintf(stderr, "FAIL m1 wide0 sync delta=%d (exp 1) armed0=%d\n",
                     g_wide_syncs - wide_before, int(ring.ev_wide_armed[0]));
        return 6;
    }
    if (!ring.ev_armed[0] || !ring.ev_armed[1] || !ring.ev_armed[2] || ring.ev_armed[3]) {
        std::fprintf(stderr, "FAIL narrow armed bitmask after 3x m1\n");
        return 7;
    }

    // 3) Return to DRWB: next_wide is 0 (even after 12 beats) -> MUST sync exactly 3 armed narrow slots {0,1,2}, NOT slot 3!
    // Also ev_wide_armed[0] was already disarmed by m1 above, so wide_syncs MUST NOT increase!
    const int narrow_before = g_narrow_syncs;
    const int wide_before_s3 = g_wide_syncs;
    if (!run_drwb(ring, 4)) return 8;
    if (g_narrow_syncs - narrow_before != 3 || g_wide_syncs != wide_before_s3) {
        std::fprintf(stderr, "FAIL DRWB wide0 narrow syncs=%d (exp 3) wide delta=%d (exp 0)\n",
                     g_narrow_syncs - narrow_before, g_wide_syncs - wide_before_s3);
        return 9;
    }
    for (int s = 0; s < 4; ++s) {
        if (ring.ev_armed[s]) {
            std::fprintf(stderr, "FAIL narrow ev_armed[%d] not cleared after DRWB wide0 sync\n", s);
            return 10;
        }
    }

    // 4) Subsequent 6 DRWB beats MUST incur 0 additional narrow syncs and exactly 6 wide syncs (11 -> 17)!
    const int narrow_steady = g_narrow_syncs;
    const int wide_steady = g_wide_syncs;
    for (int i = 0; i < 6; ++i) {
        if (!run_drwb(ring, 4)) return 11;
    }
    if (g_narrow_syncs != narrow_steady || g_wide_syncs - wide_steady != 6) {
        std::fprintf(stderr, "FAIL steady DRWB narrow_delta=%d (exp 0) wide_delta=%d (exp 6)\n",
                     g_narrow_syncs - narrow_steady, g_wide_syncs - wide_steady);
        return 12;
    }

    // 5) Fault injection: cudaEventRecord failure must NOT arm the slot (syncs wide1: 17 -> 18, leaves armed[1]=false).
    g_fail_record_once = 1;
    if (!run_drwb(ring, 2)) return 13;
    if (ring.ev_wide_armed[1] != false || g_wide_syncs != 18) {
        std::fprintf(stderr, "FAIL cudaEventRecord failure armed1=%d wide=%d (exp 18)\n",
                     int(ring.ev_wide_armed[1]), g_wide_syncs);
        return 14;
    }

    // 6) Fault injection: cudaMemcpyAsync failure syncs wide0 (18 -> 19), disarms wide0, does NOT flip next_wide or re-arm.
    const int saved_wide = ring.next_wide;
    g_fail_memcpy_once = 1;
    if (run_drwb(ring, 2) != false) {
        std::fprintf(stderr, "FAIL cudaMemcpyAsync failure returned true\n");
        return 15;
    }
    if (ring.next_wide != saved_wide || ring.ev_wide_armed[saved_wide] != false || g_wide_syncs != 19) {
        std::fprintf(stderr, "FAIL cudaMemcpyAsync failure next_wide=%d armed=%d wide=%d (exp 19)\n",
                     ring.next_wide, int(ring.ev_wide_armed[saved_wide]), g_wide_syncs);
        return 16;
    }

    // 7) Next DRWB on slot 0 after failed memcpy MUST do 0 wide sync (wide0 already disarmed) -> stays 19!
    if (!run_drwb(ring, 2)) return 17;
    if (g_wide_syncs != 19 || !ring.ev_wide_armed[0]) {
        std::fprintf(stderr, "FAIL post-memcpy-fail DRWB wide=%d (exp 19) armed0=%d\n",
                     g_wide_syncs, int(ring.ev_wide_armed[0]));
        return 18;
    }

    std::printf("R4_RING_SM_OK narrow_syncs=%d wide_syncs=%d\n", g_narrow_syncs, g_wide_syncs);
    return 0;
}
"""


# ---------------------------------------------------------------------------
# R5 transparent sequence accessors equivalence witness (live-extracts seams.cpp)
# ---------------------------------------------------------------------------
R5_ACCESSOR_HARNESS_TMPL = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace strata::poly {
struct Image {
    int64_t at = 0;
    int64_t n = 0;
    int id = 0;
};
} // namespace strata::poly

struct EngineOpt {
    int64_t max_context = 4096;
};

struct Engine {
    struct Seq {
        int64_t pos = 0;
        int64_t kv_rows = 0;
        int64_t kv_reach = 0;
        int64_t ahead_pos = -1;
        int32_t ahead_tok = 0;
        float* state = nullptr;
        std::vector<strata::poly::Image> images;
    };

    EngineOpt opt_{};
    int bound_ = 0;
    int64_t pos_ = 0;
    int64_t kv_rows_ = 0;
    int64_t kv_reach_ = 0;
    int64_t ahead_pos_ = -1;
    int32_t ahead_tok_ = 0;
    float* state_ = nullptr;
    std::vector<strata::poly::Image> images_;
    std::vector<Seq> seqs_;

    // Exact upstream Engine::room_key / Engine::room / Engine::image_at oracle.
    int upstream_room_key(int64_t p, int n) const noexcept {
        int key = 0;
        for (int64_t r = 1024; r < p + n; r *= 2) ++key;
        return key;
    }
    int upstream_room(int64_t p, int n) const noexcept {
        return int(std::min<int64_t>(int64_t(1024) << upstream_room_key(p, n), opt_.max_context));
    }
};

@LIVE_ACCESSORS@

int main() {
    float s0_buf[4]{}, s1_buf[4]{}, s2_buf[4]{};
    Engine e{};
    e.opt_.max_context = 8192;
    e.seqs_.resize(3);
    e.bound_ = 1;

    // Populate bound sequence (s=1) in live fields, and parked seqs 0 & 2 in seqs_[].
    e.pos_ = 100;
    e.kv_rows_ = 1024;
    e.kv_reach_ = 100;
    e.ahead_pos_ = 99;
    e.ahead_tok_ = 777;
    e.state_ = s1_buf;
    e.images_ = {{10, 3, 101}}; // [10, 13)

    e.seqs_[0] = {200, 2048, 200, 199, 555, s0_buf, {}};
    e.seqs_[1] = {-999, -999, -999, -999, -999, nullptr, {{999, 1, 999}}}; // stale parked copy of bound seq
    e.seqs_[2] = {300, 512, 290, -1, 0, s2_buf, {{20, 2, 202}}};           // [20, 22)

    // 1) Read isolation across bound vs parked seqs.
    if (seq_pos_ref(&e, 1) != 100 || seq_pos_ref(&e, 0) != 200 || seq_pos_ref(&e, 2) != 300) {
        std::fprintf(stderr, "FAIL seq_pos_ref dispatch\n");
        return 1;
    }
    if (seq_ahead_pos_ref(&e, 1) != 99 || seq_ahead_pos_ref(&e, 0) != 199 || seq_ahead_pos_ref(&e, 2) != -1) {
        std::fprintf(stderr, "FAIL seq_ahead_pos_ref dispatch\n");
        return 2;
    }
    if (seq_ahead_tok_ref(&e, 1) != 777 || seq_ahead_tok_ref(&e, 0) != 555 || seq_ahead_tok_ref(&e, 2) != 0) {
        std::fprintf(stderr, "FAIL seq_ahead_tok_ref dispatch\n");
        return 3;
    }
    if (seq_state_ptr(&e, 1) != s1_buf || seq_state_ptr(&e, 0) != s0_buf || seq_state_ptr(&e, 2) != s2_buf) {
        std::fprintf(stderr, "FAIL seq_state_ptr dispatch\n");
        return 4;
    }
    if (seq_kv_rows_val(&e, 1) != 1024 || seq_kv_rows_val(&e, 0) != 2048 || seq_kv_rows_val(&e, 2) != 512) {
        std::fprintf(stderr, "FAIL seq_kv_rows_val dispatch\n");
        return 5;
    }

    // 2) Write isolation: mutating parked seq 0 MUST NOT touch bound seq 1, and vice versa.
    seq_pos_ref(&e, 0) += 2;
    seq_ahead_pos_ref(&e, 0) = -1;
    seq_ahead_tok_ref(&e, 0) = 888;
    seq_kv_reach_ref(&e, 0) = 205;
    if (e.pos_ != 100 || e.ahead_pos_ != 99 || e.ahead_tok_ != 777 || e.kv_reach_ != 100 ||
        e.seqs_[0].pos != 202 || e.seqs_[0].ahead_pos != -1 || e.seqs_[0].ahead_tok != 888 || e.seqs_[0].kv_reach != 205) {
        std::fprintf(stderr, "FAIL write isolation parked->bound\n");
        return 6;
    }
    seq_pos_ref(&e, 1) += 1;
    seq_kv_reach_ref(&e, 1) = 105;
    if (e.pos_ != 101 || e.kv_reach_ != 105 || e.seqs_[1].pos != -999 || e.seqs_[0].pos != 202) {
        std::fprintf(stderr, "FAIL write isolation bound->parked\n");
        return 7;
    }

    // 3) Multimodal cross-seq & boundary [at, at+n) isolation.
    if (!seq_images_ref(&e, 0).empty() || seq_images_ref(&e, 1).size() != 1 || seq_images_ref(&e, 2).size() != 1) {
        std::fprintf(stderr, "FAIL seq_images_ref isolation\n");
        return 8;
    }
    // Bound seq 1 has [10,13); seq 0 has NONE -> querying row 11 on seq 0 MUST return nullptr!
    if (seq_image_at(&e, 0, 11) != nullptr) {
        std::fprintf(stderr, "FAIL bound image leaked into parked seq 0\n");
        return 9;
    }
    // Boundary checks on bound seq 1: [10,13)
    if (seq_image_at(&e, 1, 9) != nullptr || seq_image_at(&e, 1, 10) == nullptr ||
        seq_image_at(&e, 1, 12) == nullptr || seq_image_at(&e, 1, 13) != nullptr) {
        std::fprintf(stderr, "FAIL seq_image_at boundary on bound seq 1\n");
        return 10;
    }
    // Boundary checks on parked seq 2: [20,22) while bound seq 1 has no image there.
    if (seq_image_at(&e, 2, 19) != nullptr || seq_image_at(&e, 2, 20) == nullptr ||
        seq_image_at(&e, 2, 21) == nullptr || seq_image_at(&e, 2, 22) != nullptr ||
        seq_image_at(&e, 1, 20) != nullptr) {
        std::fprintf(stderr, "FAIL seq_image_at boundary on parked seq 2\n");
        return 11;
    }

    // 4) Exhaustive CCT boundary table for seq_room_key_for & seq_room_for vs upstream.
    const int64_t pos_grid[] = {0, 1, 1022, 1023, 1024, 1025, 2046, 2047, 2048,
                                4094, 4095, 4096, 8190, 8191, 8192, 16383, 16384};
    const int n_grid[] = {1, 2};
    const int64_t ctx_grid[] = {1024, 2048, 4096, 8192, 16384};
    for (int64_t mc : ctx_grid) {
        e.opt_.max_context = mc;
        for (int64_t p : pos_grid) {
            for (int n : n_grid) {
                const int rk_got = seq_room_key_for(p, n);
                const int rk_ref = e.upstream_room_key(p, n);
                const int rm_got = seq_room_for(&e, p, n);
                const int rm_ref = e.upstream_room(p, n);
                if (rk_got != rk_ref || rm_got != rm_ref) {
                    std::fprintf(stderr, "FAIL room parity mc=%lld p=%lld n=%d rk=%d/%d rm=%d/%d\n",
                                 (long long)mc, (long long)p, n, rk_got, rk_ref, rm_got, rm_ref);
                    return 12;
                }
            }
        }
    }
    std::printf("R5_ACCESSOR_OK\n");
    return 0;
}
"""


class TestWaveCdm9EEmitKeepDrwb(unittest.TestCase):
    """Adversarial table-driven CCT tests for Wave CDM-9E E3."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp_src = IMMA_HPP.read_text(encoding="utf-8")
        cls.hip_src = IMMA_HIP.read_text(encoding="utf-8")
        cls.seams_src = SEAMS_CPP.read_text(encoding="utf-8")
        cls.seams_clean = strip_cpp_comments(cls.seams_src)

    # ------------------------------------------------------------------
    # R1: API, resource fences & 19-row compiled host guard table + mutant
    # ------------------------------------------------------------------
    def test_r1_ptrs_api_resource_fences_and_guard_table(self) -> None:
        # Header contract: ImmaEhHPtrs4 by-value struct + ptrs launcher declaration
        self.assertRegex(
            self.hpp_src,
            r"struct\s+ImmaEhHPtrs4\s*\{\s*const\s+float\*\s+p\s*\[\s*4\s*\]\s*;\s*\}\s*;",
            "imma_repack.hpp must declare by-value struct ImmaEhHPtrs4 { const float* p[4]; };",
        )
        self.assertRegex(
            self.hpp_src,
            r"bool\s+imma_u8_eh_concat_compact_4096_ptrs\s*\(\s*const\s+float\*\s+\w+\s*,\s*ImmaEhHPtrs4\s+\w+",
            "imma_repack.hpp must declare imma_u8_eh_concat_compact_4096_ptrs taking ImmaEhHPtrs4 by value",
        )

        # Kernel resource fences
        ptrs_kernel = extract_by_pattern(
            self.hip_src,
            r"__global__\s+void\s+__launch_bounds__\(\s*256\s*,\s*4\s*\)\s*"
            r"imma_u8_eh_concat_compact_4096_ptrs_kernel\s*\(",
        )
        ptrs_kernel_clean = strip_cpp_comments(ptrs_kernel)
        self.assertIn("imma_u8_eh_concat_compact_4096_body(", ptrs_kernel_clean)
        self.assertNotIn("__shfl_down_sync", ptrs_kernel_clean)
        self.assertNotIn("atomicAdd", ptrs_kernel_clean)
        self.assertNotRegex(
            ptrs_kernel_clean,
            r"\b(?:float|int|uint32_t|uint8_t)\s+\w+\s*\[\s*\d+\s*\]",
            "ptrs_kernel must have 0 local stack arrays (0 LMEM)",
        )

        # Live-extract enable helper + host launcher and compile/run 19-row guard table
        enable_fn = extract_by_pattern(
            self.hip_src,
            r"static\s+inline\s+bool\s+imma_musa_u8_eh_compact_enabled\s*\(",
        )
        host_launcher = extract_by_pattern(
            self.hip_src,
            r"bool\s+imma_u8_eh_concat_compact_4096_ptrs\s*\(",
        )
        # Rewrite kernel launch <<<g, b, sm, st>>>(args...) to stub call for host compilation
        rewritten_launcher, n_sub = re.subn(
            r"imma_u8_eh_concat_compact_4096_ptrs_kernel\s*<<<\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*([^>]+)\s*>>>\s*\(",
            r"imma_u8_eh_concat_compact_4096_ptrs_kernel_stub(\1, \2, \3, \4, ",
            host_launcher,
        )
        self.assertEqual(n_sub, 1, "Host launcher must invoke imma_u8_eh_concat_compact_4096_ptrs_kernel exactly once")

        cpp = (
            R1_GUARD_HARNESS_TMPL
            .replace("@ENABLE_FN@", enable_fn)
            .replace("@HOST_LAUNCHER@", rewritten_launcher)
        )
        # Default enabled
        p_on = compile_and_run_cpp(cpp, tag="r1_guard_on", extra_env={"HERD_MUSA_U8_EH_COMPACT": "1"})
        self.assertIn("R1_GUARD_OK env_disabled=0", p_on.stdout)
        # Explicitly disabled via HERD_MUSA_U8_EH_COMPACT=0
        p_off = compile_and_run_cpp(cpp, tag="r1_guard_off", extra_env={"HERD_MUSA_U8_EH_COMPACT": "0"})
        self.assertIn("R1_GUARD_OK env_disabled=1", p_off.stdout)

        # Single-fault mutant: drop active h_ptrs.p[k] null check -> MUST fail guard table!
        mut_launcher, m_sub = re.subn(
            r"if\s*\(\s*!h_ptrs\.p\s*\[\s*\w+\s*\]\s*\)\s*return\s+false\s*;",
            "/* MUTANT: dropped active h_ptrs null check */",
            rewritten_launcher,
        )
        self.assertGreaterEqual(m_sub, 1, "Launcher must check active h_ptrs.p[k] != nullptr")
        mut_cpp = (
            R1_GUARD_HARNESS_TMPL
            .replace("@ENABLE_FN@", enable_fn)
            .replace("@HOST_LAUNCHER@", mut_launcher)
        )
        p_mut = compile_and_run_cpp(
            mut_cpp, tag="r1_mutant_null_hp", extra_env={"HERD_MUSA_U8_EH_COMPACT": "1"}, expect_ok=False
        )
        self.assertNotEqual(p_mut.returncode, 0, "Mutant dropping active h_ptrs.p[k] null check MUST fail")

    # ------------------------------------------------------------------
    # R2: 256-lane ucontext CTA 0-ULP witness + 2 single-fault mutants
    # ------------------------------------------------------------------
    def test_r2_ptrs_256lane_cta_0ulp_witness_and_mutants(self) -> None:
        shfl_max = extract_by_pattern(
            self.hip_src, r"__device__\s+__forceinline__\s+float\s+u8_block_max_256_shfl\s*\("
        )
        shfl_sum = extract_by_pattern(
            self.hip_src, r"__device__\s+__forceinline__\s+uint32_t\s+u8_block_sum_256_shfl\s*\("
        )
        shfl_fsum = extract_by_pattern(
            self.hip_src, r"__device__\s+__forceinline__\s+float\s+u8_block_fsum_256_shfl\s*\("
        )
        eh_body = extract_by_pattern(
            self.hip_src,
            r"__device__\s+__forceinline__\s+void\s+imma_u8_eh_concat_compact_4096_body\s*\(",
        )
        eh_ptrs_kernel = extract_by_pattern(
            self.hip_src,
            r"__global__\s+void\s+__launch_bounds__\(\s*256\s*,\s*4\s*\)\s*"
            r"imma_u8_eh_concat_compact_4096_ptrs_kernel\s*\(",
        )

        # Verify body uses no __shfl_down_sync and small SMEM (<= 64 B)
        eh_body_clean = strip_cpp_comments(eh_body)
        self.assertNotIn("__shfl_down_sync", eh_body_clean)
        self.assertNotIn("atomicAdd", eh_body_clean)

        shfl_bundle = "\n\n".join([shfl_max, shfl_sum, shfl_fsum])
        live_cpp = (
            R2_CTA_HARNESS_TMPL
            .replace("@SHFL_HELPERS@", shfl_bundle)
            .replace("@EH_BODY@", eh_body)
            .replace("@EH_PTRS_KERNEL@", eh_ptrs_kernel)
        )
        p_live = compile_and_run_cpp(live_cpp, tag="r2_cta_live")
        self.assertIn("R2_CTA_0ULP_OK cases=6", p_live.stdout)

        # Mutant A: always pick h_ptrs.p[0] instead of h_ptrs.p[t] -> MUST fail!
        mut_k_a, n_a = re.subn(r"h_ptrs\.p\s*\[\s*[123]\s*\]", "h_ptrs.p[0]", eh_ptrs_kernel)
        if n_a == 0:
            mut_k_a, n_a = re.subn(r"h_ptrs\.p\s*\[\s*\w+\s*\]", "h_ptrs.p[0]", eh_ptrs_kernel)
        self.assertGreaterEqual(n_a, 1, "Failed to inject Mutant A into ptrs_kernel")
        mut_cpp_a = (
            R2_CTA_HARNESS_TMPL
            .replace("@SHFL_HELPERS@", shfl_bundle)
            .replace("@EH_BODY@", eh_body)
            .replace("@EH_PTRS_KERNEL@", mut_k_a)
        )
        p_mut_a = compile_and_run_cpp(mut_cpp_a, tag="r2_mutant_p0", expect_ok=False)
        self.assertNotEqual(p_mut_a.returncode, 0, "Mutant A (wrong h_ptrs.p[0]) MUST fail 0-ULP witness")

        # Mutant B: drop + size_t(c) * 2048u stride on w_hnorm -> MUST fail!
        mut_k_b, n_b = re.subn(
            r"w_hnorm\s*\+\s*size_t\s*\(\s*c\s*\)\s*\*\s*2048u?",
            "w_hnorm",
            eh_ptrs_kernel,
        )
        self.assertEqual(n_b, 1, "Failed to inject Mutant B into ptrs_kernel")
        mut_cpp_b = (
            R2_CTA_HARNESS_TMPL
            .replace("@SHFL_HELPERS@", shfl_bundle)
            .replace("@EH_BODY@", eh_body)
            .replace("@EH_PTRS_KERNEL@", mut_k_b)
        )
        p_mut_b = compile_and_run_cpp(mut_cpp_b, tag="r2_mutant_whnorm", expect_ok=False)
        self.assertNotEqual(p_mut_b.returncode, 0, "Mutant B (dropped w_hnorm c-stride) MUST fail 0-ULP witness")

    # ------------------------------------------------------------------
    # R3: MusaDraftRowsHrRing ev_armed[4] / ev_wide_armed[2] static symmetry
    # ------------------------------------------------------------------
    def test_r3_ring_ev_armed_static_symmetry(self) -> None:
        ring_struct = extract_by_pattern(
            self.seams_clean, r"struct\s+MusaDraftRowsHrRing\s*\{", include_trailing_semi=True
        )
        self.assertRegex(
            ring_struct,
            r"bool\s+ev_armed\s*\[\s*4\s*\]\s*=\s*\{\s*false\s*,\s*false\s*,\s*false\s*,\s*false\s*\}\s*;",
            "MusaDraftRowsHrRing must declare bool ev_armed[4] initialized to false",
        )
        self.assertRegex(
            ring_struct,
            r"bool\s+ev_wide_armed\s*\[\s*2\s*\]\s*=\s*\{\s*false\s*,\s*false\s*\}\s*;",
            "MusaDraftRowsHrRing must declare bool ev_wide_armed[2] initialized to false",
        )

        fn_drwr = extract_by_pattern(self.seams_clean, r"void\s+musa_q4_draft_rows\s*\(")
        fn_drwb = extract_by_pattern(self.seams_clean, r"bool\s+sym_pp_draft_rows_batch\s*\(")

        # Table-driven audit of both call sites against unguarded syncs & unchecked arming
        site_table = [
            ("musa_q4_draft_rows", fn_drwr, True),
            ("sym_pp_draft_rows_batch", fn_drwb, False),
        ]
        for name, body, has_m1 in site_table:
            with self.subTest(call_site=name):
                # 1) Every cudaEventSynchronize on ring.ev or ring.ev_wide must be guarded by ev_armed / ev_wide_armed
                self.assertNotRegex(
                    body,
                    r"else\s*\{\s*\(void\)\s*cudaEventSynchronize\s*\(\s*ring\.ev(?:_wide)?\[",
                    f"{name}: must NOT unconditionally sync ring.ev/ev_wide in bare else block",
                )
                self.assertNotRegex(
                    body,
                    r"if\s*\(\s*ring\.ev\[s\]\s*\)\s*(?:\{\s*)?\(void\)\s*cudaEventSynchronize\s*\(\s*ring\.ev\[s\]\s*\)",
                    f"{name}: wide_slot==0 narrow sync MUST check ring.ev_armed[s]",
                )
                # 2) wide_slot == 0 must guard narrow slots with ev_armed[s] and disarm them
                self.assertRegex(
                    body,
                    r"ring\.ev\[s\]\s*&&\s*ring\.ev_armed\[s\]|ring\.ev_armed\[s\]\s*&&\s*ring\.ev\[s\]",
                    f"{name}: must gate narrow-slot sync on ring.ev_armed[s]",
                )
                self.assertRegex(
                    body,
                    r"ring\.ev_armed\[s\]\s*=\s*false\s*;",
                    f"{name}: must disarm ring.ev_armed[s] = false after sync",
                )
                # 3) wide slot self-sync must be gated on ev_wide_armed[...] and cleared
                self.assertRegex(
                    body,
                    r"ring\.ev_wide_armed\[[^\]]+\]",
                    f"{name}: must gate wide-slot sync on ring.ev_wide_armed[...]",
                )
                self.assertRegex(
                    body,
                    r"ring\.ev_wide_armed\[[^\]]+\]\s*=\s*false\s*;",
                    f"{name}: must disarm ring.ev_wide_armed[...] = false after sync",
                )
                # 4) Arming MUST check cudaEventRecord(...) == cudaSuccess
                self.assertRegex(
                    body,
                    r"cudaEventRecord\s*\(\s*ring\.ev_wide\[[^\]]+\]\s*,\s*st\s*\)\s*==\s*cudaSuccess",
                    f"{name}: must only set ev_wide_armed[slot] = true when cudaEventRecord == cudaSuccess",
                )
                self.assertRegex(
                    body,
                    r"ring\.ev_wide_armed\[[^\]]+\]\s*=\s*true\s*;",
                    f"{name}: must set ev_wide_armed[slot] = true on successful record",
                )
                if has_m1:
                    self.assertNotRegex(
                        body,
                        r"if\s*\(\s*ring\.ev_wide\[0\]\s*\)\s*\{[^}]*cudaEventSynchronize\s*\(\s*ring\.ev_wide\[0\]\s*\)",
                        f"{name}: four_slot_m1 guard on ring.ev_wide[0] MUST also check ring.ev_wide_armed[0]",
                    )
                    self.assertRegex(
                        body,
                        r"ring\.ev_wide\[0\]\s*&&\s*ring\.ev_wide_armed\[0\]|"
                        r"ring\.ev_wide_armed\[0\]\s*&&\s*ring\.ev_wide\[0\]",
                        f"{name}: four_slot_m1 must check ring.ev_wide_armed[0]",
                    )
                    self.assertRegex(
                        body,
                        r"ring\.ev_wide_armed\[0\]\s*=\s*false\s*;",
                        f"{name}: four_slot_m1 must clear ring.ev_wide_armed[0] = false after sync",
                    )
                    self.assertRegex(
                        body,
                        r"cudaEventRecord\s*\(\s*ring\.ev\[[^\]]+\]\s*,\s*st\s*\)\s*==\s*cudaSuccess",
                        f"{name}: four_slot_m1 must only arm ev_armed[slot] when cudaEventRecord == cudaSuccess",
                    )
                    self.assertRegex(
                        body,
                        r"ring\.ev_armed\[[^\]]+\]\s*=\s*true\s*;",
                        f"{name}: four_slot_m1 must arm ring.ev_armed[slot] = true",
                    )

    # ------------------------------------------------------------------
    # R4: MusaDraftRowsHrRing C++ state-machine + DMA race detector + mutants
    # ------------------------------------------------------------------
    def test_r4_ring_state_machine_zero_idle_sync_and_race_mutants(self) -> None:
        ring_struct = extract_by_pattern(
            self.seams_clean, r"struct\s+MusaDraftRowsHrRing\s*\{", include_trailing_semi=True
        )
        good_guard = (
            "for (int s = 0; s < 4; ++s) { "
            "if (ring.ev[s] && ring.ev_armed[s]) { "
            "(void)cudaEventSynchronize(ring.ev[s]); ring.ev_armed[s] = false; } }"
        )
        base_cpp = (
            R4_RING_STATE_MACHINE_TMPL
            .replace("@LIVE_RING_STRUCT@", ring_struct)
            .replace("@CLEAR_NARROW_SELF@", "ring.ev_armed[hr_slot] = false;")
            .replace("@CLEAR_WIDE0_IN_M1@", "ring.ev_wide_armed[0] = false;")
            .replace("@CLEAR_WIDE_SELF@", "ring.ev_wide_armed[wide_slot] = false;")
            .replace("@DRWB_WIDE0_NARROW_GUARD@", good_guard)
        )
        p_ok = compile_and_run_cpp(base_cpp, tag="r4_ring_sm_live")
        self.assertIn("R4_RING_SM_OK narrow_syncs=3 wide_syncs=19", p_ok.stdout)

        # Mutant A: drop wide_slot==0 narrow-slot sync guard -> MUST trigger FATAL_DATA_RACE (rc=42)
        mut_race_cpp = (
            R4_RING_STATE_MACHINE_TMPL
            .replace("@LIVE_RING_STRUCT@", ring_struct)
            .replace("@CLEAR_NARROW_SELF@", "ring.ev_armed[hr_slot] = false;")
            .replace("@CLEAR_WIDE0_IN_M1@", "ring.ev_wide_armed[0] = false;")
            .replace("@CLEAR_WIDE_SELF@", "ring.ev_wide_armed[wide_slot] = false;")
            .replace("@DRWB_WIDE0_NARROW_GUARD@", "/* MUTANT A: dropped narrow guard */")
        )
        p_mut_a = compile_and_run_cpp(mut_race_cpp, tag="r4_mutant_race", expect_ok=False)
        self.assertEqual(p_mut_a.returncode, 42, f"Mutant A must trigger FATAL_DATA_RACE, got rc={p_mut_a.returncode}")
        self.assertIn("FATAL_DATA_RACE", p_mut_a.stderr)

        # Mutant B: omit clearing ev_armed[s] = false after sync -> MUST fail redundant narrow sync check!
        mut_no_clear_guard = (
            "for (int s = 0; s < 4; ++s) { "
            "if (ring.ev[s] && ring.ev_armed[s]) { "
            "(void)cudaEventSynchronize(ring.ev[s]); /* MUTANT B: forgot disarm */ } }"
        )
        mut_clear_cpp = (
            R4_RING_STATE_MACHINE_TMPL
            .replace("@LIVE_RING_STRUCT@", ring_struct)
            .replace("@CLEAR_NARROW_SELF@", "ring.ev_armed[hr_slot] = false;")
            .replace("@CLEAR_WIDE0_IN_M1@", "ring.ev_wide_armed[0] = false;")
            .replace("@CLEAR_WIDE_SELF@", "ring.ev_wide_armed[wide_slot] = false;")
            .replace("@DRWB_WIDE0_NARROW_GUARD@", mut_no_clear_guard)
        )
        p_mut_b = compile_and_run_cpp(mut_clear_cpp, tag="r4_mutant_no_disarm", expect_ok=False)
        self.assertNotEqual(p_mut_b.returncode, 0, "Mutant B (missing disarm) MUST fail steady-state sync check")

    # ------------------------------------------------------------------
    # R5: Transparent sequence accessors C++ equivalence witness + mutants
    # ------------------------------------------------------------------
    def test_r5_seq_accessors_and_room_cpp_equivalence_witness(self) -> None:
        accessor_names = [
            "seq_pos_ref",
            "seq_ahead_pos_ref",
            "seq_ahead_tok_ref",
            "seq_state_ptr",
            "seq_kv_rows_val",
            "seq_kv_reach_ref",
            "seq_images_ref",
            "seq_image_at",
            "seq_room_key_for",
            "seq_room_for",
        ]
        blocks: list[str] = []
        for fn in accessor_names:
            blocks.append(
                extract_by_pattern(
                    self.seams_clean,
                    rf"static\s+inline\s+[^\n;{{}}]*\b{fn}\s*\(",
                )
            )
        live_accessors = "\n\n".join(blocks)
        cpp = R5_ACCESSOR_HARNESS_TMPL.replace("@LIVE_ACCESSORS@", live_accessors)
        p_ok = compile_and_run_cpp(cpp, tag="r5_accessors_live")
        self.assertIn("R5_ACCESSOR_OK", p_ok.stdout)

        # Mutant A: break bound dispatch (s == e->bound_) -> true -> MUST fail isolation check!
        mut_a, n_a = re.subn(r"\(\s*s\s*==\s*e->bound_\s*\)", "(true)", live_accessors, count=1)
        self.assertEqual(n_a, 1, "Failed to inject Mutant A into live accessors")
        p_mut_a = compile_and_run_cpp(
            R5_ACCESSOR_HARNESS_TMPL.replace("@LIVE_ACCESSORS@", mut_a),
            tag="r5_mutant_bound_always_true",
            expect_ok=False,
        )
        self.assertNotEqual(p_mut_a.returncode, 0, "Mutant A (always-bound dispatch) MUST fail")

        # Mutant B: off-by-one r < pos + n -> r <= pos + n in seq_room_key_for -> MUST fail!
        mut_b, n_b = re.subn(r"r\s*<\s*pos\s*\+\s*n", "r <= pos + n", live_accessors, count=1)
        self.assertEqual(n_b, 1, "Failed to inject Mutant B into seq_room_key_for")
        p_mut_b = compile_and_run_cpp(
            R5_ACCESSOR_HARNESS_TMPL.replace("@LIVE_ACCESSORS@", mut_b),
            tag="r5_mutant_room_key_le",
            expect_ok=False,
        )
        self.assertNotEqual(p_mut_b.returncode, 0, "Mutant B (r <= pos + n off-by-one) MUST fail")

    # ------------------------------------------------------------------
    # R6: emit_keep / cur_can_continue / draft_group / preload_group_row0
    # ------------------------------------------------------------------
    def test_r6_emit_keep_hold_free_and_safety_fallbacks(self) -> None:
        keep_gpu0 = extract_by_pattern(self.seams_clean, r"auto\s+keep_slot_gpu0\s*=\s*\[&\]\s*\(")
        keep_gpu1 = extract_by_pattern(self.seams_clean, r"auto\s+keep_group_gpu1\s*=\s*\[&\]\s*\(")
        preload_row0 = extract_by_pattern(self.seams_clean, r"auto\s+preload_group_row0\s*=\s*\[&\]\s*\(")
        draft_grp = extract_by_pattern(
            self.seams_clean, r"auto\s+draft_group_and_maybe_launch_nxt\s*=\s*\[&\]\s*\("
        )

        # Extract cur_can_continue check loop between keep_group_gpu1(...) and flush_slot_hn_off
        m_ccc = re.search(
            r"keep_group_gpu1\s*\(\s*cur\s*,\s*kept_cur[\s\S]*?if\s*\(\s*!cur_can_continue\s*\)",
            self.seams_clean,
        )
        self.assertIsNotNone(m_ccc, "Could not locate cur_can_continue check block in seams.cpp")
        ccc_block = m_ccc.group(0)

        # 1) keep_slot_gpu0: hold-free fast path gated by !basinkv_on() && !df2_ (inline or outer fast_keep0),
        #    plus Chesterton slow hold() fallback for basinkv_on() || df2_ || non-Qwen4 engines.
        has_outer_fk0 = bool(
            re.search(
                r"const\s+bool\s+fast_keep0\s*=\s*\(\s*q4_0\s*!=\s*nullptr\s*\)\s*&&\s*!(?:q4_0->|e0\.)basinkv_on\(\)\s*&&\s*!q4_0->df2_\s*;",
                self.seams_clean,
            )
        )
        has_inline_fk0 = bool(
            re.search(r"!e0\.basinkv_on\(\)\s*&&\s*!e0\.df2_|e0\.basinkv_on\(\)\s*\|\|\s*e0\.df2_", keep_gpu0)
        )
        self.assertTrue(
            (has_outer_fk0 and "fast_keep0" in keep_gpu0) or has_inline_fk0,
            "keep_slot_gpu0 must gate hold-free fast path on !basinkv_on() && !df2_ (and q4_0 != nullptr)",
        )
        self.assertIn("seq_pos_ref(&e0", keep_gpu0)
        self.assertIn("seq_state_ptr(&e0", keep_gpu0)
        self.assertIn("seq_ahead_pos_ref(&e0", keep_gpu0)
        self.assertIn("e0.hold(", keep_gpu0)
        self.assertIn("e0.on_keep_truncate(", keep_gpu0)
        self.assertIn("e0.on_keep(", keep_gpu0)
        self.assertIn("e0.on_after_keep(", keep_gpu0)

        # 2) keep_group_gpu1: hold-free fast path gated by !basinkv_on() && !df2_ (inline or outer fast_keep1),
        #    slow hold() fallback preserved for draft_rows() fallback and basinkv/df2 hooks.
        has_outer_fk1 = bool(
            re.search(
                r"const\s+bool\s+fast_keep1\s*=\s*!(?:q4_1|e1)->basinkv_on\(\)\s*&&\s*!q4_1->df2_\s*;",
                self.seams_clean,
            )
        )
        has_inline_fk1 = bool(
            re.search(r"!e1->basinkv_on\(\)\s*&&\s*!e1->df2_|e1->basinkv_on\(\)\s*\|\|\s*e1->df2_", keep_gpu1)
        )
        self.assertTrue(
            (has_outer_fk1 and "fast_keep1" in keep_gpu1) or has_inline_fk1,
            "keep_group_gpu1 must gate hold-free fast path on !e1->basinkv_on() && !df2_",
        )
        self.assertIn("seq_pos_ref(e1", keep_gpu1)
        self.assertIn("seq_state_ptr(e1", keep_gpu1)
        self.assertIn("seq_ahead_pos_ref(e1", keep_gpu1)
        self.assertIn("seq_ahead_tok_ref(e1", keep_gpu1)
        self.assertIn("e1->hold(", keep_gpu1)
        self.assertIn("e1->draft_rows(", keep_gpu1)
        self.assertIn("e1->on_keep(", keep_gpu1)
        self.assertIn("e1->on_after_keep(", keep_gpu1)
        # Must NOT unconditionally call e1->hold() on every slot
        self.assertNotRegex(
            keep_gpu1,
            r"const\s+int\s+kept\s*=\s*kept_vec\[[^\]]+\]\s*;\s*e1->hold\s*\(",
            "keep_group_gpu1 must NOT unconditionally call e1->hold() on every slot",
        )

        # 3) cur_can_continue loop: 0 e1->hold(), uses seq_pos_ref + seq_image_at
        self.assertNotIn("e1->hold(", ccc_block, "cur_can_continue check loop must be hold-free")
        self.assertIn("seq_pos_ref(e1", ccc_block)
        self.assertIn("seq_image_at(e1", ccc_block)

        # 4) draft_group_and_maybe_launch_nxt (DRBT fast branch): 0 e1->hold(), uses seq accessors & seq-aware image guard
        m_drbt_branch = re.search(
            r"if\s*\(\s*m\s*>=\s*2\s*&&\s*have_ded_dr_picks[\s\S]*?return\s*;\s*\}\s*\}",
            draft_grp,
        )
        self.assertIsNotNone(m_drbt_branch, "Could not locate DRBT fast branch in draft_group_and_maybe_launch_nxt")
        drbt_branch = m_drbt_branch.group(0)
        self.assertNotIn("e1->hold(", drbt_branch, "DRBT collect + ahead_pos/tok update must be hold-free")
        self.assertIn("seq_pos_ref(e1", drbt_branch)
        self.assertIn("seq_ahead_pos_ref(e1", drbt_branch)
        self.assertIn("seq_ahead_tok_ref(e1", drbt_branch)
        # Guard against multimodal bug: can_guess_next MUST NOT read bound e1->image_at() when called without hold(seq)
        can_guess = extract_by_pattern(self.seams_clean, r"auto\s+can_guess_next\s*=\s*\[&\]\s*\(")
        if "can_guess_next(" in drbt_branch:
            self.assertIn(
                "seq_image_at(e1",
                can_guess,
                "can_guess_next called without hold(seq) MUST check seq_image_at(e1, seq, ...), not bound e1->image_at()!",
            )
            self.assertNotIn(
                "e1->image_at(",
                can_guess,
                "can_guess_next must not consult bound e1->image_at() when invoked hold-free on arbitrary seq",
            )
        else:
            self.assertIn("seq_image_at(e1", drbt_branch)

        # 5) preload_group_row0: hold-free text-only fast path using e0.embed(tok, dst) + embed_scale,
        #    and safe multimodal slow path (e0.hold + e0.image_at + e0.input) when images are present.
        self.assertIn("seq_pos_ref(&e0", preload_row0)
        self.assertIn("e0.embed(", preload_row0)
        self.assertIn("e0.images_.empty()", preload_row0)
        self.assertIn("seq_images_ref(&e0", preload_row0)
        # Extract the fast branch body to verify it neither calls e0.hold() nor unbound e0.input()
        m_pre_fast = re.search(
            r"if\s*\(\s*fast_no_hold\s*&&\s*seq_images_ref\s*\(&e0\s*,\s*\w+\)\s*\.empty\(\)\s*\)\s*\{",
            preload_row0,
        )
        self.assertIsNotNone(m_pre_fast, "preload_group_row0 must gate hold-free fast path on empty images")
        pre_fast_blk = extract_brace_block(preload_row0, m_pre_fast.start())
        self.assertNotIn("e0.hold(", pre_fast_blk, "preload_group_row0 fast path must be hold-free")
        self.assertNotIn("e0.input(", pre_fast_blk, "preload_group_row0 fast path must use e0.embed(), not e0.input()")
        self.assertIn("e0.embed(", pre_fast_blk)
        self.assertIn("scale != 1.f", pre_fast_blk)

    # ------------------------------------------------------------------
    # R7: DRWB & DRBT hold-free, zero-heap, and DRWB d_proj_ fusion
    # ------------------------------------------------------------------
    def test_r7_drwb_drbt_hold_free_zero_heap_and_dproj_fusion(self) -> None:
        fn_drwb = extract_by_pattern(self.seams_clean, r"bool\s+sym_pp_draft_rows_batch\s*\(")
        fn_drbt = extract_by_pattern(self.seams_clean, r"bool\s+sym_pp_draft_batch_fused_argmax\s*\(")

        # --- DRWB checks ---
        # 1) Zero-heap stack rows[4] + thread_local wkey with clear()
        self.assertNotIn("std::vector<Engine::Row>", fn_drwb, "DRWB must not heap-allocate rows vector")
        self.assertRegex(fn_drwb, r"Engine::Row\s+rows\s*\[\s*4\s*\]")
        self.assertNotIn("rows.data()", fn_drwb, "C-array Engine::Row rows[4] has no .data() method!")
        self.assertRegex(fn_drwb, r"thread_local\s+std::vector<int>\s+wkey\s*;")
        self.assertIn("wkey.clear();", fn_drwb)

        # 2) Hold-free for m >= 2 when text-only & kv_rows covers p1+1, conservative hold for m == 1 & growth/images
        self.assertIn("seq_pos_ref(e", fn_drwb)
        self.assertIn("seq_kv_rows_val(e", fn_drwb)
        self.assertIn("seq_kv_reach_ref(e", fn_drwb)
        self.assertIn("seq_images_ref(e", fn_drwb)
        self.assertIn("seq_room_for(e", fn_drwb)
        self.assertIn("seq_room_key_for(", fn_drwb)
        self.assertRegex(
            fn_drwb,
            r"m\s*>\s*1|m\s*>=\s*2|m\s*==\s*1",
            "DRWB must distinguish m==1 (bound block_rows requires hold) from m>=2 hold-free path",
        )
        self.assertIn("e->hold(", fn_drwb, "DRWB must preserve hold() fallback for m==1 / kv cover / multimodal")
        self.assertIn("e->cover(", fn_drwb, "DRWB must preserve cover() fallback when p1 + 1 > kv_rows")
        self.assertIn("e->embed(", fn_drwb, "DRWB hold-free text path must use e->embed() instead of unbound e->input()")

        # 3) Fused d_proj_ via imma_u8_eh_concat_compact_4096_ptrs + imma_u8_decode_prequant + fallback preserved
        self.assertIn("imma_u8_eh_concat_compact_4096_ptrs(", fn_drwb)
        self.assertIn("imma_u8_decode_prequant(", fn_drwb)
        self.assertIn("imma_lookup_u8(e->d_proj_.p)", fn_drwb)
        self.assertIn("sym_mtp_eh_concat_ptrs(", fn_drwb, "DRWB must preserve sym_mtp_eh_concat_ptrs fallback")
        self.assertIn("e->lin(e->d_proj_", fn_drwb, "DRWB must preserve e->lin(e->d_proj_, ...) fallback")

        # --- DRBT checks ---
        self.assertNotIn("std::vector<Engine::Row>", fn_drbt, "DRBT must not heap-allocate rows vector")
        self.assertRegex(fn_drbt, r"Engine::Row\s+rows\s*\[\s*4\s*\]")
        self.assertNotIn(
            "rows.data()",
            fn_drbt,
            "DRBT compile bug: Engine::Row rows[4] is a C array and cannot call rows.data() — assign rows directly!",
        )
        self.assertRegex(fn_drbt, r"thread_local\s+std::vector<int>\s+wkey\s*;")
        self.assertIn("wkey.clear();", fn_drbt)
        self.assertIn("seq_pos_ref(e", fn_drbt)
        self.assertIn("seq_kv_rows_val(e", fn_drbt)
        self.assertIn("seq_kv_reach_ref(e", fn_drbt)
        self.assertIn("seq_images_ref(e", fn_drbt)
        self.assertIn("seq_room_for(e", fn_drbt)
        self.assertIn("seq_room_key_for(", fn_drbt)
        self.assertIn("e->hold(", fn_drbt, "DRBT must preserve hold() fallback for kv cover / multimodal")
        self.assertIn("e->cover(", fn_drbt, "DRBT must preserve cover() fallback")
        self.assertIn("e->embed(", fn_drbt, "DRBT hold-free text path must use e->embed()")
        # Ensure B2 dptrs fusion was not regressed
        self.assertIn("imma_u8_eh_concat_compact_4096_dptrs(", fn_drbt)
        self.assertIn("imma_u8_decode_prequant(", fn_drbt)


if __name__ == "__main__":
    unittest.main()
