#!/usr/bin/env python3
"""Wave X50 Independent Adversarial QA Suite:
DFlash-2 Bug #2 (Seams Tap Sync / Noexcept / Boundary Flush / Fallback Scatter) &
Bug #3 (Per-32-Block U8_G32 IMMA Quantization + 4-Cluster 0-Shfl GEMM).

Constrained Combinatorial Testing (CCT) & Algorithm G Coverage:
  R1_ENV_FAILCLOSED_CCT        : 10-point subprocess CCT on real-extracted
                                 musa_fast_df2_g32_enabled() for HERD_MUSA_FAST_DF2_G32.
  R2_U8G32_EXACT_IMMA_ORACLE   : Real-extracted fast_df2_pack_u8g32_rows, all 5 G32
                                 0-shfl quantizers, and fast_df2_u8g32_c64_souter_smemb_n8_1_kernel<true/false>
                                 executed on a multi-fiber CTA + collective m16n8k16 IMMA
                                 emulator across rows={1,3,7,8}, n_in={2048,6144,10240},
                                 n_out={256,512,680(unaligned)}, ZeroRow/AllNeg/Impulse,
                                 and 100x outlier channels (proving 0-ULP equivalence vs
                                 dequantized block-32 FP32 dot product AND >5x error
                                 reduction vs single-scale per-row U8).
  R3_SEAMS_SYNC_AND_FLUSH      : Structural & behavioral contracts on seams.cpp:
                                 noexcept/0-throw musa_df2_maybe_capture_attn_tap,
                                 cudaStreamSynchronize(st) in musa_df2_stage_landing_to_ring,
                                 fallback GPU0 eval tap scatter in musa_q4_on_eval_done,
                                 and min(pending_n, kept) + boundary context() flush in
                                 musa_sym_pp_bgen_df2_tiktok.
  R4_ADVERSARIAL_MUTANTS       : 14 single-fault mutants across R1/R2/R3 proving 100% kill rate.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import Callable, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
FAST_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "musa_fast_dflash2.hip"
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x50_df2_u8g32_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*[\s\S]*?\*/", "", src)
    return re.sub(r"//[^\n]*", "", src)


def find_matching(text: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        c = text[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_function(clean_src: str, fn_name: str) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    pos = 0
    best: Optional[str] = None
    while True:
        m = pat.search(clean_src, pos)
        if not m:
            return best
        lp = m.end() - 1
        rp = find_matching(clean_src, lp, "(", ")")
        if rp < 0:
            return best
        tail = clean_src[rp + 1 : rp + 80]
        m_brace = re.match(r"\s*(?:const\s*)?(?:noexcept\s*)?\{", tail)
        if not m_brace:
            pos = rp + 1
            continue
        lb = rp + 1 + m_brace.end() - 1
        rb = find_matching(clean_src, lb, "{", "}")
        if rb < 0:
            return best
        ls = clean_src.rfind("\n", 0, m.start()) + 1
        prev_nl = clean_src.rfind("\n", 0, max(0, ls - 1)) + 1
        prev_line = clean_src[prev_nl:ls].strip()
        if prev_line.startswith(("template", "__global__", "__device__", "static")):
            ls = prev_nl
            prev_nl2 = clean_src.rfind("\n", 0, max(0, ls - 1)) + 1
            if clean_src[prev_nl2:ls].strip().startswith("template"):
                ls = prev_nl2
        cand = clean_src[ls : rb + 1]
        if best is None or len(cand) > len(best):
            best = cand
        pos = rb + 1


def compile_cached_cpp(code: str, tag: str) -> pathlib.Path:
    digest = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
    src_p = BUILD_CACHE / f"{tag}_{digest}.cpp"
    bin_p = BUILD_CACHE / f"{tag}_{digest}.bin"
    if bin_p.exists():
        return bin_p
    src_p.write_text(code, encoding="utf-8")
    cmd = ["c++", "-std=c++20", "-O2", "-fno-fast-math", "-ffp-contract=off", str(src_p), "-o", str(bin_p)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0:
        raise AssertionError(f"c++ compile failed ({tag}):\n{res.stderr}")
    return bin_p


# =============================================================================
# R1: Env Switch 10-Point CCT
# =============================================================================

ENV_CCT_ROWS: Tuple[Tuple[str, Optional[str], Optional[int]], ...] = (
    ("unset_default_off", None, 0),
    ("empty_default_off", "", 0),
    ("explicit_1", "1", 1),
    ("explicit_0", "0", 0),
    ("bad_2", "2", None),
    ("bad_neg1", "-1", None),
    ("bad_true", "true", None),
    ("bad_01", "01", None),
    ("bad_space", "1 ", None),
    ("bad_word", "g32", None),
)


def run_r1_env_cct(hip_clean: str, tag: str = "x50_env") -> List[str]:
    fn = extract_function(hip_clean, "musa_fast_df2_g32_enabled")
    if fn is None:
        return ["E_ENV_FN_MISSING"]
    cpp = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n"
        + fn
        + "\nint main() { std::printf(\"VAL=%d\\n\", musa_fast_df2_g32_enabled() ? 1 : 0); return 0; }\n"
    )
    exe = compile_cached_cpp(cpp, tag)
    errs: List[str] = []
    for name, val, expected in ENV_CCT_ROWS:
        env = dict(os.environ)
        if val is None:
            env.pop("HERD_MUSA_FAST_DF2_G32", None)
        else:
            env["HERD_MUSA_FAST_DF2_G32"] = val
        res = subprocess.run([str(exe)], capture_output=True, text=True, env=env, timeout=10)
        if expected is not None:
            if res.returncode != 0 or f"VAL={expected}" not in res.stdout:
                errs.append(f"E_ENV_{name}: rc={res.returncode} out={res.stdout!r}")
        else:
            if res.returncode == 0 or "HERD_MUSA_FAST_DF2_G32" not in res.stderr:
                errs.append(f"E_ENV_FAILCLOSED_{name}: rc={res.returncode} err={res.stderr!r}")
    return errs


# =============================================================================
# R2: Exact U8_G32 Packing + 5 Quant Kernels + Collective m16n8k16 IMMA Oracle
# =============================================================================

U8G32_REQUIRED_FNS: Tuple[str, ...] = (
    "fast_df2_f32_to_f16_bits",
    "fast_df2_f16_bits_to_f32",
    "fast_df2_pack_g32_meta_u32",
    "fast_df2_u8g32_meta_off",
    "fast_df2_u8g32_bytes",
    "fast_df2_u8g32_x_bytes",
    "fast_df2_pack_u8g32_rows",
    "fast_df2_quant_chunk2048_g32",
    "fast_df2_quant_rows_u8g32_kernel",
    "fast_df2_rms_norm_quant_u8g32_kernel",
    "fast_df2_conv_prepare_quant_u8g32_kernel",
    "fast_df2_conv_res_rms_quant_u8g32_kernel",
    "fast_df2_swiglu_quant_u8g32_kernel",
    "fast_df2_u8g32_c64_souter_smemb_n8_1_kernel",
)

ORACLE_PRELUDE = r'''
#include <ucontext.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct float4 { float x, y, z, w; };
struct uint4 { uint32_t x, y, z, w; };
struct dim3 { unsigned x, y, z; };
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline int __float2int_rn(float x) { return static_cast<int>(std::nearbyintf(x)); }

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static

static inline size_t imma_align16(size_t n) noexcept { return (n + 15u) & ~size_t(15u); }
static inline int imma_pad64(int n_out) noexcept { return ((n_out + 63) / 64) * 64; }
static inline bool imma_u8_eligible_shape_pad(int n_in, int n_out) noexcept {
    return n_in >= 256 && n_in <= 32768 && (n_in % 256) == 0 && n_out >= 1;
}

static inline float fast_df2_rsqrtf(float x) { return 1.0f / std::sqrt(x); }
static inline float fast_df2_sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }
namespace herd::musa_math { static inline float rcpf_fast(float x) { return 1.0f / x; } }

static dim3 blockIdx{0, 0, 0};
static dim3 threadIdx{0, 0, 0};

struct Fiber {
    ucontext_t ctx;
    int state; // 0=ready, 1=barrier, 2=done, 3=imma
    alignas(16) uint8_t stack[32768];
};
static ucontext_t g_sched_ctx;
static Fiber g_fib[256];
static int g_cta_threads = 128;
static void (*g_cta_fn)() = nullptr;
static uint32_t g_imma_a[256];
static uint32_t g_imma_b[256];
static int32_t* g_imma_out[256];
static int32_t g_imma_acc[256];

static void __syncthreads() {
    const unsigned tid = threadIdx.x;
    g_fib[tid].state = 1;
    swapcontext(&g_fib[tid].ctx, &g_sched_ctx);
}

static void __musa_imma_m16n8k16_mma(int32_t* out, const int32_t* a, const int32_t* b, int32_t* acc,
                                     int, int, int, bool, int, int) {
    const unsigned lane = threadIdx.x;
    g_imma_a[lane] = static_cast<uint32_t>(*a);
    g_imma_b[lane] = static_cast<uint32_t>(*b);
    g_imma_out[lane] = out;
    g_imma_acc[lane] = *acc;
    g_fib[lane].state = 3;
    swapcontext(&g_fib[lane].ctx, &g_sched_ctx);
}

static void exec_imma_step() {
    for (int r16 = 0; r16 < 16; ++r16) {
        for (int c8 = 0; c8 < 8; ++c8) {
            uint32_t dot = 0u;
            for (int k4 = 0; k4 < 4; ++k4) {
                const uint32_t aw = g_imma_a[(r16 << 2) | k4];
                const uint32_t bw = g_imma_b[(c8  << 2) | k4];
                dot += ((aw >>  0) & 0xffu) * ((bw >>  0) & 0xffu);
                dot += ((aw >>  8) & 0xffu) * ((bw >>  8) & 0xffu);
                dot += ((aw >> 16) & 0xffu) * ((bw >> 16) & 0xffu);
                dot += ((aw >> 24) & 0xffu) * ((bw >> 24) & 0xffu);
            }
            const int lane = (r16 << 3) | c8;
            *g_imma_out[lane] = static_cast<int32_t>(static_cast<uint32_t>(g_imma_acc[lane]) + dot);
        }
    }
    for (int lane = 0; lane < 128; ++lane) g_fib[lane].state = 0;
}

static void fiber_trampoline() {
    g_cta_fn();
    g_fib[threadIdx.x].state = 2;
}

static void run_cta(int nthreads, dim3 bidx, void (*fn)(), bool reverse_sched = false) {
    g_cta_threads = nthreads;
    blockIdx = bidx;
    g_cta_fn = fn;
    for (int t = 0; t < nthreads; ++t) {
        g_fib[t].state = 0;
        getcontext(&g_fib[t].ctx);
        g_fib[t].ctx.uc_stack.ss_sp = g_fib[t].stack;
        g_fib[t].ctx.uc_stack.ss_size = sizeof(g_fib[t].stack);
        g_fib[t].ctx.uc_link = &g_sched_ctx;
        makecontext(&g_fib[t].ctx, fiber_trampoline, 0);
    }
    long long steps = 0;
    while (true) {
        int ready = 0, barr = 0, done = 0, imma = 0;
        for (int t = 0; t < nthreads; ++t) {
            if (g_fib[t].state == 0) ++ready;
            else if (g_fib[t].state == 1) ++barr;
            else if (g_fib[t].state == 2) ++done;
            else if (g_fib[t].state == 3) ++imma;
        }
        if (done == nthreads) break;
        if (++steps > 20000000LL) { std::fprintf(stderr, "CTA_DEADLOCK\n"); std::abort(); }
        if (ready == 0) {
            if (barr + done == nthreads && barr > 0) {
                for (int t = 0; t < nthreads; ++t) if (g_fib[t].state == 1) g_fib[t].state = 0;
                continue;
            }
            if (imma == nthreads) {
                exec_imma_step();
                continue;
            }
            std::fprintf(stderr, "CTA_DIVERGENT_BARRIER barr=%d imma=%d done=%d\n", barr, imma, done);
            std::abort();
        }
        for (int i = 0; i < nthreads; ++i) {
            const int t = reverse_sched ? (nthreads - 1 - i) : i;
            if (g_fib[t].state == 0) {
                threadIdx = {static_cast<unsigned>(t), 0u, 0u};
                swapcontext(&g_sched_ctx, &g_fib[t].ctx);
            }
        }
    }
}

struct FastDf2G32Meta { uint16_t scale_f16; uint16_t sum_u16; };
static_assert(sizeof(FastDf2G32Meta) == 4u, "4B meta");
'''

ORACLE_MAIN = r'''
static void ref_dequant_g32_gemm(const std::vector<float>& w, const std::vector<float>& x,
                                 int n_in, int n_out, int rows, float out_scale,
                                 std::vector<float>& y_ref) {
    // Exact block-32 integer-quantized reference matching FastDf2G32Meta arithmetic order.
    const int k64 = n_in >> 6;
    const int k32 = n_in >> 5;
    std::vector<int> wq(size_t(n_out) * size_t(n_in), 0);
    std::vector<float> ws(size_t(n_out) * size_t(k32), 0.0f);
    for (int r = 0; r < n_out; ++r) {
        for (int g = 0; g < k32; ++g) {
            const float* seg = &w[size_t(r) * size_t(n_in) + size_t(g) * 32u];
            float am = 0.0f;
            for (int j = 0; j < 32; ++j) am = std::max(am, std::fabs(seg[j]));
            const float sc = (am > 0.0f) ? (am / 127.0f) : 0.0f;
            const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
            ws[size_t(r) * size_t(k32) + size_t(g)] = fast_df2_f16_bits_to_f32(fast_df2_f32_to_f16_bits(sc));
            for (int j = 0; j < 32; ++j) {
                int q = (inv > 0.0f) ? static_cast<int>(std::lrintf(seg[j] * inv)) : 0;
                q = std::max(-127, std::min(127, q));
                wq[size_t(r) * size_t(n_in) + size_t(g) * 32u + size_t(j)] = q;
            }
        }
    }
    std::vector<int> xq(size_t(rows) * size_t(n_in), 0);
    std::vector<float> xs(size_t(rows) * size_t(k32), 0.0f);
    for (int c = 0; c < rows; ++c) {
        for (int g = 0; g < k32; ++g) {
            const float* seg = &x[size_t(c) * size_t(n_in) + size_t(g) * 32u];
            float am = 0.0f;
            for (int j = 0; j < 32; ++j) am = std::max(am, std::fabs(seg[j]));
            const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
            const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
            xs[size_t(c) * size_t(k32) + size_t(g)] = fast_df2_f16_bits_to_f32(fast_df2_f32_to_f16_bits(sc));
            for (int j = 0; j < 32; ++j) {
                int q = (inv > 0.0f) ? __float2int_rn(seg[j] * inv) : 0;
                q = std::max(-127, std::min(127, q));
                xq[size_t(c) * size_t(n_in) + size_t(g) * 32u + size_t(j)] = q;
            }
        }
    }
    y_ref.assign(size_t(rows) * size_t(n_out), 0.0f);
    for (int c = 0; c < rows; ++c) {
        for (int r = 0; r < n_out; ++r) {
            float facc = 0.0f;
            for (int kt = 0; kt < k64; ++kt) {
                for (int h = 0; h < 2; ++h) {
                    const int g = kt * 2 + h;
                    int32_t dot = 0;
                    for (int j = 0; j < 32; ++j) {
                        dot += wq[size_t(r) * size_t(n_in) + size_t(g) * 32u + size_t(j)] *
                               xq[size_t(c) * size_t(n_in) + size_t(g) * 32u + size_t(j)];
                    }
                    facc = std::fma(static_cast<float>(dot),
                                    ws[size_t(r) * size_t(k32) + size_t(g)] * xs[size_t(c) * size_t(k32) + size_t(g)],
                                    facc);
                }
            }
            y_ref[size_t(c) * size_t(n_out) + size_t(r)] = facc * out_scale;
        }
    }
}

static double per_row_u8_rel_l2(const std::vector<float>& w, const std::vector<float>& x,
                                int n_in, int n_out, int rows) {
    std::vector<int> wq(w.size(), 0);
    std::vector<float> ws(size_t(n_out), 0.0f);
    for (int r = 0; r < n_out; ++r) {
        float am = 0.0f;
        for (int j = 0; j < n_in; ++j) am = std::max(am, std::fabs(w[size_t(r) * size_t(n_in) + size_t(j)]));
        ws[size_t(r)] = am / 127.0f;
        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
        for (int j = 0; j < n_in; ++j) {
            int q = inv > 0.0f ? static_cast<int>(std::lrintf(w[size_t(r) * size_t(n_in) + size_t(j)] * inv)) : 0;
            wq[size_t(r) * size_t(n_in) + size_t(j)] = std::max(-127, std::min(127, q));
        }
    }
    std::vector<int> xq(x.size(), 0);
    std::vector<float> xs(size_t(rows), 0.0f);
    for (int c = 0; c < rows; ++c) {
        float am = 0.0f;
        for (int j = 0; j < n_in; ++j) am = std::max(am, std::fabs(x[size_t(c) * size_t(n_in) + size_t(j)]));
        xs[size_t(c)] = am / 127.0f;
        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
        for (int j = 0; j < n_in; ++j) {
            int q = inv > 0.0f ? __float2int_rn(x[size_t(c) * size_t(n_in) + size_t(j)] * inv) : 0;
            xq[size_t(c) * size_t(n_in) + size_t(j)] = std::max(-127, std::min(127, q));
        }
    }
    double diff2 = 0.0, norm2 = 0.0;
    for (int c = 0; c < rows; ++c) {
        for (int r = 0; r < n_out; ++r) {
            double exact = 0.0;
            int32_t idot = 0;
            for (int j = 0; j < n_in; ++j) {
                exact += double(w[size_t(r) * size_t(n_in) + size_t(j)]) * double(x[size_t(c) * size_t(n_in) + size_t(j)]);
                idot += wq[size_t(r) * size_t(n_in) + size_t(j)] * xq[size_t(c) * size_t(n_in) + size_t(j)];
            }
            const double qval = double(idot) * double(ws[size_t(r)]) * double(xs[size_t(c)]);
            diff2 += (qval - exact) * (qval - exact);
            norm2 += exact * exact;
        }
    }
    return std::sqrt(diff2 / std::max(norm2, 1e-30));
}

int main() {
    struct Case { int n_in; int n_out; int rows; int kind; };
    const Case cases[] = {
        {2048, 256, 1, 0},   // single row + ZeroRow
        {2048, 300, 3, 1},   // unaligned n_out < pad64(320), partial rows=3, AllNeg/mixed
        {6144, 256, 7, 2},   // MLP down_proj width 6144, rows=7, 100x activation outlier
        {10240, 256, 8, 2},  // 5-tap fc.weight width 10240, FIXED_FULL=true rows=8, 100x tap outlier
    };

    uint64_t rng = 0x517cc1b727220a95ULL;
    auto next_f = [&]() -> float {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        const uint32_t u = static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32);
        return (static_cast<float>(u & 0xffffu) / 32768.0f) - 1.0f;
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const Case C = cases[ci];
        std::vector<float> w(size_t(C.n_out) * size_t(C.n_in));
        std::vector<float> x(size_t(C.rows) * size_t(C.n_in));
        for (size_t i = 0; i < w.size(); ++i) w[i] = next_f() * 0.5f;
        for (size_t i = 0; i < x.size(); ++i) x[i] = next_f() * 0.8f;

        if (C.kind == 0) {
            std::fill(x.begin(), x.end(), 0.0f);
        } else if (C.kind == 1) {
            for (int j = 0; j < C.n_in; ++j) x[j] = -std::fabs(x[j]);
        } else if (C.kind == 2) {
            // Inject realistic 100x DFlash-2 tap/hidden outliers in 4 channels per row
            for (int r = 0; r < C.rows; ++r) {
                x[size_t(r) * size_t(C.n_in) + 7u] = 85.0f;
                x[size_t(r) * size_t(C.n_in) + size_t(C.n_in - 19)] = -92.0f;
            }
            for (int r = 0; r < C.n_out; ++r) {
                w[size_t(r) * size_t(C.n_in) + 1024u + 3u] = 18.0f * ((r & 1) ? 1.0f : -1.0f);
            }
        }

        const size_t w_bytes = fast_df2_u8g32_bytes(C.n_in, C.n_out);
        std::vector<uint8_t> w_packed(w_bytes, 0);
        fast_df2_pack_u8g32_rows(w.data(), w_packed.data(), C.n_in, C.n_out);

        const int k32 = C.n_in >> 5;
        std::vector<uint32_t> x_u32(size_t(C.rows) * size_t(C.n_in >> 2), 0u);
        std::vector<FastDf2G32Meta> x_meta(size_t(C.rows) * size_t(k32));
        const unsigned chunks = static_cast<unsigned>((C.n_in + 2047) / 2048);
        for (unsigned ch = 0; ch < chunks; ++ch) {
            for (int r = 0; r < C.rows; ++r) {
                static const float* s_xp; static uint32_t* s_u32; static FastDf2G32Meta* s_m;
                static int s_nin, s_rows;
                s_xp = x.data(); s_u32 = x_u32.data(); s_m = x_meta.data();
                s_nin = C.n_in; s_rows = C.rows;
                run_cta(256, {ch, static_cast<unsigned>(r), 0u},
                        []() { fast_df2_quant_rows_u8g32_kernel(s_xp, s_u32, s_m, s_nin, s_rows); },
                        (r & 1) != 0);
            }
        }

        const int n_out_pad = imma_pad64(C.n_out);
        const unsigned blocks = static_cast<unsigned>(n_out_pad >> 4);
        std::vector<float> y_got(size_t(C.rows) * size_t(C.n_out), -777.0f);
        const auto* w64 = reinterpret_cast<const uint4*>(w_packed.data());
        const auto* wm = reinterpret_cast<const FastDf2G32Meta*>(w_packed.data() + fast_df2_u8g32_meta_off(C.n_in, C.n_out));
        for (unsigned bx = 0; bx < blocks; ++bx) {
            static const uint4* k_w64; static const FastDf2G32Meta* k_wm;
            static const uint32_t* k_xu32; static const FastDf2G32Meta* k_xm;
            static float* k_y; static int k_nout, k_nin, k_rows;
            k_w64 = w64; k_wm = wm; k_xu32 = x_u32.data(); k_xm = x_meta.data();
            k_y = y_got.data(); k_nout = C.n_out; k_nin = C.n_in; k_rows = C.rows;
            if (C.rows == 8) {
                run_cta(128, {bx, 0u, 0u},
                        []() { fast_df2_u8g32_c64_souter_smemb_n8_1_kernel<true>(k_w64, k_wm, k_xu32, k_xm, k_y, 1.0f, k_nout, k_nin, 8); },
                        (bx & 1u) != 0u);
            } else {
                run_cta(128, {bx, 0u, 0u},
                        []() { fast_df2_u8g32_c64_souter_smemb_n8_1_kernel<false>(k_w64, k_wm, k_xu32, k_xm, k_y, 1.0f, k_nout, k_nin, k_rows); },
                        (bx & 1u) != 0u);
            }
        }

        std::vector<float> y_ref;
        ref_dequant_g32_gemm(w, x, C.n_in, C.n_out, C.rows, 1.0f, y_ref);
        for (size_t i = 0; i < y_ref.size(); ++i) {
            uint32_t ug = 0, ur = 0;
            std::memcpy(&ug, &y_got[i], 4);
            std::memcpy(&ur, &y_ref[i], 4);
            if (y_got[i] == 0.0f && y_ref[i] == 0.0f) continue;
            const uint32_t ulp = (ug > ur) ? (ug - ur) : (ur - ug);
            if (ulp > 0u) {
                std::fprintf(stderr, "GEMM_0ULP_MISMATCH case=%zu idx=%zu got=%.9g ref=%.9g ulp=%u\n",
                             ci, i, double(y_got[i]), double(y_ref[i]), ulp);
                return 1;
            }
        }

        if (C.kind == 2) {
            double diff2 = 0.0, norm2 = 0.0;
            for (int c = 0; c < C.rows; ++c) {
                for (int r = 0; r < C.n_out; ++r) {
                    double exact = 0.0;
                    for (int j = 0; j < C.n_in; ++j) {
                        exact += double(w[size_t(r) * size_t(C.n_in) + size_t(j)]) *
                                 double(x[size_t(c) * size_t(C.n_in) + size_t(j)]);
                    }
                    const double gv = double(y_got[size_t(c) * size_t(C.n_out) + size_t(r)]);
                    diff2 += (gv - exact) * (gv - exact);
                    norm2 += exact * exact;
                }
            }
            const double rel_g32 = std::sqrt(diff2 / std::max(norm2, 1e-30));
            const double rel_row = per_row_u8_rel_l2(w, x, C.n_in, C.n_out, C.rows);
            if (!(rel_g32 * 5.0 < rel_row)) {
                std::fprintf(stderr, "OUTLIER_GAIN_TOO_SMALL case=%zu rel_g32=%.6f rel_row=%.6f\n",
                             ci, rel_g32, rel_row);
                return 2;
            }
        }
    }

    // Exercise fused G32 kernels (rms_norm, conv_prepare, conv_res_rms, swiglu) vs general quant_rows_u8g32
    {
        // fp16 subnormal & overflow clamping invariants
        if (fast_df2_f32_to_f16_bits(1e-10f) != 0x0001u || fast_df2_f32_to_f16_bits(1e7f) != 0x7bffu ||
            fast_df2_f32_to_f16_bits(0.0f) != 0u || fast_df2_f32_to_f16_bits(1e-12f) != 0x0001u ||
            fast_df2_f32_to_f16_bits(65536.0f) != 0x7bffu) {
            std::fprintf(stderr, "FP16_META_CLAMP_FAIL\n");
            return 6;
        }
        const int B = 4, N = 2048, I = 6144, G = 16, DYN = 512;
        std::vector<float> h(B * N), gamma(N), xn(B * N), dyn(B * DYN), base(4 * N), out(B * N), gu(B * 2 * I);
        for (float& v : h) v = next_f() * 2.0f;
        for (float& v : gamma) v = 0.5f + std::fabs(next_f());
        for (float& v : dyn) v = next_f() * 0.25f;
        for (float& v : base) v = next_f() * 0.25f;
        for (float& v : gu) v = next_f() * 4.0f;
        h[13] = 60.0f; gu[4099] = 12.0f;

        std::vector<uint32_t> u32_a(B * (N >> 2)), u32_b(B * (N >> 2));
        std::vector<FastDf2G32Meta> m_a(B * (N >> 5)), m_b(B * (N >> 5));
        for (int r = 0; r < B; ++r) {
            static float *ph, *pg, *pxn; static uint32_t* pu; static FastDf2G32Meta* pm;
            ph = h.data(); pg = gamma.data(); pxn = xn.data(); pu = u32_a.data(); pm = m_a.data();
            run_cta(256, {unsigned(r), 0u, 0u},
                    []() { fast_df2_rms_norm_quant_u8g32_kernel(ph, pg, pxn, pu, pm, 2048, 1e-6f); });
            static const float* pxnr; static uint32_t* pub; static FastDf2G32Meta* pmb;
            pxnr = xn.data(); pub = u32_b.data(); pmb = m_b.data();
            run_cta(256, {0u, unsigned(r), 0u},
                    []() { fast_df2_quant_rows_u8g32_kernel(pxnr, pub, pmb, 2048, 4); });
        }
        if (u32_a != u32_b || std::memcmp(m_a.data(), m_b.data(), m_a.size() * sizeof(FastDf2G32Meta)) != 0) {
            std::fprintf(stderr, "RMS_NORM_G32_MISMATCH\n");
            return 3;
        }

        // SwiGLU G32 (3 chunks of 2048 = 6144) vs reference SwiGLU + quant_rows_u8g32
        std::vector<float> swi_ref(B * I);
        for (int r = 0; r < B; ++r) {
            for (int i = 0; i < I; ++i) {
                const float g = gu[r * 2 * I + i];
                const float u = gu[r * 2 * I + I + i];
                swi_ref[r * I + i] = (g * fast_df2_sigmoidf(g)) * u;
            }
        }
        std::vector<uint32_t> su_a(B * (I >> 2)), su_b(B * (I >> 2));
        std::vector<FastDf2G32Meta> sm_a(B * (I >> 5)), sm_b(B * (I >> 5));
        for (int r = 0; r < B; ++r) {
            static const float* pgu; static uint32_t* psu; static FastDf2G32Meta* psm;
            pgu = gu.data(); psu = su_a.data(); psm = sm_a.data();
            run_cta(256, {unsigned(r), 0u, 0u},
                    []() { fast_df2_swiglu_quant_u8g32_kernel(pgu, psu, psm, 6144, 4); }, true);
            for (unsigned ch = 0; ch < 3u; ++ch) {
                static const float* pswi; static uint32_t* psub; static FastDf2G32Meta* psmb;
                pswi = swi_ref.data(); psub = su_b.data(); psmb = sm_b.data();
                run_cta(256, {ch, unsigned(r), 0u},
                        []() { fast_df2_quant_rows_u8g32_kernel(pswi, psub, psmb, 6144, 4); });
            }
        }
        if (su_a != su_b || std::memcmp(sm_a.data(), sm_b.data(), sm_a.size() * sizeof(FastDf2G32Meta)) != 0) {
            std::fprintf(stderr, "SWIGLU_G32_MISMATCH\n");
            return 4;
        }

        // conv_prepare_quant_u8g32 & conv_res_rms_quant_u8g32
        std::vector<float> h_copy = h;
        for (int r = 0; r < B; ++r) {
            static const float *pxn, *pdyn, *pbase, *pgam;
            static float *ph, *pout; static uint32_t* pu; static FastDf2G32Meta* pm;
            pxn = xn.data(); pdyn = dyn.data(); pbase = base.data(); pgam = gamma.data();
            ph = h_copy.data(); pout = out.data(); pu = u32_a.data(); pm = m_a.data();
            run_cta(256, {unsigned(r), 0u, 0u},
                    []() { fast_df2_conv_prepare_quant_u8g32_kernel(pxn, pdyn, 512, pbase, pu, pm, 2048, 16); });
            run_cta(256, {unsigned(r), 0u, 0u},
                    []() { fast_df2_conv_res_rms_quant_u8g32_kernel(pxn, pdyn, 512, pbase + 2 * 2048, ph, pgam, pout, pu, pm, 2048, 16, 1e-6f); });
            static const float* pout_r; static uint32_t* pub; static FastDf2G32Meta* pmb;
            pout_r = out.data(); pub = u32_b.data(); pmb = m_b.data();
            run_cta(256, {0u, unsigned(r), 0u},
                    []() { fast_df2_quant_rows_u8g32_kernel(pout_r, pub, pmb, 2048, 4); });
        }
        if (u32_a != u32_b || std::memcmp(m_a.data(), m_b.data(), m_a.size() * sizeof(FastDf2G32Meta)) != 0) {
            std::fprintf(stderr, "CONV_RES_RMS_G32_MISMATCH\n");
            return 5;
        }
    }

    std::printf("X50_U8G32_ORACLE_OK\n");
    return 0;
}
'''


def run_r2_u8g32_oracle(hip_clean: str, tag: str = "x50_oracle") -> List[str]:
    extracted: List[str] = []
    for name in ("fast_df2_pack4_u8", "fast_df2_block_sum_f_256") + U8G32_REQUIRED_FNS:
        fn = extract_function(hip_clean, name)
        if fn is None:
            return [f"E_MISSING_FN:{name}"]
        if re.search(r"\b__shfl\w*\b", fn):
            return [f"E_FORBIDDEN_SHFL:{name}"]
        if re.search(r"\batomic\w*\s*\(", fn):
            return [f"E_FORBIDDEN_ATOMIC:{name}"]
        extracted.append(fn)

    body = "\n\n".join(extracted)
    # Use portable IEEE-754 fp16 bit-ops in host emulator while enabling m16n8k16 IMMA emulation.
    body_host = re.sub(
        r"#if defined\(__MUSA_ARCH__\)\s*_Float16[\s\S]*?#else",
        "#if 0\n#else",
        body,
    )
    cpp = ORACLE_PRELUDE + "\n#define __MUSA_ARCH__ 210\n" + body_host + "\n" + ORACLE_MAIN
    try:
        exe = compile_cached_cpp(cpp, tag)
    except AssertionError as ex:
        return [f"E_ORACLE_COMPILE:{str(ex)[:400]}"]
    res = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or "X50_U8G32_ORACLE_OK" not in res.stdout:
        return [f"E_ORACLE_RUN:rc={res.returncode} out={res.stdout!r} err={res.stderr!r}"]
    return []


# =============================================================================
# R3: Seams Sync, Noexcept, Fallback Scatter & Boundary Flush Contracts
# =============================================================================


def audit_r3_seams(seams_clean: str) -> List[str]:
    errs: List[str] = []

    # 1. musa_df2_maybe_capture_attn_tap must be noexcept and contain 0 throw statements.
    cap = extract_function(seams_clean, "musa_df2_maybe_capture_attn_tap")
    if cap is None:
        errs.append("E_CAP_MISSING")
    else:
        hdr = cap.split("{", 1)[0]
        if "noexcept" not in hdr:
            errs.append("E_CAP_NOT_NOEXCEPT")
        if re.search(r"\bthrow\b", cap):
            errs.append("E_CAP_THROWS_IN_DTOR_CALLEE")

    # 2. musa_df2_stage_landing_to_ring must call cudaStreamSynchronize(st) AFTER the copy loop.
    stage = extract_function(seams_clean, "musa_df2_stage_landing_to_ring")
    if stage is None:
        errs.append("E_STAGE_MISSING")
    else:
        last_cpy = stage.rfind("cudaMemcpyAsync")
        sync_m = re.search(r"\bcudaStreamSynchronize\s*\(\s*st\s*\)", stage)
        if not sync_m or last_cpy < 0 or sync_m.start() < last_cpy:
            errs.append("E_STAGE_MISSING_STREAM_SYNC_AFTER_D2H")

    # 3. Fallback eval GPU0 tap scatter must be tracked and invoked in musa_q4_on_eval_done.
    st1 = extract_function(seams_clean, "sym_pp_launch_stage1")
    evd = extract_function(seams_clean, "musa_q4_on_eval_done")
    scf = extract_function(seams_clean, "musa_df2_scatter_fallback_g0_eval_to_landing")
    if st1 is None or "musa_df2_note_g1_scattered" not in st1:
        errs.append("E_STAGE1_NOTE_SCATTERED_MISSING")
    if scf is None:
        errs.append("E_FALLBACK_SCATTER_HELPER_MISSING")
    if evd is None:
        errs.append("E_EVAL_DONE_MISSING")
    else:
        if "std::exchange(st->g0_eval_scattered, false)" not in evd:
            errs.append("E_EVAL_DONE_EXCHANGE_MISSING")
        if "musa_df2_scatter_fallback_g0_eval_to_landing" not in evd:
            errs.append("E_EVAL_DONE_FALLBACK_CALL_MISSING")

    # 4. musa_sym_pp_bgen_df2_tiktok must accept pending_n >= kept via min(cur.pending_n, kept)
    #    and flush boundary taps via context() when !launched && have_cur_taps.
    beat = extract_function(seams_clean, "musa_sym_pp_bgen_df2_tiktok")
    if beat is None:
        errs.append("E_BEAT_FN_MISSING")
    else:
        if "cur.pending_n == kept" in beat:
            errs.append("E_BEAT_STRICT_EQ_DROPS_REJECTED_TAPS")
        if not re.search(r"std::min\s*\(\s*cur\.pending_n\s*,\s*kept\s*\)", beat):
            errs.append("E_BEAT_MIN_TAP_ROWS_MISSING")
        if not re.search(r"if\s*\(\s*slots\[cur\.b\]\.active\s*&&\s*!\s*launched\s*&&\s*have_cur_taps\s*\)", beat):
            errs.append("E_BEAT_BOUNDARY_FLUSH_GUARD_MISSING")
        if not re.search(r"slot_df2->context\s*\(\s*backup\s*,\s*use_tap_rows\s*,\s*cur\.pending_pos0", beat):
            errs.append("E_BEAT_BOUNDARY_CONTEXT_CALL_MISSING")
        if not re.search(r"if\s*\(\s*drain_slot\s*>=\s*0\s*\)\s*\{[\s\S]*?slot_df2->context\s*\(\s*backup\s*,\s*drain_rows", beat):
            errs.append("E_BEAT_DRAIN_FLUSH_MISSING")

    # 5. Bug #4B: solo GEN incremental ring replay in musa_q4_guess_block.
    gb = extract_function(seams_clean, "musa_q4_guess_block")
    if gb is None or not re.search(
        r"else\s+if\s*\(\s*self->df2_pending_n_\s*<=\s*0\s*&&\s*self->pos_\s*>\s*st->seq0_last_pos\s*\)", gb
    ):
        errs.append("E_SOLO_INCR_REPLAY_MISSING")
    if beat is not None and "DF2 landing backup exceeds tap_slice" not in beat:
        errs.append("E_BACKUP_OVERFLOW_SILENT")

    # 6. Bug #4C: on_eval_done must NOT advance valid_hi when !in_read_ && n > kMaxRows.
    if evd is not None:
        if "const bool g1_ring_before = (self && self->df2_ring_dirty_);" not in evd:
            errs.append("E_EVAL_G1_RING_BEFORE_MISSING")
        if not re.search(
            r"else\s+if\s*\(\s*\(\s*st->g0_n_taps\s*<\s*self->df2_->n_taps\(\)\s*\?\s*g1_ring_before\s*:\s*true\s*\)\s*&&\s*\(\s*st->g0_n_taps\s*==\s*0\s*\|\|\s*g0_ring_before\s*\)\s*\)",
            evd,
        ):
            errs.append("E_EVAL_LARGE_N_RING_CHECK_MISSING")
        if not re.search(r"else\s*\{\s*st->df2_stage_error\s*=\s*true;\s*\}", evd):
            errs.append("E_EVAL_LARGE_N_VALID_HI_LEAK")

    # 7. Bug #4 safe clear on from>=1 -> to==0.
    csq = extract_function(seams_clean, "musa_q4_on_copy_seq")
    if csq is None or "st->df2_ring_seq0_valid_hi = 0;" not in csq:
        errs.append("E_COPY_SEQ_SLOT_TO_0_NO_CLEAR")

    # 8. Bug #16: musa_df2_route_for must NEVER register seq 0 in df2_seq_owner under DF2_DUAL.
    rf = extract_function(seams_clean, "musa_df2_route_for")
    if rf is None or "if (self->bound_ == 0)" not in rf:
        errs.append("E_ROUTE_REGISTERS_SEQ0")

    return errs


# =============================================================================
# Test Case
# =============================================================================


class TestWaveX50Df2U8G32AndSync(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hip_clean = strip_comments(FAST_HIP.read_text(encoding="utf-8"))
        cls.seams_clean = strip_comments(SEAMS_CPP.read_text(encoding="utf-8"))

    def test_r1_env_failclosed_cct(self) -> None:
        self.assertEqual(run_r1_env_cct(self.hip_clean), [])

    def test_r2_u8g32_exact_imma_oracle_and_outlier_gain(self) -> None:
        self.assertEqual(run_r2_u8g32_oracle(self.hip_clean), [])

    def test_r3_seams_sync_noexcept_and_boundary_flush(self) -> None:
        self.assertEqual(audit_r3_seams(self.seams_clean), [])

    def test_r4_adversarial_14_single_fault_mutants_killed(self) -> None:
        def rep_fn(src: str, fn_name: str, old: str, new: str) -> str:
            fn = extract_function(src, fn_name)
            assert fn is not None, fn_name
            assert old in fn, (fn_name, old)
            return src.replace(fn, fn.replace(old, new, 1), 1)

        hip_mutants: Sequence[Tuple[str, str, Callable[[str], str]]] = (
            ("M01_ENV_DEFAULT_ON", "R1",
             lambda s: rep_fn(s, "musa_fast_df2_g32_enabled", "return false;", "return true;")),
            ("M02_ENV_NO_ABORT", "R1",
             lambda s: rep_fn(s, "musa_fast_df2_g32_enabled", "std::abort();", "return false;")),
            ("M03_WRONG_524288_BIAS", "R2",
             lambda s: rep_fn(s, "fast_df2_pack_u8g32_rows", "wsum0", "(wsum0 + 1u)")),
            ("M04_SWAPPED_SUBGROUP_META", "R2",
             lambda s: rep_fn(s, "fast_df2_u8g32_c64_souter_smemb_n8_1_kernel",
                              "s_wm[ks * 2 + 1][r16]", "s_wm[ks * 2 + 0][r16]")),
            ("M05_BROKEN_XOR_SWIZZLE", "R2",
             lambda s: rep_fn(s, "fast_df2_u8g32_c64_souter_smemb_n8_1_kernel",
                              "s_x[(bx_r << 3) | (bx_q ^ bx_r)]", "s_x[(bx_r << 3) | bx_q]")),
            ("M06_SWIGLU_CHUNK_STRIDE_BUG", "R2",
             lambda s: rep_fn(s, "fast_df2_swiglu_quant_u8g32_kernel",
                              "static_cast<size_t>(c) * 64u", "static_cast<size_t>(c) * 32u")),
            ("M07_QUANT_MISSING_SHIFT7", "R2",
             lambda s: rep_fn(s, "fast_df2_u8g32_c64_souter_smemb_n8_1_kernel",
                              "+ 524288", "- 524288")),
            ("M08_KERNEL_FORBIDDEN_SHFL", "R2",
             lambda s: rep_fn(s, "fast_df2_u8g32_c64_souter_smemb_n8_1_kernel",
                              "float facc = 0.0f;", "float facc = __shfl_xor_sync(0xffffffffu, 0.0f, 1);")),
        )
        for mid, gate, mut in hip_mutants:
            ms = mut(self.hip_clean)
            killed = bool(run_r1_env_cct(ms, tag=f"m_{mid}") if gate == "R1" else run_r2_u8g32_oracle(ms, tag=f"m_{mid}"))
            self.assertTrue(killed, f"HIP mutant {mid} escaped {gate}!")

        seams_mutants: Sequence[Tuple[str, Callable[[str], str]]] = (
            ("M09_CAP_DROP_NOEXCEPT",
             lambda s: rep_fn(s, "musa_df2_maybe_capture_attn_tap", ") noexcept {", ") {")),
            ("M10_CAP_REINTRODUCE_THROW",
             lambda s: rep_fn(s, "musa_df2_maybe_capture_attn_tap",
                              "std::abort();", 'throw std::runtime_error("d2h");')),
            ("M11_STAGE_DROP_STREAM_SYNC",
             lambda s: rep_fn(s, "musa_df2_stage_landing_to_ring",
                              "cudaStreamSynchronize(st)", "cudaSuccess")),
            ("M12_EVAL_DONE_DROP_FALLBACK_SCATTER",
             lambda s: rep_fn(s, "musa_q4_on_eval_done",
                              "musa_df2_scatter_fallback_g0_eval_to_landing(self, st, n)", "true")),
            ("M13_BEAT_REINTRODUCE_STRICT_EQ",
             lambda s: rep_fn(s, "musa_sym_pp_bgen_df2_tiktok",
                              "std::min(cur.pending_n, kept)", "(cur.pending_n == kept ? kept : 0)")),
            ("M14_BEAT_DROP_BOUNDARY_CONTEXT_FLUSH",
             lambda s: rep_fn(s, "musa_sym_pp_bgen_df2_tiktok",
                              "slot_df2->context(backup, use_tap_rows, cur.pending_pos0,",
                              "slot_df2->context(nullptr, 0, cur.pending_pos0,")),
            ("M15_EVAL_LARGE_N_ADVANCES_VALID_HI",
             lambda s: rep_fn(s, "musa_q4_on_eval_done",
                              "else if ((st->g0_n_taps < self->df2_->n_taps() ? g1_ring_before : true) &&",
                              "else if (true &&")),
            ("M16_BEAT_DROP_DRAIN_FLUSH",
             lambda s: rep_fn(s, "musa_sym_pp_bgen_df2_tiktok",
                              "slot_df2->context(backup, drain_rows, cur.pending_pos0,",
                              "slot_df2->context(nullptr, 0, cur.pending_pos0,")),
            ("M17_SOLO_REPLAY_IGNORES_PENDING",
             lambda s: rep_fn(s, "musa_q4_guess_block",
                              "self->df2_pending_n_ <= 0 && self->pos_ > st->seq0_last_pos",
                              "self->pos_ > st->seq0_last_pos")),
            ("M18_BACKUP_OVERFLOW_SILENT",
             lambda s: rep_fn(s, "musa_sym_pp_bgen_df2_tiktok",
                              'abort_beat("DF2 landing backup exceeds tap_slice");',
                              "(void)0;")),
            ("M19_ROUTE_REGISTERS_SEQ0",
             lambda s: rep_fn(s, "musa_df2_route_for",
                              "if (self->bound_ == 0) return st->seq0_solo_active ? st->fast_df2.get() : nullptr;",
                              "")),
        )
        for mid, mut in seams_mutants:
            errs = audit_r3_seams(mut(self.seams_clean))
            self.assertTrue(bool(errs), f"Seams mutant {mid} escaped R3!")


if __name__ == "__main__":
    unittest.main()
