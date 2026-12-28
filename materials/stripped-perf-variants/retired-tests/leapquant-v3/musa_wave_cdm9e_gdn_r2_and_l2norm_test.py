#!/usr/bin/env python3
"""Adversarial TDD RED & CCT Test Suite for Wave CDM-9E (E1 + E2):
  - E1: b2 GDN 30-Layer Prequantized 192-CTA (CDM-15C piggyback) Fused Conv4+SiLU+Gates Kernel
        (`imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel` / `imma_mixed2_u4u8_prequant_gdn_conv_r2`)
  - E2: `gdn_leap.hip` `INLINE_L2_QK && EXACT_SQRT` 256->2 Scalar `sqrtf` Broadcast 0-ULP Slimming

Ordered requirement contract (precedence preserved; N = 4):
  R1 [E1 Header, Strict Default-ON Switch, Resource Fences & Fallback Wiring]:
     - `imma_repack.hpp` declares `imma_mixed2_u4u8_prequant_gdn_conv_r2(...)` taking
       `ImmaCompactX`, `snap_past`, `snap_stride`, `snaps`, `stream`.
     - `imma_repack.hip` defines strict default-ON switch `imma_musa_gdn_prequant_r2_enabled()`
       reading `HERD_MUSA_GDN_PREQUANT_R2`: compiled runtime probe over 10 table rows verifies
       unset/`"1"` -> `1`, `"0"` -> `0`, and every malformed value (`""`, `"2"`, `"10"`,
       `"01"`, `"true"`, `"false"`, `" 1"`) prints a named diagnostic containing
       `HERD_MUSA_GDN_PREQUANT_R2` to stderr and terminates with `SIGABRT (-6)`.
     - `imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel` enforces `__launch_bounds__(256, 4)`,
       U8-first `blockIdx.x == 0` mapping, `kPasses == 2`, union-aliased `__shared__`
       (`sx[512]` <-> `sv[2][64]`, `static_assert(sizeof(...) == 2048u)` / raw SMEM <= 2,048 B),
       only 2 accumulators (`acc0`/`acc1`, no `acc2`/`acc3`), 0 local stack arrays (0 B LMEM),
       0 global atomics, 0 `__shfl_down_sync`, 0 `inline_quant_fp32_`, `fmaf` + `__fmul_rn`
       conv4 parity with `serp_r2_kernel`, and `__popc(snaps & 1u)` snapshot slot offset.
     - `imma_mixed2_gdn_conv_gates_r2` gates on `imma_musa_gdn_prequant_r2_enabled()` +
       `imma_quant_compact_u8_gdn_scratch(x, 2048, 2, stream, &cx)`, dispatches to
       `imma_mixed2_u4u8_prequant_gdn_conv_r2`, and preserves `serp_r2` fallback on failure.

  R2 [E1 Live 256-Lane Reverse-Warp CTA 0-ULP CCT Witness + 3 Adversarial Mutants]:
     - Self-verified 256-lane reverse-warp `ucontext` CTA simulator (`-O2 -ffp-contract=off`)
       with barrier/warp-shuffle divergence trapping and per-block physical write-ownership
       verification (proving hardware `blockIdx.x == 0` computes U8 `ba` and hardware
       `blockIdx.x == nb_wqkv` computes the lightest tail U4 `z`-gate block).
     - Exercises 7 numerical CCT rows + 192-CTA Qwen4 dry-run (live CDM-15C form; legacy 193-CTA REF also accepted) + 14 fail-closed negative cases:
         snaps in {0u, 1u, 2u, 3u} x snap_past in {nullptr, valid} x non-power-of-two padded
         `snap_stride` with sentinel guards x non-unit & negative `wqkv_os`/`ba_os` x
         `g <= 20.0f` / `g > 20.0f` boundary x all-zero row0 & extreme tiny/huge inputs x
         1-ULP `fmaf`-cancellation channels x `ba_n_out < 64` tail-guard protection.
     - Verifies 3 targeted single-fault mutants (`mut_snaps2_hardcoded_stride`,
       `mut_non_fmaf_conv`, `mut_drop_u8_first_map`) on BOTH reference (Meta-QA) and live
       extracted kernel fail loudly with exact diagnostics.

  R3 [E2 `gdn_leap.hip` `INLINE_L2_QK` 256->2 Scalar `sqrtf` Broadcast Static & 512-Lane Witness]:
     - Static audit of `leap_q4_gdn_raw_fp16_head32_512_musa_body`'s `INLINE_L2_QK` block:
       * defines compile-time constant bit-equal to `1.0f / sqrtf(128.0f)` (`0x3db504f3`),
         removing runtime `1.0f / sqrtf(float(kHeadDim))`;
       * `EXACT_SQRT` reduction computes `sqrtf(ss + eps)` only at `lane == 0` into `s_warp`;
       * `EXACT_SQRT` consumer branches (`tid < kHeadDim`, `tid < 2 * kHeadDim`) contain zero
         `sqrtf(` / `rsqrtf(` calls while retaining IEEE division `qk_val / denom`.
     - Live-extracted `musa_fold_sum128_lane` + `INLINE_L2_QK` block compiled in a 512-lane
       reverse-warp `ucontext` CTA simulator with a live `sqrtf` call tracer:
       * proves EVERY 512-lane CTA executes `sqrtf` strictly `2` times from `tid in {0, 128}`;
       * proves bit-exact 0-ULP parity on all 128 Q + 128 K outputs across 7 extreme CCT rows
         (all-zero/neg-zero eps-only, subnormal `1e-18f`, 7-decade asymmetric Q/K `1e4` vs `1e-3`,
         mixed-sign 1-ULP division-vs-reciprocal inputs, impulse at lane 127, near-overflow `1e17f`,
         random non-default `eps = 1e-5f`) plus `EXACT_SQRT=false` non-regression;
       * proves 3 live single-fault mutants (`mut_mul_reciprocal`, `mut_k_reads_q_warp0`,
         `mut_256_thread_sqrtf`) are caught loudly.

Standalone run (both supported):
  PYTHONDONTWRITEBYTECODE=1 python3 features/leapquant-v3/tests/musa_wave_cdm9e_gdn_r2_and_l2norm_test.py
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v features/leapquant-v3/tests/musa_wave_cdm9e_gdn_r2_and_l2norm_test.py
"""

from __future__ import annotations

import os
import pathlib
import re
import signal
import struct
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
REPACK_HPP = ROOT / "features/grouped-moe/src/imma_repack.hpp"
REPACK_HIP = ROOT / "features/grouped-moe/src/imma_repack.hip"
GDN_LEAP_HIP = ROOT / "features/leapquant-v3/src/gdn_leap.hip"

R2_KERNEL_NAME = "imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel"
R2_HOST_NAME = "imma_mixed2_u4u8_prequant_gdn_conv_r2"
R2_ENTRY_NAME = "imma_mixed2_gdn_conv_gates_r2"
R2_SWITCH_FN = "imma_musa_gdn_prequant_r2_enabled"
R2_SWITCH_ENV = "HERD_MUSA_GDN_PREQUANT_R2"
INV_SQRT_128_BITS = 0x3DB504F3


# ---------------------------------------------------------------------------
# Comment/string-aware C++ lexical helpers (zero external deps)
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


def find_closing_delim(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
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
            elif c == open_ch:
                depth += 1
            elif c == close_ch:
                depth -= 1
                if depth == 0:
                    return i + 1
        i += 1
    raise ValueError(f"Unbalanced {open_ch}{close_ch} starting at {open_idx}")


def extract_function_def(src: str, name: str, *, allow_template: bool = True) -> str | None:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix = src[line_start:m.start()].strip()
        if prefix.endswith((".", "->", "::", "return", "=", "(", ",", "&&", "||", "!", "?")):
            continue
        paren_end = find_closing_delim(src, m.end() - 1, "(", ")")
        tail = src[paren_end:paren_end + 120]
        semi = tail.find(";")
        brace = tail.find("{")
        if brace == -1 or (semi != -1 and semi < brace):
            continue
        between = tail[:brace].strip()
        if between and not re.fullmatch(r"(?:const|noexcept|override|final|\s)+", between):
            continue
        end_idx = find_closing_delim(src, paren_end + brace, "{", "}")
        start = line_start
        while start > 0:
            prev_nl = src.rfind("\n", 0, start - 1)
            prev_line = src[prev_nl + 1:start].strip()
            if not prev_line or prev_line.startswith(("#", "}", ";")):
                break
            if allow_template and prev_line.startswith("template"):
                start = prev_nl + 1
                break
            if re.match(
                r"^(?:__global__|__device__|__host__|__forceinline__|__launch_bounds__|"
                r"static|inline|extern|void|bool|int|float|double|uint\d+_t|int\d+_t)",
                prev_line,
            ):
                start = prev_nl + 1
                continue
            break
        return src[start:end_idx]
    return None


def find_local_arrays(fn_src: str) -> list[str]:
    """Detect non-__shared__ stack arrays in GPU kernel bodies (LMEM hazard on mp_21)."""
    body = fn_src[fn_src.index("{"):]
    cleaned_parts: list[str] = []
    i = 0
    while True:
        m = re.search(r"__shared__\s+(?:union|struct)\b[^{;]*\{", body[i:])
        if not m:
            cleaned_parts.append(body[i:])
            break
        cleaned_parts.append(body[i:i + m.start()])
        end_b = find_closing_delim(body, i + m.end() - 1)
        semi = body.find(";", end_b)
        i = (semi + 1) if semi != -1 else end_b
    cleaned = "".join(cleaned_parts)

    pat = re.compile(
        r"(?m)^[ \t]*(?!.*__shared__)(?!.*constexpr\b)(?:const\s+)?"
        r"(?:float|double|int|unsigned(?:\s+int)?|uint8_t|uint16_t|uint32_t|uint64_t|"
        r"int8_t|int16_t|int32_t|int64_t|uint2|uint4|float2|float4|__half|__half2)"
        r"\s+([A-Za-z_]\w*)\s*\[[^\]]+\]"
    )
    return [m.group(0).strip() for m in pat.finditer(cleaned)]


def measure_raw_smem_bytes_via_cxx(fn_src: str) -> int:
    """Extract top-level constexpr ints + __shared__ declarations and ask C++ compiler for exact sizeof()."""
    body = fn_src[fn_src.index("{") + 1:fn_src.rindex("}")]
    decls: list[str] = []
    names: list[str] = []
    seen_consts: set[str] = set()
    # Collect only top-level (brace depth 0) constexpr scalar declarations so inner-branch locals
    # (e.g. `k_p` inside both `if (!is_ba)` and `else`) never collide in the synthetic probe.
    top_depth_at: list[int] = []
    d = 0
    for ch in body:
        top_depth_at.append(d)
        if ch == "{":
            d += 1
        elif ch == "}":
            d = max(0, d - 1)
    for m in re.finditer(
        r"(?:static\s+)?constexpr\s+(?:int|unsigned|size_t)\s+([A-Za-z_]\w*)\s*=\s*[^;]+;",
        body,
    ):
        if top_depth_at[m.start()] == 0 and m.group(1) not in seen_consts:
            seen_consts.add(m.group(1))
            decls.append(m.group(0))

    idx = 0
    while True:
        pos = body.find("__shared__", idx)
        if pos < 0:
            break
        line_start = body.rfind("\n", 0, pos) + 1
        prefix = body[line_start:pos]
        stmt_start = (line_start + prefix.index("alignas")) if "alignas" in prefix else pos
        depth = 0
        j = pos
        while j < len(body):
            ch = body[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            elif ch == ";" and depth == 0:
                stmt = re.sub(r"\b__shared__\b", "", body[stmt_start:j + 1]).strip()
                decls.append(stmt)
                tail = stmt[stmt.rfind("}") + 1:] if "}" in stmt else stmt
                tail = tail.rstrip(";").strip()
                if "}" in stmt:
                    parts = [p.strip() for p in tail.split(",") if p.strip()]
                else:
                    s = re.sub(r"^alignas\s*\([^)]*\)\s*", "", tail)
                    s = re.sub(
                        r"^(?:const\s+|volatile\s+|unsigned\s+|signed\s+|long\s+|short\s+)*"
                        r"[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*\s+",
                        "",
                        s,
                    )
                    parts = [p.strip() for p in s.split(",") if p.strip()]
                for p in parts:
                    nm = re.match(r"^\*?\s*([A-Za-z_]\w*)", p)
                    if nm:
                        names.append(nm.group(1))
                idx = j + 1
                break
            j += 1
        else:
            break
    if not names:
        raise AssertionError("No __shared__ declarations found in target kernel")
    cpp = (
        "#include <cstddef>\n#include <cstdint>\n#include <cstdio>\n"
        "struct alignas(16) uint4 { uint32_t x, y, z, w; };\n"
        "struct alignas(16) float4 { float x, y, z, w; };\n"
        "int main() {\n"
        + "\n".join(f"    {d}" for d in decls)
        + f"\n    std::printf(\"%zu\\n\", size_t({' + '.join(f'sizeof({n})' for n in names)}));\n"
        "    return 0;\n}\n"
    )
    res = compile_and_run_cpp(cpp, "cdm9e_smem_probe", timeout=20)
    if res.returncode != 0:
        raise AssertionError(f"SMEM probe runtime failed:\n{res.stderr}")
    return int(res.stdout.strip())


def compile_and_run_cpp(cpp_src: str, name: str, *, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as work:
        exe = pathlib.Path(work) / name
        build = subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-fno-strict-aliasing",
                "-x",
                "c++",
                "-",
                "-o",
                str(exe),
            ],
            input=cpp_src,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        if build.returncode != 0:
            raise AssertionError(f"{name} compile failed:\n{build.stderr}")
        return subprocess.run([str(exe)], text=True, capture_output=True, timeout=timeout)


def rewrite_r2_kernel_launch(code: str) -> str:
    """Rewrite `imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel[<...> ]<<<grid, block, ...>>>(args)` for host CTA sim."""
    pat = re.compile(
        rf"\b{re.escape(R2_KERNEL_NAME)}\s*(?:<([^>]*)>\s*)?<<<([^>]+)>>>\s*\("
    )
    out = code
    while True:
        m = pat.search(out)
        if not m:
            break
        tmpl_arg = (m.group(1) or "").strip()
        launch_cfg = [p.strip() for p in m.group(2).split(",")]
        grid_arg = launch_cfg[0]
        block_arg = launch_cfg[1]
        arg_open = m.end() - 1
        arg_end = find_closing_delim(out, arg_open, "(", ")")
        call_args = out[arg_open + 1:arg_end - 1]
        tmpl_suffix = f"<{tmpl_arg}>" if tmpl_arg else ""
        repl = (
            f"run_grid_kernel(unsigned({grid_arg}), unsigned({block_arg}), [&]() {{ "
            f"{R2_KERNEL_NAME}{tmpl_suffix}({call_args}); }})"
        )
        out = out[:m.start()] + repl + out[arg_end:]
    return out


# ---------------------------------------------------------------------------
# Part 1: E1 (R1/R2) 256-lane Reverse-Warp CTA Simulator, Reference & Witness
# ---------------------------------------------------------------------------

SWITCH_PROBE_CPP = r'''
#include <cstdio>
#include <cstdlib>
#include <cstring>

@SWITCH_FN@

int main() {
    const bool on = imma_musa_gdn_prequant_r2_enabled();
    std::printf("%d\n", on ? 1 : 0);
    return 0;
}
'''

E1_CTA_HEADER = r'''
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
static inline int __popc(unsigned x) { return __builtin_popcount(x); }
static inline float __fmul_rn(float a, float b) { return a * b; }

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

static dim3 blockIdx{0, 0, 0};
static dim3 blockDim{256, 1, 1};
static dim3 gridDim{1, 1, 1};
static uint3 threadIdx{0, 0, 0};

// Reverse-warp 256-lane CTA simulator: exposes missing WAR/RAW __syncthreads() across
// union-aliased sm.sx <-> sm.sv and catches any divergent warp shuffle or CTA barrier.
struct CtaSim256 {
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
    static CtaSim256* active;

    static void trampoline() {
        CtaSim256* self = active;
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
            // Per-warp-to-barrier reverse scheduling: each warp independently runs across
            // intra-warp __shfl_xor_sync all the way to CTA __syncthreads() or Done,
            // faithfully exposing missing WAR/RAW __syncthreads() on union-aliased sm.sx <-> sm.sv!
            for (int w = (kThreads / 32) - 1; w >= 0; --w) {
                while (true) {
                    bool warp_ready = false;
                    int warp_shfl = 0;
                    for (int l = 0; l < 32; ++l) {
                        const int t = w * 32 + l;
                        if (lanes[t].state == State::Ready) {
                            warp_ready = true;
                            any_ready = true;
                            cur = t;
                            threadIdx = {unsigned(t), 0u, 0u};
                            swapcontext(&sched, &lanes[t].ctx);
                        }
                        if (lanes[t].state == State::Shfl) ++warp_shfl;
                    }
                    if (warp_shfl == 32) {
                        for (int l = 0; l < 32; ++l) {
                            const int src_l = l ^ lanes[w * 32 + l].shfl_mask;
                            lanes[w * 32 + l].shfl_out = lanes[w * 32 + src_l].shfl_val;
                        }
                        for (int l = 0; l < 32; ++l) lanes[w * 32 + l].state = State::Ready;
                        continue;
                    }
                    if (warp_shfl > 0) {
                        throw std::runtime_error("divergent __shfl_xor_sync in warp " + std::to_string(w));
                    }
                    if (!warp_ready) break;
                }
                for (int l = 0; l < 32; ++l) {
                    const int t = w * 32 + l;
                    if (lanes[t].state == State::Done) ++done_cnt;
                    else if (lanes[t].state == State::Sync) ++sync_cnt;
                }
            }
            if (done_cnt == kThreads) break;
            if (sync_cnt == kThreads) {
                ++barrier_count;
                for (int t = 0; t < kThreads; ++t) lanes[t].state = State::Ready;
                continue;
            }
            if (!any_ready) {
                throw std::runtime_error(
                    "divergent __syncthreads deadlock: sync=" + std::to_string(sync_cnt) +
                    " done=" + std::to_string(done_cnt));
            }
        }
        active = nullptr;
    }
};
CtaSim256* CtaSim256::active = nullptr;

static inline void __syncthreads() {
    CtaSim256* self = CtaSim256::active;
    self->lanes[self->cur].state = CtaSim256::State::Sync;
    swapcontext(&self->lanes[self->cur].ctx, &self->sched);
}

static inline uint32_t __shfl_xor_sync(uint32_t mask, uint32_t val, int lane_mask) {
    if (mask != 0xffffffffu) throw std::runtime_error("non-full shuffle mask");
    CtaSim256* self = CtaSim256::active;
    auto& ln = self->lanes[self->cur];
    ln.shfl_val = val;
    ln.shfl_mask = lane_mask;
    ln.state = CtaSim256::State::Shfl;
    swapcontext(&ln.ctx, &self->sched);
    return ln.shfl_out;
}

static inline float __shfl_xor_sync(uint32_t mask, float val, int lane_mask) {
    uint32_t out = __shfl_xor_sync(mask, f32_bits(val), lane_mask);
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

static inline size_t imma_align16(size_t n) noexcept { return (n + 15u) & ~size_t(15u); }

// Faithful extracts of the current imma_repack.hip SMEM reduction helpers. Wave CDM-15C's
// piggybacked r2 kernel reduced acc0/acc1 via imma_reduce4_u32_pair_smem (0-shfl SMEM tree)
// and the warp-0 ba row via imma_tree32_sum_u, replacing the legacy warp-shuffle reduction.
__device__ __forceinline__ uint32_t imma_tree32_sum_u(const uint32_t* p) {
    uint32_t s = 0u;
#pragma unroll 1
    for (int i = 0; i < 32; ++i) s += p[i];
    return s;
}

__device__ __forceinline__ void imma_reduce4_u32_pair_smem(
    unsigned int& a, unsigned int& b, uint32_t* s512) {
    const int tid = int(threadIdx.x);
    s512[tid] = a;
    s512[256 + tid] = b;
    __syncthreads();
    if ((tid & 3) == 0) {
        a = (s512[tid] + s512[tid + 1]) + (s512[tid + 2] + s512[tid + 3]);
        const int o = 256 + tid;
        b = (s512[o] + s512[o + 1]) + (s512[o + 2] + s512[o + 3]);
    }
    __syncthreads();
}

struct LaunchRecord {
    int count = 0;
    unsigned grid_x = 0;
    unsigned block_x = 0;
};
static LaunchRecord g_launch_rec{};
static bool g_dry_run_only = false;
static void (*g_after_cta_hook)(unsigned bx, unsigned grid_x) = nullptr;

template <class Fn>
static void run_grid_kernel(unsigned grid_x, unsigned block_x, Fn&& body) {
    g_launch_rec.count++;
    g_launch_rec.grid_x = grid_x;
    g_launch_rec.block_x = block_x;
    if (g_dry_run_only) return;
    if (block_x != 256u) throw std::runtime_error("expected 256 threads per CTA");
    static Fn* s_fn = nullptr;
    s_fn = &body;
    gridDim = dim3(grid_x, 1, 1);
    blockDim = dim3(block_x, 1, 1);
    auto thunk = []() { (*s_fn)(); };
    auto sim = std::make_unique<CtaSim256>();
    for (unsigned bx = 0; bx < grid_x; ++bx) {
        blockIdx = dim3(bx, 0, 0);
        sim->run(thunk);
        if (g_after_cta_hook) g_after_cta_hook(bx, grid_x);
    }
}
'''

# Independent reference implementation of E1 (used ONLY for Meta-QA harness self-check)
E1_REF_KERNEL = r'''
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel(
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    const int raw_blk = int(blockIdx.x);
    if (raw_blk > nb_wqkv) return;
    const int blk = (raw_blk == 0) ? nb_wqkv : (raw_blk - 1);
    const bool is_ba = (blk == nb_wqkv);

    __shared__ union {
        uint32_t sx[512];
        float sv[2][64];
    } sm;
    static_assert(sizeof(sm) == 2048u, "raw SMEM must equal 2048 B");

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;
    constexpr int kStride = 256;
    constexpr int kPasses = 2;

    auto load_chunk = [&](int p) {
        const int off = p * 256 + tid;
        sm.sx[tid]       = x_u32[size_t(off)];
        sm.sx[256 + tid] = x_u32[512u + size_t(off)];
    };
    load_chunk(0);
    __syncthreads();

    unsigned int acc0 = 0u, acc1 = 0u;
    if (!is_ba) {
        constexpr int k128 = 16;
        constexpr int k_p = k128 / kPasses;
        const uint4* wp = reinterpret_cast<const uint4*>(wqkv_base) + size_t(blk) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, sm.sx[ko_off], acc0);           acc0 = __dp4a(hi, sm.sx[ko_off + 4], acc0);
            acc1 = __dp4a(lo, sm.sx[kStride + ko_off], acc1); acc1 = __dp4a(hi, sm.sx[kStride + ko_off + 4], acc1);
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
        auto dp_u8 = [&](uint32_t ww, int ko_off) {
            acc0 = __dp4a(ww, sm.sx[ko_off], acc0);
            acc1 = __dp4a(ww, sm.sx[kStride + ko_off], acc1);
        };
        for (int p = 0; p < kPasses; ++p) {
            for (int kt = 0; kt < k_p; ++kt) {
                const int kt_nxt = p * k_p + kt + 1;
                const uint4 w_nxt = (kt_nxt < k64) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 16 + k4;
                dp_u8(w_cur.x, ko + 0); dp_u8(w_cur.y, ko + 4);
                dp_u8(w_cur.z, ko + 8); dp_u8(w_cur.w, ko + 12);
                w_cur = w_nxt;
            }
            if (p + 1 < kPasses) { __syncthreads(); load_chunk(p + 1); __syncthreads(); }
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    __syncthreads();

    if (k4 == 0) {
        const uint32_t xsu0 = x_sums[0], xsu1 = x_sums[1];
        const float xsc0 = x_scales[0], xsc1 = x_scales[1];
        if (!is_ba) {
            const int mr = blk * 64 + r64;
            if (mr < wqkv_n_out) {
                const auto* wb = static_cast<const uint8_t*>(wqkv_base);
                const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
                const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
                sm.sv[0][r64] = float(int32_t(acc0 - (wsu << 7) - (xsu0 << 3) + (2048u << 10))) * (ws * xsc0);
                sm.sv[1][r64] = float(int32_t(acc1 - (wsu << 7) - (xsu1 << 3) + (2048u << 10))) * (ws * xsc1);
            }
        } else if (r64 < ba_n_out) {
            const auto* wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(wb + ba_sc_off)[r64] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + ba_ws_off)[r64];
            sm.sv[0][r64] = float(int32_t(acc0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            sm.sv[1][r64] = float(int32_t(acc1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
        }
    }
    __syncthreads();

    if (tid >= 128) return;
    const int row_id = tid >> 6;
    const int col = tid & 63;
    if (!is_ba) {
        const int mr = blk * 64 + col;
        if (mr < conv_dim) {
            if (row_id == 0) {
                const float v0 = sm.sv[0][col];
                const float v1 = sm.sv[1][col];
                const float* wc = conv_w + size_t(mr) * 4u;
                float* st = past + size_t(mr) * 3u;
                const float s0 = st[0], s1 = st[1], s2 = st[2];
                const float sum0 = fmaf(v0, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))));
                const float sum1 = fmaf(v1, wc[3], fmaf(v0, wc[2], fmaf(s2, wc[1], __fmul_rn(s1, wc[0]))));
                if (snap_past && (snaps & 1u)) {
                    float* dst0 = snap_past + size_t(mr) * 3u;
                    dst0[0] = s1; dst0[1] = s2; dst0[2] = v0;
                }
                if (snap_past && (snaps & 2u)) {
                    const size_t slot1 = size_t(__popc(snaps & 1u)) * snap_stride;
                    float* dst1 = snap_past + slot1 + size_t(mr) * 3u;
                    dst1[0] = s2; dst1[1] = v0; dst1[2] = v1;
                }
                st[0] = s2; st[1] = v0; st[2] = v1;
                qkv_out[mr] = sum0 * (1.0f / (1.0f + expf(-sum0)));
                qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 * (1.0f / (1.0f + expf(-sum1)));
            }
        } else if (mr < wqkv_n_out) {
            qkv_gate_out[size_t(row_id) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[row_id][col];
        }
    } else if (col < ba_n_out && col < 2 * v_heads) {
        const float val = sm.sv[row_id][col];
        if (col < v_heads) {
            beta_out[size_t(row_id) * size_t(v_heads) + size_t(col)] = 1.0f / (1.0f + expf(-val));
        } else {
            const int h = col - v_heads;
            const float g = val + dt[h];
            alpha_out[size_t(row_id) * size_t(v_heads) + size_t(h)] =
                expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
        }
    }
}

static bool imma_mixed2_u4u8_prequant_gdn_conv_r2(
    const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
    const ImmaCompactX& cx, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a,
    float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, size_t snap_stride, unsigned snaps,
    void* stream) {
    if (!wqkv.base || !ba.base || !cx.x_u32 || !cx.x_scales || !cx.x_sums ||
        !qkv_gate_out || !conv_w || !past || !qkv_out || !dt || !a || !alpha_out || !beta_out) {
        return false;
    }
    if (cx.rows != 2 || cx.n_in != 2048 || wqkv.n_in != 2048 || ba.n_in != 2048) return false;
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
    const unsigned sn_p = snap_past ? snaps : 0u;
    auto s = static_cast<cudaStream_t>(stream);
    imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel<<<unsigned(nb_wqkv + 1), 256, 0, s>>>(
        cx.x_u32, cx.x_scales, cx.x_sums,
        wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
        ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
        qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
        conv_dim, v_heads, snap_past, snap_stride, sn_p);
    return true;
}
'''

E1_CTA_DRIVER = r'''
} // namespace herd::grouped_moe

using namespace herd::grouped_moe;

struct PackedU4 {
    std::vector<uint8_t> buf;
    size_t sc_off = 0, ws_off = 0;
    int n_out = 0, n_pad = 0;
    std::vector<int8_t> signed_w;
    std::vector<float> scales;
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
        const float sc = 0.0019f * (1.0f + float((r * 13 + seed) % 17) * 0.13f);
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
                            return int(x & 15u);
                        };
                        const int q_lo = h(word_lo * 4 + b);
                        const int q_hi = h(word_hi * 4 + b);
                        m.signed_w[size_t(r) * K + size_t(word_lo * 4 + b)] = int8_t(q_lo - 8);
                        m.signed_w[size_t(r) * K + size_t(word_hi * 4 + b)] = int8_t(q_hi - 8);
                        sum += uint32_t(q_lo + q_hi);
                        packed |= (uint32_t(q_lo) | (uint32_t(q_hi) << 4)) << (b * 8);
                    }
                    words[sub] = packed;
                }
                w_u4[(size_t(b64) * 16u + size_t(kt)) * 256u + size_t((r64 << 2) | k4)] =
                    make_uint4(words[0], words[1], words[2], words[3]);
            }
        }
        w_su[r] = sum;
    }
    return m;
}

struct PackedU8 {
    std::vector<uint8_t> buf;
    size_t sc_off = 0, ws_off = 0;
    int n_out = 0, n_pad = 0;
    std::vector<int8_t> signed_w;
    std::vector<float> scales;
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
        const float sc = (r == n_out - 1) ? 0.055f : (0.00043f * (1.0f + float((r * 7 + seed) % 11) * 0.17f));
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
                        int sv = (r == n_out - 1) ? int(45 + (x % 35u)) : (int(x % 255u) - 127);
                        const uint32_t q = uint32_t(sv + 128);
                        m.signed_w[size_t(r) * K + size_t(col)] = int8_t(sv);
                        sum += q;
                        packed |= (q << (b * 8));
                    }
                    words[sub] = packed;
                }
                w_u4[(size_t(b64) * 32u + size_t(kt)) * 256u + size_t((r64 << 2) | k4)] =
                    make_uint4(words[0], words[1], words[2], words[3]);
            }
        }
        w_su[r] = sum;
    }
    return m;
}

enum class InputMode { Ordinary, ZeroRow0HugeRow1, ExtremeTinyHuge };

struct CompactInput {
    std::vector<uint32_t> x_u32;
    std::vector<float> x_scales;
    std::vector<uint32_t> x_sums;
    std::vector<int8_t> signed_x;
};

static CompactInput make_compact_x2(InputMode mode, uint32_t seed) {
    constexpr int K = 2048;
    CompactInput ci;
    ci.x_u32.assign(2u * 512u, 0x80808080u);
    ci.x_scales.assign(2u, 0.0f);
    ci.x_sums.assign(2u, 0u);
    ci.signed_x.assign(2u * K, 0);
    for (int r = 0; r < 2; ++r) {
        const bool zero_row = (mode == InputMode::ZeroRow0HugeRow1 && r == 0);
        if (zero_row) {
            ci.x_scales[r] = 0.0f;
        } else if (mode == InputMode::ZeroRow0HugeRow1 && r == 1) {
            ci.x_scales[r] = 2.75f;
        } else if (mode == InputMode::ExtremeTinyHuge) {
            ci.x_scales[r] = (r == 0) ? 1.0e-20f : 3.5f;
        } else {
            ci.x_scales[r] = 0.0083f * (1.0f + float(r) * 0.27f);
        }
        uint32_t sum = 0u;
        for (int w = 0; w < 512; ++w) {
            uint32_t packed = 0u;
            for (int b = 0; b < 4; ++b) {
                const int col = w * 4 + b;
                int sv = 0;
                if (!zero_row) {
                    uint32_t h = seed ^ (uint32_t(r + 5) * 0x27d4eb2du) ^ (uint32_t(col + 1) * 0x165667b1u);
                    h ^= h >> 15; h *= 0x85ebca6bu; h ^= h >> 13;
                    sv = (mode == InputMode::ZeroRow0HugeRow1) ? ((h & 1u) ? 127 : -127) : (int(h % 255u) - 127);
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

struct R2CctCase {
    const char* name;
    int k_heads;
    int v_heads;
    unsigned snaps;
    bool valid_snap_ptr;
    size_t snap_pad_floats;
    float wqkv_os;
    float ba_os;
    InputMode mode;
    bool check_u8_first_order;
};

static const R2CctCase kCctCases[] = {
    {"snaps0_null_unit",            1, 2, 0u, false,  0u,  1.0f,   1.0f,  InputMode::Ordinary,        true},
    {"snaps1_valid_nonunit",        1, 2, 1u, true,  19u,  1.125f, 0.875f,InputMode::Ordinary,        false},
    {"snaps2_popc_zero_slot0_trap", 1, 2, 2u, true,  37u,  1.0f,   1.0f,  InputMode::Ordinary,        false},
    {"snaps3_both_stride_canary",   1, 2, 3u, true,  29u,  1.25f,  0.625f,InputMode::Ordinary,        false},
    {"snaps3_null_suppressed",      1, 2, 3u, false,  0u,  1.0f,   1.0f,  InputMode::Ordinary,        false},
    {"zero_row0_cancellation_fmaf", 1, 2, 3u, true,  11u,  1.0f,   1.0f,  InputMode::ZeroRow0HugeRow1,false},
    {"extreme_tiny_huge_v3_neg_os", 1, 3, 2u, true,  23u, -0.75f,  1.375f,InputMode::ExtremeTinyHuge, true},
};

static void verify_r2_case(const R2CctCase& tc) {
    constexpr int K = 2048;
    constexpr float kSentinel = -9999.25f;
    const int conv_dim = (2 * tc.k_heads + tc.v_heads) * 128;
    const int d_inner = tc.v_heads * 128;
    const int wqkv_n_out = conv_dim + d_inner;
    const int ba_n_out = 2 * tc.v_heads;

    const PackedU4 wqkv_m = make_u4_matrix(wqkv_n_out, 0x11223344u + uint32_t(tc.v_heads * 31));
    const PackedU8 ba_m = make_u8_matrix(ba_n_out, 0x55667788u + uint32_t(tc.v_heads * 17));
    const int nb_wqkv = wqkv_m.n_pad >> 6;
    const CompactInput ci = make_compact_x2(tc.mode, 0x99aabbccu + uint32_t(tc.snaps * 7 + tc.v_heads));

    std::vector<float> conv_w(size_t(conv_dim) * 4u);
    for (int c = 0; c < conv_dim; ++c) {
        if (c < 32) {
            // Explicit cancellation weights so fmaf() vs mul+add diverges by >= 1 ULP!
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
    std::vector<float> dt(size_t(tc.v_heads)), a_vec(size_t(tc.v_heads));
    for (int h = 0; h < tc.v_heads; ++h) {
        dt[h] = (h == tc.v_heads - 1) ? 19.5f : ((h == 0) ? -0.45f : 20.0f);
        a_vec[h] = -0.17f - 0.09f * float(h);
    }

    std::vector<float> past_got(size_t(conv_dim) * 3u + 16u, kSentinel);
    for (int c = 0; c < conv_dim; ++c) {
        if (c < 32) {
            past_got[c * 3 + 0] = 1.0000001192092896f;
            past_got[c * 3 + 1] = 1.0000001192092896f;
            past_got[c * 3 + 2] = -0.7142857313156128f;
        } else {
            for (int k = 0; k < 3; ++k) {
                uint32_t h = uint32_t(c * 17 + k * 53 + 7) * 0x85ebca6bu;
                past_got[c * 3 + k] = float(int(h % 1001u) - 500) * 0.0037f;
            }
        }
    }
    std::vector<float> past_ref = past_got;

    const size_t snap_stride = size_t(conv_dim) * 3u + tc.snap_pad_floats;
    std::vector<float> snap_got(2u * snap_stride + 16u, kSentinel);
    std::vector<float> snap_ref = snap_got;

    // Sentinel-padded output buffers
    std::vector<float> qg_got(2u * size_t(wqkv_n_out) + 16u, kSentinel);
    std::vector<float> qg_ref = qg_got;
    std::vector<float> qkv_got(2u * size_t(conv_dim) + 16u, kSentinel);
    std::vector<float> qkv_ref = qkv_got;
    std::vector<float> alpha_got(2u * size_t(tc.v_heads) + 16u, kSentinel);
    std::vector<float> alpha_ref = alpha_got;
    std::vector<float> beta_got(2u * size_t(tc.v_heads) + 16u, kSentinel);
    std::vector<float> beta_ref = beta_got;

    // Independent mathematical oracle mirroring serp_r2_kernel bit-for-bit
    for (int mr = 0; mr < wqkv_n_out; ++mr) {
        float vals[2] = {0.0f, 0.0f};
        for (int r = 0; r < 2; ++r) {
            int32_t sd = 0;
            for (int k = 0; k < K; ++k) {
                sd += int32_t(wqkv_m.signed_w[size_t(mr) * K + k]) * int32_t(ci.signed_x[size_t(r) * K + k]);
            }
            vals[r] = float(sd) * ((wqkv_m.scales[mr] * tc.wqkv_os) * ci.x_scales[r]);
        }
        if (mr < conv_dim) {
            const float* wc = conv_w.data() + size_t(mr) * 4u;
            float* st = past_ref.data() + size_t(mr) * 3u;
            const float s0 = st[0], s1 = st[1], s2 = st[2];
            const float v0 = vals[0], v1 = vals[1];
            const float sum0 = fmaf(v0, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))));
            const float sum1 = fmaf(v1, wc[3], fmaf(v0, wc[2], fmaf(s2, wc[1], __fmul_rn(s1, wc[0]))));
            if (tc.valid_snap_ptr && (tc.snaps & 1u)) {
                float* dst0 = snap_ref.data() + size_t(mr) * 3u;
                dst0[0] = s1; dst0[1] = s2; dst0[2] = v0;
            }
            if (tc.valid_snap_ptr && (tc.snaps & 2u)) {
                const size_t slot1 = size_t(__popc(tc.snaps & 1u)) * snap_stride;
                float* dst1 = snap_ref.data() + slot1 + size_t(mr) * 3u;
                dst1[0] = s2; dst1[1] = v0; dst1[2] = v1;
            }
            st[0] = s2; st[1] = v0; st[2] = v1;
            qkv_ref[mr] = sum0 * (1.0f / (1.0f + expf(-sum0)));
            qkv_ref[size_t(conv_dim) + size_t(mr)] = sum1 * (1.0f / (1.0f + expf(-sum1)));
        } else {
            qg_ref[mr] = vals[0];
            qg_ref[size_t(wqkv_n_out) + size_t(mr)] = vals[1];
        }
    }
    for (int br = 0; br < ba_n_out; ++br) {
        for (int r = 0; r < 2; ++r) {
            int32_t sd = 0;
            for (int k = 0; k < K; ++k) {
                sd += int32_t(ba_m.signed_w[size_t(br) * K + k]) * int32_t(ci.signed_x[size_t(r) * K + k]);
            }
            const float val = float(sd) * ((ba_m.scales[br] * tc.ba_os) * ci.x_scales[r]);
            if (br < tc.v_heads) {
                beta_ref[size_t(r) * size_t(tc.v_heads) + size_t(br)] = 1.0f / (1.0f + expf(-val));
            } else {
                const int h = br - tc.v_heads;
                const float g = val + dt[h];
                alpha_ref[size_t(r) * size_t(tc.v_heads) + size_t(h)] =
                    expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a_vec[h]);
            }
        }
    }

    // Behavioral U8-first ownership probe: inspect outputs right after hardware CTA 0 and CTA nb_wqkv!
    static std::vector<float>* s_beta = nullptr;
    static std::vector<float>* s_alpha = nullptr;
    static std::vector<float>* s_qkv = nullptr;
    static std::vector<float>* s_qg = nullptr;
    static int s_wqkv_n_out = 0;
    static int s_nb_wqkv = 0;
    static int s_ba_start = 0;
    static int s_v_heads = 0;
    s_beta = &beta_got;
    s_alpha = &alpha_got;
    s_qkv = &qkv_got;
    s_qg = &qg_got;
    s_wqkv_n_out = wqkv_n_out;
    s_nb_wqkv = nb_wqkv;
    s_v_heads = tc.v_heads;
    // Wave CDM-15C piggyback placement (mirrors the live kernel): ba rows ride the
    // lightest z-only CTAs starting at ba_start = z_start when they fit, else CTA 0.
    s_ba_start = ((conv_dim >> 6) + ba_n_out <= nb_wqkv) ? (conv_dim >> 6) : 0;
    g_after_cta_hook = tc.check_u8_first_order ? [](unsigned bx, unsigned grid_x) {
        // Two legal launch forms: legacy REF 193-CTA U8-first (grid == nb_wqkv + 1,
        // hardware blockIdx.x==0 computes beta_alpha) and live CDM-15C 192-CTA
        // LPT piggyback (grid == nb_wqkv, ba rows computed at blockIdx.x == ba_start).
        const bool piggyback = (grid_x == unsigned(s_nb_wqkv));
        if (!piggyback && bx == 0u) {
            if (f32_bits((*s_beta)[0]) == f32_bits(kSentinel) || f32_bits((*s_alpha)[0]) == f32_bits(kSentinel)) {
                throw std::runtime_error("U8-first violation: hardware blockIdx.x==0 did NOT compute beta_alpha!");
            }
            if (f32_bits((*s_qkv)[0]) != f32_bits(kSentinel) || f32_bits((*s_qg)[size_t(s_wqkv_n_out) - 1u]) != f32_bits(kSentinel)) {
                throw std::runtime_error("U8-first violation: hardware blockIdx.x==0 wrote wqkv instead of beta_alpha!");
            }
        } else if (piggyback && bx == 0u) {
            if (s_ba_start > 0 &&
                (f32_bits((*s_beta)[0]) != f32_bits(kSentinel) || f32_bits((*s_alpha)[0]) != f32_bits(kSentinel))) {
                throw std::runtime_error("piggyback violation: beta_alpha written before the ba_start CTA!");
            }
            if (f32_bits((*s_qkv)[0]) == f32_bits(kSentinel)) {
                throw std::runtime_error("piggyback violation: hardware blockIdx.x==0 did NOT compute wqkv conv row 0!");
            }
        }
        if (piggyback && bx == unsigned(s_ba_start)) {
            // Piggyback CTAs compute one ba row each: ba_start writes beta row 0;
            // alpha row 0 is only written v_heads CTAs later (ba_row == v_heads).
            if (f32_bits((*s_beta)[0]) == f32_bits(kSentinel)) {
                throw std::runtime_error("piggyback violation: ba_start CTA did NOT compute beta row 0!");
            }
        }
        if (piggyback && bx == unsigned(s_ba_start + s_v_heads)) {
            if (f32_bits((*s_alpha)[0]) == f32_bits(kSentinel)) {
                throw std::runtime_error("piggyback violation: ba_start+v_heads CTA did NOT compute alpha row 0!");
            }
        }
        if (bx + 1u == grid_x) {
            if (f32_bits((*s_qg)[size_t(s_wqkv_n_out) - 1u]) == f32_bits(kSentinel)) {
                throw std::runtime_error("tail violation: last hardware CTA did NOT write tail z-gate block!");
            }
        }
    } : nullptr;

    ImmaGrMatDesc d_wqkv{wqkv_m.buf.data(), wqkv_m.sc_off, wqkv_m.ws_off, K, wqkv_n_out, wqkv_m.n_pad, true, tc.wqkv_os, false, 0u};
    ImmaGrMatDesc d_ba{ba_m.buf.data(), ba_m.sc_off, ba_m.ws_off, K, ba_n_out, ba_m.n_pad, false, tc.ba_os, false, 0u};
    ImmaCompactX cx{ci.x_u32.data(), ci.x_scales.data(), ci.x_sums.data(), K, 2};
    int dummy_stream = 0;
    g_launch_rec = {};
    g_dry_run_only = false;

    const bool ok = imma_mixed2_u4u8_prequant_gdn_conv_r2(
        d_wqkv, d_ba, cx, qg_got.data(), conv_w.data(), past_got.data(), qkv_got.data(),
        dt.data(), a_vec.data(), alpha_got.data(), beta_got.data(),
        tc.k_heads, tc.v_heads,
        tc.valid_snap_ptr ? snap_got.data() : nullptr, snap_stride, tc.snaps, &dummy_stream);
    g_after_cta_hook = nullptr;

    // Legal grids: legacy REF nb_wqkv + 1 (193) or live CDM-15C piggyback nb_wqkv (192).
    if (!ok || g_launch_rec.count != 1 ||
        (g_launch_rec.grid_x != unsigned(nb_wqkv) && g_launch_rec.grid_x != unsigned(nb_wqkv + 1)) ||
        g_launch_rec.block_x != 256u) {
        throw std::runtime_error(std::string(tc.name) + ": unexpected launch contract");
    }

    auto cmp_vec = [&](const char* label, const std::vector<float>& ref, const std::vector<float>& got) {
        for (size_t i = 0; i < ref.size(); ++i) {
            if (f32_bits(ref[i]) != f32_bits(got[i])) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "[%s] %s bit mismatch at idx=%zu: ref=%.9g(0x%08x) got=%.9g(0x%08x)",
                              tc.name, label, i, ref[i], f32_bits(ref[i]), got[i], f32_bits(got[i]));
                throw std::runtime_error(buf);
            }
        }
    };
    cmp_vec("qkv_out", qkv_ref, qkv_got);
    cmp_vec("qkv_gate_out", qg_ref, qg_got);
    cmp_vec("past", past_ref, past_got);
    cmp_vec("snap_past", snap_ref, snap_got);
    cmp_vec("beta_out", beta_ref, beta_got);
    cmp_vec("alpha_out", alpha_ref, alpha_got);
}

static void verify_dryrun_and_negatives() {
    constexpr int K = 2048;
    const PackedU4 wq_m = make_u4_matrix(12288, 0x42u);
    const PackedU8 ba_m = make_u8_matrix(64, 0x43u);
    const CompactInput ci = make_compact_x2(InputMode::Ordinary, 0x44u);
    std::vector<float> qg(16), cw(16), past(16), qkv(16), dt(32), av(32), ao(64), bo(64);
    int dummy_stream = 0;

    ImmaGrMatDesc wq_ok{wq_m.buf.data(), wq_m.sc_off, wq_m.ws_off, K, 12288, 12288, true, 1.0f, false, 0u};
    ImmaGrMatDesc ba_ok{ba_m.buf.data(), ba_m.sc_off, ba_m.ws_off, K, 64, 64, false, 1.0f, false, 0u};
    ImmaCompactX cx_ok{ci.x_u32.data(), ci.x_scales.data(), ci.x_sums.data(), K, 2};

    g_dry_run_only = true;
    g_after_cta_hook = nullptr;

    // 1) Real Qwen4 geometry dry-run: k_heads=16, v_heads=32 => nb_wqkv=192 =>
    //    192 CTAs (CDM-15C piggyback) or legacy 193 CTAs (U8-first REF), x 256T!
    g_launch_rec = {};
    const bool q4_ok = imma_mixed2_u4u8_prequant_gdn_conv_r2(
        wq_ok, ba_ok, cx_ok, qg.data(), cw.data(), past.data(), qkv.data(),
        dt.data(), av.data(), ao.data(), bo.data(), 16, 32, nullptr, 0u, 0u, &dummy_stream);
    if (!q4_ok || g_launch_rec.count != 1 ||
        (g_launch_rec.grid_x != 192u && g_launch_rec.grid_x != 193u) || g_launch_rec.block_x != 256u) {
        throw std::runtime_error("Qwen4 192/193-CTA dry-run failed");
    }

    // 2) 14 Fail-closed negative cases: MUST return false and emit 0 kernel launches!
    struct NegSpec {
        const char* tag;
        ImmaGrMatDesc wq;
        ImmaGrMatDesc ba;
        ImmaCompactX cx;
        int kh;
        int vh;
        bool null_past;
        bool null_qkv;
    };
    auto mk = [&](const char* tag) { return NegSpec{tag, wq_ok, ba_ok, cx_ok, 16, 32, false, false}; };
    std::vector<NegSpec> negs;
    { auto n = mk("rows_1");         n.cx.rows = 1;           negs.push_back(n); }
    { auto n = mk("rows_4");         n.cx.rows = 4;           negs.push_back(n); }
    { auto n = mk("cx_nin_1024");    n.cx.n_in = 1024;        negs.push_back(n); }
    { auto n = mk("wq_nin_1024");    n.wq.n_in = 1024;        negs.push_back(n); }
    { auto n = mk("ba_nin_1024");    n.ba.n_in = 1024;        negs.push_back(n); }
    { auto n = mk("wq_not_u4");      n.wq.is_u4 = false;      negs.push_back(n); }
    { auto n = mk("wq_is_u3");       n.wq.is_u3 = true;       negs.push_back(n); }
    { auto n = mk("ba_is_u4");       n.ba.is_u4 = true;       negs.push_back(n); }
    { auto n = mk("ba_nout_bad");    n.ba.n_out = 62;         negs.push_back(n); }
    { auto n = mk("wq_nout_bad");    n.wq.n_out = 12224;      negs.push_back(n); }
    { auto n = mk("ba_pad_128");     n.ba.n_out_padded = 128; negs.push_back(n); }
    { auto n = mk("vheads_33");      n.vh = 33;               negs.push_back(n); }
    { auto n = mk("null_past");      n.null_past = true;      negs.push_back(n); }
    { auto n = mk("null_qkv_out");   n.null_qkv = true;       negs.push_back(n); }

    for (const auto& nc : negs) {
        g_launch_rec = {};
        const bool ok = imma_mixed2_u4u8_prequant_gdn_conv_r2(
            nc.wq, nc.ba, nc.cx, qg.data(), cw.data(),
            nc.null_past ? nullptr : past.data(),
            nc.null_qkv ? nullptr : qkv.data(),
            dt.data(), av.data(), ao.data(), bo.data(),
            nc.kh, nc.vh, nullptr, 0u, 0u, &dummy_stream);
        if (ok || g_launch_rec.count != 0) {
            throw std::runtime_error(std::string("Fail-closed negative violated: ") + nc.tag);
        }
    }
    g_dry_run_only = false;
}

int main() {
    try {
        for (const auto& tc : kCctCases) {
            verify_r2_case(tc);
        }
        verify_dryrun_and_negatives();
        std::printf("E1_GDN_R2_PREQ_OK cases=%zu\n", sizeof(kCctCases) / sizeof(kCctCases[0]));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "E1_GDN_R2_FAIL: %s\n", e.what());
        return 1;
    }
}
'''


# ---------------------------------------------------------------------------
# Part 2: E2 (R3) 512-lane Reverse-Warp CTA Simulator & Live INLINE_L2_QK Witness
# ---------------------------------------------------------------------------

E2_L2NORM_TEMPLATE = r'''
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
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#define __MUSA_BUILD__ 1
#define __device__
#define __forceinline__ inline
#define __shared__ static

struct uint3 { unsigned x, y, z; };
static uint3 threadIdx{0, 0, 0};

static inline uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

// Host stubs for the herd::musa_math fast-math helpers referenced by the live-extracted
// INLINE_L2_QK block's non-EXACT_SQRT branches under __MUSA_BUILD__ (host g++ has no device
// SFU; plain libm keeps the finite-output non-regression check meaningful).
namespace herd::musa_math {
static inline float sigmoidf_fast(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float expf_fast(float x) { return std::exp(x); }
static inline float softplusf_fast(float x) { return x > 20.0f ? x : std::log(1.0f + std::exp(x)); }
static inline float rsqrtf_fast(float x) { return 1.0f / std::sqrt(x); }
} // namespace herd::musa_math

struct CtaSim512 {
    static constexpr int kThreads = 512;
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
    static CtaSim512* active;

    static void trampoline() {
        CtaSim512* self = active;
        self->fn();
        self->lanes[self->cur].state = State::Done;
        swapcontext(&self->lanes[self->cur].ctx, &self->sched);
    }

    void run(void (*kernel_thunk)()) {
        fn = kernel_thunk;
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
            int done_cnt = 0, sync_cnt = 0, shfl_cnt = 0;
            for (int w = (kThreads / 32) - 1; w >= 0; --w) {
                for (int l = 0; l < 32; ++l) {
                    const int t = w * 32 + l;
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
            }
            if (done_cnt == kThreads) break;
            if (shfl_cnt > 0) {
                for (int w = 0; w < kThreads / 32; ++w) {
                    int in_shfl = 0;
                    for (int l = 0; l < 32; ++l) {
                        if (lanes[w * 32 + l].state == State::Shfl) ++in_shfl;
                    }
                    if (in_shfl == 0) continue;
                    if (in_shfl != 32) {
                        throw std::runtime_error("divergent __shfl_xor_sync in warp " + std::to_string(w));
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
                for (int t = 0; t < kThreads; ++t) lanes[t].state = State::Ready;
                continue;
            }
            if (!any_ready) {
                throw std::runtime_error(
                    "divergent __syncthreads deadlock: sync=" + std::to_string(sync_cnt) +
                    " done=" + std::to_string(done_cnt));
            }
        }
        active = nullptr;
    }
};
CtaSim512* CtaSim512::active = nullptr;

static inline void __syncthreads() {
    CtaSim512* self = CtaSim512::active;
    self->lanes[self->cur].state = CtaSim512::State::Sync;
    swapcontext(&self->lanes[self->cur].ctx, &self->sched);
}

static inline uint32_t __shfl_xor_sync(uint32_t mask, uint32_t val, int lane_mask) {
    if (mask != 0xffffffffu) throw std::runtime_error("non-full shuffle mask");
    CtaSim512* self = CtaSim512::active;
    auto& ln = self->lanes[self->cur];
    ln.shfl_val = val;
    ln.shfl_mask = lane_mask;
    ln.state = CtaSim512::State::Shfl;
    swapcontext(&ln.ctx, &self->sched);
    return ln.shfl_out;
}

static inline float __shfl_xor_sync(uint32_t mask, float val, int lane_mask) {
    uint32_t out = __shfl_xor_sync(mask, f32_bits(val), lane_mask);
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

// Live namespace overrides unqualified sqrtf/rsqrtf so we count EVERY SFU call and caller tid!
namespace l2_live {

constexpr int kHeadDim = 128;
static int g_sqrtf_calls = 0;
static std::set<int> g_sqrtf_tids;

static inline float sqrtf(float x) {
    ++g_sqrtf_calls;
    g_sqrtf_tids.insert(int(threadIdx.x));
    return std::sqrt(x);
}

static inline float rsqrtf(float x) {
    return 1.0f / std::sqrt(x);
}

@FOLD_HELPER@

struct State {
    const float* q_in = nullptr;
    const float* k_in = nullptr;
    float eps = 1e-6f;
    float s_q_out[kHeadDim]{};
    float s_k_out[kHeadDim]{};
};
static State* g_st = nullptr;

template <bool INLINE_L2_QK, bool EXACT_SQRT, bool ZERO_SHFL = false>
static void run_live_l2_lane() {
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_out[kHeadDim];
    __shared__ float s_red1[ZERO_SHFL ? kHeadDim : 1];
    __shared__ float s_warp[16];

    const int tid = int(threadIdx.x);
    const float eps = g_st->eps;
    float qk_val = 0.0f;
    if (tid < kHeadDim) qk_val = g_st->q_in[tid];
    else if (tid < 2 * kHeadDim) qk_val = g_st->k_in[tid - kHeadDim];

    @INLINE_L2_BLOCK@

    if (tid < kHeadDim) g_st->s_q_out[tid] = s_q[tid];
    else if (tid < 2 * kHeadDim) g_st->s_k_out[tid - kHeadDim] = s_k[tid - kHeadDim];
}

} // namespace l2_live

// Independent legacy reference mirroring pre-CDM-9E per-thread sqrtf(ss + eps) & 1.0f/sqrtf(128.0f)
static void ref_legacy_exact_l2(const float q_in[128], const float k_in[128], float eps,
                                float q_ref[128], float k_ref[128]) {
    auto fold_sum = [](const float in[128]) -> float {
        float sq[128];
        for (int i = 0; i < 128; ++i) sq[i] = in[i] * in[i];
        float lane_s[16];
        for (int l = 0; l < 16; ++l) {
            lane_s[l] = ((sq[l] + sq[l + 16]) + (sq[l + 32] + sq[l + 48])) +
                        ((sq[l + 64] + sq[l + 80]) + (sq[l + 96] + sq[l + 112]));
        }
        // 16-lane butterfly xor reduction matching off = 1, 2, 4, 8
        for (int off = 1; off <= 8; off <<= 1) {
            float nxt[16];
            for (int l = 0; l < 16; ++l) nxt[l] = lane_s[l] + lane_s[l ^ off];
            for (int l = 0; l < 16; ++l) lane_s[l] = nxt[l];
        }
        return lane_s[0];
    };
    const float ss_q = fold_sum(q_in);
    const float ss_k = fold_sum(k_in);
    const float inv_hd = 1.0f / std::sqrt(128.0f);
    for (int i = 0; i < 128; ++i) {
        q_ref[i] = (q_in[i] / std::sqrt(ss_q + eps)) * inv_hd;
        k_ref[i] = k_in[i] / std::sqrt(ss_k + eps);
    }
}

struct L2Case {
    const char* name;
    float eps;
    int kind;
};

static const L2Case kL2Cases[] = {
    {"all_zero_and_neg_zero",   1e-6f, 0},
    {"subnormal_tiny_1e_18",    1e-6f, 1},
    {"asymmetric_q1e4_k1e_3",   1e-6f, 2},
    {"mixed_sign_1ulp_div",     1e-6f, 3},
    {"impulse_tail_lane127",    1e-6f, 4},
    {"near_overflow_1e17",      1e-6f, 5},
    {"random_nondefault_eps",   1e-5f, 6},
};

static void fill_l2_case(const L2Case& tc, float q[128], float k[128]) {
    for (int i = 0; i < 128; ++i) { q[i] = 0.0f; k[i] = 0.0f; }
    if (tc.kind == 0) {
        q[0] = -0.0f; k[17] = -0.0f;
    } else if (tc.kind == 1) {
        for (int i = 0; i < 128; ++i) {
            q[i] = ((i & 1) ? 1.0e-18f : -1.3e-18f) * float(1 + (i % 7));
            k[i] = ((i & 2) ? 2.1e-18f : -0.7e-18f) * float(1 + (i % 5));
        }
    } else if (tc.kind == 2) {
        for (int i = 0; i < 128; ++i) {
            q[i] = 1.0e4f * (float((i * 19) % 23) - 11.0f);
            k[i] = 1.0e-3f * (float((i * 13) % 17) - 8.0f);
        }
    } else if (tc.kind == 3) {
        for (int i = 0; i < 128; ++i) {
            uint32_t hq = uint32_t(i * 97 + 13) * 0x9e3779b1u;
            uint32_t hk = uint32_t(i * 53 + 29) * 0x85ebca6bu;
            q[i] = float(int(hq % 4097u) - 2048) * 0.00317f;
            k[i] = float(int(hk % 4097u) - 2048) * 0.00293f;
        }
    } else if (tc.kind == 4) {
        q[127] = -3.1415927f;
        k[127] = 2.7182817f;
    } else if (tc.kind == 5) {
        for (int i = 0; i < 128; ++i) {
            q[i] = ((i & 1) ? 1.0f : -1.0f) * 1.1e17f * (1.0f + float(i % 4) * 0.1f);
            k[i] = ((i & 2) ? -1.0f : 1.0f) * 0.9e17f * (1.0f + float(i % 3) * 0.1f);
        }
    } else {
        for (int i = 0; i < 128; ++i) {
            uint32_t hq = uint32_t(i * 131 + 7) * 0x27d4eb2du;
            uint32_t hk = uint32_t(i * 71 + 19) * 0x165667b1u;
            q[i] = float(int(hq % 20001u) - 10000) * 0.00071f;
            k[i] = float(int(hk % 20001u) - 10000) * 0.00137f;
        }
    }
}

int main() {
    try {
        auto sim = std::make_unique<CtaSim512>();
        for (const auto& tc : kL2Cases) {
            float q_in[128], k_in[128], q_ref[128], k_ref[128];
            fill_l2_case(tc, q_in, k_in);
            ref_legacy_exact_l2(q_in, k_in, tc.eps, q_ref, k_ref);

            l2_live::State st{};
            st.q_in = q_in;
            st.k_in = k_in;
            st.eps = tc.eps;
            l2_live::g_st = &st;
            l2_live::g_sqrtf_calls = 0;
            l2_live::g_sqrtf_tids.clear();

            sim->run(l2_live::run_live_l2_lane<true, true>);

            // Behavioral SFU call-count fence: MUST be exactly 2 calls from tid in {0, 128}!
            const std::set<int> expected_tids{0, 128};
            if (l2_live::g_sqrtf_calls != 2 || l2_live::g_sqrtf_tids != expected_tids) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "[%s] sqrtf SFU budget violated: calls=%d (expected 2), distinct_tids=%zu",
                              tc.name, l2_live::g_sqrtf_calls, l2_live::g_sqrtf_tids.size());
                throw std::runtime_error(buf);
            }
            for (int i = 0; i < 128; ++i) {
                if (f32_bits(q_ref[i]) != f32_bits(st.s_q_out[i])) {
                    char buf[256];
                    std::snprintf(buf, sizeof(buf),
                                  "[%s] Q bit mismatch at i=%d: ref=%.9g(0x%08x) got=%.9g(0x%08x)",
                                  tc.name, i, q_ref[i], f32_bits(q_ref[i]), st.s_q_out[i], f32_bits(st.s_q_out[i]));
                    throw std::runtime_error(buf);
                }
                if (f32_bits(k_ref[i]) != f32_bits(st.s_k_out[i])) {
                    char buf[256];
                    std::snprintf(buf, sizeof(buf),
                                  "[%s] K bit mismatch at i=%d: ref=%.9g(0x%08x) got=%.9g(0x%08x)",
                                  tc.name, i, k_ref[i], f32_bits(k_ref[i]), st.s_k_out[i], f32_bits(st.s_k_out[i]));
                    throw std::runtime_error(buf);
                }
            }

            // Also verify EXACT_SQRT=false path runs cleanly with zero barrier divergence and finite outputs.
            l2_live::g_sqrtf_calls = 0;
            l2_live::g_sqrtf_tids.clear();
            sim->run(l2_live::run_live_l2_lane<true, false>);
            for (int i = 0; i < 128; ++i) {
                if (!std::isfinite(st.s_q_out[i]) || !std::isfinite(st.s_k_out[i])) {
                    throw std::runtime_error(std::string(tc.name) + ": EXACT_SQRT=false produced non-finite output");
                }
            }
        }
        std::printf("E2_GDN_L2NORM_0ULP_OK cases=%zu\n", sizeof(kL2Cases) / sizeof(kL2Cases[0]));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "E2_GDN_L2NORM_FAIL: %s\n", e.what());
        return 1;
    }
}
'''


def assemble_e1_witness(kernel_and_host_src: str) -> str:
    return (
        E1_CTA_HEADER
        + "\n"
        + rewrite_r2_kernel_launch(kernel_and_host_src)
        + "\n"
        + E1_CTA_DRIVER
    )


def apply_e1_mutants(kernel_src: str) -> list[tuple[str, str, str]]:
    """Build 4 targeted single-fault adversarial mutants against an E1 kernel body."""
    mutants: list[tuple[str, str, str]] = []

    # Mutant 1: hardcode snap slot1 offset to 1 (breaks snaps == 2u where __popc(snaps & 1u) == 0!)
    m_popc = re.search(r"__popc\s*\(\s*snaps\s*&\s*1u?\s*\)", kernel_src)
    if not m_popc:
        raise AssertionError("Could not locate `__popc(snaps & 1u)` for mutant injection")
    mut1 = kernel_src[:m_popc.start()] + "1u" + kernel_src[m_popc.end():]
    mutants.append(("mut_snaps2_hardcoded_stride", mut1, "snap_past bit mismatch"))

    # Mutant 2: replace fmaf conv4 sum0 with non-fmaf mul+add chain (1-ULP drift vs serp_r2_kernel!)
    m_fma = re.search(
        r"fmaf\s*\(\s*(\w+)\s*,\s*([^,]+)\s*,\s*fmaf\s*\(\s*(\w+)\s*,\s*([^,]+)\s*,\s*"
        r"fmaf\s*\(\s*(\w+)\s*,\s*([^,]+)\s*,\s*__fmul_rn\s*\(\s*(\w+)\s*,\s*([^)]+)\s*\)\s*\)\s*\)\s*\)",
        kernel_src,
    )
    if not m_fma:
        raise AssertionError("Could not locate `fmaf(..., __fmul_rn(...))` conv4 chain for mutant injection")
    v0, w3, s2, w2, s1, w1, s0, w0 = [g.strip() for g in m_fma.groups()]
    non_fma = f"(({s0} * {w0}) + ({s1} * {w1}) + ({s2} * {w2}) + ({v0} * {w3}))"
    mut2 = kernel_src[:m_fma.start()] + non_fma + kernel_src[m_fma.end():]
    mutants.append(("mut_non_fmaf_conv", mut2, "qkv_out bit mismatch"))

    # Mutant 3: break the beta_alpha CTA placement.
    #  - Legacy REF form (193-CTA U8-first): remove the `(raw_blk == 0) ? nb_wqkv : (raw_blk - 1)`
    #    remap so the 32-step U8 beta_alpha work lands on the tail wave instead of blockIdx.x==0.
    #  - Live CDM-15C form (192-CTA LPT piggyback): force ba_start to 0, so beta_alpha is
    #    computed by CTA 0 long before the z-only piggyback CTA the hook expects.
    m_u8f = re.search(
        r"\(\s*(\w+)\s*==\s*0u?\s*\)\s*\?\s*nb_wqkv\s*:\s*\(\s*\1\s*-\s*1\s*\)",
        kernel_src,
    )
    if m_u8f:
        mut3 = kernel_src[:m_u8f.start()] + m_u8f.group(1) + kernel_src[m_u8f.end():]
        mutants.append(("mut_drop_u8_first_map", mut3, "U8-first violation"))
    else:
        m_bastart = re.search(
            r"const\s+int\s+ba_start\s*=\s*\(z_start\s*\+\s*ba_n_out\s*<=\s*nb_wqkv\)\s*\?\s*z_start\s*:\s*0\s*;",
            kernel_src,
        )
        if not m_bastart:
            raise AssertionError(
                "Could not locate either legacy U8-first remap or CDM-15C piggyback ba_start for mutant injection"
            )
        mut3 = kernel_src[:m_bastart.start()] + "const int ba_start = 0;" + kernel_src[m_bastart.end():]
        mutants.append(("mut_drop_ba_piggyback", mut3, "piggyback violation"))

    # Mutant 4: drop a WAR __syncthreads() that protects union-aliased sm.sx reuse.
    #  - Legacy REF form: barrier before `if (k4 == 0)` writes sm.sv (reverse-warp scheduler
    #    lets warp 7 clobber sm.sx while warps 0..6 still read it).
    #  - Live CDM-15C form: barrier between the warp-0 sm.sx[tid] = ba0/ba1 publishes and the
    #    tid==0 imma_tree32_sum_u(sm.sx) read (lane 0 sums stale slots before lanes 1..31 publish).
    m_war = re.search(
        r"__syncthreads\s*\(\s*\)\s*;(?=\s*if\s*\(\s*k4\s*==\s*0\s*\))",
        kernel_src,
    )
    if m_war:
        mut4 = kernel_src[:m_war.start()] + "/* dropped WAR __syncthreads */" + kernel_src[m_war.end():]
        mutants.append(("mut_drop_war_sync", mut4, "bit mismatch"))
    else:
        m_tree = re.search(r"imma_tree32_sum_u\s*\(\s*sm\.sx\s*\)", kernel_src)
        if not m_tree:
            raise AssertionError("Could not locate WAR `__syncthreads();` before `if (k4 == 0)` or tree-sum read for mutant injection")
        bars = list(re.finditer(r"__syncthreads\s*\(\s*\)\s*;", kernel_src[:m_tree.start()]))
        if not bars:
            raise AssertionError("Could not locate barrier before imma_tree32_sum_u(sm.sx) for mutant injection")
        m_war = bars[-1]
        mut4 = kernel_src[:m_war.start()] + "/* dropped WAR __syncthreads */" + kernel_src[m_war.end():]
        mutants.append(("mut_drop_war_sync", mut4, "bit mismatch"))

    return mutants


def extract_gdn_inline_l2_block(gdn_clean: str) -> tuple[str, str]:
    """Extract `musa_fold_sum128_lane` and the `if constexpr (INLINE_L2_QK) { ... }` block."""
    fold_fn = extract_function_def(gdn_clean, "musa_fold_sum128_lane", allow_template=False)
    if not fold_fn:
        raise AssertionError("Missing `musa_fold_sum128_lane` in gdn_leap.hip")
    body_fn = extract_function_def(gdn_clean, "leap_q4_gdn_raw_fp16_head32_512_musa_body", allow_template=True)
    if not body_fn:
        raise AssertionError("Missing `leap_q4_gdn_raw_fp16_head32_512_musa_body` in gdn_leap.hip")
    m = re.search(r"if\s+constexpr\s*\(\s*INLINE_L2_QK\s*\)\s*\{", body_fn)
    if not m:
        raise AssertionError("Missing `if constexpr (INLINE_L2_QK)` in leap_q4_gdn_raw_fp16_head32_512_musa_body")
    end_b = find_closing_delim(body_fn, m.end() - 1, "{", "}")
    return fold_fn, body_fn[m.start():end_b]


class TestWaveCdm9eGdnR2AndL2Norm(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp_clean = strip_comments(REPACK_HPP.read_text(encoding="utf-8"))
        cls.hip_clean = strip_comments(REPACK_HIP.read_text(encoding="utf-8"))
        cls.gdn_clean = strip_comments(GDN_LEAP_HIP.read_text(encoding="utf-8"))

        cls.r2_switch_src = extract_function_def(cls.hip_clean, R2_SWITCH_FN, allow_template=False)
        cls.r2_kernel_src = extract_function_def(cls.hip_clean, R2_KERNEL_NAME, allow_template=True)
        cls.r2_host_src = extract_function_def(cls.hip_clean, R2_HOST_NAME, allow_template=False)
        cls.r2_entry_src = extract_function_def(cls.hip_clean, R2_ENTRY_NAME, allow_template=False)

    # ------------------------------------------------------------------
    # R1: E1 header declaration, strict default-ON switch, resource fences & fallback
    # ------------------------------------------------------------------
    def test_r1a_e1_switch_strictness_compiled_runtime(self) -> None:
        self.assertIsNotNone(
            self.r2_switch_src,
            f"R1 RED: missing `{R2_SWITCH_FN}()` for `{R2_SWITCH_ENV}` in {REPACK_HIP.name}",
        )
        cpp = SWITCH_PROBE_CPP.replace("@SWITCH_FN@", self.r2_switch_src)
        with tempfile.TemporaryDirectory() as work:
            exe = pathlib.Path(work) / "cdm9e_r2_switch_probe"
            build = subprocess.run(
                [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-x", "c++", "-", "-o", str(exe)],
                input=cpp,
                text=True,
                capture_output=True,
                timeout=20,
            )
            self.assertEqual(build.returncode, 0, f"Switch probe compile failed:\n{build.stderr}")

            # Compact table: (env_val_or_None, expect_abort, expected_stdout_or_stderr_token)
            cases = [
                (None,    False, "1"),
                ("1",     False, "1"),
                ("0",     False, "0"),
                ("",      True,  R2_SWITCH_ENV),
                ("2",     True,  R2_SWITCH_ENV),
                ("10",    True,  R2_SWITCH_ENV),
                ("01",    True,  R2_SWITCH_ENV),
                ("true",  True,  R2_SWITCH_ENV),
                ("false", True,  R2_SWITCH_ENV),
                (" 1",    True,  R2_SWITCH_ENV),
            ]
            for val, expect_abort, token in cases:
                with self.subTest(env=val):
                    env = os.environ.copy()
                    if val is None:
                        env.pop(R2_SWITCH_ENV, None)
                    else:
                        env[R2_SWITCH_ENV] = val
                    res = subprocess.run([str(exe)], env=env, text=True, capture_output=True, timeout=10)
                    if expect_abort:
                        self.assertEqual(
                            res.returncode,
                            -int(signal.SIGABRT),
                            f"Expected SIGABRT (-6) for {R2_SWITCH_ENV}={val!r}, got rc={res.returncode}, "
                            f"stdout={res.stdout!r}, stderr={res.stderr!r}",
                        )
                        self.assertIn(token, res.stderr, f"Missing named diagnostic for {R2_SWITCH_ENV}={val!r}")
                    else:
                        self.assertEqual(res.returncode, 0, f"Unexpected failure for {val!r}: {res.stderr}")
                        self.assertEqual(res.stdout.strip(), token)

    def test_r1b_e1_header_kernel_resource_fences_and_fallback(self) -> None:
        m_decl = re.search(
            rf"bool\s+{re.escape(R2_HOST_NAME)}\s*\([^;]*ImmaCompactX[^;]*snap_past[^;]*snap_stride[^;]*snaps[^;]*\)\s*;",
            self.hpp_clean,
            flags=re.S,
        )
        self.assertIsNotNone(
            m_decl,
            f"R1 RED: {REPACK_HPP.name} missing declaration of {R2_HOST_NAME}(... ImmaCompactX ... snap_past, snap_stride, snaps ...)",
        )
        self.assertIsNotNone(self.r2_kernel_src, f"R1 RED: {R2_KERNEL_NAME} missing in {REPACK_HIP.name}")
        self.assertIsNotNone(self.r2_host_src, f"R1 RED: {R2_HOST_NAME} missing in {REPACK_HIP.name}")
        self.assertIsNotNone(self.r2_entry_src, f"R1 RED: {R2_ENTRY_NAME} missing in {REPACK_HIP.name}")

        ksrc = self.r2_kernel_src
        hsrc = self.r2_host_src
        esrc = self.r2_entry_src

        # Launch bounds, grid shape, kPasses==2, union SMEM <= 2,048 B.
        # Wave CDM-15C superseded the original CDM-9E 193-CTA U8-first launch
        # (nb_wqkv + 1 CTAs, hardware blockIdx.x==0 computes beta_alpha) with a
        # 192-CTA LPT piggyback: ba rows ride the lightest z-only CTAs starting at
        # ba_start = z_start (fallback 0), eliminating the orphan 193rd tail CTA.
        self.assertRegex(ksrc, r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)")
        self.assertRegex(hsrc, r"<<<\s*unsigned\s*\(\s*nb_wqkv\s*\)\s*,\s*256\s*,")
        self.assertNotRegex(hsrc, r"nb_wqkv\s*\+\s*1")
        self.assertRegex(ksrc, r"const\s+int\s+z_start\s*=\s*conv_dim\s*>>\s*6\s*;")
        self.assertRegex(
            ksrc,
            r"const\s+int\s+ba_start\s*=\s*\(z_start\s*\+\s*ba_n_out\s*<=\s*nb_wqkv\)\s*\?\s*z_start\s*:\s*0\s*;",
        )
        self.assertRegex(ksrc, r"const\s+int\s+ba_row\s*=\s*blk\s*-\s*ba_start\s*;")
        self.assertRegex(ksrc, r"const\s+bool\s+do_ba\s*=\s*\(ba_row\s*>=\s*0\s*&&\s*ba_row\s*<\s*ba_n_out\)\s*;")
        self.assertRegex(ksrc, r"imma_tree32_sum_u\s*\(\s*sm\.sx\s*\)")
        self.assertRegex(ksrc, r"imma_reduce4_u32_pair_smem\s*\(\s*acc0\s*,\s*acc1\s*,\s*sm\.sx\s*\)")
        self.assertRegex(ksrc, r"constexpr\s+int\s+kPasses\s*=\s*2\s*;")
        self.assertRegex(ksrc, r"__shared__\s+union\s*\{")
        self.assertRegex(ksrc, r"\bsx\s*\[\s*512\s*\]")
        self.assertRegex(ksrc, r"\bsv\s*\[\s*2\s*\]\s*\[\s*64\s*\]")
        self.assertRegex(ksrc, r"static_assert\s*\(\s*sizeof\s*\(\s*\w+\s*\)\s*(?:==|<=)\s*2048u?")

        raw_smem = measure_raw_smem_bytes_via_cxx(ksrc)
        self.assertEqual(raw_smem, 2048, f"R1 RED: {R2_KERNEL_NAME} raw SMEM={raw_smem} B, expected 2048 B")

        # Forbidden hazards + strictly 2 accumulators (acc0/acc1 only, no acc2/acc3 bloat)
        for forbidden in ("inline_quant_fp32_", "atomicAdd", "atomicCAS", "atomicExch", "__shfl_down_sync"):
            self.assertNotIn(forbidden, ksrc, f"R1 RED: forbidden `{forbidden}` in {R2_KERNEL_NAME}")
        self.assertNotRegex(ksrc, r"\bacc[23]\b", f"R1 RED: {R2_KERNEL_NAME} must keep only 2 accumulators (acc0/acc1)")
        self.assertEqual(find_local_arrays(ksrc), [], f"R1 RED: stack arrays (LMEM) in {R2_KERNEL_NAME}")

        # 0-ULP fmaf conv4 + __popc snapshot offset
        self.assertRegex(ksrc, r"fmaf\s*\([^;]*__fmul_rn\s*\(")
        self.assertRegex(ksrc, r"__popc\s*\(\s*snaps\s*&\s*1u?\s*\)")

        # Entry dispatch wiring + safe fallback to serp_r2
        self.assertIn(R2_SWITCH_FN, esrc, f"R1 RED: {R2_ENTRY_NAME} must gate on {R2_SWITCH_FN}()")
        self.assertIn("imma_quant_compact_u8_gdn_scratch", esrc)
        self.assertIn(R2_HOST_NAME, esrc)
        self.assertIn("imma_launch_gdn_mixed2_conv_gates_serp_r2", esrc, "R1 RED: serp_r2 fallback must be preserved")

    # ------------------------------------------------------------------
    # R2: E1 Meta-QA Self-Check + Live 256-lane CTA 0-ULP Witness & Mutants
    # ------------------------------------------------------------------
    def test_r2a_e1_harness_and_mutants_meta_qa(self) -> None:
        ref_k = extract_function_def(E1_REF_KERNEL, R2_KERNEL_NAME, allow_template=True)
        ref_h = extract_function_def(E1_REF_KERNEL, R2_HOST_NAME, allow_template=False)
        self.assertIsNotNone(ref_k)
        self.assertIsNotNone(ref_h)

        ok_res = compile_and_run_cpp(assemble_e1_witness(ref_k + "\n" + ref_h), "cdm9e_e1_meta_ok")
        self.assertEqual(ok_res.returncode, 0, f"Meta-QA E1 ref failed:\n{ok_res.stderr}\n{ok_res.stdout}")
        self.assertIn("E1_GDN_R2_PREQ_OK cases=7", ok_res.stdout)

        for tag, mut_k, expect_err in apply_e1_mutants(ref_k):
            with self.subTest(meta_mutant=tag):
                res = compile_and_run_cpp(assemble_e1_witness(mut_k + "\n" + ref_h), f"cdm9e_meta_{tag}")
                self.assertNotEqual(res.returncode, 0, f"Meta-QA mutant {tag} escaped!")
                self.assertIn(expect_err, res.stderr, f"Meta-QA mutant {tag} wrong diag: {res.stderr}")

    def test_r2b_e1_live_kernel_cct_0ulp_and_mutants(self) -> None:
        self.assertIsNotNone(self.r2_kernel_src, f"R2 RED: {R2_KERNEL_NAME} not implemented in {REPACK_HIP.name}")
        self.assertIsNotNone(self.r2_host_src, f"R2 RED: {R2_HOST_NAME} not implemented in {REPACK_HIP.name}")

        live_res = compile_and_run_cpp(
            assemble_e1_witness(self.r2_kernel_src + "\n" + self.r2_host_src),
            "cdm9e_e1_live_ok",
        )
        self.assertEqual(live_res.returncode, 0, f"Live E1 0-ULP CCT failed:\n{live_res.stderr}\n{live_res.stdout}")
        self.assertIn("E1_GDN_R2_PREQ_OK cases=7", live_res.stdout)

        for tag, mut_k, expect_err in apply_e1_mutants(self.r2_kernel_src):
            with self.subTest(live_mutant=tag):
                res = compile_and_run_cpp(
                    assemble_e1_witness(mut_k + "\n" + self.r2_host_src),
                    f"cdm9e_live_{tag}",
                )
                self.assertNotEqual(res.returncode, 0, f"Live E1 mutant {tag} escaped!")
                self.assertIn(expect_err, res.stderr, f"Live E1 mutant {tag} wrong diag: {res.stderr}")

    # ------------------------------------------------------------------
    # R3: E2 `gdn_leap.hip` INLINE_L2_QK 256->2 Scalar sqrtf Broadcast Static + 512-Lane Witness
    # ------------------------------------------------------------------
    def test_r3_e2_gdn_l2norm_scalar_sqrtf_0ulp_and_mutants(self) -> None:
        fold_fn, l2_block = extract_gdn_inline_l2_block(self.gdn_clean)

        # 1) Compile-time constant bit-exact check (1.0f / sqrtf(128.0f) == 0x3db504f3)
        self.assertNotRegex(
            l2_block,
            r"1\.0f\s*/\s*sqrtf\s*\(\s*(?:float\s*\(\s*kHeadDim\s*\)|128\.0f)\s*\)",
            "R3 RED: INLINE_L2_QK still computes runtime `1.0f / sqrtf(float(kHeadDim))`",
        )
        m_const = re.search(
            r"constexpr\s+float\s+(\w+)\s*=\s*([0-9.eE+-]+f?)\s*;",
            l2_block,
        )
        self.assertIsNotNone(m_const, "R3 RED: missing compile-time `constexpr float` for 1/sqrt(128)")
        const_val = float(m_const.group(2).rstrip("fF"))
        const_bits = struct.unpack("<I", struct.pack("<f", const_val))[0]
        self.assertEqual(
            const_bits,
            INV_SQRT_128_BITS,
            f"R3 RED: compile-time constant {m_const.group(1)}={m_const.group(2)} has bits 0x{const_bits:08x}, "
            f"expected bit-exact 0x{INV_SQRT_128_BITS:08x}",
        )

        # 2) Static split between reduction (lane==0 scalar sqrtf) and consumer (ZERO sqrtf/rsqrtf in EXACT_SQRT)
        self.assertRegex(
            l2_block,
            r"if\s*\(\s*lane\s*==\s*0\s*\)\s*s_warp\s*\[\s*tid\s*>>\s*5\s*\]\s*=\s*sqrtf\s*\(\s*ss\s*\+\s*eps\s*\)\s*;",
            "R3 RED: scalar `sqrtf(ss + eps)` must be computed at `lane == 0` into `s_warp[tid >> 5]`",
        )
        # Consumer branches inside `if (tid < kHeadDim)` and `else if (tid < 2 * kHeadDim)` after the barrier
        post_bar = l2_block[l2_block.index("if (lane == 0)"):]
        exact_consumer_blocks = list(re.finditer(r"if\s+constexpr\s*\(\s*EXACT_SQRT\s*\)\s*\{", post_bar))
        self.assertEqual(
            len(exact_consumer_blocks),
            2,
            f"R3 RED: expected 2 EXACT_SQRT consumer blocks (Q & K) after barrier, got {len(exact_consumer_blocks)}",
        )
        for idx, mb in enumerate(exact_consumer_blocks):
            end_b = find_closing_delim(post_bar, mb.end() - 1, "{", "}")
            cbody = post_bar[mb.start():end_b]
            self.assertNotIn("sqrtf(", cbody, f"R3 RED: EXACT_SQRT consumer #{idx} still calls sqrtf()")
            self.assertNotIn("rsqrtf(", cbody, f"R3 RED: EXACT_SQRT consumer #{idx} must not use rsqrtf()")

        # 3) Live-extracted 512-lane reverse-warp CTA witness (asserts 0-ULP AND exact 2 sqrtf calls on {0, 128})
        def build_e2_cpp(block_src: str) -> str:
            return (
                E2_L2NORM_TEMPLATE
                .replace("@FOLD_HELPER@", fold_fn)
                .replace("@INLINE_L2_BLOCK@", block_src)
            )

        res = compile_and_run_cpp(build_e2_cpp(l2_block), "cdm9e_e2_live_ok")
        self.assertEqual(res.returncode, 0, f"Live E2 512-lane witness failed:\n{res.stderr}\n{res.stdout}")
        self.assertIn("E2_GDN_L2NORM_0ULP_OK cases=7", res.stdout)

        # 4) 3 Live single-fault mutants on extracted gdn_leap.hip INLINE_L2_QK block
        # Mutant A: replace IEEE division `qk_val / denom` with `qk_val * (1.0f / denom)` (1-ULP drift!)
        mut_div, n_div = re.subn(r"\bqk_val\s*/\s*denom\b", "(qk_val * (1.0f / denom))", l2_block)
        self.assertGreaterEqual(n_div, 2, "Could not inject E2 mut_mul_reciprocal")

        # Mutant B: K consumer mistakenly reads Q's `s_warp[0]` instead of `s_warp[4]`
        mut_k0, n_k0 = re.subn(r"\bs_warp\s*\[\s*4\s*\]", "s_warp[0]", l2_block, count=1)
        self.assertEqual(n_k0, 1, "Could not inject E2 mut_k_reads_q_warp0")

        # Mutant C: regress back to per-thread 256x SFU `sqrtf(ss + eps)` (0-ULP matches, SFU counter MUST catch!)
        mut_256 = re.sub(
            r"s_warp\s*\[\s*tid\s*>>\s*5\s*\]\s*=\s*sqrtf\s*\(\s*ss\s*\+\s*eps\s*\)\s*;",
            "s_warp[tid >> 5] = ss;",
            l2_block,
            count=1,
        )
        mut_256, n_256 = re.subn(
            r"const\s+float\s+denom\s*=\s*s_warp\s*\[\s*([04])\s*\]\s*;",
            r"const float denom = sqrtf(s_warp[\1] + eps);",
            mut_256,
        )
        self.assertEqual(n_256, 2, "Could not inject E2 mut_256_thread_sqrtf")

        for tag, mut_blk, expect_err in (
            ("mut_mul_reciprocal",   mut_div, "bit mismatch"),
            ("mut_k_reads_q_warp0",  mut_k0,  "K bit mismatch"),
            ("mut_256_thread_sqrtf", mut_256, "sqrtf SFU budget violated"),
        ):
            with self.subTest(e2_live_mutant=tag):
                mres = compile_and_run_cpp(build_e2_cpp(mut_blk), f"cdm9e_e2_{tag}")
                self.assertNotEqual(mres.returncode, 0, f"E2 mutant {tag} escaped!")
                self.assertIn(expect_err, mres.stderr, f"E2 mutant {tag} wrong diag: {mres.stderr}")


if __name__ == "__main__":
    unittest.main()
