#!/usr/bin/env python3
"""Adversarial CCT + live 256-lane CTA + MMU-trapped + single-fault mutant suite for Wave CDM-9G-1."""

import ctypes
import hashlib
import json
import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest

SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "imma_repack.hip"
HDR = pathlib.Path(__file__).resolve().parents[1] / "src" / "imma_repack.hpp"
DISPATCH_FN = "imma_gr_fused_norm_down_and_up_gate_mean"
FUSE_KERNEL = "imma_gr_finish_up_128cta_rN_kernel"
PREP_KERNEL = "imma_gr_prep_norm_quant_kernel"
FALLBACK_LO_KERNEL = "imma_gr_finish_lo_quant_kernel"
FALLBACK_UP_KERNEL = "imma_gr_up_gate_mean_128cta_rN_kernel"
ENV_NAME = "HERD_MUSA_GR_FUSE_FINISH"

ORDERED_REQS = ("R1_ENV_DISPATCH", "R2_SMEM_RESOURCES", "R3_CTA256_0ULP_MMU", "R4_MUTANTS")

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_cdm9g_gr_fuse_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)


def extract_definition(text: str, name: str, include_template: bool = True) -> str:
    ret_tok = r"(?:__device__|__global__|__forceinline__|__launch_bounds__\s*\([^)]*\)|inline|bool|void|float|float4|size_t|uint32_t|int|struct)"
    pat = re.compile(
        rf"(?m)^(?:template\s*<[^\n]+>\s*\n)?(?:{ret_tok}\s+)*\b{re.escape(name)}\b\s*(?:\([^;]*\)\s*(?:noexcept\s*)?\{{|\{{)"
    )
    m = pat.search(text)
    if m is None:
        # Handle multi-line function signatures before `{`
        pat2 = re.compile(
            rf"(?ms)^(?:template\s*<[^\n]+>\s*\n)?(?:{ret_tok}\s+)+\b{re.escape(name)}\b\b"
        )
        m2 = pat2.search(text)
        if m2 is None:
            raise AssertionError(f"Missing definition: {name}")
        pos = m2.end()
        paren = 0
        brace_open = -1
        while pos < len(text):
            ch = text[pos]
            if ch == "(":
                paren += 1
            elif ch == ")":
                paren -= 1
            elif ch == "{" and paren == 0:
                brace_open = pos
                break
            elif ch == ";" and paren == 0:
                m2 = pat2.search(text, pos + 1)
                if m2 is None:
                    raise AssertionError(f"Missing body for definition: {name}")
                pos = m2.end() - 1
            pos += 1
        if brace_open < 0:
            raise AssertionError(f"Unmatched opening brace for: {name}")
        start_idx = m2.start()
        depth = 1
        end_idx = brace_open + 1
        while end_idx < len(text) and depth > 0:
            if text[end_idx] == "{":
                depth += 1
            elif text[end_idx] == "}":
                depth -= 1
            end_idx += 1
        if depth != 0:
            raise AssertionError(f"Unclosed definition: {name}")
        raw = text[start_idx:end_idx]
    else:
        brace_open = text.rfind("{", m.start(), m.end())
        depth = 1
        end_idx = brace_open + 1
        while end_idx < len(text) and depth > 0:
            if text[end_idx] == "{":
                depth += 1
            elif text[end_idx] == "}":
                depth -= 1
            end_idx += 1
        if depth != 0:
            raise AssertionError(f"Unclosed definition: {name}")
        raw = text[m.start():end_idx]
        if text[m.start():].lstrip().startswith("struct"):
            raw += ";"
    if not include_template and raw.lstrip().startswith("template"):
        lines = raw.splitlines()
        while lines and lines[0].lstrip().startswith("template"):
            lines.pop(0)
        raw = "\n".join(lines)
    return raw


def extract_shared_decls(kernel_src: str) -> str:
    decls = []
    pos = 0
    for m in re.finditer(r"__shared__\s+", kernel_src):
        if m.start() < pos:
            continue
        i = m.end()
        brace = 0
        while i < len(kernel_src):
            ch = kernel_src[i]
            if ch == "{":
                brace += 1
            elif ch == "}":
                brace -= 1
            elif ch == ";" and brace == 0:
                decls.append(kernel_src[m.end():i + 1])
                pos = i + 1
                break
            i += 1
    assert decls, "No __shared__ declarations found"
    return "\n".join(decls)


def extract_fuse_env_decl(dispatch_src: str) -> str:
    m = re.search(
        r"static\s+const\s+bool\s+gr_fuse_finish\s*=\s*\[\]\(\)[^{]*\{",
        dispatch_src,
    )
    assert m is not None, f"Missing gr_fuse_finish lambda in {DISPATCH_FN}"
    depth = 1
    i = m.end()
    while i < len(dispatch_src) and depth > 0:
        if dispatch_src[i] == "{":
            depth += 1
        elif dispatch_src[i] == "}":
            depth -= 1
        i += 1
    tail = dispatch_src[i:i + 16]
    end_semi = tail.find(";")
    assert end_semi >= 0, "Malformed gr_fuse_finish lambda"
    return dispatch_src[m.start():i + end_semi + 1]


def mutate_once(text: str, pattern: str, repl: str, desc: str) -> str:
    out, cnt = re.subn(pattern, repl, text, count=1, flags=re.MULTILINE | re.DOTALL)
    if cnt != 1:
        raise AssertionError(f"Mutant anchor '{desc}' matched {cnt} times (expected 1)")
    return out


def compile_cached_cpp(cpp_src: str, tag: str) -> pathlib.Path:
    digest = hashlib.sha256(cpp_src.encode("utf-8")).hexdigest()[:16]
    exe = BUILD_CACHE / f"{tag}_{digest}"
    if exe.exists():
        return exe
    cpp_path = BUILD_CACHE / f"{tag}_{digest}.cpp"
    tmp_exe = BUILD_CACHE / f".tmp_{tag}_{digest}_{os.getpid()}"
    cpp_path.write_text(cpp_src, encoding="utf-8")
    res = subprocess.run(
        [
            "g++",
            "-O2",
            "-std=c++17",
            "-fno-strict-aliasing",
            "-Wall",
            "-Wextra",
            "-Werror=return-type",
            str(cpp_path),
            "-o",
            str(tmp_exe),
        ],
        text=True,
        capture_output=True,
    )
    if res.returncode != 0:
        raise AssertionError(f"g++ compile failed for {tag}:\n{res.stderr}\n--- SOURCE ---\n{cpp_path}")
    tmp_exe.replace(exe)
    return exe


def rewrite_host_dispatch(dispatch_src: str) -> str:
    """Rewrite CUDA <<<...>>> launches inside extracted host launcher into tracked mock calls."""
    out = []
    i = 0
    pat = re.compile(r"\b(imma_gr_[A-Za-z0-9_]+)(?:\s*<([^>]+)>)?\s*<<<")
    while i < len(dispatch_src):
        m = pat.search(dispatch_src, i)
        if not m:
            out.append(dispatch_src[i:])
            break
        out.append(dispatch_src[i:m.start()])
        kname = m.group(1)
        targs = (m.group(2) or "").strip()
        # Find balanced >>>
        j = m.end()
        paren = 0
        chevron_end = -1
        while j < len(dispatch_src) - 2:
            c = dispatch_src[j]
            if c == "(":
                paren += 1
            elif c == ")":
                paren -= 1
            elif paren == 0 and dispatch_src[j:j + 3] == ">>>":
                chevron_end = j
                break
            j += 1
        if chevron_end < 0:
            raise AssertionError(f"Unclosed <<< for {kname}")
        cfg_str = dispatch_src[m.end():chevron_end]
        # Split top-level commas in cfg_str
        parts = []
        cur = []
        dp = 0
        for c in cfg_str:
            if c == "(":
                dp += 1
            elif c == ")":
                dp -= 1
            if c == "," and dp == 0:
                parts.append("".join(cur).strip())
                cur = []
            else:
                cur.append(c)
        if cur:
            parts.append("".join(cur).strip())
        grid_expr = parts[0]
        blk_expr = parts[1]
        # Expect '(' next
        rest = dispatch_src[chevron_end + 3:].lstrip()
        ws = len(dispatch_src[chevron_end + 3:]) - len(rest)
        assert dispatch_src[chevron_end + 3 + ws] == "(", f"Expected ( after >>> for {kname}"
        full_name = f"{kname}<{targs}>" if targs else kname
        targs_escaped = targs.replace('"', '\\"')
        out.append(f'(set_launch_meta("{kname}", "{targs_escaped}", dim3({grid_expr}), unsigned({blk_expr})), &{full_name})(')
        i = chevron_end + 3 + ws + 1
    return "".join(out)


def rewrite_kernels_for_tracked_cta(src_blob: str, union_finish_wmax_wsum: bool = False) -> str:
    """Instrument kernel SMEM declarations & helper pointer parameters to use TrackedArena."""
    s = re.sub(r"//[^\n]*", "", src_blob)
    s = re.sub(r"(?m)^\s*#pragma\s+unroll[^\n]*\n", "", s)
    # Generalize helper pointer params so TrackedPtr works identically to raw pointers without decay.
    s = re.sub(
        r"imma_block_max_256_shfl\(float v, float\* sw\)",
        "template <typename SwPtr>\n__device__ __forceinline__ float imma_block_max_256_shfl(float v, SwPtr sw)",
        s,
    )
    s = re.sub(
        r"__device__ __forceinline__ float template <typename SwPtr>\n__device__ __forceinline__ float",
        "template <typename SwPtr>\n__device__ __forceinline__ float",
        s,
    )
    s = re.sub(
        r"imma_block_sum_u_256_shfl\(uint32_t v, uint32_t\* sw\)",
        "template <typename SwPtr>\n__device__ __forceinline__ uint32_t imma_block_sum_u_256_shfl(uint32_t v, SwPtr sw)",
        s,
    )
    s = re.sub(
        r"__device__ __forceinline__ uint32_t template <typename SwPtr>\n__device__ __forceinline__ uint32_t",
        "template <typename SwPtr>\n__device__ __forceinline__ uint32_t",
        s,
    )
    # Wave X2 0-shfl helper template generalization for TrackedPtr/TrackedArray.
    for sig, repl in (
        (r"__device__ __forceinline__ float imma_tree32_max_f\(const float\* p\)",
         "template <typename Ptr>\n__device__ __forceinline__ float imma_tree32_max_f(Ptr p)"),
        (r"__device__ __forceinline__ float imma_tree32_sum_f\(const float\* p\)",
         "template <typename Ptr>\n__device__ __forceinline__ float imma_tree32_sum_f(Ptr p)"),
        (r"__device__ __forceinline__ uint32_t imma_tree32_sum_u\(const uint32_t\* p\)",
         "template <typename Ptr>\n__device__ __forceinline__ uint32_t imma_tree32_sum_u(Ptr p)"),
        (r"__device__ __forceinline__ float imma_block_max_256_smem\(float v, float\* s256, float\* sw8\)",
         "template <typename P1, typename P2>\n__device__ __forceinline__ float imma_block_max_256_smem(float v, P1 s256, P2 sw8)"),
        (r"__device__ __forceinline__ uint32_t imma_block_sum_u_256_smem\(uint32_t v, uint32_t\* s256, uint32_t\* sw8\)",
         "template <typename P1, typename P2>\n__device__ __forceinline__ uint32_t imma_block_sum_u_256_smem(uint32_t v, P1 s256, P2 sw8)"),
        (r"__device__ __forceinline__ void imma_reduce4_u32_smem\(unsigned int& v, uint32_t\* s256\)",
         "template <typename Ptr>\n__device__ __forceinline__ void imma_reduce4_u32_smem(unsigned int& v, Ptr s256)"),
        (r"__device__ __forceinline__ void imma_reduce4_u32_pair_smem\(\s*unsigned int& a, unsigned int& b, uint32_t\* s512\)",
         "template <typename Ptr>\n__device__ __forceinline__ void imma_reduce4_u32_pair_smem(unsigned int& a, unsigned int& b, Ptr s512)"),
    ):
        s = re.sub(sig, repl, s)
    s = s.replace("const uint32_t* xp, unsigned int& a", "auto xp, unsigned int& a")
    s = s.replace("const float* m4 = &buf.s_mix[", "auto m4 = &buf.s_mix[")

    # Replace __shared__ declarations inside the 4 kernels with static Tracked proxies bound to cta->arenas.
    s = re.sub(
        r"__shared__\s+float\s+s_wrms\[16\];",
        "static TrackedArray<float> s_wrms(&cta->a_wrms, 0, 16);",
        s,
    )
    s = re.sub(
        r"__shared__\s+union\s*\{\s*float\s+wmax\[8\];\s*uint32_t\s+wsum\[8\];\s*\}\s*rbuf;",
        "static TrackedUnion<float, uint32_t> rbuf(&cta->a_rbuf, 8);",
        s,
    )
    s = s.replace("rbuf.wmax", "rbuf.first").replace("rbuf.wsum", "rbuf.second")
    s = re.sub(
        r"__shared__\s+float\s+s_wm\[16\];",
        "static TrackedArray<float> s_wm(&cta->a_wm, 0, 16);",
        s,
    )
    s = re.sub(
        r"__shared__\s+union\s*\{\s*float\s+s_wmax\[8\];\s*uint32_t\s+s_wsum\[8\];\s*\}\s*rw;",
        "static TrackedUnion<float, uint32_t> rw(&cta->a_rw, 8);",
        s,
    )
    s = s.replace("rw.s_wmax", "rw.first").replace("rw.s_wsum", "rw.second")

    # Wave X33-E 0-shfl finish_lo: rw(s_f/s_u[256]), rsw(sw_f/sw_u[8]), s_b[256].
    s = re.sub(
        r"__shared__\s+union\s*\{\s*float\s+s_f\[256\];\s*uint32_t\s+s_u\[256\];\s*\}\s*rw;",
        "static TrackedUnion<float, uint32_t> rw(&cta->a_sred, 256);",
        s,
    )
    s = re.sub(
        r"__shared__\s+union\s*\{\s*float\s+sw_f\[8\];\s*uint32_t\s+sw_u\[8\];\s*\}\s*rsw;",
        "static TrackedUnion<float, uint32_t> rsw(&cta->a_rw, 8);",
        s,
    )
    s = re.sub(
        r"__shared__\s+uint8_t\s+s_b\[256\];",
        "static TrackedArray<uint32_t> s_b(&cta->a_sb, 0, 256);",
        s,
    )
    s = s.replace("rw.s_f", "rw.first").replace("rw.s_u", "rw.second")
    s = s.replace("rsw.sw_f", "rsw.first").replace("rsw.sw_u", "rsw.second")

    # Wave X2 0-shfl s_red union in prep (512) and finish_lo (256 + byte pack).
    s = re.sub(
        r"__shared__\s+union\s*\{\s*float\s+f\[512\];\s*uint32_t\s+u\[(?:256|512)\];\s*\}\s*s_red;",
        "static TrackedUnion<float, uint32_t> s_red(&cta->a_sred, 512);",
        s,
    )
    s = re.sub(
        r"__shared__\s+union\s*\{\s*float\s+f\[256\];\s*uint32_t\s+u\[256\];\s*alignas\(4\)\s+uint8_t\s+b\[256\];\s*\}\s*s_red;",
        "static TrackedUnion<float, uint32_t> s_red(&cta->a_sred, 256);",
        s,
    )
    s = s.replace("s_red.b[tid] = static_cast<uint8_t>(u & 0xFFu);", "s_red.second[tid] = (u & 0xFFu);")
    s = re.sub(
        r"reinterpret_cast<const uint32_t\*>\(s_red\.b\)\[tid >> 2\]",
        "(uint32_t(s_red.second[tid]) | (uint32_t(s_red.second[tid + 1]) << 8) | (uint32_t(s_red.second[tid + 2]) << 16) | (uint32_t(s_red.second[tid + 3]) << 24))",
        s,
    )
    s = s.replace("s_red.f", "s_red.first").replace("s_red.u", "s_red.second")

    def _repl_buf_union(m: re.Match) -> str:
        sred_expr = (m.group(1) or "").strip()
        if sred_expr == "512":
            return "static TrackedUnion<uint32_t, float> buf(&cta->a_buf, (R * 64 > 512) ? (R * 64) : 512);"
        return "static TrackedUnion<uint32_t, float> buf(&cta->a_buf, (R * 64 > ((R == 8) ? 512 : 256)) ? (R * 64) : ((R == 8) ? 512 : 256));"

    s = re.sub(
        r"__shared__\s+union\s*\{\s*uint32_t\s+s_lo\[R \* 64\];\s*float\s+s_mix\[R \* 64\];(?:\s*uint32_t\s+s_red\[([^\]]+)\];)?\s*\}\s*buf;",
        _repl_buf_union,
        s,
    )
    s = s.replace("buf.s_lo", "buf.first").replace("buf.s_mix", "buf.second").replace("buf.s_red", "buf.first")
    s = re.sub(
        r"__shared__\s+float\s+s_lo_sc\[R\];",
        "static TrackedArray<float> s_lo_sc(&cta->a_lo_sc, 0, R);",
        s,
    )
    s = re.sub(
        r"__shared__\s+uint32_t\s+s_lo_su\[R\];",
        "static TrackedArray<uint32_t> s_lo_su(&cta->a_lo_su, 0, R);",
        s,
    )

    if union_finish_wmax_wsum:
        # M7 mutant creates a union sharing one arena without inter-barrier!
        s = re.sub(
            r"__shared__\s+float\s+s_wmax\[8\];",
            "static TrackedArray<float> s_wmax(&cta->a_wmax, 0, 8);",
            s,
        )
        s = re.sub(
            r"__shared__\s+uint32_t\s+s_wsum\[8\];",
            "static TrackedArray<uint32_t> s_wsum(&cta->a_wmax, 0, 8);",
            s,
        )
    else:
        s = re.sub(
            r"__shared__\s+float\s+s_wmax\[8\];",
            "static TrackedArray<float> s_wmax(&cta->a_wmax, 0, 8);",
            s,
        )
        s = re.sub(
            r"__shared__\s+uint32_t\s+s_wsum\[8\];",
            "static TrackedArray<uint32_t> s_wsum(&cta->a_wsum, 0, 8);",
            s,
        )
    return s


COMMON_CUDA_TYPES_CPP = r'''
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <ucontext.h>
#include <unistd.h>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__ __restrict

using std::expf;
using std::fabsf;
using std::fmaf;
using std::fmaxf;
using std::max;
using std::min;

#define __expf(x) (std::exp(x))
#define rsqrtf(x) (1.0f / std::sqrt(x))
static inline int __float2int_rn(float x) { return int(std::nearbyint(x)); }

struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) uint2 { uint32_t x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
static inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }
static inline uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return {a, b, c, d}; }

using __half = uint16_t;
static inline float __half2float(__half v) {
    const uint32_t s = (uint32_t(v) & 0x8000u) << 16;
    const uint32_t e = (uint32_t(v) >> 10) & 0x1fu;
    const uint32_t m = uint32_t(v) & 0x03ffu;
    uint32_t out = 0;
    if (e == 0u) {
        if (m == 0u) {
            out = s;
        } else {
            uint32_t mm = m, ee = 127u - 14u;
            while ((mm & 0x0400u) == 0u) { mm <<= 1; --ee; }
            out = s | (ee << 23) | ((mm & 0x03ffu) << 13);
        }
    } else if (e == 31u) {
        out = s | 0x7f800000u | (m << 13);
    } else {
        out = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    for (int i = 0; i < 4; ++i) {
        c += ((a >> (i * 8)) & 0xFFu) * ((b >> (i * 8)) & 0xFFu);
    }
    return c;
}
'''


CTA_HARNESS_CPP = COMMON_CUDA_TYPES_CPP + r'''
struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
static dim3 blockIdx{0, 0, 0}, threadIdx{0, 0, 0};

static void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

constexpr int kThreads = 256;
constexpr int kWarpSize = 32;
constexpr int kWarps = kThreads / kWarpSize;

enum class Phase { ready, barrier, shuffle, done };
struct Lane {
    ucontext_t ctx{};
    alignas(std::max_align_t) char stack[32768];
    Phase phase = Phase::ready;
    uint32_t sent = 0, recv = 0;
    int key = 0;
};

struct TrackedArenaBase {
    static constexpr int kMaxWords = 1024;
    const char* label = "smem";
    int capacity = 0;
    std::array<uint32_t, kMaxWords> data{};
    std::array<bool, kMaxWords> init{};
    std::array<int, kMaxWords> w_epoch{};
    std::array<int, kMaxWords> w_tid{};
    std::array<int, kMaxWords> r_epoch{};
    std::array<std::array<uint64_t, 4>, kMaxWords> r_mask{};

    void reset(const char* lbl, int cap) {
        label = lbl;
        capacity = cap;
        for (int i = 0; i < cap; ++i) {
            data[i] = 0xDEADBEEFu;
            init[i] = false;
            w_epoch[i] = -1;
            w_tid[i] = -1;
            r_epoch[i] = -1;
            r_mask[i] = {0, 0, 0, 0};
        }
    }

    static bool has_other_reader(const std::array<uint64_t, 4>& mask, int tid) {
        const int word = tid >> 6;
        const uint64_t bit = uint64_t(1) << (tid & 63);
        for (int i = 0; i < 4; ++i) {
            const uint64_t m = (i == word) ? (mask[i] & ~bit) : mask[i];
            if (m != 0u) return true;
        }
        return false;
    }

    uint32_t raw_read(int idx, int tid, int epoch) {
        if (idx < 0 || idx >= capacity) {
            std::ostringstream os;
            os << "SMEM_OOB_READ(" << label << "[" << idx << "], cap=" << capacity << ")";
            throw std::runtime_error(os.str());
        }
        if (!init[idx]) {
            std::ostringstream os;
            os << "SMEM_UNINIT_READ(" << label << "[" << idx << "] at epoch=" << epoch << ", tid=" << tid << ")";
            throw std::runtime_error(os.str());
        }
        if (w_epoch[idx] == epoch && w_tid[idx] != tid) {
            std::ostringstream os;
            os << "SMEM_RAW_RACE(" << label << "[" << idx << "] epoch=" << epoch
               << " writer=" << w_tid[idx] << " reader=" << tid << ")";
            throw std::runtime_error(os.str());
        }
        if (r_epoch[idx] != epoch) {
            r_epoch[idx] = epoch;
            r_mask[idx] = {0, 0, 0, 0};
        }
        r_mask[idx][tid >> 6] |= (uint64_t(1) << (tid & 63));
        return data[idx];
    }

    void raw_write(int idx, uint32_t val, int tid, int epoch) {
        if (idx < 0 || idx >= capacity) {
            std::ostringstream os;
            os << "SMEM_OOB_WRITE(" << label << "[" << idx << "], cap=" << capacity << ")";
            throw std::runtime_error(os.str());
        }
        if (w_epoch[idx] == epoch && w_tid[idx] != tid) {
            std::ostringstream os;
            os << "SMEM_WAW_RACE(" << label << "[" << idx << "] epoch=" << epoch
               << " prev_writer=" << w_tid[idx] << " writer=" << tid << ")";
            throw std::runtime_error(os.str());
        }
        if (r_epoch[idx] == epoch && has_other_reader(r_mask[idx], tid)) {
            std::ostringstream os;
            os << "SMEM_WAR_RACE(" << label << "[" << idx << "] epoch=" << epoch
               << " writer=" << tid << " after same-epoch cross-thread read)";
            throw std::runtime_error(os.str());
        }
        data[idx] = val;
        init[idx] = true;
        w_epoch[idx] = epoch;
        w_tid[idx] = tid;
    }
};

struct CtaRuntime {
    std::array<Lane, kThreads> lanes;
    ucontext_t host{};
    std::function<void()> step;
    std::exception_ptr error;
    int epoch = 0;

    TrackedArenaBase a_wrms, a_rbuf, a_wm, a_rw, a_buf, a_lo_sc, a_lo_su, a_wmax, a_wsum, a_sred, a_sb;

    void reset_smem(int r_cap) {
        a_wrms.reset("s_wrms", 16);
        a_rbuf.reset("rbuf", 8);
        a_wm.reset("s_wm", 16);
        a_rw.reset("rw", 8);
        a_buf.reset("buf", (r_cap * 64 > 512) ? (r_cap * 64) : 512);
        a_lo_sc.reset("s_lo_sc", r_cap);
        a_lo_su.reset("s_lo_su", r_cap);
        a_wmax.reset("s_wmax", 8);
        a_wsum.reset("s_wsum", 8);
        a_sred.reset("s_red", 512);
        a_sb.reset("s_b", 256);
    }
};
static CtaRuntime* cta = nullptr;

template <typename T>
struct TrackedRef {
    TrackedArenaBase* arena;
    int idx;
    int cap;
    operator T() const {
        if (idx < 0 || idx >= cap) {
            std::ostringstream os;
            os << "SMEM_LOGICAL_OOB_READ(" << arena->label << "[" << idx << "], logical_cap=" << cap << ")";
            throw std::runtime_error(os.str());
        }
        uint32_t raw = arena->raw_read(idx, int(threadIdx.x), cta->epoch);
        T v{};
        static_assert(sizeof(T) == 4);
        std::memcpy(&v, &raw, 4);
        return v;
    }
    TrackedRef& operator=(T v) {
        if (idx < 0 || idx >= cap) {
            std::ostringstream os;
            os << "SMEM_LOGICAL_OOB_WRITE(" << arena->label << "[" << idx << "], logical_cap=" << cap << ")";
            throw std::runtime_error(os.str());
        }
        uint32_t raw = 0;
        static_assert(sizeof(T) == 4);
        std::memcpy(&raw, &v, 4);
        arena->raw_write(idx, raw, int(threadIdx.x), cta->epoch);
        return *this;
    }
    struct Ptr {
        TrackedArenaBase* arena;
        int idx;
        int cap;
        Ptr operator+(int d) const { return {arena, idx + d, cap}; }
        Ptr operator+(size_t d) const { return {arena, idx + int(d), cap}; }
        TrackedRef operator[](int d) const { return {arena, idx + d, cap}; }
    };
    Ptr operator&() const { return {arena, idx, cap}; }
};

template <typename T>
using TrackedPtr = typename TrackedRef<T>::Ptr;

template <typename T>
struct TrackedArray {
    TrackedArenaBase* arena;
    int base;
    int cap;
    TrackedArray(TrackedArenaBase* a, int b, int c) : arena(a), base(b), cap(c) {}
    TrackedRef<T> operator[](int i) const { return {arena, base + i, base + cap}; }
    operator TrackedPtr<T>() const { return {arena, base, base + cap}; }
    TrackedPtr<T> operator+(int d) const { return {arena, base + d, base + cap}; }
};

template <typename T1, typename T2>
struct TrackedUnion {
    TrackedArray<T1> first;
    TrackedArray<T2> second;
    TrackedUnion(TrackedArenaBase* a, int cap) : first(a, 0, cap), second(a, 0, cap) {}
};

static void suspend(Phase p, int key) {
    auto& l = cta->lanes[threadIdx.x];
    l.phase = p;
    l.key = key;
    require(swapcontext(&l.ctx, &cta->host) == 0, "swapcontext failed");
}
#define __syncthreads() suspend(Phase::barrier, __LINE__)

template <class T>
static T __shfl_xor_sync(uint32_t mask, T value, int off) {
    static_assert(sizeof(T) == 4);
    require(mask == 0xffffffffu && off > 0 && off < kWarpSize, "invalid __shfl_xor_sync");
    auto& l = cta->lanes[threadIdx.x];
    std::memcpy(&l.sent, &value, 4);
    suspend(Phase::shuffle, off);
    std::memcpy(&value, &l.recv, 4);
    return value;
}

static void lane_entry() {
    try {
        cta->step();
    } catch (...) {
        cta->error = std::current_exception();
    }
    cta->lanes[threadIdx.x].phase = Phase::done;
}

static void execute_cta(int r_cap, dim3 bx, std::function<void()> fn) {
    blockIdx = bx;
    cta->reset_smem(r_cap);
    cta->epoch = 0;
    cta->error = {};
    cta->step = std::move(fn);
    for (int i = 0; i < kThreads; ++i) {
        auto& l = cta->lanes[i];
        require(getcontext(&l.ctx) == 0, "getcontext failed");
        l.phase = Phase::ready;
        l.ctx.uc_stack.ss_sp = l.stack;
        l.ctx.uc_stack.ss_size = sizeof(l.stack);
        l.ctx.uc_link = &cta->host;
        makecontext(&l.ctx, lane_entry, 0);
    }

    // Adversarial non-FIFO warp scheduler: rotates reverse, staggered, odd-even, and interleaved
    // schedules across barrier epochs, running each selected warp as far forward as possible to maximize
    // RAW/WAR/WAW exposure between barriers.
    static constexpr int kOrders[4][kWarps] = {
        {7, 6, 5, 4, 3, 2, 1, 0},
        {1, 3, 5, 7, 0, 2, 4, 6},
        {0, 7, 1, 6, 2, 5, 3, 4},
        {3, 4, 2, 5, 1, 6, 0, 7},
    };

    for (;;) {
        bool progressed = false;
        const int* order = kOrders[cta->epoch & 3];
        for (int wi = 0; wi < kWarps; ++wi) {
            const int w = order[wi];
            auto* lanes = cta->lanes.data() + w * kWarpSize;
            bool warp_ran = false;
            for (;;) {
                bool stepped = false;
                for (int l = 0; l < kWarpSize; ++l) {
                    if (lanes[l].phase != Phase::ready) continue;
                    threadIdx.x = unsigned(w * kWarpSize + l);
                    require(swapcontext(&cta->host, &lanes[l].ctx) == 0, "swapcontext resume failed");
                    if (cta->error) std::rethrow_exception(cta->error);
                    stepped = true;
                    warp_ran = true;
                }
                if (lanes[0].phase == Phase::shuffle) {
                    const int off = lanes[0].key;
                    for (int l = 0; l < kWarpSize; ++l) {
                        require(lanes[l].phase == Phase::shuffle && lanes[l].key == off, "divergent warp shuffle");
                        lanes[l].recv = lanes[l ^ off].sent;
                        lanes[l].phase = Phase::ready;
                    }
                    warp_ran = true;
                    continue;
                }
                if (!stepped) break;
            }
            if (warp_ran) progressed = true;
        }
        if (progressed) continue;
        bool all_done = true;
        for (const auto& l : cta->lanes) {
            if (l.phase != Phase::done) { all_done = false; break; }
        }
        if (all_done) return;
        const int key = cta->lanes[0].key;
        for (auto& l : cta->lanes) {
            require(l.phase == Phase::barrier && l.key == key, "divergent __syncthreads barrier");
            l.phase = Phase::ready;
        }
        ++cta->epoch;
    }
}

template <typename T>
struct GuardedBuf {
    void* base = nullptr;
    size_t map_bytes = 0;
    T* ptr = nullptr;
    size_t count = 0;

    GuardedBuf() = default;
    GuardedBuf(size_t n, bool tail_guard) { alloc(n, tail_guard); }
    ~GuardedBuf() { release(); }
    GuardedBuf(const GuardedBuf&) = delete;
    GuardedBuf& operator=(const GuardedBuf&) = delete;

    void release() {
        if (base) {
            munmap(base, map_bytes);
            base = nullptr;
            ptr = nullptr;
            map_bytes = 0;
        }
    }

    void alloc(size_t n, bool tail_guard) {
        release();
        count = n;
        const size_t pg = size_t(sysconf(_SC_PAGESIZE));
        const size_t data_bytes = n * sizeof(T);
        const size_t data_pages = ((data_bytes + pg - 1) / pg) * pg;
        const size_t pages = std::max(pg, data_pages);
        map_bytes = pages + (tail_guard ? pg : 0u);
        base = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        require(base != MAP_FAILED, "mmap failed");
        if (tail_guard) {
            void* guard_page = static_cast<uint8_t*>(base) + pages;
            require(mprotect(guard_page, pg, PROT_NONE) == 0, "mprotect PROT_NONE tail failed");
            // Align pointer strictly to the edge before PROT_NONE so even +1 element read traps!
            ptr = reinterpret_cast<T*>(static_cast<uint8_t*>(guard_page) - data_bytes);
            require((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u || (data_bytes & 15u) != 0u, "align");
        } else {
            ptr = static_cast<T*>(base);
        }
    }

    void lock_readonly() {
        const size_t pg = size_t(sysconf(_SC_PAGESIZE));
        const size_t pages = ((count * sizeof(T) + pg - 1) / pg) * pg;
        require(mprotect(base, std::max(pg, pages), PROT_READ) == 0, "mprotect PROT_READ failed");
    }

    void unlock_rw() {
        const size_t pg = size_t(sysconf(_SC_PAGESIZE));
        const size_t pages = ((count * sizeof(T) + pg - 1) / pg) * pg;
        require(mprotect(base, std::max(pg, pages), PROT_READ | PROT_WRITE) == 0, "mprotect RW failed");
    }
};

@DEVICE@
'''


def build_dispatch_harness_cpp(src_text: str, hdr_text: str, mutant: str | None = None) -> str:
    hdr_sub = extract_definition(hdr_text, "ImmaGrMatDesc") + "\n" + extract_definition(hdr_text, "ImmaGrFusedMoeCombine")
    align16 = extract_definition(hdr_text, "imma_align16")
    raw_fn = extract_definition(src_text, DISPATCH_FN)
    if mutant == "M3_gr_fast2_drops_update_r":
        raw_fn, cnt = re.subn(r"\bupdate_r\s*=\s*true\s*;", "update_r = false;", raw_fn)
        assert cnt >= 2, f"Expected >=2 `update_r = true;` sites for M3, got {cnt}"
    elif mutant == "M6_relax_fuse_finish_env_check":
        raw_fn = mutate_once(
            raw_fn,
            r'std::fprintf\(stderr, "FATAL: invalid HERD_MUSA_GR_FUSE_FINISH=.*?\n\s*std::abort\(\);',
            "return true;",
            "M6",
        )
    rewritten_fn = rewrite_host_dispatch(raw_fn)

    return COMMON_CUDA_TYPES_CPP + r'''
struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};

using cudaStream_t = void*;
using cudaEvent_t = void*;
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0 };
constexpr int cudaSuccess = 0;
static inline int cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* st) { *st = cudaStreamCaptureStatusNone; return 0; }
static inline void cudaEventCreate(cudaEvent_t*) {}
static inline void cudaEventRecord(cudaEvent_t, cudaStream_t) {}
static inline void cudaEventSynchronize(cudaEvent_t) {}
static inline void cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 0.0f; }
static inline void cudaEventDestroy(cudaEvent_t) {}

''' + align16 + "\n" + hdr_sub + r'''

struct LaunchEvent {
    std::string kernel;
    std::string targs;
    unsigned gx, gy, gz, blk;
    int extra_a = -1; // comb_out != nullptr (for prep) or upd_ao != nullptr (for up)
    int extra_b = -1; // upd_inj != nullptr (for up)
};
static std::vector<LaunchEvent> g_launches;
static struct {
    const char* kname;
    const char* targs;
    dim3 grid;
    unsigned blk;
} g_next_meta;

static inline void set_launch_meta(const char* kname, const char* targs, dim3 g, unsigned b) {
    g_next_meta = {kname, targs, g, b};
}

template <bool DO_MOE, bool WRITE_PREV, bool WRITE_R_INPLACE = false>
static void imma_gr_prep_norm_quant_kernel(float*, const float*, const float*, const float*,
                                           const float*, const float*, const float*, const float*,
                                           const uint16_t*, float*, float* comb_out, uint32_t*,
                                           float*, uint32_t*, int, float) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk,
                          comb_out != nullptr ? 1 : 0, -1});
}

template <int R, bool IS_U4_UP, bool UPDATE_R>
static void imma_gr_finish_up_128cta_rN_kernel(const float*, const float*, float, int,
                                               float*, float*, bool, const uint4*, const float*,
                                               const uint32_t*, const float*, float*, float*,
                                               const float* upd_ao, const float* upd_inj,
                                               float, int, int) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk,
                          upd_ao != nullptr ? 1 : 0, upd_inj != nullptr ? 1 : 0});
}

template <int R, bool IS_U4_UP, bool UPDATE_R>
static void imma_gr_up_gate_mean_128cta_rN_kernel(const uint32_t*, const float*, const uint32_t*,
                                                 const uint4*, const float*, const uint32_t*,
                                                 const float*, float*, float*,
                                                 const float* upd_ao, const float* upd_inj, int, int) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk,
                          upd_ao != nullptr ? 1 : 0, upd_inj != nullptr ? 1 : 0});
}

static void imma_gr_finish_lo_quant_kernel(const float*, const float*, float, int, float*,
                                           float*, bool, uint32_t*, float*, uint32_t*, float, int) {
    g_launches.push_back({g_next_meta.kname, "", g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1, -1});
}

#define DECL_STUB(NAME) \
    template <typename... Args> \
    static void NAME(Args...) { \
        g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x, \
                              g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1, -1}); \
    }

DECL_STUB(imma_gr_down_prequant_rN_kernel)
DECL_STUB(imma_gr_moe_combine_only_kernel)
DECL_STUB(imma_gr_fused_norm_down_20x4x256_r4_kernel)
DECL_STUB(imma_gr_fused_norm_down_20x4x256_r2_kernel)
DECL_STUB(imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel)
DECL_STUB(imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel)
DECL_STUB(imma_gr_fused_moe_combine_norm_down_10x4x512_kernel)
DECL_STUB(imma_gr_fused_norm_down_20x4x256_kernel)
DECL_STUB(imma_gr_finish_up_gate_mean_32x256_rN_kernel)
DECL_STUB(imma_gr_finish_up_gate_mean_32x256_kernel)

template <int R, bool IS_U4_DN>
static void imma_gr_down_prequant_rN_kernel(const uint4*, const uint32_t*, const float*,
                                            const uint32_t*, float*, int, int, int) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1, -1});
}

template <int NT>
static void imma_gr_moe_combine_only_kernel(const float*, const float*, const float*, const float*, float*, int) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1, -1});
}

template <bool A, bool B>
static void imma_gr_fused_norm_down_20x4x256_r4_kernel(const uint4*, const float*, const float*, const float*,
                                                       const float*, const uint16_t*, float*, float*, int, int, int, float) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1, -1});
}

template <bool A, bool B>
static void imma_gr_fused_norm_down_20x4x256_r2_kernel(const uint4*, const float*, const float*, const float*,
                                                       const float*, const uint16_t*, float*, float*, int, float) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1, -1});
}

template <bool A>
static void imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel(const uint4*, const float*, const float*, const float*,
                                                                   const float*, const float*, const float*, const float*,
                                                                   const uint16_t*, float*, float*, float*, int, int, int, int, float) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1, -1});
}

template <bool A>
static void imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel(const uint4*, const float*, const float*, const float*,
                                                                   const float*, const float*, const float*, const float*,
                                                                   const uint16_t*, float*, float*, float*, int, int, float) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1, -1});
}

template <bool A>
static void imma_gr_fused_moe_combine_norm_down_10x4x512_kernel(const uint4*, const float*, const float*, const float*,
                                                                const float*, const float*, const float*, const float*,
                                                                const uint16_t*, float*, float*, float*, int, int, int, float) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1, -1});
}

template <bool A, bool B>
static void imma_gr_fused_norm_down_20x4x256_kernel(const uint4*, const float*, const float*, const float*,
                                                    const float*, const uint16_t*, float*, float*, int, int, float) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1, -1});
}

template <int R, bool A, bool B>
static void imma_gr_finish_up_gate_mean_32x256_rN_kernel(const float*, const float*, float, int, float*, float*, bool,
                                                         const uint4*, const float*, const uint32_t*, const float*,
                                                         float*, float*, const float*, const float*, float, int, int) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1, -1});
}

template <bool A, bool B>
static void imma_gr_finish_up_gate_mean_32x256_kernel(const float*, const float*, float, int, float*, float*, bool,
                                                      const uint4*, const float*, const uint32_t*, const float*,
                                                      float*, float*, const float*, const float*, float, int) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1, -1});
}

''' + rewritten_fn + r'''

int main(int argc, char** argv) {
    // Args: rows u4_dn u4_up mode fused_inj hc_lr work_bytes_mode alias_inj hc_val
    if (argc != 10) return 2;
    const int rows = std::atoi(argv[1]);
    const bool u4_dn = std::atoi(argv[2]) != 0;
    const bool u4_up = std::atoi(argv[3]) != 0;
    const int mode = std::atoi(argv[4]); // 0=READ_ONLY, 1=WRITE_PREV, 2=DO_MOE
    const bool fused_inj = std::atoi(argv[5]) != 0;
    const int hc_lr = std::atoi(argv[6]);
    const int work_mode = std::atoi(argv[7]); // 0=full, 1=tight_part_comb, 2=only_4096_room, 3=too_small
    const bool alias_inj = std::atoi(argv[8]) != 0;
    const int hc_val = std::atoi(argv[9]);

    const int n_pad = 320;
    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(n_pad) * sizeof(float));
    const size_t comb_b = (mode == 2) ? imma_align16(size_t(rows) * 2048u * sizeof(float)) : 0u;
    size_t work_bytes = part_b + comb_b + (256u << 10);
    if (work_mode == 1) work_bytes = part_b + comb_b;
    else if (work_mode == 2) work_bytes = part_b + comb_b + 4096u;
    else if (work_mode == 3) work_bytes = (part_b + comb_b > 16u) ? (part_b + comb_b - 16u) : 0u;

    alignas(16) static uint8_t d_dummy[16][64] = {};
    float* r_io = reinterpret_cast<float*>(d_dummy[0]);
    float* block_out = reinterpret_cast<float*>(d_dummy[1]);
    float* prev_inj = reinterpret_cast<float*>(d_dummy[2]);
    float* w_norm = reinterpret_cast<float*>(d_dummy[3]);
    float* gr_xn = reinterpret_cast<float*>(d_dummy[4]);
    float* gr_lo = reinterpret_cast<float*>(d_dummy[5]);
    float* out_inj = reinterpret_cast<float*>(d_dummy[6]);
    float* out_mixed = reinterpret_cast<float*>(d_dummy[7]);
    float* fo = reinterpret_cast<float*>(d_dummy[8]);
    float* sg = reinterpret_cast<float*>(d_dummy[9]);
    float* d_exp = reinterpret_cast<float*>(d_dummy[10]);
    float* w_moe = reinterpret_cast<float*>(d_dummy[11]);
    void* wd_base = d_dummy[12];
    void* wu_base = d_dummy[13];
    void* scratch = d_dummy[14];
    void* stream = d_dummy[15];

    ImmaGrMatDesc w_down{wd_base, 64u, 128u, 8192, fused_inj ? hc_lr + 4 : hc_lr, n_pad, u4_dn, 1.0f, false, 0u};
    ImmaGrMatDesc w_up{wu_base, 64u, 128u, hc_lr, 8192, 8192, u4_up, 1.0f, false, 0u};
    ImmaGrFusedMoeCombine moe{fo, sg, d_exp, w_moe, alias_inj ? out_inj : prev_inj, 8};

    g_launches.clear();
    const bool ok = imma_gr_fused_norm_down_and_up_gate_mean(
        w_down, w_up, r_io,
        mode == 1 ? block_out : nullptr,
        mode == 1 ? (alias_inj ? out_inj : prev_inj) : nullptr,
        w_norm, gr_xn, gr_lo, out_inj, out_mixed,
        hc_lr, 2048, hc_val, rows, 1e-5f,
        mode == 1, fused_inj,
        mode == 2 ? &moe : nullptr,
        scratch, work_bytes, stream);

    std::printf("{\"ret\":%d,\"launches\":[", ok ? 1 : 0);
    for (size_t k = 0; k < g_launches.size(); ++k) {
        const auto& e = g_launches[k];
        if (k) std::printf(",");
        std::printf("{\"k\":\"%s\",\"t\":\"%s\",\"g\":[%u,%u,%u],\"b\":%u,\"a\":%d,\"bflag\":%d}",
                    e.kernel.c_str(), e.targs.c_str(), e.gx, e.gy, e.gz, e.blk, e.extra_a, e.extra_b);
    }
    std::printf("]}\n");
    return 0;
}
'''


def build_cta_witness_cpp(
    src_text: str,
    mutant: str | None = None,
) -> str:
    helpers = "\n".join([
        extract_definition(src_text, "imma_tree32_max_f"),
        extract_definition(src_text, "imma_tree32_sum_f"),
        extract_definition(src_text, "imma_tree32_sum_u"),
        extract_definition(src_text, "imma_block_max_256_smem"),
        extract_definition(src_text, "imma_block_sum_u_256_smem"),
        extract_definition(src_text, "imma_reduce4_u32_smem"),
        extract_definition(src_text, "imma_reduce4_u32_pair_smem"),
        extract_definition(src_text, "imma_block_max_256_shfl"),
        extract_definition(src_text, "imma_block_sum_u_256_shfl"),
        extract_definition(src_text, "pack4_u8_from_f4"),
        extract_definition(src_text, "imma_apply_smooth_f4"),
    ])
    prep_src = extract_definition(src_text, PREP_KERNEL)
    lo_src = extract_definition(src_text, FALLBACK_LO_KERNEL)
    up_src = extract_definition(src_text, FALLBACK_UP_KERNEL)
    fuse_src = extract_definition(src_text, FUSE_KERNEL)

    union_wmax_wsum = False
    if mutant == "M1_drop_b16_gr_lo_guard":
        fuse_src = mutate_once(fuse_src, r"if \(b16 == 0 && gr_lo\)", "if (gr_lo)", "M1_gr_lo")
    elif mutant == "M1b_drop_b16_out_inj_guard":
        fuse_src = mutate_once(
            fuse_src,
            r"if \(b16 == 0 && fused_inj && out_inj && tid < 4\)",
            "if (fused_inj && out_inj && tid < 4)",
            "M1b_out_inj",
        )
    elif mutant == "M2_readonly_writes_r_io_same":
        prep_src = mutate_once(
            prep_src,
            r"(else\s*\{\s*const float4\*\s+r4\s*=\s*reinterpret_cast<const float4\*>\(r_io \+ stream_off\);\s*f0\s*=\s*r4\[tid\];\s*f1\s*=\s*r4\[256 \+ tid\];\s*\})",
            "else { const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off); f0 = r4[tid]; f1 = r4[256 + tid]; reinterpret_cast<volatile float*>(r_io + stream_off)[tid * 4] = f0.x; }",
            "M2_readonly",
        )
    elif mutant == "M4_drop_inactive_rows_clear":
        m_if = re.search(r"if\s*\(rows\s*<\s*R\)\s*\{", fuse_src)
        assert m_if is not None, "Missing if (rows < R) block for M4"
        depth, pos = 1, m_if.end()
        while pos < len(fuse_src) and depth > 0:
            depth += (fuse_src[pos] == "{") - (fuse_src[pos] == "}")
            pos += 1
        assert depth == 0, "Unclosed if (rows < R) block"
        fuse_src = fuse_src[:m_if.start()] + fuse_src[pos:]
    elif mutant == "M4b_corrupt_s_lo_sc_cleanup":
        fuse_src = mutate_once(
            fuse_src,
            r"if \(tid < R && tid >= rows\)",
            "if (tid < R)",
            "M4b_corrupt_sc",
        )
    elif mutant == "M5_pairwise_finish_dot_sum":
        fuse_src = mutate_once(
            fuse_src,
            r"const float sum4 = pbase\[0 \* size_t\(down_n_pad\) \+ size_t\(tid\)\]\s*\+\s*pbase\[1 \* size_t\(down_n_pad\) \+ size_t\(tid\)\]\s*\+\s*pbase\[2 \* size_t\(down_n_pad\) \+ size_t\(tid\)\]\s*\+\s*pbase\[3 \* size_t\(down_n_pad\) \+ size_t\(tid\)\];",
            "const float sum4 = (pbase[0 * size_t(down_n_pad) + size_t(tid)] + pbase[1 * size_t(down_n_pad) + size_t(tid)]) + (pbase[2 * size_t(down_n_pad) + size_t(tid)] + pbase[3 * size_t(down_n_pad) + size_t(tid)]);",
            "M5_pairwise",
        )
    elif mutant == "M7_union_wmax_wsum_war_race":
        union_wmax_wsum = True
    elif mutant == "M8_drop_fused_inj_guard_oob":
        fuse_src = mutate_once(
            fuse_src,
            r"\(b16 == 0 && fused_inj && out_inj && tid < 4\)",
            "(b16 == 0 && tid < 4)",
            "M8_oob",
        )

    dev_code = rewrite_kernels_for_tracked_cta(
        helpers + "\n" + prep_src + "\n" + lo_src + "\n" + up_src + "\n" + fuse_src,
        union_finish_wmax_wsum=union_wmax_wsum,
    )

    driver = r'''
struct CctRow {
    const char* name;
    int R;
    int rows;
    int hc_lr;
    bool u4_up;
    int mode;        // 0=READ_ONLY, 1=WRITE_PREV, 2=DO_MOE
    bool fused_inj;
    bool has_gr_lo;
    bool smooth;
    bool fast2_update_r; // false => INPLACE_FUSED (prep updates r_io), true => GR_FAST=2 (finish_up updates r_io)
    int b16;
    int zero_row;    // -1 or 0..rows-1
    bool extremes;
    bool cancel4sum;
};

static uint32_t hash_u(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static float det_f(uint32_t s, float amp) {
    const int v = int(hash_u(s) % 2001u) - 1000;
    return float(v) * (amp * 0.001f);
}

static bool bit_eq_arr(const float* a, const float* b, size_t n, std::string& msg, const char* tag) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua, ub;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            std::ostringstream os;
            os << tag << " bit mismatch at idx=" << i << ": ref=" << a[i] << " (0x" << std::hex << ua
               << ") vs got=" << b[i] << " (0x" << ub << ")";
            msg = os.str();
            return false;
        }
    }
    return true;
}

template <typename T>
static bool bit_eq_raw(const T* a, const T* b, size_t n, std::string& msg, const char* tag) {
    if (std::memcmp(a, b, n * sizeof(T)) == 0) return true;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            std::ostringstream os;
            os << tag << " mismatch at idx=" << i << ": ref=" << a[i] << " vs got=" << b[i];
            msg = os.str();
            return false;
        }
    }
    return false;
}

template <int R, bool IS_U4_UP, bool UPDATE_R>
static void dispatch_up_ref(const uint32_t* lo_u32, const float* lo_sc, const uint32_t* lo_su,
                            const uint4* wu, const float* wu_sc, const uint32_t* wu_su,
                            const float* gr_xn, float* out_mixed, float* r_io,
                            const float* upd_ao, const float* upd_inj, int hc_lr, int rows, int b16) {
    execute_cta(R, dim3(unsigned(b16), 1, 1), [&]() {
        imma_gr_up_gate_mean_128cta_rN_kernel<R, IS_U4_UP, UPDATE_R>(
            lo_u32, lo_sc, lo_su, wu, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
    });
}

template <int R, bool IS_U4_UP, bool UPDATE_R>
static void dispatch_finish_up(const float* partials, const float* wd_sc, float down_os, int n_pad,
                               float* gr_lo, float* out_inj, bool fused_inj,
                               const uint4* wu, const float* wu_sc, const uint32_t* wu_su,
                               const float* gr_xn, float* out_mixed, float* r_io,
                               const float* upd_ao, const float* upd_inj, float up_os, int hc_lr, int rows, int b16) {
    execute_cta(R, dim3(unsigned(b16), 1, 1), [&]() {
        imma_gr_finish_up_128cta_rN_kernel<R, IS_U4_UP, UPDATE_R>(
            partials, wd_sc, down_os, n_pad, gr_lo, out_inj, fused_inj,
            wu, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, up_os, hc_lr, rows);
    });
}

static bool run_cct_row(const CctRow& c, std::string& err) {
    constexpr int W = 2048;
    constexpr int HC = 4;
    constexpr int N_PAD = 320;
    const int n_used = 8;
    const float eps = 1e-5f;

    // 1. Prepare Prep + Combine inputs
    std::vector<float> r_init(size_t(c.rows) * HC * W, 0.0f);
    std::vector<float> block_out(size_t(c.rows) * W, 0.0f);
    std::vector<float> fo(size_t(c.rows) * W, 0.0f);
    std::vector<float> sg(c.rows, 0.7f);
    std::vector<float> d_exp(size_t(c.rows) * n_used * W, 0.0f);
    std::vector<float> w_moe(size_t(c.rows) * n_used, 0.0f);
    std::vector<float> prev_inj(size_t(c.rows) * HC, 0.0f);
    std::vector<float> w_norm(HC * W, 1.0f);
    std::vector<uint16_t> w_smooth(HC * W, 0x3C00u);

    for (size_t i = 0; i < r_init.size(); ++i) {
        const int row = int(i / (HC * W));
        r_init[i] = (row == c.zero_row) ? 0.0f : det_f(uint32_t(i + 11u), c.extremes ? 48.0f : 1.7f);
    }
    for (int row = 0; row < c.rows; ++row) {
        sg[row] = (row == c.zero_row) ? 0.0f : det_f(uint32_t(row * 97 + 3), 2.5f);
        for (int s = 0; s < HC; ++s) {
            prev_inj[row * HC + s] = det_f(uint32_t(row * 17 + s * 31 + 5), 3.0f);
        }
        for (int e = 0; e < n_used; ++e) {
            w_moe[row * n_used + e] = (row == c.zero_row) ? 0.0f : det_f(uint32_t(row * 13 + e * 7 + 9), 1.2f);
        }
        for (int j = 0; j < W; ++j) {
            if (row == c.zero_row) continue;
            block_out[row * W + j] = det_f(uint32_t(row * W + j + 101u), c.extremes ? 32.0f : 1.3f);
            fo[row * W + j] = det_f(uint32_t(row * W + j + 503u), c.extremes ? 20.0f : 1.1f);
            for (int e = 0; e < n_used; ++e) {
                d_exp[(row * n_used + e) * W + j] = det_f(uint32_t((row * n_used + e) * W + j + 907u), 0.9f);
            }
        }
    }
    for (int i = 0; i < HC * W; ++i) {
        w_norm[i] = 0.8f + det_f(uint32_t(i + 777u), 0.5f);
        static constexpr uint16_t sm_lut[4] = {0x3800u, 0x3a00u, 0x3e00u, 0x4000u};
        w_smooth[i] = sm_lut[(i * 7 + i / W) & 3];
    }

    // 2. Run Prep Reference (WRITE_R_INPLACE = false) vs Test (INPLACE_FUSED if !fast2 && mode != READ_ONLY)
    GuardedBuf<float> r_ref(r_init.size(), false), r_tst(r_init.size(), false);
    std::memcpy(r_ref.ptr, r_init.data(), r_init.size() * sizeof(float));
    std::memcpy(r_tst.ptr, r_init.data(), r_init.size() * sizeof(float));
    if (c.mode == 0) {
        // Hardware-enforce 0 writes to r_io on READ_ONLY path (triggers SIGSEGV on M2!).
        r_tst.lock_readonly();
    }

    std::vector<float> comb_ref(size_t(c.rows) * W, -999.0f);
    std::vector<float> comb_tst(size_t(c.rows) * W, -999.0f);
    std::vector<float> xn_ref(size_t(c.rows) * HC * W, -111.0f), xn_tst(size_t(c.rows) * HC * W, -222.0f);
    std::vector<uint32_t> su32_ref(32 * 512, 0xAAAAAAAAu), su32_tst(32 * 512, 0xBBBBBBBBu);
    std::vector<float> ssc_ref(32, -1.0f), ssc_tst(32, -2.0f);
    std::vector<uint32_t> ssu_ref(32, 0u), ssu_tst(32, 1u);

    const uint16_t* sm_ptr = c.smooth ? w_smooth.data() : nullptr;
    for (int r = 0; r < c.rows; ++r) {
        for (int ks = 0; ks < HC; ++ks) {
            execute_cta(c.R, dim3(unsigned(ks), unsigned(r), 1), [&]() {
                if (c.mode == 2) {
                    imma_gr_prep_norm_quant_kernel<true, false, false>(
                        r_ref.ptr, nullptr, fo.data(), sg.data(), d_exp.data(), w_moe.data(),
                        prev_inj.data(), w_norm.data(), sm_ptr, xn_ref.data(), comb_ref.data(),
                        su32_ref.data(), ssc_ref.data(), ssu_ref.data(), n_used, eps);
                } else if (c.mode == 1) {
                    imma_gr_prep_norm_quant_kernel<false, true, false>(
                        r_ref.ptr, block_out.data(), nullptr, nullptr, nullptr, nullptr,
                        prev_inj.data(), w_norm.data(), sm_ptr, xn_ref.data(), nullptr,
                        su32_ref.data(), ssc_ref.data(), ssu_ref.data(), 0, eps);
                } else {
                    imma_gr_prep_norm_quant_kernel<false, false, false>(
                        r_ref.ptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        nullptr, w_norm.data(), sm_ptr, xn_ref.data(), nullptr,
                        su32_ref.data(), ssc_ref.data(), ssu_ref.data(), 0, eps);
                }
            });
            execute_cta(c.R, dim3(unsigned(ks), unsigned(r), 1), [&]() {
                if (c.mode == 2 && !c.fast2_update_r) {
                    imma_gr_prep_norm_quant_kernel<true, false, true>(
                        r_tst.ptr, nullptr, fo.data(), sg.data(), d_exp.data(), w_moe.data(),
                        prev_inj.data(), w_norm.data(), sm_ptr, xn_tst.data(), nullptr,
                        su32_tst.data(), ssc_tst.data(), ssu_tst.data(), n_used, eps);
                } else if (c.mode == 2 && c.fast2_update_r) {
                    imma_gr_prep_norm_quant_kernel<true, false, false>(
                        r_tst.ptr, nullptr, fo.data(), sg.data(), d_exp.data(), w_moe.data(),
                        prev_inj.data(), w_norm.data(), sm_ptr, xn_tst.data(), comb_tst.data(),
                        su32_tst.data(), ssc_tst.data(), ssu_tst.data(), n_used, eps);
                } else if (c.mode == 1 && !c.fast2_update_r) {
                    imma_gr_prep_norm_quant_kernel<false, true, true>(
                        r_tst.ptr, block_out.data(), nullptr, nullptr, nullptr, nullptr,
                        prev_inj.data(), w_norm.data(), sm_ptr, xn_tst.data(), nullptr,
                        su32_tst.data(), ssc_tst.data(), ssu_tst.data(), 0, eps);
                } else if (c.mode == 1 && c.fast2_update_r) {
                    imma_gr_prep_norm_quant_kernel<false, true, false>(
                        r_tst.ptr, block_out.data(), nullptr, nullptr, nullptr, nullptr,
                        prev_inj.data(), w_norm.data(), sm_ptr, xn_tst.data(), nullptr,
                        su32_tst.data(), ssc_tst.data(), ssu_tst.data(), 0, eps);
                } else {
                    imma_gr_prep_norm_quant_kernel<false, false, false>(
                        r_tst.ptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        nullptr, w_norm.data(), sm_ptr, xn_tst.data(), nullptr,
                        su32_tst.data(), ssc_tst.data(), ssu_tst.data(), 0, eps);
                }
            });
        }
    }

    if (!bit_eq_arr(xn_ref.data(), xn_tst.data(), xn_ref.size(), err, "prep.gr_xn")) return false;
    for (int ks = 0; ks < HC; ++ks) {
        for (int r = 0; r < c.rows; ++r) {
            const size_t sidx = size_t(ks) * 8u + size_t(r);
            if (!bit_eq_raw(&su32_ref[sidx * 512u], &su32_tst[sidx * 512u], 512u, err, "prep.seg_u32")) return false;
            if (!bit_eq_arr(&ssc_ref[sidx], &ssc_tst[sidx], 1, err, "prep.seg_sc")) return false;
            if (!bit_eq_raw(&ssu_ref[sidx], &ssu_tst[sidx], 1, err, "prep.seg_su")) return false;
        }
    }

    // Check r_io at boundary between prep & finish:
    // - On READ_ONLY: both untouched.
    // - On INPLACE_FUSED (!fast2 && mode != 0): r_tst already updated, while r_ref not yet updated!
    //   Now hand r_ref to old Finish+Up with UPDATE_R = (mode != 0), while r_tst goes to finish_up with UPDATE_R = (mode != 0 && fast2).
    const float* upd_ao_ref = (c.mode == 2) ? comb_ref.data() : ((c.mode == 1) ? block_out.data() : nullptr);
    const float* upd_ao_tst = (c.mode == 2) ? comb_tst.data() : ((c.mode == 1) ? block_out.data() : nullptr);
    const float* upd_inj = (c.mode != 0) ? prev_inj.data() : nullptr;

    // 3. Prepare Finish + Up inputs (including adversarial 4-sum cancellation & zero_row & PROT_NONE wd_scales tail)
    std::vector<float> partials(size_t(c.rows) * HC * N_PAD, 0.0f);
    for (int r = 0; r < c.rows; ++r) {
        for (int mr = 0; mr < c.hc_lr + 4; ++mr) {
            if (r == c.zero_row) {
                for (int ks = 0; ks < 4; ++ks) partials[(size_t(r) * 4u + size_t(ks)) * N_PAD + size_t(mr)] = 0.0f;
                continue;
            }
            if (c.cancel4sum && mr < 16) {
                // Left-assoc: ((2^23 + 1.0f) - 2^23) + 0.25f = 1.25f
                // Pairwise: (2^23 + 1.0f) + (-2^23 + 0.25f) = 8388609 - 8388608 = 1.0f
                partials[(size_t(r) * 4u + 0u) * N_PAD + size_t(mr)] = 8388608.0f;
                partials[(size_t(r) * 4u + 1u) * N_PAD + size_t(mr)] = 1.0f;
                partials[(size_t(r) * 4u + 2u) * N_PAD + size_t(mr)] = -8388608.0f;
                partials[(size_t(r) * 4u + 3u) * N_PAD + size_t(mr)] = 0.25f;
            } else {
                for (int ks = 0; ks < 4; ++ks) {
                    partials[(size_t(r) * 4u + size_t(ks)) * N_PAD + size_t(mr)] =
                        det_f(uint32_t(r * 10000 + ks * 1000 + mr + 7), c.extremes ? 95.0f : 2.3f);
                }
            }
        }
    }

    const size_t wd_sc_count = size_t(c.fused_inj ? (c.hc_lr + 4) : c.hc_lr);
    GuardedBuf<float> wd_sc(wd_sc_count, /*tail_guard=*/!c.fused_inj);
    for (size_t i = 0; i < wd_sc_count; ++i) wd_sc.ptr[i] = 0.25f + det_f(uint32_t(i * 19 + 41), 0.15f);
    const float down_out_scale = 0.625f;
    const float up_out_scale = 0.875f;

    // w_up layout for 128-CTA kernel: (c * 32 + b64) * ktiles * 256 + sub16 * 64 + l64
    const int ktiles = c.u4_up ? (c.hc_lr >> 7) : (c.hc_lr >> 6);
    std::vector<uint4> wu(128u * size_t(ktiles) * 256u);
    for (size_t i = 0; i < wu.size(); ++i) {
        wu[i] = {hash_u(uint32_t(i * 4 + 1)), hash_u(uint32_t(i * 4 + 2)),
                 hash_u(uint32_t(i * 4 + 3)), hash_u(uint32_t(i * 4 + 4))};
    }
    std::vector<float> wu_sc(HC * W);
    std::vector<uint32_t> wu_su(HC * W);
    for (int i = 0; i < HC * W; ++i) {
        wu_sc[i] = 0.01f + fabsf(det_f(uint32_t(i + 511), 0.02f));
        wu_su[i] = uint32_t(c.hc_lr) * (c.u4_up ? 7u : 128u) + (hash_u(uint32_t(i + 3)) % 256u);
    }

    // Guarded global outputs (b16 > 0 MUST NOT write gr_lo or out_inj!)
    const size_t gr_lo_cnt = size_t(c.rows) * size_t(c.hc_lr);
    const size_t inj_cnt = size_t(c.rows) * 4u;
    GuardedBuf<float> gr_lo_ref(gr_lo_cnt, false), gr_lo_tst(gr_lo_cnt, false);
    GuardedBuf<float> out_inj_ref(inj_cnt, false), out_inj_tst(inj_cnt, false);
    for (size_t i = 0; i < gr_lo_cnt; ++i) { gr_lo_ref.ptr[i] = -77.0f; gr_lo_tst.ptr[i] = -77.0f; }
    for (size_t i = 0; i < inj_cnt; ++i) { out_inj_ref.ptr[i] = -88.0f; out_inj_tst.ptr[i] = -88.0f; }

    std::vector<uint32_t> lo_u32(size_t(c.rows) * 64u, 0u);
    std::vector<float> lo_sc(size_t(c.rows), 0.0f);
    std::vector<uint32_t> lo_su(size_t(c.rows), 0u);

    // Reference step 1: imma_gr_finish_lo_quant_kernel per row
    for (int r = 0; r < c.rows; ++r) {
        execute_cta(c.R, dim3(unsigned(r), 1, 1), [&]() {
            imma_gr_finish_lo_quant_kernel(
                partials.data(), wd_sc.ptr, down_out_scale, N_PAD,
                c.has_gr_lo ? gr_lo_ref.ptr : nullptr, out_inj_ref.ptr, c.fused_inj,
                lo_u32.data(), lo_sc.data(), lo_su.data(), up_out_scale, c.hc_lr);
        });
    }

    // Lock gr_lo_tst & out_inj_tst strictly read-only when b16 > 0!
    if (c.b16 > 0) {
        gr_lo_tst.lock_readonly();
        out_inj_tst.lock_readonly();
    }

    std::vector<float> out_mix_ref(size_t(c.rows) * W, -555.0f);
    std::vector<float> out_mix_tst(size_t(c.rows) * W, -666.0f);

    // Reference step 2: old up_gate_mean_128cta at CTA b16
    const bool ref_upd = (c.mode != 0);
    auto run_ref = [&]() {
        if (c.R == 2 && c.u4_up && ref_upd) dispatch_up_ref<2, true, true>(lo_u32.data(), lo_sc.data(), lo_su.data(), wu.data(), wu_sc.data(), wu_su.data(), xn_ref.data(), out_mix_ref.data(), r_ref.ptr, upd_ao_ref, upd_inj, c.hc_lr, c.rows, c.b16);
        else if (c.R == 2 && c.u4_up && !ref_upd) dispatch_up_ref<2, true, false>(lo_u32.data(), lo_sc.data(), lo_su.data(), wu.data(), wu_sc.data(), wu_su.data(), xn_ref.data(), out_mix_ref.data(), r_ref.ptr, nullptr, nullptr, c.hc_lr, c.rows, c.b16);
        else if (c.R == 2 && !c.u4_up && ref_upd) dispatch_up_ref<2, false, true>(lo_u32.data(), lo_sc.data(), lo_su.data(), wu.data(), wu_sc.data(), wu_su.data(), xn_ref.data(), out_mix_ref.data(), r_ref.ptr, upd_ao_ref, upd_inj, c.hc_lr, c.rows, c.b16);
        else if (c.R == 2 && !c.u4_up && !ref_upd) dispatch_up_ref<2, false, false>(lo_u32.data(), lo_sc.data(), lo_su.data(), wu.data(), wu_sc.data(), wu_su.data(), xn_ref.data(), out_mix_ref.data(), r_ref.ptr, nullptr, nullptr, c.hc_lr, c.rows, c.b16);
        else if (c.R == 4 && c.u4_up && ref_upd) dispatch_up_ref<4, true, true>(lo_u32.data(), lo_sc.data(), lo_su.data(), wu.data(), wu_sc.data(), wu_su.data(), xn_ref.data(), out_mix_ref.data(), r_ref.ptr, upd_ao_ref, upd_inj, c.hc_lr, c.rows, c.b16);
        else if (c.R == 4 && c.u4_up && !ref_upd) dispatch_up_ref<4, true, false>(lo_u32.data(), lo_sc.data(), lo_su.data(), wu.data(), wu_sc.data(), wu_su.data(), xn_ref.data(), out_mix_ref.data(), r_ref.ptr, nullptr, nullptr, c.hc_lr, c.rows, c.b16);
        else if (c.R == 4 && !c.u4_up && ref_upd) dispatch_up_ref<4, false, true>(lo_u32.data(), lo_sc.data(), lo_su.data(), wu.data(), wu_sc.data(), wu_su.data(), xn_ref.data(), out_mix_ref.data(), r_ref.ptr, upd_ao_ref, upd_inj, c.hc_lr, c.rows, c.b16);
        else if (c.R == 4 && !c.u4_up && !ref_upd) dispatch_up_ref<4, false, false>(lo_u32.data(), lo_sc.data(), lo_su.data(), wu.data(), wu_sc.data(), wu_su.data(), xn_ref.data(), out_mix_ref.data(), r_ref.ptr, nullptr, nullptr, c.hc_lr, c.rows, c.b16);
        else if (c.R == 8 && c.u4_up && ref_upd) dispatch_up_ref<8, true, true>(lo_u32.data(), lo_sc.data(), lo_su.data(), wu.data(), wu_sc.data(), wu_su.data(), xn_ref.data(), out_mix_ref.data(), r_ref.ptr, upd_ao_ref, upd_inj, c.hc_lr, c.rows, c.b16);
        else if (c.R == 8 && c.u4_up && !ref_upd) dispatch_up_ref<8, true, false>(lo_u32.data(), lo_sc.data(), lo_su.data(), wu.data(), wu_sc.data(), wu_su.data(), xn_ref.data(), out_mix_ref.data(), r_ref.ptr, nullptr, nullptr, c.hc_lr, c.rows, c.b16);
        else if (c.R == 8 && !c.u4_up && ref_upd) dispatch_up_ref<8, false, true>(lo_u32.data(), lo_sc.data(), lo_su.data(), wu.data(), wu_sc.data(), wu_su.data(), xn_ref.data(), out_mix_ref.data(), r_ref.ptr, upd_ao_ref, upd_inj, c.hc_lr, c.rows, c.b16);
        else dispatch_up_ref<8, false, false>(lo_u32.data(), lo_sc.data(), lo_su.data(), wu.data(), wu_sc.data(), wu_su.data(), xn_ref.data(), out_mix_ref.data(), r_ref.ptr, nullptr, nullptr, c.hc_lr, c.rows, c.b16);
    };

    const bool tst_upd = (c.mode != 0) && c.fast2_update_r;
    auto run_tst = [&]() {
        float* glo = c.has_gr_lo ? gr_lo_tst.ptr : nullptr;
        float* oinj = out_inj_tst.ptr;
        if (c.R == 2 && c.u4_up && tst_upd) dispatch_finish_up<2, true, true>(partials.data(), wd_sc.ptr, down_out_scale, N_PAD, glo, oinj, c.fused_inj, wu.data(), wu_sc.data(), wu_su.data(), xn_tst.data(), out_mix_tst.data(), r_tst.ptr, upd_ao_tst, upd_inj, up_out_scale, c.hc_lr, c.rows, c.b16);
        else if (c.R == 2 && c.u4_up && !tst_upd) dispatch_finish_up<2, true, false>(partials.data(), wd_sc.ptr, down_out_scale, N_PAD, glo, oinj, c.fused_inj, wu.data(), wu_sc.data(), wu_su.data(), xn_tst.data(), out_mix_tst.data(), r_tst.ptr, nullptr, nullptr, up_out_scale, c.hc_lr, c.rows, c.b16);
        else if (c.R == 2 && !c.u4_up && tst_upd) dispatch_finish_up<2, false, true>(partials.data(), wd_sc.ptr, down_out_scale, N_PAD, glo, oinj, c.fused_inj, wu.data(), wu_sc.data(), wu_su.data(), xn_tst.data(), out_mix_tst.data(), r_tst.ptr, upd_ao_tst, upd_inj, up_out_scale, c.hc_lr, c.rows, c.b16);
        else if (c.R == 2 && !c.u4_up && !tst_upd) dispatch_finish_up<2, false, false>(partials.data(), wd_sc.ptr, down_out_scale, N_PAD, glo, oinj, c.fused_inj, wu.data(), wu_sc.data(), wu_su.data(), xn_tst.data(), out_mix_tst.data(), r_tst.ptr, nullptr, nullptr, up_out_scale, c.hc_lr, c.rows, c.b16);
        else if (c.R == 4 && c.u4_up && tst_upd) dispatch_finish_up<4, true, true>(partials.data(), wd_sc.ptr, down_out_scale, N_PAD, glo, oinj, c.fused_inj, wu.data(), wu_sc.data(), wu_su.data(), xn_tst.data(), out_mix_tst.data(), r_tst.ptr, upd_ao_tst, upd_inj, up_out_scale, c.hc_lr, c.rows, c.b16);
        else if (c.R == 4 && c.u4_up && !tst_upd) dispatch_finish_up<4, true, false>(partials.data(), wd_sc.ptr, down_out_scale, N_PAD, glo, oinj, c.fused_inj, wu.data(), wu_sc.data(), wu_su.data(), xn_tst.data(), out_mix_tst.data(), r_tst.ptr, nullptr, nullptr, up_out_scale, c.hc_lr, c.rows, c.b16);
        else if (c.R == 4 && !c.u4_up && tst_upd) dispatch_finish_up<4, false, true>(partials.data(), wd_sc.ptr, down_out_scale, N_PAD, glo, oinj, c.fused_inj, wu.data(), wu_sc.data(), wu_su.data(), xn_tst.data(), out_mix_tst.data(), r_tst.ptr, upd_ao_tst, upd_inj, up_out_scale, c.hc_lr, c.rows, c.b16);
        else if (c.R == 4 && !c.u4_up && !tst_upd) dispatch_finish_up<4, false, false>(partials.data(), wd_sc.ptr, down_out_scale, N_PAD, glo, oinj, c.fused_inj, wu.data(), wu_sc.data(), wu_su.data(), xn_tst.data(), out_mix_tst.data(), r_tst.ptr, nullptr, nullptr, up_out_scale, c.hc_lr, c.rows, c.b16);
        else if (c.R == 8 && c.u4_up && tst_upd) dispatch_finish_up<8, true, true>(partials.data(), wd_sc.ptr, down_out_scale, N_PAD, glo, oinj, c.fused_inj, wu.data(), wu_sc.data(), wu_su.data(), xn_tst.data(), out_mix_tst.data(), r_tst.ptr, upd_ao_tst, upd_inj, up_out_scale, c.hc_lr, c.rows, c.b16);
        else if (c.R == 8 && c.u4_up && !tst_upd) dispatch_finish_up<8, true, false>(partials.data(), wd_sc.ptr, down_out_scale, N_PAD, glo, oinj, c.fused_inj, wu.data(), wu_sc.data(), wu_su.data(), xn_tst.data(), out_mix_tst.data(), r_tst.ptr, nullptr, nullptr, up_out_scale, c.hc_lr, c.rows, c.b16);
        else if (c.R == 8 && !c.u4_up && tst_upd) dispatch_finish_up<8, false, true>(partials.data(), wd_sc.ptr, down_out_scale, N_PAD, glo, oinj, c.fused_inj, wu.data(), wu_sc.data(), wu_su.data(), xn_tst.data(), out_mix_tst.data(), r_tst.ptr, upd_ao_tst, upd_inj, up_out_scale, c.hc_lr, c.rows, c.b16);
        else dispatch_finish_up<8, false, false>(partials.data(), wd_sc.ptr, down_out_scale, N_PAD, glo, oinj, c.fused_inj, wu.data(), wu_sc.data(), wu_su.data(), xn_tst.data(), out_mix_tst.data(), r_tst.ptr, nullptr, nullptr, up_out_scale, c.hc_lr, c.rows, c.b16);
    };

    run_ref();
    run_tst();

    // Verify 0-ULP on b16's 16 output columns across all active rows
    for (int r = 0; r < c.rows; ++r) {
        const size_t off = size_t(r) * W + size_t(c.b16) * 16u;
        if (!bit_eq_arr(&out_mix_ref.data()[off], &out_mix_tst.data()[off], 16u, err, "finish_up.out_mixed")) return false;
        for (int s = 0; s < HC; ++s) {
            const size_t roff = (size_t(r) * HC + size_t(s)) * W + size_t(c.b16) * 16u;
            if (!bit_eq_arr(&r_ref.ptr[roff], &r_tst.ptr[roff], 16u, err, "finish_up.r_io")) return false;
        }
    }
    if (c.b16 == 0) {
        if (c.has_gr_lo && !bit_eq_arr(gr_lo_ref.ptr, gr_lo_tst.ptr, gr_lo_cnt, err, "finish_up.gr_lo")) return false;
        if (c.fused_inj && !bit_eq_arr(out_inj_ref.ptr, out_inj_tst.ptr, inj_cnt, err, "finish_up.out_inj")) return false;
        if (!c.fused_inj) {
            for (size_t i = 0; i < inj_cnt; ++i) {
                if (out_inj_tst.ptr[i] != -88.0f) { err = "out_inj modified when fused_inj=false"; return false; }
            }
        }
    }
    if (c.zero_row >= 0) {
        for (int i = 0; i < 16; ++i) {
            const float mv = out_mix_tst.data()[size_t(c.zero_row) * W + size_t(c.b16) * 16u + size_t(i)];
            if (std::isnan(mv) || std::isinf(mv)) { err = "zero_row produced NaN/Inf"; return false; }
        }
    }
    return true;
}

static constexpr CctRow kCctRows[] = {
    // 16 constrained combinatorial rows covering R x rows(<R,=R) x hc_lr x U4/U8 x mode x fused_inj x gr_lo x smooth x fast2 x b16 x numerics
    {"r2_rows1_u4_moe_cancel_b0",          2, 1, 128, true,  2, true,  true,  true,  false, 0,  -1,  false, true},
    {"r2_rows2_u8_prev_noinj_nolo_b1",      2, 2, 256, false, 1, false, false, false, false, 1,  -1,  false, true},
    {"r4_rows3_u4_readonly_sm_z2_b63",      4, 3, 128, true,  0, true,  true,  true,  false, 63,  2,  false, false},
    {"r4_rows3_u8_moe_noinj_fast2_ext_b0",  4, 3, 256, false, 2, false, true,  true,  true,  0,  -1,  true,  false},
    {"r8_rows5_u4_prev_nolo_z4_b127",       8, 5, 128, true,  1, true,  false, false, false, 127, 4,  false, true},
    {"r8_rows7_u4_moe_fast2_ext_b1",        8, 7, 256, true,  2, true,  true,  true,  true,  1,  -1,  true,  true},
    {"r8_rows8_u8_moe_ext_b0",              8, 8, 256, false, 2, true,  true,  false, false, 0,  -1,  true,  false},
    {"r8_rows6_u8_prev_noinj_fast2_b0",     8, 6, 128, false, 1, false, true,  true,  true,  0,  -1,  false, true},
    {"r4_rows4_u8_prev_nolo_fast2_b127",    4, 4, 128, false, 1, true,  false, false, true,  127,-1,  false, false},
    {"r2_rows2_u4_moe_noinj_fast2_b63",     2, 2, 128, true,  2, false, true,  false, true,  63, -1,  false, false},
    {"r4_rows4_u4_readonly_noinj_b0",       4, 4, 256, true,  0, false, false, false, false, 0,  -1,  false, false},
    {"r8_rows5_u8_readonly_sm_b0",          8, 5, 256, false, 0, true,  true,  true,  false, 0,  -1,  false, false},
    {"r2_rows1_u8_prev_z0_ext_b127",        2, 1, 256, false, 1, true,  true,  true,  false, 127, 0,  true,  false},
    {"r4_rows3_u4_moe_b1",                  4, 3, 256, true,  2, true,  true,  false, false, 1,  -1,  false, true},
    {"r8_rows7_u8_prev_noinj_b1",           8, 7, 128, false, 1, false, true,  false, false, 1,  -1,  false, false},
    {"r8_rows8_u4_moe_fast2_noinj_b127",    8, 8, 128, true,  2, false, true,  true,  true,  127,-1,  false, true},
};

int main(int argc, char** argv) {
    auto rt = std::make_unique<CtaRuntime>();
    cta = rt.get();
    const int n = int(sizeof(kCctRows) / sizeof(kCctRows[0]));
    int begin = 0, end = n;
    if (argc >= 2) {
        const int single = std::atoi(argv[1]);
        if (single < 0 || single >= n) return 2;
        begin = single;
        end = single + 1;
    }
    for (int i = begin; i < end; ++i) {
        std::string err;
        try {
            if (!run_cct_row(kCctRows[i], err)) {
                std::fprintf(stderr, "FAIL row[%d] %s: %s\n", i, kCctRows[i].name, err.c_str());
                return 1;
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "EXC row[%d] %s: %s\n", i, kCctRows[i].name, ex.what());
            return 1;
        }
    }
    return 0;
}
'''
    return CTA_HARNESS_CPP.replace("@DEVICE@", dev_code) + driver


class TestWaveCdm9gGrFuseFinish(unittest.TestCase):
    src_text: str
    hdr_text: str
    base_cta_exe: pathlib.Path
    base_dispatch_exe: pathlib.Path
    env_probe_exe: pathlib.Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.src_text = SRC.read_text(encoding="utf-8")
        cls.hdr_text = HDR.read_text(encoding="utf-8")

        # 1. Standalone fail-closed HERD_MUSA_GR_FUSE_FINISH probe
        disp_src = extract_definition(cls.src_text, DISPATCH_FN)
        env_decl = extract_fuse_env_decl(disp_src)
        env_cpp = (
            COMMON_CUDA_TYPES_CPP
            + "int main() {\n"
            + env_decl
            + '\n  std::printf("%d\\n", gr_fuse_finish ? 1 : 0);\n  return 0;\n}\n'
        )
        cls.env_probe_exe = compile_cached_cpp(env_cpp, "env_probe")

        # 2. Host dispatch simulator
        cls.base_dispatch_exe = compile_cached_cpp(
            build_dispatch_harness_cpp(cls.src_text, cls.hdr_text, mutant=None),
            "dispatch_base",
        )

        # 3. Live 256-lane CTA + TrackedArena + MMU witness binary
        cls.base_cta_exe = compile_cached_cpp(
            build_cta_witness_cpp(cls.src_text, mutant=None),
            "cta_base",
        )

    def _run_env_probe(self, exe: pathlib.Path, val: str | None) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        if val is None:
            env.pop(ENV_NAME, None)
        else:
            env[ENV_NAME] = val
        return subprocess.run([str(exe)], env=env, text=True, capture_output=True, timeout=15)

    def _run_dispatch(self, exe: pathlib.Path, env_over: dict[str, str | None], args: list[int]) -> dict:
        env = os.environ.copy()
        for k in ("HERD_MUSA_GR_FAST", "HERD_MUSA_GR_SHARE_WEIGHTS",
                  "HERD_MUSA_GR_FAST_MIN_ROWS", "HERD_MUSA_DECOUPLE_MOE_COMBINE",
                  "HERD_MUSA_GR_INPLACE_R", ENV_NAME):
            env.pop(k, None)
        for k, v in env_over.items():
            if v is not None:
                env[k] = v
        p = subprocess.run([str(exe)] + [str(x) for x in args], env=env, text=True, capture_output=True, timeout=15)
        self.assertEqual(p.returncode, 0, f"dispatch harness failed: {p.stderr}")
        return json.loads(p.stdout.strip())

    def _verify_dispatch_signature(self, res: dict, spec: tuple, cid: str) -> None:
        exp_ret, exp_steps = spec
        self.assertEqual(res["ret"], exp_ret, f"[{cid}] ret mismatch: {res}")
        launches = res["launches"]
        self.assertEqual(len(launches), len(exp_steps), f"[{cid}] launch count mismatch: {launches}")
        for idx, (ev, es) in enumerate(zip(launches, exp_steps)):
            exp_k, exp_t, exp_g, exp_a, exp_b = es
            self.assertEqual(ev["k"], exp_k, f"[{cid}] step {idx} kernel mismatch: {ev}")
            if exp_t is not None:
                self.assertEqual(ev["t"].replace(" ", ""), exp_t.replace(" ", ""), f"[{cid}] step {idx} targs mismatch: {ev}")
            if exp_g is not None:
                self.assertEqual(ev["g"], list(exp_g), f"[{cid}] step {idx} grid mismatch: {ev}")
            if exp_a is not None:
                self.assertEqual(ev["a"], exp_a, f"[{cid}] step {idx} flag a mismatch: {ev}")
            if exp_b is not None:
                self.assertEqual(ev["bflag"], exp_b, f"[{cid}] step {idx} flag b mismatch: {ev}")

    def test_r1_env_switch_fail_closed_and_dispatch_cct(self) -> None:
        # Part A: Compact table-driven HERD_MUSA_GR_FUSE_FINISH contract
        env_table = [
            (None,    False, "0"),
            ("1",     True,  "1"),
            ("0",     False, "0"),
            ("",      False, "ABORT"),
            ("2",     False, "ABORT"),
            ("yes",   False, "ABORT"),
            ("true",  False, "ABORT"),
            ("false", False, "ABORT"),
            ("10",    False, "ABORT"),
            ("01",    False, "ABORT"),
            (" 1",    False, "ABORT"),
        ]
        for val, _, expected in env_table:
            p = self._run_env_probe(self.env_probe_exe, val)
            if expected == "ABORT":
                self.assertNotEqual(p.returncode, 0, f"Invalid {ENV_NAME}={val!r} did not abort!")
                self.assertIn(ENV_NAME, p.stderr, f"Abort stderr missing {ENV_NAME} for {val!r}: {p.stderr!r}")
            else:
                self.assertEqual(p.returncode, 0, f"Valid {ENV_NAME}={val!r} failed: {p.stderr}")
                self.assertEqual(p.stdout.strip(), expected)

        # Part B: Constrained Combinatorial Dispatch Matrix (mode: 0=READ_ONLY, 1=WRITE_PREV, 2=DO_MOE; work: 0=full,1=tight,2=4096room,3=small)
        # Signature: (case_id, reqs, env, [rows, u4_dn, u4_up, mode, fused_inj, hc_lr, work_mode, alias_inj, hc_val], (ret, [(kernel, targs, grid, a, b), ...]))
        dispatch_table = [
            # Opt-in (HERD_MUSA_GR_FUSE_FINISH=1) in-place 3-launch vertical fusion across DO_MOE / WRITE_PREV / READ_ONLY, U4/U8, R=2/4/8
            ("d01_moe_r4_inplace_u4", (ORDERED_REQS[0],), {ENV_NAME: "1"}, [4, 1, 1, 2, 1, 256, 0, 0, 4],
             (1, [
                 (PREP_KERNEL, "true,false,true", (4, 4, 1), 0, None), # comb_out == nullptr!
                 ("imma_gr_down_prequant_rN_kernel", "4,true", (17, 4, 1), None, None),
                 (FUSE_KERNEL, "4,true,false", (128, 1, 1), 0, 0),
             ])),
            ("d02_prev_r8_inplace_u8", (ORDERED_REQS[0],), {ENV_NAME: "1"}, [7, 0, 0, 1, 0, 128, 0, 0, 4],
             (1, [
                 (PREP_KERNEL, "false,true,true", (4, 7, 1), 0, None),
                 ("imma_gr_down_prequant_rN_kernel", "8,false", (8, 4, 1), None, None),
                 (FUSE_KERNEL, "8,false,false", (128, 1, 1), 0, 0),
             ])),
            ("d03_readonly_r2_no_inplace_write", (ORDERED_REQS[0],), {ENV_NAME: "1"}, [2, 1, 0, 0, 1, 128, 0, 0, 4],
             (1, [
                 (PREP_KERNEL, "false,false,false", (4, 2, 1), 0, None),
                 ("imma_gr_down_prequant_rN_kernel", "2,true", (9, 4, 1), None, None),
                 (FUSE_KERNEL, "2,false,false", (128, 1, 1), 0, 0),
             ])),
            ("d04_rows1_minrows1_inplace_r2", (ORDERED_REQS[0],), {ENV_NAME: "1", "HERD_MUSA_GR_FAST_MIN_ROWS": "1"}, [1, 1, 1, 2, 1, 128, 0, 0, 4],
             (1, [
                 (PREP_KERNEL, "true,false,true", (4, 1, 1), 0, None),
                 ("imma_gr_down_prequant_rN_kernel", "2,true", (9, 4, 1), None, None),
                 (FUSE_KERNEL, "2,true,false", (128, 1, 1), 0, 0),
             ])),
            # CRITICAL GR_FAST=2 & tight work_bytes under HERD_MUSA_GR_FUSE_FINISH=1: !use_fast_down && use_fast_up MUST retain UPDATE_R=true!
            ("d05_grfast2_moe_must_update_r", (ORDERED_REQS[0],), {ENV_NAME: "1", "HERD_MUSA_GR_FAST": "2"}, [3, 1, 1, 2, 1, 256, 0, 0, 4],
             (1, [
                 ("imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel", "true", (17, 4, 1), None, None),
                 (FUSE_KERNEL, "4,true,true", (128, 1, 1), 1, 1),
             ])),
            ("d06_grfast2_prev_must_update_r", (ORDERED_REQS[0],), {ENV_NAME: "1", "HERD_MUSA_GR_FAST": "2"}, [5, 0, 0, 1, 0, 256, 0, 0, 4],
             (1, [
                 ("imma_gr_fused_norm_down_20x4x256_r4_kernel", "false,true", (16, 4, 2), None, None),
                 (FUSE_KERNEL, "8,false,true", (128, 1, 1), 1, 1),
             ])),
            ("d07_grfast2_readonly_update_r_false", (ORDERED_REQS[0],), {ENV_NAME: "1", "HERD_MUSA_GR_FAST": "2"}, [2, 1, 1, 0, 1, 128, 0, 0, 4],
             (1, [
                 ("imma_gr_fused_norm_down_20x4x256_r2_kernel", "true,false", (9, 4, 1), None, None),
                 (FUSE_KERNEL, "2,true,false", (128, 1, 1), 0, 0),
             ])),
            ("d08_tight_work_bytes_skips_4096_keeps_fuse_finish_update_r", (ORDERED_REQS[0],), {ENV_NAME: "1"}, [4, 1, 1, 2, 1, 256, 1, 0, 4],
             (1, [
                 ("imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel", "true", (17, 4, 1), None, None),
                 (FUSE_KERNEL, "4,true,true", (128, 1, 1), 1, 1),
             ])),
            # Default (unset): 4-launch finish_lo_quant + up_gate_mean_128cta with Wave X3 default HERD_MUSA_GR_INPLACE_R=1
            ("d09_default_unset_moe_4launch_fast_path", (ORDERED_REQS[0],), {}, [4, 1, 1, 2, 1, 256, 0, 0, 4],
             (1, [
                 (PREP_KERNEL, "true,false,true", (4, 4, 1), 0, None), # Wave X3 default inplace_r=1 skips comb_out!
                 ("imma_gr_down_prequant_rN_kernel", "4,true", (17, 4, 1), None, None),
                 (FALLBACK_LO_KERNEL, "", (4, 1, 1), None, None),
                 (FALLBACK_UP_KERNEL, "4,true,false", (128, 1, 1), 0, 0),
             ])),
            ("d09b_fuse0_moe_4launch_fallback", (ORDERED_REQS[0],), {ENV_NAME: "0", "HERD_MUSA_GR_INPLACE_R": "0"}, [4, 1, 1, 2, 1, 256, 0, 0, 4],
             (1, [
                 (PREP_KERNEL, "true,false,false", (4, 4, 1), 1, None), # explicit INPLACE_R=0 writes comb_out!
                 ("imma_gr_down_prequant_rN_kernel", "4,true", (17, 4, 1), None, None),
                 (FALLBACK_LO_KERNEL, "", (4, 1, 1), None, None),
                 (FALLBACK_UP_KERNEL, "4,true,true", (128, 1, 1), 1, 1),
             ])),
            ("d10_default_unset_tight_work_falls_back_32x256", (ORDERED_REQS[0],), {}, [4, 1, 0, 1, 1, 128, 1, 0, 4],
             (1, [
                 ("imma_gr_fused_norm_down_20x4x256_r4_kernel", "true,true", (9, 4, 1), None, None),
                 ("imma_gr_finish_up_gate_mean_32x256_rN_kernel", "4,false,true", (64, 1, 1), None, None),
             ])),
            ("d11_fuse0_exact_4096_enables_fast_up", (ORDERED_REQS[0],), {ENV_NAME: "0"}, [8, 0, 1, 2, 0, 128, 2, 0, 4],
             (1, [
                 ("imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel", "false", (8, 4, 2), None, None),
                 (FALLBACK_LO_KERNEL, "", (8, 1, 1), None, None),
                 (FALLBACK_UP_KERNEL, "8,true,true", (128, 1, 1), 1, 1),
             ])),
            # Wave X3 Contract A: inplace_r_in_prep is decoupled from use_fast_up, so GR_FAST=3 takes inplace_r when FUSE_FINISH=1 (or INPLACE_R=1),
            # and falls back to comb_buf + UPDATE_R=true when both FUSE_FINISH=0 and INPLACE_R=0.
            ("d15_grfast3_down_only_decoupled_inplace", (ORDERED_REQS[0],), {ENV_NAME: "1", "HERD_MUSA_GR_FAST": "3"}, [4, 1, 1, 2, 1, 256, 0, 0, 4],
             (1, [
                 (PREP_KERNEL, "true,false,true", (4, 4, 1), 0, None), # Wave X3 decoupled inplace_r skips comb_buf!
                 ("imma_gr_down_prequant_rN_kernel", "4,true", (17, 4, 1), None, None),
                 ("imma_gr_finish_up_gate_mean_32x256_rN_kernel", "4,true,false", (64, 1, 1), None, None),
             ])),
            ("d15b_grfast3_down_only_explicit_no_inplace", (ORDERED_REQS[0],), {ENV_NAME: "0", "HERD_MUSA_GR_INPLACE_R": "0", "HERD_MUSA_GR_FAST": "3"}, [4, 1, 1, 2, 1, 256, 0, 0, 4],
             (1, [
                 (PREP_KERNEL, "true,false,false", (4, 4, 1), 1, None), # writes comb_buf!
                 ("imma_gr_down_prequant_rN_kernel", "4,true", (17, 4, 1), None, None),
                 ("imma_gr_finish_up_gate_mean_32x256_rN_kernel", "4,true,true", (64, 1, 1), None, None),
             ])),
            # Poka-yoke invalid argument rejections (0 launches, returns false)
            ("d12_pokayoke_hc_not4", (ORDERED_REQS[0],), {}, [4, 1, 1, 2, 1, 256, 0, 0, 2], (0, [])),
            ("d13_pokayoke_inj_alias", (ORDERED_REQS[0],), {}, [4, 1, 1, 2, 1, 256, 0, 1, 4], (0, [])),
            ("d14_pokayoke_small_scratch", (ORDERED_REQS[0],), {}, [4, 1, 1, 2, 1, 256, 3, 0, 4], (0, [])),
        ]
        for cid, _, env_over, args, spec in dispatch_table:
            res = self._run_dispatch(self.base_dispatch_exe, env_over, args)
            self._verify_dispatch_signature(res, spec, cid)

    def test_r2_smem_cliff_bounds_and_static_invariants(self) -> None:
        fuse_src = extract_definition(self.src_text, FUSE_KERNEL)
        prep_src = extract_definition(self.src_text, PREP_KERNEL)

        # Static architecture invariants
        for kname, ksrc in ((FUSE_KERNEL, fuse_src), (PREP_KERNEL, prep_src)):
            self.assertIn("__launch_bounds__(256, 4)", ksrc, f"{kname} missing __launch_bounds__(256, 4)")
            self.assertIsNone(re.search(r"\batomic[A-Za-z0-9_]*\s*\(", ksrc), f"{kname} must contain 0 atomics")
            # Ensure zero local array declarations outside __shared__
            no_shared = re.sub(r"__shared__\s+union\s*\{[^}]+\}\s*\w+\s*;|__shared__[^;]+;", "", ksrc)
            local_arr = re.findall(r"(?:const\s+)?(?:float|uint32_t|int|uint4)\s+\w+\s*\[[^\]]+\]\s*;", no_shared)
            self.assertEqual(local_arr, [], f"{kname} contains stack array spill risk: {local_arr}")

        # Verify s_wmax and s_wsum are separate __shared__ declarations (not inside a union)
        shared_text = extract_shared_decls(fuse_src)
        self.assertRegex(shared_text, r"float\s+s_wmax\s*\[\s*8\s*\]\s*;")
        self.assertRegex(shared_text, r"uint32_t\s+s_wsum\s*\[\s*8\s*\]\s*;")
        self.assertNotRegex(shared_text, r"union\s*\{[^}]*s_wmax[^}]*s_wsum[^}]*\}")

        # Real g++ sizeof measurement of extracted __shared__ struct for R in {2, 4, 8}
        probe_cpp = (
            "#include <cstdint>\n#include <cstdio>\n"
            "template <int R>\nstruct SmemLayout {\n"
            + shared_text
            + "\n};\n"
            'int main() { std::printf("%zu %zu %zu\\n", sizeof(SmemLayout<2>), sizeof(SmemLayout<4>), sizeof(SmemLayout<8>)); return 0; }\n'
        )
        exe = compile_cached_cpp(probe_cpp, "smem_probe")
        ran = subprocess.run([str(exe)], text=True, capture_output=True, check=True)
        sm2, sm4, sm8 = (int(x) for x in ran.stdout.strip().split())
        self.assertLessEqual(sm2, 640, f"R=2 SMEM {sm2} B exceeds 640 B budget")
        self.assertLessEqual(sm4, 1152, f"R=4 SMEM {sm4} B exceeds 1152 B budget")
        self.assertLessEqual(sm8, 2208, f"R=8 SMEM {sm8} B exceeds 2208 B budget")
        self.assertLessEqual(sm8 + 560, 3072, f"R=8 SMEM {sm8} + 560 driver headroom exceeds 3072 B 4-Cluster cliff")

    def test_r3_live_cta256_cct_0ulp_and_smem_race_witness(self) -> None:
        # Execute all 16 constrained combinatorial rows independently on the real extracted 256-lane CTA + MMU binary
        for idx in range(16):
            p = subprocess.run([str(self.base_cta_exe), str(idx)], text=True, capture_output=True, timeout=30)
            self.assertEqual(
                p.returncode, 0,
                f"CCT row {idx} failed on baseline production kernel (rc={p.returncode}): {p.stderr}",
            )

    def test_r4_adversarial_single_fault_mutants(self) -> None:
        # Each mutant MUST trigger a clear failure (SIGSEGV, TrackedArena race/uninit, abort miss, or bit mismatch).
        cta_mutants = [
            ("M1_drop_b16_gr_lo_guard",       2,  { -signal.SIGSEGV }, ""),               # b16=63, gr_lo PROT_READ -> SIGSEGV
            ("M1b_drop_b16_out_inj_guard",    4,  { -signal.SIGSEGV }, ""),               # b16=127, out_inj PROT_READ -> SIGSEGV
            ("M2_readonly_writes_r_io_same",  2,  { -signal.SIGSEGV }, ""),               # READ_ONLY r_io PROT_READ -> SIGSEGV even on identical store!
            ("M4_drop_inactive_rows_clear",   0,  { 1 },               "SMEM_UNINIT_READ"), # rows=1 < R=2 -> uninit read of buf.s_lo[64..]
            ("M4b_corrupt_s_lo_sc_cleanup",   3,  { 1 },               "SMEM_WAW_RACE"),    # tid==rows-1 collides at same epoch with tid==0 on s_lo_sc[rows-1]
            ("M5_pairwise_finish_dot_sum",    0,  { 1 },               "finish_up.out_mixed"), # (p0+p1)+(p2+p3) fails cancel4sum 1.25 vs 1.0
            ("M7_union_wmax_wsum_war_race",   1,  { 1 },               "SMEM_WAR_RACE"),    # rows=2 barrierless union -> cross-warp WAR
            ("M8_drop_fused_inj_guard_oob",   1,  { -signal.SIGSEGV }, ""),               # fused_inj=false, b16=1? wait run on b16=0 row!
        ]
        for mut_name, row_idx, exp_codes, exp_substr in cta_mutants:
            # M8 specifically triggers at b16 == 0 && fused_inj == false -> use CCT row 7 (b16=0, fused_inj=false)
            actual_row = 7 if mut_name == "M8_drop_fused_inj_guard_oob" else row_idx
            mut_cpp = build_cta_witness_cpp(self.src_text, mutant=mut_name)
            exe = compile_cached_cpp(mut_cpp, f"mut_{mut_name}")
            p = subprocess.run([str(exe), str(actual_row)], text=True, capture_output=True, timeout=30)
            self.assertIn(
                p.returncode, exp_codes,
                f"Mutant {mut_name} SURVIVED row={actual_row}! rc={p.returncode}, expected={exp_codes}, stderr={p.stderr!r}",
            )
            if exp_substr:
                self.assertIn(exp_substr, p.stderr, f"Mutant {mut_name} failed for unexpected reason: {p.stderr!r}")

        # Host-side mutant M3: GR_FAST=2 and tight work_bytes lose UPDATE_R=true
        m3_exe = compile_cached_cpp(
            build_dispatch_harness_cpp(self.src_text, self.hdr_text, mutant="M3_gr_fast2_drops_update_r"),
            "mut_M3",
        )
        for m3_cid, m3_env, m3_args, m3_k, m3_t in (
            ("d05_grfast2_moe_must_update_r", {ENV_NAME: "1", "HERD_MUSA_GR_FAST": "2"}, [3, 1, 1, 2, 1, 256, 0, 0, 4],
             "imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel", "4,true,true"),
            ("d08_tight_work_bytes_keeps_update_r", {ENV_NAME: "1"}, [4, 1, 1, 2, 1, 256, 1, 0, 4],
             "imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel", "4,true,true"),
        ):
            m3_res = self._run_dispatch(m3_exe, m3_env, m3_args)
            with self.assertRaises(AssertionError, msg=f"M3 survived {m3_cid}"):
                self._verify_dispatch_signature(
                    m3_res,
                    (1, [(m3_k, None, None, None, None), (FUSE_KERNEL, m3_t, (128, 1, 1), 1, 1)]),
                    m3_cid,
                )

        # Host-side mutant M6: relaxed HERD_MUSA_GR_FUSE_FINISH accepts invalid value without aborting
        disp_mut_env = extract_fuse_env_decl(
            mutate_once(
                extract_definition(self.src_text, DISPATCH_FN),
                r'std::fprintf\(stderr, "FATAL: invalid HERD_MUSA_GR_FUSE_FINISH=.*?\n\s*std::abort\(\);',
                "return true;",
                "M6_probe",
            )
        )
        m6_exe = compile_cached_cpp(
            COMMON_CUDA_TYPES_CPP
            + "int main() {\n"
            + disp_mut_env
            + '\n  std::printf("%d\\n", gr_fuse_finish ? 1 : 0);\n  return 0;\n}\n',
            "mut_M6",
        )
        m6_p = self._run_env_probe(m6_exe, "2")
        self.assertEqual(m6_p.returncode, 0, "M6 should exit 0 instead of aborting so contract fails loudly")


if __name__ == "__main__":
    unittest.main()
