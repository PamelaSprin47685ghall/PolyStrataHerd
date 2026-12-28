#!/usr/bin/env python3
"""Adversarial CCT + live 256-lane ucontext CTA + byte-tracked SMEM race + mutant suite for Wave CDM-10A-3A.

Target: `ov_saw_skinny_window2_hot` & `ov_musa_qsa_shared_kv2_mode` in
`features/turboquant-kv/src/attention_overhaul.hip`.
"""

import hashlib
import os
import pathlib
import re
import subprocess
import tempfile
import unittest

SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "attention_overhaul.hip"
KERNEL_NAME = "ov_saw_skinny_window2_hot"
ENV_FN_NAME = "ov_musa_qsa_shared_kv2_mode"
ENV_NAME = "HERD_MUSA_QSA_SHARED_KV2"

ORDERED_REQS = ("R1_STATIC_SMEM_ENV", "R2_CTA256_0ULP_RACE", "R3_ADVERSARIAL_MUTANTS")

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_cdm10a_qsa_kv2_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)


def extract_definition(text: str, name: str) -> str:
    """Extract full C++/CUDA function or template function definition by name."""
    pat = re.compile(
        rf"(?m)^(?:template\s*<[^\n]+>\s*\n)?"
        rf"(?:(?:__device__|__global__|__host__|__forceinline__|__launch_bounds__\s*\([^)]*\)|static|inline|void|int|int64_t|uint32_t|float|float\*|OvSawQ16)\s+)*"
        rf"\b{re.escape(name)}\b\s*\("
    )
    m = pat.search(text)
    if m is None:
        raise AssertionError(f"Missing definition: {name}")
    pos = m.end() - 1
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
            m = pat.search(text, pos + 1)
            if m is None:
                raise AssertionError(f"Missing body for definition: {name}")
            pos = m.end() - 1
            continue
        pos += 1
    if brace_open < 0:
        raise AssertionError(f"Unclosed signature for definition: {name}")
    depth = 1
    end_idx = brace_open + 1
    while end_idx < len(text) and depth > 0:
        if text[end_idx] == "{":
            depth += 1
        elif text[end_idx] == "}":
            depth -= 1
        end_idx += 1
    if depth != 0:
        raise AssertionError(f"Unclosed body for definition: {name}")
    return text[m.start():end_idx]


def extract_shared_decls(kernel_src: str) -> str:
    """Extract all top-level __shared__ declarations inside kernel_src."""
    decls = []
    pos = 0
    for m in re.finditer(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+", kernel_src):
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
                decl = kernel_src[m.start():i + 1]
                decl = re.sub(r"__shared__\s+", "", decl, count=1)
                decls.append(decl)
                pos = i + 1
                break
            i += 1
    assert decls, f"No __shared__ declarations found in {KERNEL_NAME}"
    return "\n".join(decls)


def strip_comments(s: str) -> str:
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.DOTALL)
    s = re.sub(r"//[^\n]*", "", s)
    return s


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
            "-Wno-unused-function",
            "-Wno-unused-parameter",
            "-Werror=return-type",
            str(cpp_path),
            "-o",
            str(tmp_exe),
        ],
        text=True,
        capture_output=True,
    )
    if res.returncode != 0:
        raise AssertionError(f"g++ compile failed for {tag}:\n{res.stderr}\n--- SOURCE: {cpp_path} ---")
    tmp_exe.replace(exe)
    return exe


def rewrite_kernel_for_tracked_cta(kernel_src: str) -> str:
    """Instrument extracted ov_saw_skinny_window2_hot for 256-lane ucontext CTA + byte-tracked SMEM."""
    s = strip_comments(kernel_src)
    s = re.sub(r"(?m)^\s*#pragma\s+unroll[^\n]*\n", "", s)
    # Remove asm volatile fences (keep qz = 0 semantics intact)
    s = re.sub(r'asm\s+volatile\s*\([^;]*\)\s*;', "(void)0;", s)
    # Remove raw __shared__ blocks and their static_assert; replace with tracked proxies bound to cta->smem
    s = re.sub(
        r"alignas\s*\(\s*16\s*\)\s*__shared__\s+union\s*\{.*?\}\s*smem_u\s*;",
        "TrackedSmemU smem_u{&cta->smem};",
        s,
        count=1,
        flags=re.DOTALL,
    )
    s = re.sub(
        r"__shared__\s+float\s+shrink\s*\[\s*2\s*\]\s*\[\s*8\s*\]\s*;",
        "TrackedMat2D<float, 2, 8> shrink{&cta->smem, kOffShrink};",
        s,
        count=1,
    )
    s = re.sub(
        r"__shared__\s+struct\s*\{.*?\}\s*s_args\s*;",
        "TrackedSArgs s_args{&cta->smem, kOffSArgs};",
        s,
        count=1,
        flags=re.DOTALL,
    )
    s = re.sub(r"static_assert\s*\(\s*sizeof\s*\(\s*smem_u\s*\)[^;]*\)\s*;", "", s)
    # Allow tracked const reference instead of volatile-qualified struct ref
    s = s.replace("const volatile auto& sa = s_args;", "const TrackedSArgs& sa = s_args;")
    # Redirect pointer reinterpret_casts on tracked SMEM arrays to tracked typed pointers
    s = s.replace(
        "const uint2* sk_u64 = reinterpret_cast<const uint2*>(smem_u.cold.sk);",
        "const TrackedPtr<uint2> sk_u64(&cta->smem, kOffColdSk);",
    )
    s = s.replace(
        "const uint32_t* sk_v32 = reinterpret_cast<const uint32_t*>(smem_u.cold.sk);",
        "const TrackedPtr<uint32_t> sk_v32(&cta->smem, kOffColdSk);",
    )
    s = s.replace(
        "const uint32_t* sh_u32 = reinterpret_cast<const uint32_t*>(smem_u.hot.sh);",
        "const TrackedPtr<uint32_t> sh_u32(&cta->smem, kOffHotSh);",
    )
    s = re.sub(
        r"const\s+float4\*\s+wp\s*=\s*reinterpret_cast<const\s+float4\*>\s*\(\s*smem_u\.cold\.weights\[([^\]]+)\]\[([^\]]+)\]\s*\)\s*;",
        r"const TrackedPtr<float4> wp(&cta->smem, kOffColdWeights + ((size_t(\1) * 16u + size_t(\2)) * 8u) * sizeof(float));",
        s,
    )
    s = re.sub(
        r"const\s+float4\*\s+wp\s*=\s*reinterpret_cast<const\s+float4\*>\s*\(\s*smem_u\.hot\.weights\[([^\]]+)\]\[([^\]]+)\]\s*\)\s*;",
        r"const TrackedPtr<float4> wp(&cta->smem, kOffHotWeights + ((size_t(\1) * 4u + size_t(\2)) * 8u) * sizeof(float));",
        s,
    )
    return s


CTA_HARNESS_HEADER = r'''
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
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <ucontext.h>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__ __restrict

using std::expf;
using std::fabsf;
using std::fmaf;
using std::fmaxf;
using std::max;
using std::min;

struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) uint2 { uint32_t x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
static inline float2 make_float2(float a, float b) { return {a, b}; }
static inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }
static inline uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return {a, b, c, d}; }

using __half = uint16_t;
static inline __half __ushort_as_half(uint16_t u) { return u; }
static inline float __half2float(__half h) {
    const uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
    const uint32_t exp = (uint32_t(h) >> 10) & 0x1Fu;
    const uint32_t mant = uint32_t(h) & 0x3FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0u) { m <<= 1; --e; }
            m &= 0x3FFu;
            bits = sign | (uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}
static inline uint16_t float_to_half_bits(float f) {
    uint32_t x = 0u;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int exp = int((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}
static inline int __float2int_rn(float x) { return int(std::nearbyint(x)); }
static inline int32_t __dp4a(int32_t a, int32_t b, int32_t c) {
    int32_t acc = c;
    for (int i = 0; i < 4; ++i) {
        int8_t ai = int8_t((uint32_t(a) >> (i * 8)) & 0xFFu);
        int8_t bi = int8_t((uint32_t(b) >> (i * 8)) & 0xFFu);
        acc += int32_t(ai) * int32_t(bi);
    }
    return acc;
}
static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t acc = c;
    for (int i = 0; i < 4; ++i) {
        uint8_t ai = uint8_t((a >> (i * 8)) & 0xFFu);
        uint8_t bi = uint8_t((b >> (i * 8)) & 0xFFu);
        acc += uint32_t(ai) * uint32_t(bi);
    }
    return acc;
}

struct Dim3 { unsigned x = 0, y = 0, z = 0; };
static thread_local Dim3 blockIdx{0, 0, 0};
static thread_local Dim3 threadIdx{0, 0, 0};

// Exact byte offsets matching ov_saw_skinny_window2_hot __shared__ layout:
// smem_u: [0..2304), shrink[2][8]: [2304..2368), s_args: [2368..2504)
static constexpr size_t kOffColdSk      = 0u;
static constexpr size_t kOffColdSks     = 1024u;
static constexpr size_t kOffColdKsum    = 1088u;
static constexpr size_t kOffColdWeights = 1152u;
static constexpr size_t kOffHotSh       = 0u;
static constexpr size_t kOffHotWeights  = 2048u;
static constexpr size_t kOffShrink      = 2304u;
static constexpr size_t kOffSArgs       = 2368u;
static constexpr size_t kTotalSmemBytes = 2560u;
static constexpr size_t kTotalWords     = kTotalSmemBytes / 4u;

struct WordMeta {
    bool initialized = false;
    int write_epoch = -1;
    int writer_tid = -1;
    int read_epoch = -1;
    std::array<uint64_t, 4> readers{};
    void clear_readers() { readers.fill(0ULL); }
    void mark_reader(int tid) { readers[size_t(tid >> 6)] |= (1ULL << (tid & 63)); }
    bool has_other_reader(int tid) const {
        for (int i = 0; i < 4; ++i) {
            uint64_t m = readers[size_t(i)];
            if (i == (tid >> 6)) m &= ~(1ULL << (tid & 63));
            if (m != 0ULL) return true;
        }
        return false;
    }
};

struct TrackedSmem {
    alignas(16) uint8_t bytes[kTotalSmemBytes]{};
    WordMeta meta[kTotalWords]{};
    int epoch = 1;
    int cur_tid = 0;

    void reset() {
        std::memset(bytes, 0xCC, sizeof(bytes));
        for (auto& m : meta) m = WordMeta{};
        epoch = 1;
    }
    void check_read(size_t off, size_t sz) {
        if (off + sz > kTotalSmemBytes || (off & 3u) != 0u || (sz & 3u) != 0u) {
            throw std::runtime_error("SMEM_OOB_READ");
        }
        const size_t w0 = off >> 2, nw = sz >> 2;
        for (size_t i = 0; i < nw; ++i) {
            auto& m = meta[w0 + i];
            if (!m.initialized) {
                std::ostringstream oss;
                oss << "SMEM_UNINIT_READ off=" << ((w0 + i) * 4u) << " tid=" << cur_tid << " epoch=" << epoch;
                throw std::runtime_error(oss.str());
            }
            if (m.write_epoch == epoch && m.writer_tid != cur_tid) {
                std::ostringstream oss;
                oss << "SMEM_RAW_RACE off=" << ((w0 + i) * 4u)
                    << " writer=" << m.writer_tid << " reader=" << cur_tid << " epoch=" << epoch;
                throw std::runtime_error(oss.str());
            }
            if (m.read_epoch != epoch) {
                m.read_epoch = epoch;
                m.clear_readers();
            }
            m.mark_reader(cur_tid);
        }
    }
    void check_write(size_t off, size_t sz) {
        if (off + sz > kTotalSmemBytes || (off & 3u) != 0u || (sz & 3u) != 0u) {
            throw std::runtime_error("SMEM_OOB_WRITE");
        }
        const size_t w0 = off >> 2, nw = sz >> 2;
        for (size_t i = 0; i < nw; ++i) {
            auto& m = meta[w0 + i];
            if (m.read_epoch == epoch && m.has_other_reader(cur_tid)) {
                std::ostringstream oss;
                oss << "SMEM_WAR_RACE off=" << ((w0 + i) * 4u)
                    << " writer=" << cur_tid << " epoch=" << epoch;
                throw std::runtime_error(oss.str());
            }
            if (m.write_epoch == epoch && m.writer_tid != cur_tid) {
                std::ostringstream oss;
                oss << "SMEM_WAW_RACE off=" << ((w0 + i) * 4u)
                    << " w1=" << m.writer_tid << " w2=" << cur_tid << " epoch=" << epoch;
                throw std::runtime_error(oss.str());
            }
            m.initialized = true;
            m.write_epoch = epoch;
            m.writer_tid = cur_tid;
        }
    }
    template <typename T>
    T load(size_t off) {
        check_read(off, sizeof(T));
        T v{};
        std::memcpy(&v, bytes + off, sizeof(T));
        return v;
    }
    template <typename T>
    void store(size_t off, const T& v) {
        check_write(off, sizeof(T));
        std::memcpy(bytes + off, &v, sizeof(T));
    }
};

template <typename T>
struct TrackedRef {
    TrackedSmem* sm;
    size_t off;
    operator T() const { return sm->load<T>(off); }
    TrackedRef& operator=(const T& v) { sm->store<T>(off, v); return *this; }
    TrackedRef& operator=(const TrackedRef& o) { T v = o; sm->store<T>(off, v); return *this; }
};

template <typename T>
struct TrackedPtr {
    TrackedSmem* sm;
    size_t base_off;
    TrackedPtr(TrackedSmem* s, size_t b) : sm(s), base_off(b) {}
    T operator[](size_t idx) const { return sm->load<T>(base_off + idx * sizeof(T)); }
};

template <typename T, size_t D1>
struct TrackedArr1D {
    TrackedSmem* sm;
    size_t base_off;
    TrackedRef<T> operator[](size_t i) const { return {sm, base_off + i * sizeof(T)}; }
};

template <typename T, size_t D1, size_t D2>
struct TrackedMat2D {
    TrackedSmem* sm;
    size_t base_off;
    TrackedArr1D<T, D2> operator[](size_t i) const { return {sm, base_off + i * D2 * sizeof(T)}; }
};

template <typename T, size_t D1, size_t D2, size_t D3>
struct TrackedMat3D {
    TrackedSmem* sm;
    size_t base_off;
    TrackedMat2D<T, D2, D3> operator[](size_t i) const { return {sm, base_off + i * D2 * D3 * sizeof(T)}; }
};

struct TrackedSmemU {
    struct Cold {
        TrackedMat2D<uint4, 8, 8> sk;
        TrackedMat2D<float, 8, 2> sks;
        TrackedMat2D<uint32_t, 8, 2> sk_ksum;
        TrackedMat3D<float, 2, 16, 8> weights;
    } cold;
    struct Hot {
        TrackedArr1D<uint4, 128> sh;
        TrackedMat3D<float, 2, 4, 8> weights;
    } hot;
    explicit TrackedSmemU(TrackedSmem* sm)
        : cold{{sm, kOffColdSk}, {sm, kOffColdSks}, {sm, kOffColdKsum}, {sm, kOffColdWeights}},
          hot{{sm, kOffHotSh}, {sm, kOffHotWeights}} {}
};

struct TrackedSArgs {
    TrackedRef<uint64_t> kc, ks, vc, vs, hot_k, hot_v, rec;
    TrackedRef<int> c_beg, c_end, h_beg, h_end;
    TrackedArr1D<int, 2> c_lo, c_hi, h_lo, h_hi;
    TrackedRef<int> kv_heads, heads, kh, split, stride, first, t_pair;
    TrackedRef<unsigned> empty_mask;
    TrackedSArgs(TrackedSmem* sm, size_t b)
        : kc{sm, b + 0}, ks{sm, b + 8}, vc{sm, b + 16}, vs{sm, b + 24},
          hot_k{sm, b + 32}, hot_v{sm, b + 40}, rec{sm, b + 48},
          c_beg{sm, b + 56}, c_end{sm, b + 60}, h_beg{sm, b + 64}, h_end{sm, b + 68},
          c_lo{sm, b + 72}, c_hi{sm, b + 80}, h_lo{sm, b + 88}, h_hi{sm, b + 96},
          kv_heads{sm, b + 104}, heads{sm, b + 108}, kh{sm, b + 112}, split{sm, b + 116},
          stride{sm, b + 120}, first{sm, b + 124}, t_pair{sm, b + 128}, empty_mask{sm, b + 132} {}
};

// 256-lane ucontext CTA simulator with adversarial out-of-order warp scheduling
struct Cta256Runtime {
    static constexpr int kThreads = 256;
    static constexpr size_t kStackSize = 65536;
    TrackedSmem smem;
    ucontext_t sched_ctx{};
    std::array<ucontext_t, kThreads> lane_ctx{};
    std::vector<uint8_t> stacks;
    std::array<bool, kThreads> done{};
    std::array<bool, kThreads> at_bar{};
    std::array<bool, kThreads> at_shfl{};
    std::array<uint32_t, kThreads> shfl_in{};
    std::array<uint32_t, kThreads> shfl_out{};
    int shfl_mask = 0;
    int shfl_width = 32;
    int active_tid = 0;
    int bar_count = 0;
    std::function<void()> fn;
    std::exception_ptr exc;

    Cta256Runtime() : stacks(size_t(kThreads) * kStackSize) {}

    static void trampoline(int tid);

    void run(Dim3 bidx, std::function<void()> kernel_fn) {
        blockIdx = bidx;
        smem.reset();
        done.fill(false);
        at_bar.fill(false);
        at_shfl.fill(false);
        bar_count = 0;
        exc = nullptr;
        fn = std::move(kernel_fn);
        for (int t = 0; t < kThreads; ++t) {
            getcontext(&lane_ctx[size_t(t)]);
            lane_ctx[size_t(t)].uc_stack.ss_sp = stacks.data() + size_t(t) * kStackSize;
            lane_ctx[size_t(t)].uc_stack.ss_size = kStackSize;
            lane_ctx[size_t(t)].uc_link = &sched_ctx;
            makecontext(&lane_ctx[size_t(t)], reinterpret_cast<void (*)()>(trampoline), 1, t);
        }

        // Adversarial warp schedules rotating across epochs (tloc=1 before tloc=0, odd/even, reversed)
        static constexpr int kWarpOrders[4][8] = {
            {7, 6, 5, 4, 3, 2, 1, 0},
            {4, 0, 5, 1, 6, 2, 7, 3},
            {7, 3, 6, 2, 5, 1, 4, 0},
            {5, 7, 4, 6, 1, 3, 0, 2},
        };

        while (true) {
            bool any_alive = false;
            for (int t = 0; t < kThreads; ++t) if (!done[size_t(t)]) { any_alive = true; break; }
            if (!any_alive) break;

            const int* worder = kWarpOrders[smem.epoch & 3];
            // Step each warp until all active lanes in that warp hit either done or barrier
            for (int wi = 0; wi < 8; ++wi) {
                const int w = worder[wi];
                const int t0 = w * 32;
                while (true) {
                    bool stepped = false;
                    int waiting_shfl = 0;
                    int active_in_warp = 0;
                    for (int l = 0; l < 32; ++l) {
                        const int t = t0 + l;
                        if (done[size_t(t)] || at_bar[size_t(t)]) continue;
                        ++active_in_warp;
                        if (at_shfl[size_t(t)]) { ++waiting_shfl; continue; }
                        active_tid = t;
                        threadIdx = {unsigned(t), 0u, 0u};
                        smem.cur_tid = t;
                        swapcontext(&sched_ctx, &lane_ctx[size_t(t)]);
                        stepped = true;
                        if (exc) std::rethrow_exception(exc);
                    }
                    if (waiting_shfl > 0 && waiting_shfl == active_in_warp) {
                        // Resolve warp/sub-warp shuffle xor
                        const int width = shfl_width;
                        const int mask = shfl_mask;
                        for (int l = 0; l < 32; ++l) {
                            const int t = t0 + l;
                            if (!at_shfl[size_t(t)]) continue;
                            const int sub_base = (l / width) * width;
                            const int src_l = sub_base + ((l - sub_base) ^ mask);
                            shfl_out[size_t(t)] = shfl_in[size_t(t0 + src_l)];
                            at_shfl[size_t(t)] = false;
                        }
                        continue;
                    }
                    if (!stepped) break;
                }
            }

            // Check barrier convergence across all 256 lanes
            int n_done = 0, n_bar = 0;
            for (int t = 0; t < kThreads; ++t) {
                if (done[size_t(t)]) ++n_done;
                else if (at_bar[size_t(t)]) ++n_bar;
            }
            if (n_done == kThreads) break;
            if (n_bar == kThreads) {
                at_bar.fill(false);
                ++bar_count;
                ++smem.epoch;
            } else {
                std::ostringstream oss;
                oss << "BARRIER_DIVERGENCE done=" << n_done << " at_bar=" << n_bar << " epoch=" << smem.epoch;
                throw std::runtime_error(oss.str());
            }
        }
    }
};

static Cta256Runtime* cta = nullptr;

void Cta256Runtime::trampoline(int tid) {
    try {
        cta->fn();
    } catch (...) {
        cta->exc = std::current_exception();
    }
    cta->done[size_t(tid)] = true;
    swapcontext(&cta->lane_ctx[size_t(tid)], &cta->sched_ctx);
}

static inline void __syncthreads() {
    const int t = cta->active_tid;
    cta->at_bar[size_t(t)] = true;
    swapcontext(&cta->lane_ctx[size_t(t)], &cta->sched_ctx);
}

static inline float __shfl_xor(float v, int lane_mask, int width = 32) {
    const int t = cta->active_tid;
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, 4);
    cta->shfl_in[size_t(t)] = bits;
    cta->shfl_mask = lane_mask;
    cta->shfl_width = width;
    cta->at_shfl[size_t(t)] = true;
    swapcontext(&cta->lane_ctx[size_t(t)], &cta->sched_ctx);
    float out = 0.0f;
    std::memcpy(&out, &cta->shfl_out[size_t(t)], 4);
    return out;
}

static inline uint32_t __shfl_xor_sync(uint32_t, uint32_t v, int lane_mask) {
    const int t = cta->active_tid;
    cta->shfl_in[size_t(t)] = v;
    cta->shfl_mask = lane_mask;
    cta->shfl_width = 32;
    cta->at_shfl[size_t(t)] = true;
    swapcontext(&cta->lane_ctx[size_t(t)], &cta->sched_ctx);
    return cta->shfl_out[size_t(t)];
}

static inline float __shfl_xor_sync(uint32_t, float v, int lane_mask) {
    return __shfl_xor(v, lane_mask, 32);
}

constexpr int kRecord = 258;
'''

# Template-ized ov_saw_accum_hot_v8_f4 so it accepts TrackedPtr<float4> directly
HELPER_OVERRIDES = r'''
template <typename WPtr>
__device__ __forceinline__ void ov_saw_accum_hot_v8_f4(
    float (&acc)[8][2], WPtr weights, float lo, float hi) {
    {
        const float4 w03 = weights[0];
        ov_saw_accum_v4_f4<0>(acc, w03, lo, hi);
    }
    {
        const float4 w47 = weights[1];
        ov_saw_accum_v4_f4<4>(acc, w47, lo, hi);
    }
}
'''

CTA_DRIVER_CPP = r'''
// Independent 128T per-token exact reference (strictly matches single-token ov_saw_regq_hottail_scan math & rounding)
static void ref_token_128t(
    const float* query, const uint8_t* kc, const uint16_t* ks,
    const uint8_t* vc, const uint16_t* vs,
    const uint16_t* hot_k, const uint16_t* hot_v,
    float* rec, int heads, int kv_heads, int64_t pos, const long long* at,
    int room, int first, int tokens, bool whole, float scale,
    int splits, int stride, int kh, int split, int my_t) {
    constexpr int Tile = 16;
    constexpr int HotTile = 4;
    constexpr int SubTile = 8;
    const int64_t p_cur = at ? *at : pos;
    const int delta = whole ? (first + tokens) : (first + my_t + 1);
    const int n = int(ov_visible(p_cur, delta, room));
    int begin = 0, end = 0;
    ov_saw_split_range<Tile>(n, split, splits, begin, end);
    float* my_rec = rec + size_t(my_t) * size_t(heads) * size_t(stride);
    if (begin >= end) {
        for (int hh = 0; hh < 8; ++hh) {
            float* hdr = ov_saw_record(my_rec, kh, hh, stride, split);
            hdr[0] = -INFINITY;
            hdr[1] = 0.0f;
        }
        return;
    }

    const int cold_end = n & ~63;
    const int cold_hi = min(end, cold_end);
    const int hot_lo = max(begin, cold_end);
    const size_t q_off = size_t(first + my_t) * size_t(heads) * 256u;

    // Maintain exact per-ltid (0..127) state so 16-lane xor / 32-lane softmax / fmaf order is bit-identical
    float acc[128][8][2]{};
    float top[8];
    float sum[8];
    for (int hh = 0; hh < 8; ++hh) { top[hh] = -INFINITY; sum[hh] = 0.0f; }

    auto shfl16_sum = [](const float (&vals)[16]) -> float {
        float tmp[16];
        for (int i = 0; i < 16; ++i) tmp[i] = vals[i];
        for (int off = 8; off > 0; off >>= 1) {
            float nxt[16];
            for (int i = 0; i < 16; ++i) nxt[i] = tmp[i] + tmp[i ^ off];
            for (int i = 0; i < 16; ++i) tmp[i] = nxt[i];
        }
        return tmp[0];
    };
    auto shfl32_max = [](const float (&vals)[32]) -> float {
        float tmp[32];
        for (int i = 0; i < 32; ++i) tmp[i] = vals[i];
        for (int off = 16; off > 0; off >>= 1) {
            float nxt[32];
            for (int i = 0; i < 32; ++i) nxt[i] = fmaxf(tmp[i], tmp[i ^ off]);
            for (int i = 0; i < 32; ++i) tmp[i] = nxt[i];
        }
        return tmp[0];
    };
    auto shfl32_sum = [](const float (&vals)[32]) -> float {
        float tmp[32];
        for (int i = 0; i < 32; ++i) tmp[i] = vals[i];
        for (int off = 16; off > 0; off >>= 1) {
            float nxt[32];
            for (int i = 0; i < 32; ++i) nxt[i] = tmp[i] + tmp[i ^ off];
            for (int i = 0; i < 32; ++i) tmp[i] = nxt[i];
        }
        return tmp[0];
    };

    // Cold segment
    for (int base = begin; base < cold_hi; base += Tile) {
        const int cnt = min(Tile, cold_hi - base);
        float weights[Tile][8]{};
        for (int sub_off = 0; sub_off < cnt; sub_off += SubTile) {
            const int scnt = min(SubTile, cnt - sub_off);
            for (int i = 0; i < scnt; ++i) {
                const size_t row0 = size_t(base + sub_off + i) * kv_heads + kh;
                const uint2* ku = reinterpret_cast<const uint2*>(kc + row0 * 128u);
                const float ks0 = __half2float(__ushort_as_half(ks[row0 * 2u + 0u]));
                const float ks1 = __half2float(__ushort_as_half(ks[row0 * 2u + 1u]));
                for (int h = 0; h < 8; ++h) {
                    float lane_d[16]{};
                    for (int l16 = 0; l16 < 16; ++l16) {
                        const float4* qh = reinterpret_cast<const float4*>(query + q_off) + (kh * 8 + h) * 64 + l16 * 4;
                        float4 q0 = qh[0], q1 = qh[1], q2 = qh[2], q3 = qh[3];
                        q0.x *= scale; q0.y *= scale; q0.z *= scale; q0.w *= scale;
                        q1.x *= scale; q1.y *= scale; q1.z *= scale; q1.w *= scale;
                        q2.x *= scale; q2.y *= scale; q2.z *= scale; q2.w *= scale;
                        q3.x *= scale; q3.y *= scale; q3.z *= scale; q3.w *= scale;
                        const uint2 w01 = ku[l16];
                        const float sk_s = (l16 >> 3) ? ks1 : ks0;
                        float d = ov_saw_dot_s4_f4_half(w01.x, q0, q1, 0.f);
                        d = ov_saw_dot_s4_f4_half(w01.y, q2, q3, d) * sk_s;
                        lane_d[l16] = d;
                    }
                    weights[sub_off + i][h] = shfl16_sum(lane_d);
                }
            }
        }
        float shrink[8]{};
        for (int hh = 0; hh < 8; ++hh) {
            float p_lanes[32];
            for (int l = 0; l < 32; ++l) {
                const float dot = (l < cnt) ? weights[l][hh] : -INFINITY;
                p_lanes[l] = fmaxf(top[hh], dot);
            }
            const float peak = shfl32_max(p_lanes);
            const float factor = (peak == -INFINITY) ? 1.f : expf(top[hh] - peak);
            float z_lanes[32];
            for (int l = 0; l < 32; ++l) {
                const float dot = (l < cnt) ? weights[l][hh] : -INFINITY;
                const float z = (peak == -INFINITY) ? 0.f : expf(dot - peak);
                if (l < cnt) weights[l][hh] = z;
                z_lanes[l] = z;
            }
            const float zsum = shfl32_sum(z_lanes);
            sum[hh] = fmaf(sum[hh], factor, zsum);
            top[hh] = peak;
            shrink[hh] = factor;
        }
        uint32_t allzero = 0u;
        for (int hh = 0; hh < 8; ++hh) allzero |= (shrink[hh] != 0.f) ? 1u : 0u;
        if (allzero != 0u) {
            for (int ltid = 0; ltid < 128; ++ltid) {
                for (int hh = 0; hh < 8; ++hh) {
                    acc[ltid][hh][0] *= shrink[hh];
                    acc[ltid][hh][1] *= shrink[hh];
                }
            }
        }
        for (int i = 0; i < cnt; ++i) {
            const size_t row0 = size_t(base + i) * kv_heads + kh;
            const uint32_t* vu = reinterpret_cast<const uint32_t*>(vc + row0 * 128u);
            const float vs0 = __half2float(__ushort_as_half(vs[row0 * 2u + 0u]));
            const float vs1 = __half2float(__ushort_as_half(vs[row0 * 2u + 1u]));
            const float4* wp = reinterpret_cast<const float4*>(weights[i]);
            for (int ltid = 0; ltid < 128; ++ltid) {
                const unsigned word = vu[ltid >> 2];
                const float norm = (ltid >> 6) ? vs1 : vs0;
                const unsigned byte = word >> ((ltid & 3) * 8);
                const float lo = float(ov_s4_unpack_nib(byte)) * norm;
                const float hi = float(ov_s4_unpack_nib(byte >> 4)) * norm;
                if (lo != 0.f || hi != 0.f) {
                    ov_saw_accum_hot_v8_f4(acc[ltid], wp, lo, hi);
                }
            }
        }
    }

    // Hot segment
    for (int base = hot_lo; base < end; base += HotTile) {
        const int cnt = min(HotTile, end - base);
        float weights[HotTile][8]{};
        for (int i = 0; i < cnt; ++i) {
            const size_t row0 = size_t((base + i) & 127) * kv_heads + kh;
            const uint4* hku = reinterpret_cast<const uint4*>(hot_k) + row0 * 32u;
            for (int h = 0; h < 8; ++h) {
                float lane_d[16]{};
                for (int l16 = 0; l16 < 16; ++l16) {
                    const float4* qh = reinterpret_cast<const float4*>(query + q_off) + (kh * 8 + h) * 64 + l16 * 4;
                    float4 q0 = qh[0], q1 = qh[1], q2 = qh[2], q3 = qh[3];
                    q0.x *= scale; q0.y *= scale; q0.z *= scale; q0.w *= scale;
                    q1.x *= scale; q1.y *= scale; q1.z *= scale; q1.w *= scale;
                    q2.x *= scale; q2.y *= scale; q2.z *= scale; q2.w *= scale;
                    q3.x *= scale; q3.y *= scale; q3.z *= scale; q3.w *= scale;
                    float d = ov_saw_dot_f16x8(hku[l16 * 2], q0, q1, 0.f);
                    d = ov_saw_dot_f16x8(hku[l16 * 2 + 1], q2, q3, d);
                    lane_d[l16] = d;
                }
                weights[i][h] = shfl16_sum(lane_d);
            }
        }
        float shrink[8]{};
        for (int hh = 0; hh < 8; ++hh) {
            float p_lanes[32];
            for (int l = 0; l < 32; ++l) {
                const float dot = (l < cnt) ? weights[l][hh] : -INFINITY;
                p_lanes[l] = fmaxf(top[hh], dot);
            }
            const float peak = shfl32_max(p_lanes);
            const float factor = (peak == -INFINITY) ? 1.f : expf(top[hh] - peak);
            float z_lanes[32];
            for (int l = 0; l < 32; ++l) {
                const float dot = (l < cnt) ? weights[l][hh] : -INFINITY;
                const float z = (peak == -INFINITY) ? 0.f : expf(dot - peak);
                if (l < cnt) weights[l][hh] = z;
                z_lanes[l] = z;
            }
            const float zsum = shfl32_sum(z_lanes);
            sum[hh] = fmaf(sum[hh], factor, zsum);
            top[hh] = peak;
            shrink[hh] = factor;
        }
        uint32_t allzero = 0u;
        for (int hh = 0; hh < 8; ++hh) allzero |= (shrink[hh] != 0.f) ? 1u : 0u;
        if (allzero != 0u) {
            for (int ltid = 0; ltid < 128; ++ltid) {
                for (int hh = 0; hh < 8; ++hh) {
                    acc[ltid][hh][0] *= shrink[hh];
                    acc[ltid][hh][1] *= shrink[hh];
                }
            }
        }
        for (int i = 0; i < cnt; ++i) {
            const size_t row0 = size_t((base + i) & 127) * kv_heads + kh;
            const uint32_t* hvu = reinterpret_cast<const uint32_t*>(hot_v + row0 * 256u);
            const float4* wp = reinterpret_cast<const float4*>(weights[i]);
            for (int ltid = 0; ltid < 128; ++ltid) {
                const uint32_t vp = hvu[ltid];
                const float lo = __half2float(__ushort_as_half(vp & 0xffffu));
                const float hi = __half2float(__ushort_as_half(vp >> 16));
                if (lo != 0.f || hi != 0.f) {
                    ov_saw_accum_hot_v8_f4(acc[ltid], wp, lo, hi);
                }
            }
        }
    }

    for (int hh = 0; hh < 8; ++hh) {
        float* hdr = ov_saw_record(my_rec, kh, hh, stride, split);
        hdr[0] = top[hh];
        hdr[1] = sum[hh];
        for (int ltid = 0; ltid < 128; ++ltid) {
            reinterpret_cast<float2*>(hdr + 2)[ltid] = make_float2(acc[ltid][hh][0], acc[ltid][hh][1]);
        }
    }
}

static uint32_t hash_u(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
static float det_f(uint32_t seed, float mag) {
    return (float(int32_t(hash_u(seed) & 0xFFFFu) - 32768) / 32768.0f) * mag;
}

struct CctCase {
    const char* name;
    int64_t pos;
    int64_t at_val; // <0 means at == nullptr
    int room;
    int first;
    int tokens;
    bool whole;
    int kv_heads;
    int kh;
    int splits;
    int split;
    int pair;
    bool extreme_neg;
    bool poison_t1_key;
    int exp_empty_mask; // exact 0..3 mask verified at runtime
};

static constexpr CctCase kCases[] = {
    {"b2_288_split0_cold",            288,  -1, 4096, 0, 2, false, 2, 0,  5,  0, 0, false, false, 0},
    {"b2_288_split4_cold_hot_cross",  280,  -1, 4096, 0, 2, false, 2, 1,  5,  4, 0, false, false, 0},
    {"b2_1280_split0_cold",          1280,  -1, 4096, 0, 2, false, 2, 0, 16,  0, 0, false, false, 0},
    {"b2_1280_split15_cold_hot",     1280,  -1, 4096, 0, 2, false, 2, 1, 16, 15, 0, false, false, 0},
    {"asym_64_t0_cold_t1_hot",        127,  -1, 4096, 0, 2, false, 2, 0,  2,  1, 0, false, false, 0},
    {"asym_empty0_active1",            15,  -1, 4096, 0, 2, false, 2, 0,  2,  0, 0, false, false, 1},
    {"asym_empty1_active0",            31,  -1, 4096, 0, 2, false, 2, 1,  5,  2, 0, false, false, 2},
    {"asym_empty_both",                15,  -1, 4096, 0, 2, false, 2, 0,  4,  0, 0, false, false, 3},
    {"devil_n0_63_hot_n1_64_cold",     62,  -1, 4096, 0, 2, false, 2, 0,  2,  0, 0, false, false, 0},
    {"hot_tail_partial_tile",          70,  -1, 4096, 0, 2, false, 2, 0,  5,  4, 0, false, false, 0},
    {"whole_true_pair1_kh1_first1",   130,  -1, 4096, 1, 4, true,  2, 1,  4,  2, 1, false, false, 0},
    {"at_ptr_overrides_pos_and_room", 9999, 195, 196, 0, 2, false, 2, 0,  4,  3, 0, false, false, 0},
    {"extreme_neg_scores_no_nan",     140,  -1, 4096, 0, 2, false, 2, 0,  3,  2, 0, true,  false, 0},
    {"poison_t1_hot_leak_guard",      134,  -1, 4096, 0, 2, false, 2, 0,  2,  1, 0, false, true,  0},
    {"poison_t1_cold_leak_guard",     254,  -1, 4096, 0, 2, false, 2, 0,  2,  1, 0, false, true,  0},
};

static int expected_overlapped_barriers(const CctCase& c, int& actual_empty_mask) {
    const int64_t eff_pos = (c.at_val >= 0) ? c.at_val : c.pos;
    const int tp = c.pair * 2;
    const int d0 = c.whole ? (c.first + c.tokens) : (c.first + tp + 1);
    const int d1 = c.whole ? (c.first + c.tokens) : (c.first + tp + 2);
    const int n0 = int(ov_visible(eff_pos, d0, c.room));
    const int n1 = int(ov_visible(eff_pos, d1, c.room));
    int b0, e0, b1, e1;
    ov_saw_split_range<16>(n0, c.split, c.splits, b0, e0);
    ov_saw_split_range<16>(n1, c.split, c.splits, b1, e1);
    actual_empty_mask = (b0 >= e0 ? 1 : 0) | (b1 >= e1 ? 2 : 0);
    if (actual_empty_mask == 3) return 1;
    const int ce0 = n0 & ~63, chi0 = min(e0, ce0), hlo0 = max(b0, ce0);
    const int ce1 = n1 & ~63, chi1 = min(e1, ce1), hlo1 = max(b1, ce1);
    const bool hc0 = b0 < chi0, hc1 = b1 < chi1;
    const int c_beg = (hc0 && hc1) ? min(b0, b1) : (hc0 ? b0 : (hc1 ? b1 : 0));
    const int c_end = (hc0 && hc1) ? max(chi0, chi1) : (hc0 ? chi0 : (hc1 ? chi1 : 0));
    const bool hh0 = hlo0 < e0, hh1 = hlo1 < e1;
    const int h_beg = (hh0 && hh1) ? min(hlo0, hlo1) : (hh0 ? hlo0 : (hh1 ? hlo1 : 0));
    const int h_end = (hh0 && hh1) ? max(e0, e1) : (hh0 ? e0 : (hh1 ? e1 : 0));
    int bars = 1;
    for (int base = c_beg; base < c_end; base += 16) {
        const int lc = min(16, c_end - base);
        const int nsub = (lc + 7) / 8;
        bars += 4 * nsub; // 8 per 16-key Cold Tile (down from 9!)
    }
    for (int base = h_beg; base < h_end; base += 4) {
        bars += 4;
    }
    return bars;
}

static bool run_case(const CctCase& c, std::string& err) {
    const int heads = c.kv_heads * 8;
    const int stride = c.splits * kRecord;
    const int64_t eff_pos = (c.at_val >= 0) ? c.at_val : c.pos;
    const int max_n = std::max(128, int(std::min<int64_t>(c.room, eff_pos + c.first + c.tokens + 8)));

    std::vector<float> query(size_t(c.first + c.tokens) * size_t(heads) * 256u);
    for (size_t i = 0; i < query.size(); ++i) {
        query[i] = c.extreme_neg ? (-20.0f - fabsf(det_f(uint32_t(i + 17), 15.0f))) : det_f(uint32_t(i + 17), 1.4f);
    }
    std::vector<uint8_t> kc(size_t(max_n) * size_t(c.kv_heads) * 128u);
    std::vector<uint8_t> vc(size_t(max_n) * size_t(c.kv_heads) * 128u);
    std::vector<uint16_t> ks(size_t(max_n) * size_t(c.kv_heads) * 2u);
    std::vector<uint16_t> vs(size_t(max_n) * size_t(c.kv_heads) * 2u);
    for (size_t i = 0; i < kc.size(); ++i) {
        kc[i] = uint8_t(hash_u(uint32_t(i * 3 + 5)) & 0xFFu);
        vc[i] = uint8_t(hash_u(uint32_t(i * 7 + 11)) & 0xFFu);
    }
    for (size_t i = 0; i < ks.size(); ++i) {
        ks[i] = float_to_half_bits(0.15f + fabsf(det_f(uint32_t(i + 101), 0.35f)));
        vs[i] = float_to_half_bits(0.15f + fabsf(det_f(uint32_t(i + 202), 0.35f)));
    }
    std::vector<uint16_t> hot_k(128u * size_t(c.kv_heads) * 256u);
    std::vector<uint16_t> hot_v(128u * size_t(c.kv_heads) * 256u);
    for (size_t i = 0; i < hot_k.size(); ++i) {
        hot_k[i] = float_to_half_bits(c.extreme_neg ? 12.0f : det_f(uint32_t(i + 303), 1.2f));
        hot_v[i] = float_to_half_bits(det_f(uint32_t(i + 404), 1.2f));
    }
    if (c.poison_t1_key) {
        // Poison the key index visible ONLY to t1 (not t0) so any my_cnt < load_cnt leak explodes!
        const int n0 = int(ov_visible(eff_pos, c.first + c.pair * 2 + 1, c.room));
        const int n1 = int(ov_visible(eff_pos, c.first + c.pair * 2 + 2, c.room));
        if (n1 > n0) {
            const size_t krow = size_t(n0) * size_t(c.kv_heads) + size_t(c.kh);
            if (krow * 2u + 1u < ks.size()) {
                ks[krow * 2u + 0u] = float_to_half_bits(60.0f);
                ks[krow * 2u + 1u] = float_to_half_bits(60.0f);
                vs[krow * 2u + 0u] = float_to_half_bits(60.0f);
                vs[krow * 2u + 1u] = float_to_half_bits(60.0f);
            }
            const size_t hrow = size_t(n0 & 127) * size_t(c.kv_heads) + size_t(c.kh);
            for (int d = 0; d < 256; ++d) {
                hot_k[hrow * 256u + size_t(d)] = float_to_half_bits(32.0f);
                hot_v[hrow * 256u + size_t(d)] = float_to_half_bits(32.0f);
            }
        }
    }

    const size_t rec_n = size_t(c.tokens) * size_t(heads) * size_t(stride);
    const uint32_t kSentinel = 0xDEADBEEFu;
    float sentinel_f = 0.0f;
    std::memcpy(&sentinel_f, &kSentinel, 4);
    std::vector<float> rec_ref(rec_n, sentinel_f);
    std::vector<float> rec_tst(rec_n, sentinel_f);

    const long long at_ll = static_cast<long long>(c.at_val);
    const long long* at_ptr = (c.at_val >= 0) ? &at_ll : nullptr;
    const float scale = 0.0625f;

    // 1. Reference 128T per token
    const int t0 = c.pair * 2;
    const int t1 = t0 + 1;
    ref_token_128t(query.data(), kc.data(), ks.data(), vc.data(), vs.data(),
                   hot_k.data(), hot_v.data(), rec_ref.data(),
                   heads, c.kv_heads, c.pos, at_ptr, c.room, c.first, c.tokens, c.whole,
                   scale, c.splits, stride, c.kh, c.split, t0);
    ref_token_128t(query.data(), kc.data(), ks.data(), vc.data(), vs.data(),
                   hot_k.data(), hot_v.data(), rec_ref.data(),
                   heads, c.kv_heads, c.pos, at_ptr, c.room, c.first, c.tokens, c.whole,
                   scale, c.splits, stride, c.kh, c.split, t1);

    // 2. Live 256-lane ucontext execution of extracted ov_saw_skinny_window2_hot<false>
    int actual_em = -1;
    const int exp_max_bars = expected_overlapped_barriers(c, actual_em);
    if (actual_em != c.exp_empty_mask) {
        std::ostringstream oss;
        oss << "CASE_COORD_MISMATCH actual_empty_mask=" << actual_em << " != exp=" << c.exp_empty_mask;
        err = oss.str();
        return false;
    }

    cta->run(Dim3{unsigned(c.kh), unsigned(c.split), unsigned(c.pair)}, [&]() {
        ov_saw_skinny_window2_hot<false>(
            query.data(), kc.data(), ks.data(), vc.data(), vs.data(),
            hot_k.data(), hot_v.data(), rec_tst.data(),
            heads, c.kv_heads, c.pos, at_ptr, c.room, c.first, c.tokens, c.whole,
            scale, c.splits, stride);
    });

    if (cta->bar_count > exp_max_bars) {
        std::ostringstream oss;
        oss << "BARRIER_BUDGET_EXCEEDED observed=" << cta->bar_count
            << " > expected_overlapped_max=" << exp_max_bars;
        err = oss.str();
        return false;
    }

    // 3. Bit-exact 0-ULP comparison across EVERY float in rec (including untouched sentinel regions!)
    for (size_t i = 0; i < rec_n; ++i) {
        uint32_t b_ref = 0u, b_tst = 0u;
        std::memcpy(&b_ref, &rec_ref[i], 4);
        std::memcpy(&b_tst, &rec_tst[i], 4);
        if (b_ref != b_tst) {
            std::ostringstream oss;
            oss << "BIT_MISMATCH idx=" << i << " ref=" << rec_ref[i] << " (0x" << std::hex << b_ref
                << ") tst=" << rec_tst[i] << " (0x" << b_tst << ")";
            err = oss.str();
            return false;
        }
    }
    if (c.extreme_neg) {
        for (int tt : {t0, t1}) {
            float* rbase = rec_tst.data() + size_t(tt) * size_t(heads) * size_t(stride);
            for (int hh = 0; hh < 8; ++hh) {
                const float* hdr = ov_saw_record(rbase, c.kh, hh, stride, c.split);
                if (std::isnan(hdr[0]) || std::isnan(hdr[1])) {
                    err = "EXTREME_NEG_PRODUCED_NAN";
                    return false;
                }
            }
        }
    }

    // 4. Also exercise ColdDp4a=true on the same 256-lane ucontext + tracked SMEM runtime
    //    (verifies sk_ksum sync, 0 SMEM races, barrier budget <= exp_max_bars, sentinel intactness, and numerical sanity).
    std::vector<float> rec_dp4a(rec_n, sentinel_f);
    cta->run(Dim3{unsigned(c.kh), unsigned(c.split), unsigned(c.pair)}, [&]() {
        ov_saw_skinny_window2_hot<true>(
            query.data(), kc.data(), ks.data(), vc.data(), vs.data(),
            hot_k.data(), hot_v.data(), rec_dp4a.data(),
            heads, c.kv_heads, c.pos, at_ptr, c.room, c.first, c.tokens, c.whole,
            scale, c.splits, stride);
    });
    if (cta->bar_count > exp_max_bars) {
        std::ostringstream oss;
        oss << "DP4A_BARRIER_BUDGET_EXCEEDED observed=" << cta->bar_count
            << " > expected_overlapped_max=" << exp_max_bars;
        err = oss.str();
        return false;
    }
    for (int t = 0; t < c.tokens; ++t) {
        const bool in_pair = (t == t0 || t == t1);
        const int tl = (t == t1) ? 1 : 0;
        const bool tok_empty = in_pair && ((actual_em & (1 << tl)) != 0);
        for (int hh = 0; hh < heads; ++hh) {
            for (int sp = 0; sp < c.splits; ++sp) {
                const size_t base_off = (size_t(t) * size_t(heads) + size_t(hh)) * size_t(stride) + size_t(sp) * size_t(kRecord);
                const bool is_my_slot = in_pair && ((hh / 8) == c.kh) && (sp == c.split);
                if (!is_my_slot) {
                    for (int k = 0; k < kRecord; ++k) {
                        uint32_t b_ref = 0u, b_dp = 0u;
                        std::memcpy(&b_ref, &rec_ref[base_off + size_t(k)], 4);
                        std::memcpy(&b_dp, &rec_dp4a[base_off + size_t(k)], 4);
                        if (b_ref != b_dp) {
                            err = "DP4A_OOB_SLOT_CORRUPTED";
                            return false;
                        }
                    }
                    continue;
                }
                if (tok_empty) {
                    for (int k = 0; k < kRecord; ++k) {
                        uint32_t b_ref = 0u, b_dp = 0u;
                        std::memcpy(&b_ref, &rec_ref[base_off + size_t(k)], 4);
                        std::memcpy(&b_dp, &rec_dp4a[base_off + size_t(k)], 4);
                        if (b_ref != b_dp) {
                            err = "DP4A_EMPTY_SENTINEL_CORRUPTED";
                            return false;
                        }
                    }
                } else {
                    const float ref_m = rec_ref[base_off + 0u];
                    const float dp_m  = rec_dp4a[base_off + 0u];
                    if (std::isnan(dp_m) || std::isnan(rec_dp4a[base_off + 1u])) {
                        err = "DP4A_PRODUCED_NAN";
                        return false;
                    }
                    if (!c.extreme_neg && std::isfinite(ref_m)) {
                        const float tol = fmaxf(0.6f, 0.08f * fabsf(ref_m));
                        if (fabsf(dp_m - ref_m) > tol) {
                            std::ostringstream oss;
                            oss << "DP4A_MAX_DRIFT ref_m=" << ref_m << " dp_m=" << dp_m << " tol=" << tol;
                            err = oss.str();
                            return false;
                        }
                    }
                }
            }
        }
    }
    return true;
}

int main(int argc, char** argv) {
    auto rt = std::make_unique<Cta256Runtime>();
    cta = rt.get();
    const int n = int(sizeof(kCases) / sizeof(kCases[0]));
    int beg = 0, end = n;
    if (argc >= 2 && std::string(argv[1]) == "--count") {
        std::printf("%d\n", n);
        return 0;
    }
    if (argc >= 2) {
        const int idx = std::atoi(argv[1]);
        if (idx < 0 || idx >= n) return 2;
        beg = idx;
        end = idx + 1;
    }
    for (int i = beg; i < end; ++i) {
        std::string err;
        try {
            if (!run_case(kCases[i], err)) {
                std::fprintf(stderr, "FAIL case[%d] %s: %s\n", i, kCases[i].name, err.c_str());
                return 1;
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "EXC case[%d] %s: %s\n", i, kCases[i].name, ex.what());
            return 1;
        }
    }
    return 0;
}
'''


def _extract_brace_block(text: str, open_idx: int) -> tuple[int, int]:
    assert text[open_idx] == "{"
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return open_idx, i + 1
    raise AssertionError("unmatched '{' in block extraction")


def _strip_shared_blocks(clean: str) -> str:
    out: list[str] = []
    pos = 0
    for m in re.finditer(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\b", clean):
        if m.start() < pos:
            continue
        out.append(clean[pos:m.start()])
        i = m.end()
        brace_depth = 0
        while i < len(clean):
            ch = clean[i]
            if ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth -= 1
            elif ch == ";" and brace_depth == 0:
                i += 1
                break
            i += 1
        pos = i
    out.append(clean[pos:])
    return "".join(out)


def build_cta_witness_cpp(src_text: str, mutant: str | None = None) -> str:
    helpers = [
        extract_definition(src_text, "ov_s4_unpack_nib"),
        extract_definition(src_text, "ov_visible"),
        extract_definition(src_text, "ov_saw_dot_s4_f4_half"),
        extract_definition(src_text, "ov_saw_accum_v4_f4"),
        "struct OvSawQ16 { uint4 lo, hi; uint32_t sum; float scale; };",
        extract_definition(src_text, "ov_saw_pack4_u16"),
        extract_definition(src_text, "ov_saw_quant_q128_u16_pair"),
        extract_definition(src_text, "ov_saw_xor_and_sum_u4"),
        extract_definition(src_text, "ov_saw_dot_u4_dp4a_half"),
        extract_definition(src_text, "ov_saw_record"),
        extract_definition(src_text, "ov_saw_dot_f16x8"),
        extract_definition(src_text, "ov_saw_split_range"),
    ]
    ksrc = extract_definition(src_text, KERNEL_NAME)
    if mutant in ("M1_v0_load_before_kdot_sync", "M2_drop_v0_overlap_keep_skip", "M2b_v0_overlap_gated_by_my_act"):
        m_hdr = re.search(
            r"(\s*__syncthreads\(\);\s*\n\s*\}\s*\n)(\s*// Overlap Cold V[^\n]*\n\s*)\{",
            ksrc,
        )
        assert m_hdr is not None, f"{mutant} anchor not found"
        b_start, b_end = _extract_brace_block(ksrc, m_hdr.end() - 1)
        v0_code = ksrc[b_start:b_end]
        if mutant == "M1_v0_load_before_kdot_sync":
            # Move Cold V0 overlap load BEFORE the closing __syncthreads() of the K-dot sub_off loop -> SMEM WAR/RAW race!
            ksrc = ksrc[:m_hdr.start()] + "\n" + v0_code + "\n__syncthreads();\n}\n" + ksrc[b_end:]
        elif mutant == "M2_drop_v0_overlap_keep_skip":
            # Delete the Cold V0 overlap block while keeping `if (sub_off > 0)` -> reads stale K codes as V0!
            ksrc = ksrc[:m_hdr.end(1)] + "\n" + ksrc[b_end:]
        else:
            # Gate Cold V0 overlap load by `if (my_act)` -> breaks devil_n0_63_hot_n1_64_cold where t0 has my_act==false!
            ksrc = ksrc[:m_hdr.end(1)] + "\nif (my_act) " + v0_code + "\n" + ksrc[b_end:]
    elif mutant == "M3_break_empty_mask_single":
        # Break single-token empty() fast exit so empty token writes garbage acc/top/sum
        ksrc = mutate_once(ksrc, r"if\s*\(\s*empty\(\)\s*\)", "if (false)", "M3_break_empty_single")
    elif mutant == "M3b_invert_empty_mask_bit":
        # Invert (1u << tloc) -> (1u << (1 - tloc)) -> wipes active t0 and clobbers empty t1 on empty_mask==2
        ksrc = mutate_once(
            ksrc,
            r"\(sa\.empty_mask\s*&\s*\(1u\s*<<\s*tloc\)\)",
            "(sa.empty_mask & (1u << (1 - tloc)))",
            "M3b_invert_empty_bit",
        )
    elif mutant == "M5a_leak_t1_hot_key_into_t0":
        # Corrupt Hot my_cnt to h_load_cnt so t0 attends to t1's poisoned hot key in the same 4-key HotTile!
        ksrc = mutate_once(
            ksrc,
            r"const int my_cnt = \(base >= sa\.h_lo\[tloc\] && base < sa\.h_hi\[tloc\]\)\s*\?\s*min\(HotTile, sa\.h_hi\[tloc\] - base\)\s*:\s*0;",
            "const int my_cnt = (base >= sa.h_lo[tloc] && base < sa.h_hi[tloc]) ? h_load_cnt : 0;",
            "M5a_leak_hot_cnt",
        )
    elif mutant == "M5b_leak_t1_cold_tail_into_t0":
        # Drop per-token c_hi[tloc] guard in Cold loop so t0 eats t1's extra Cold tail [192..256)!
        ksrc = mutate_once(
            ksrc,
            r"const int my_cnt = \(base >= sa\.c_lo\[tloc\] && base < sa\.c_hi\[tloc\]\)\s*\?\s*min\(Tile, sa\.c_hi\[tloc\] - base\)\s*:\s*0;",
            "const int my_cnt = (base >= sa.c_lo[tloc] && base < sa.c_end) ? load_cnt : 0;",
            "M5b_leak_cold_tail",
        )
    elif mutant == "M8_drop_softmax_sync_before_v0":
        # Remove the Cold-segment __syncthreads() right after Softmax (uniquely anchored by following `if (my_act)`) -> SMEM RAW race!
        ksrc = mutate_once(
            ksrc,
            r"(if\s*\(lane\s*==\s*0\)\s*shrink\[tloc\]\[hh\]\s*=\s*factor;\s*\n\s*\}\s*\n\s*\}\s*\n)\s*__syncthreads\(\);(\s*\n\s*if\s*\(my_act\))",
            r"\1\2",
            "M8_drop_softmax_sync",
        )
    elif mutant == "M9_regress_v0_barrier_budget":
        # Regress `if (sub_off > 0)` to `if (true)` -> 0-ULP correct but blows 9->8 overlapped barrier budget!
        ksrc = mutate_once(ksrc, r"if\s*\(\s*sub_off\s*>\s*0\s*\)", "if (true)", "M9_regress_v0_barrier")

    dev_code = "\n".join(helpers) + "\n" + HELPER_OVERRIDES + "\n" + rewrite_kernel_for_tracked_cta(ksrc)
    return CTA_HARNESS_HEADER + "\n" + dev_code + "\n" + CTA_DRIVER_CPP


def audit_static_r1(ksrc: str) -> list[str]:
    errs: list[str] = []
    clean = strip_comments(ksrc)
    if "__launch_bounds__(256, 4)" not in clean:
        errs.append("R1_LAUNCH_BOUNDS: missing __launch_bounds__(256, 4)")
    if re.search(r"\batomic[A-Za-z0-9_]*\s*\(", clean):
        errs.append("R1_ATOMICS: kernel contains forbidden atomic call")
    for dbl in ("w01_next", "sk_s_next", "word_next", "norm_next"):
        if re.search(rf"\b{dbl}\b", clean):
            errs.append(f"R1_DOUBLE_BUF: Cold double-buffer variable '{dbl}' still present")
    if not re.search(r"__shared__\s+struct\s*\{[^}]*\}\s*s_args\s*;", clean, flags=re.DOTALL):
        errs.append("R1_S_ARGS: missing compact __shared__ s_args struct")
    if not re.search(r"const\s+volatile\s+auto\s*&\s*\w+\s*=\s*s_args\s*;", clean):
        errs.append("R1_VOLATILE_S_ARGS: missing const volatile auto& s_args barrier against cross-phase LICM")
    if "if (sub_off > 0)" not in clean or "scnt0" not in clean:
        errs.append("R1_V0_OVERLAP: missing Cold V sub_off==0 overlap with Softmax barrier")
    # Check no large local stack arrays outside __shared__ (acc[8][2], top[2], sum[2] are allowed)
    no_shared = _strip_shared_blocks(clean)
    for m in re.finditer(r"(?:float|uint32_t|int|uint4|uint2|float4)\s+(\w+)\s*\[([^\]]+)\](?:\[([^\]]+)\])?\s*(?:=|;|{)", no_shared):
        name = m.group(1)
        if name not in ("acc", "top", "sum"):
            errs.append(f"R1_LOCAL_ARRAY: unexpected local array '{name}'")
    return errs


def measure_shared_bytes(ksrc: str) -> tuple[int, int]:
    shared_decls = extract_shared_decls(ksrc)
    cpp = (
        "#include <cstdint>\n#include <cstdio>\n"
        "struct alignas(16) uint4 { uint32_t x, y, z, w; };\n"
        "template<bool ColdDp4a>\nstruct SmemProbe {\n"
        "  static constexpr int Tile = 16;\n"
        "  static constexpr int HotTile = 4;\n"
        "  static constexpr int SubTile = 8;\n"
        + shared_decls
        + "\n};\n"
        'int main() { std::printf("%zu %zu\\n", sizeof(SmemProbe<false>), sizeof(SmemProbe<true>)); return 0; }\n'
    )
    exe = compile_cached_cpp(cpp, "qsa_kv2_smem")
    out = subprocess.run([str(exe)], text=True, capture_output=True, check=True).stdout.strip()
    a, b = (int(x) for x in out.split())
    return a, b


class TestWaveCdm10aQsaSharedKv2(unittest.TestCase):
    src_text: str
    kernel_src: str
    base_cta_exe: pathlib.Path
    env_exe: pathlib.Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.src_text = SRC.read_text(encoding="utf-8")
        cls.kernel_src = extract_definition(cls.src_text, KERNEL_NAME)
        cls.base_cta_exe = compile_cached_cpp(build_cta_witness_cpp(cls.src_text, mutant=None), "qsa_kv2_cta_base")

        env_fn = extract_definition(cls.src_text, ENV_FN_NAME)
        env_cpp = (
            "#include <cstdio>\n#include <cstdlib>\n"
            + env_fn
            + '\nint main() { std::printf("%d\\n", ov_musa_qsa_shared_kv2_mode()); return 0; }\n'
        )
        cls.env_exe = compile_cached_cpp(env_cpp, "qsa_kv2_env")

    def test_r1_static_launch_bounds_smem_cliff_and_env_contract(self) -> None:
        errs = audit_static_r1(self.kernel_src)
        self.assertEqual(errs, [], f"R1 static audit failed: {errs}")

        sm_f, sm_t = measure_shared_bytes(self.kernel_src)
        self.assertLessEqual(sm_f, 2540, f"ColdDp4a=false raw SMEM {sm_f} B exceeds 2,540 B cliff budget")
        self.assertLessEqual(sm_t, 2540, f"ColdDp4a=true raw SMEM {sm_t} B exceeds 2,540 B cliff budget")
        self.assertLessEqual(sm_f + 532, 3072, f"ColdDp4a=false ELF SMEM est {sm_f+532} B exceeds 3,072 B")

        # Verify HERD_MUSA_QSA_SHARED_KV2 0/1/2 contract preserved (m10v / m10t2 compatible)
        env_table = [
            (None, "0"), ("", "0"), ("0", "0"), ("1", "1"), ("2", "2"),
            ("3", "0"), ("yes", "0"), ("10", "0"), (" 1", "0"),
        ]
        for raw, exp in env_table:
            env = os.environ.copy()
            if raw is None:
                env.pop(ENV_NAME, None)
            else:
                env[ENV_NAME] = raw
            p = subprocess.run([str(self.env_exe)], env=env, text=True, capture_output=True, check=True, timeout=10)
            self.assertEqual(p.stdout.strip(), exp, f"{ENV_NAME}={raw!r} got {p.stdout.strip()!r}, expected {exp!r}")

    def test_r2_live_cta256_cct_0ulp_and_tracked_smem_races(self) -> None:
        # Execute ALL constrained combinatorial cases on live 256-lane ucontext + byte-tracked SMEM binary
        cnt_out = subprocess.run([str(self.base_cta_exe), "--count"], text=True, capture_output=True, check=True, timeout=10).stdout.strip()
        n_cases = int(cnt_out)
        self.assertEqual(n_cases, 15, f"expected 15 CCT cases, got {n_cases}")
        for idx in range(n_cases):
            p = subprocess.run([str(self.base_cta_exe), str(idx)], text=True, capture_output=True, timeout=30)
            self.assertEqual(
                p.returncode, 0,
                f"CCT case[{idx}] failed on production {KERNEL_NAME}: rc={p.returncode}, stderr={p.stderr}",
            )

    def test_r3_adversarial_single_fault_mutants(self) -> None:
        # Dynamic 256-lane CTA single-fault mutants (all 9 MUST fail with exact failure signature)
        dynamic_mutants = [
            ("M1_v0_load_before_kdot_sync",     0,  ("SMEM_WAR_RACE", "SMEM_RAW_RACE")),
            ("M2_drop_v0_overlap_keep_skip",    0,  ("BIT_MISMATCH",)),
            ("M2b_v0_overlap_gated_by_my_act",  8,  ("BIT_MISMATCH",)),
            ("M3_break_empty_mask_single",      5,  ("BIT_MISMATCH",)),
            ("M3b_invert_empty_mask_bit",       6,  ("BIT_MISMATCH",)),
            ("M5a_leak_t1_hot_key_into_t0",    13,  ("BIT_MISMATCH",)),
            ("M5b_leak_t1_cold_tail_into_t0",  14,  ("BIT_MISMATCH",)),
            ("M8_drop_softmax_sync_before_v0",  0,  ("SMEM_RAW_RACE", "SMEM_UNINIT_READ")),
            ("M9_regress_v0_barrier_budget",    0,  ("BARRIER_BUDGET_EXCEEDED",)),
        ]
        for mname, case_idx, exp_sigs in dynamic_mutants:
            mcpp = build_cta_witness_cpp(self.src_text, mutant=mname)
            mexe = compile_cached_cpp(mcpp, f"qsa_kv2_mut_{mname}")
            p = subprocess.run([str(mexe), str(case_idx)], text=True, capture_output=True, timeout=30)
            self.assertNotEqual(p.returncode, 0, f"Mutant {mname} SURVIVED case[{case_idx}]!")
            self.assertTrue(
                any(sig in p.stderr for sig in exp_sigs),
                f"Mutant {mname} failed with unexpected stderr: {p.stderr!r} (expected one of {exp_sigs})",
            )

        # Static / SMEM cliff single-fault mutants
        # M4: bloat s_args by +64 B -> exceeds 2,540 B cliff
        m4_ksrc = mutate_once(
            self.kernel_src,
            r"(unsigned\s+empty_mask\s*;)",
            r"\1 uint64_t bloat_pad[8];",
            "M4_bloat_s_args",
        )
        sm_f4, _ = measure_shared_bytes(m4_ksrc)
        self.assertGreater(sm_f4, 2540, "M4 bloated s_args must exceed 2,540 B cliff budget")

        # M6: revert __launch_bounds__(256, 4) -> (256, 2)
        m6_ksrc = mutate_once(self.kernel_src, r"__launch_bounds__\(256,\s*4\)", "__launch_bounds__(256, 2)", "M6_lb")
        self.assertTrue(any("R1_LAUNCH_BOUNDS" in e for e in audit_static_r1(m6_ksrc)), "M6 survived R1 audit")

        # M7: reintroduce Cold K double-buffer w01_next
        m7_ksrc = mutate_once(
            self.kernel_src,
            r"(const uint2 w01 = sk_u64\[i \* 16 \+ l16\];)",
            r"\1 uint2 w01_next = w01; (void)w01_next;",
            "M7_dbl_buf",
        )
        self.assertTrue(any("R1_DOUBLE_BUF" in e for e in audit_static_r1(m7_ksrc)), "M7 survived R1 audit")


if __name__ == "__main__":
    unittest.main()
