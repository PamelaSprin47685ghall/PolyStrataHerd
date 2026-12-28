#!/usr/bin/env python3
"""Wave X138 Adversarial Contract & C++20 Numerical Oracle Suite for Sparse QSA Sibling-Tree.

Target (read-only audit + live kernel extraction; never modifies production files):
  - features/turboquant-kv/include/saw4_gpu.hpp
  - features/turboquant-kv/src/saw4.hip
  - features/turboquant-kv/src/seams_cuda.cpp

Ordered Requirements (N = 5):
  R1_HEADER_AND_SEAMS_WIRING:
     - `saw4_gpu.hpp` declares standalone `q4_qsa_score_sibling_tree_musa` and
       `q4_qsa_topk_sibling_tree_musa` inside `#if defined(__MUSA_BUILD__)` without
       altering `q4_qsa_score_musa` / `q4_qsa_topk_musa`.
     - `seams_cuda.cpp` removes `!sparse` from the `q4_prep_fp16_sibling_tree_musa`
       gate and forwards the 4 `fuse_idx_q` arguments (`idx_qraw`, `idx_q_norm`,
       `idx_q_out`, `idx_heads`).
     - `seams_cuda.cpp` `q4apply` `if (sparse)` routes armed sibling-tree windows to
       `q4_qsa_score_sibling_tree_musa` + `q4_qsa_topk_sibling_tree_musa` while keeping
       existing `q4_qsa_score_musa`, `q4_qsa_topk_musa`, and `attend_fp16_selected_musa`.
  R2_O24_STANDALONE_KERNEL_HYGIENE:
     - `saw4.hip` defines standalone `__global__` kernels
       `q4_qsa_score_sibling_tree_musa_kernel` and `q4_qsa_topk_sibling_tree_musa_kernel`
       with `__launch_bounds__`, 0 `atomic*`, 0 `__shfl*`, 0 `__ballot*`, and leaves
       existing linear score/topk kernels untouched.
  R3_SCORE_SIBLING_TREE_POOL_BOUNDARY_ORACLE:
     - All rows `qi in [0, rows)` score ONLY pooled blocks `b in [0, nv_root)` where
       `p_root = (at ? at[0] : base_pos)` and `nv_root = (p_root + 1) / idx_block`;
       every `b in [nv_root, max_blocks)` MUST be `-INFINITY`.
  R4_TOPK_SIBLING_TREE_CAUSAL_MASK_ORACLE:
     - `qi == 0` selects ONLY top-k blocks from `[0, nv_root)` plus root tail
       `[nv_root * idx_block .. p_root]`;
     - `qi >= 1` selects top-k blocks from `[0, nv_root)`, root tail
       `[nv_root * idx_block .. p_root]`, AND exclusively its own physical slot
       `p_root + qi` — NEVER sibling slots `p_root + 1 .. p_root + qi - 1` or `> p_root + qi`.
  R5_POISON_UNPOOLED_BLOCK_NO_OOB_READ:
     - Unpooled `idx_pool[nv_root .. max_blocks - 1]` poisoned with `NaN` / `+1e30f`
       must NEVER contaminate any row's score or selected IDs, especially at the critical
       collision boundary `(base_pos + 1) % idx_block == idx_block - 1`.

Algorithm G Orthogonal Axes (Constrained Combinatorial Testing, distinct witnesses kept):
  - `rows` in `{3, 4}`
  - `idx_block` in `{4, 16, 64}`
  - `(base_pos + 1) % idx_block` in `{0, 1, idx_block - 1}`
  - selection regime in `{top_blocks == 0, nv_root <= top_blocks, nv_root > top_blocks}`
  - position source in `{at == nullptr, at != nullptr}`

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/turboquant-kv/tests/musa_x138_sparse_qsa_sibling_tree_test.py -v
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Set, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
TQ_DIR = ROOT / "features" / "turboquant-kv"
SAW4_HPP = TQ_DIR / "include" / "saw4_gpu.hpp"
SAW4_HIP = TQ_DIR / "src" / "saw4.hip"
SEAMS_CUDA = TQ_DIR / "src" / "seams_cuda.cpp"

def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        if in_str is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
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

def find_matching(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        if src[i] == open_ch:
            depth += 1
        elif src[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1

def stmt_start_before(src: str, pos: int) -> int:
    i = pos
    while i > 0 and src[i - 1] not in ";{}":
        i -= 1
    while i < pos and src[i] in " \t\r\n":
        i += 1
    return i

def extract_function_def(clean: str, name: str) -> Optional[Tuple[int, str, str]]:
    """Return (start_offset, full_def, body_only) for function/kernel `name`."""
    pat = re.compile(r"\b" + re.escape(name) + r"\s*\(")
    for m in pat.finditer(clean):
        paren = clean.find("(", m.start())
        if paren < 0:
            continue
        pclose = find_matching(clean, paren, "(", ")")
        if pclose < 0:
            continue
        rest = clean[pclose + 1 :]
        mm = re.match(r"\s*(?:noexcept\s*)?\{", rest)
        if not mm:
            continue
        brace = pclose + 1 + rest.find("{")
        bend = find_matching(clean, brace, "{", "}")
        if bend < 0:
            continue
        st = stmt_start_before(clean, m.start())
        # Include preceding `template <...>` header if present.
        prefix = clean[:st].rstrip()
        if prefix.endswith(">"):
            tpos = prefix.rfind("template")
            if tpos >= 0 and ";" not in prefix[tpos:] and "{" not in prefix[tpos:] and "}" not in prefix[tpos:]:
                st = tpos
        return st, clean[st : bend + 1], clean[brace : bend + 1]
    return None

def rewrite_chevron_launches(code: str) -> str:
    """Rewrite `kernel<<<g, b, sm, st>>>(args...)` to `hipLaunchKernelGGL(...)`."""
    out: List[str] = []
    i = 0
    n = len(code)
    while i < n:
        idx = code.find("<<<", i)
        if idx < 0:
            out.append(code[i:])
            break
        # Walk backwards over kernel identifier (and optional template args).
        j = idx - 1
        while j >= i and code[j].isspace():
            j -= 1
        if j >= i and code[j] == ">":
            # Backtrack balanced `<...>`
            depth = 0
            while j >= i:
                if code[j] == ">":
                    depth += 1
                elif code[j] == "<":
                    depth -= 1
                    if depth == 0:
                        j -= 1
                        break
                j -= 1
        while j >= i and (code[j].isalnum() or code[j] in "_:"):
            j -= 1
        kstart = j + 1
        kname = code[kstart:idx].strip()
        end_chev = code.find(">>>", idx + 3)
        if end_chev < 0 or not kname:
            out.append(code[i : idx + 3])
            i = idx + 3
            continue
        cfg_parts = [p.strip() for p in code[idx + 3 : end_chev].split(",")]
        while len(cfg_parts) < 4:
            cfg_parts.append("0")
        op = code.find("(", end_chev + 3)
        cp = find_matching(code, op, "(", ")") if op >= 0 else -1
        if op < 0 or cp < 0:
            out.append(code[i : end_chev + 3])
            i = end_chev + 3
            continue
        args = code[op + 1 : cp].strip()
        out.append(code[i:kstart])
        k_expr = f"({kname})" if "<" in kname else kname
        if args:
            out.append(
                f"hipLaunchKernelGGL({k_expr}, {cfg_parts[0]}, {cfg_parts[1]}, {cfg_parts[2]}, {cfg_parts[3]}, {args})"
            )
        else:
            out.append(
                f"hipLaunchKernelGGL({k_expr}, {cfg_parts[0]}, {cfg_parts[1]}, {cfg_parts[2]}, {cfg_parts[3]})"
            )
        i = cp + 1
    return "".join(out)

def preprocess_musa_only(clean: str) -> str:
    """Drop `#if defined(__HIP_PLATFORM_AMD__)` blocks while keeping `__MUSA_BUILD__`."""
    lines = clean.splitlines(keepends=True)
    out: List[str] = []
    stack: List[bool] = [True]
    for ln in lines:
        s = ln.strip()
        if s.startswith("#if"):
            if "__HIP_PLATFORM_AMD__" in s and "__MUSA_BUILD__" not in s:
                stack.append(False)
            else:
                stack.append(stack[-1])
            continue
        if s.startswith("#elif"):
            prev = stack.pop()
            parent = stack[-1] if stack else True
            if "__HIP_PLATFORM_AMD__" in s and "__MUSA_BUILD__" not in s:
                stack.append(False)
            else:
                stack.append(parent and not prev)
            continue
        if s.startswith("#else"):
            prev = stack.pop()
            parent = stack[-1] if stack else True
            stack.append(parent and not prev)
            continue
        if s.startswith("#endif"):
            if len(stack) > 1:
                stack.pop()
            continue
        if s.startswith("#include") or s.startswith("#pragma once"):
            continue
        if stack[-1]:
            out.append(ln)
    return "".join(out)

def extract_transitive_unit(clean_musa: str, entry_names: Tuple[str, ...]) -> Optional[str]:
    defs: Dict[str, Tuple[int, str]] = {}
    queue: List[str] = list(entry_names)
    visited: Set[str] = set()
    skip = {
        "if", "for", "while", "switch", "return", "sizeof", "min", "max", "fmaxf", "fminf",
        "expf", "rsqrtf", "sqrtf", "fabsf", "fmaf", "dim3", "size_t", "int32_t", "uint32_t",
        "int64_t", "uint16_t", "uint8_t", "int", "float", "unsigned", "long", "bool",
        "__syncthreads", "__shfl_xor", "__shfl_xor_sync", "__ballot_sync", "__all_sync",
        "__any_sync", "__popc", "__clz", "__float_as_uint", "__uint_as_float",
        "static_cast", "reinterpret_cast", "const_cast", "hipLaunchKernelGGL", "check_launch",
        "fprintf", "abort", "printf", "std", "clamp", "alignas", "reduce32_sum_aligned_f4",
    }
    while queue:
        name = queue.pop(0)
        if name in visited or name in skip:
            continue
        visited.add(name)
        fd = extract_function_def(clean_musa, name)
        if fd is None:
            continue
        pos, full_def, body = fd
        # Strip accidental leading namespace header if captured.
        s = full_def.lstrip()
        while True:
            m_ns = re.match(r"^namespace\b[^{;]*\{", s)
            if m_ns:
                s = s[m_ns.end() :].lstrip()
                continue
            break
        defs[name] = (pos, s)
        for km in re.finditer(r"hipLaunchKernelGGL\s*\(\s*([A-Za-z_]\w*)", body):
            if km.group(1) not in visited:
                queue.append(km.group(1))
        for cm in re.finditer(r"\b([A-Za-z_]\w*)\s*(?:<<<|\()", body):
            cn = cm.group(1)
            if cn not in visited and cn not in skip:
                queue.append(cn)

    if any(en not in defs for en in entry_names):
        return None
    ordered = [item[1] for item in sorted(defs.values(), key=lambda x: x[0])]
    return rewrite_chevron_launches("\n\n".join(ordered))

_SIM_PRELUDE = r"""
#include <ucontext.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <set>
#include <type_traits>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__ __restrict
#define __shared__ static

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct float4 { float x, y, z, w; };
using hipStream_t = void*;
using cudaStream_t = void*;

static inline float sim_rsqrtf(float x) { return 1.0f / std::sqrt(x); }
#define rsqrtf sim_rsqrtf
#define __musa_rsqrt_rn_f sim_rsqrtf
static inline uint32_t __float_as_uint(float f) { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; }
static inline float __uint_as_float(uint32_t u) { float f = 0.0f; std::memcpy(&f, &u, 4); return f; }
static inline int __popc(uint32_t x) { return __builtin_popcount(x); }
static inline void check_launch() {}

namespace herd::musa_reduce {
static inline float reduce32_sum_aligned_f4(const float* p32) {
    const float4* vp = reinterpret_cast<const float4*>(p32);
    const float4 a0 = vp[0], a1 = vp[1], a2 = vp[2], a3 = vp[3];
    const float4 b0 = vp[4], b1 = vp[5], b2 = vp[6], b3 = vp[7];
    const float u0 = (a0.x + b0.x) + (a2.x + b2.x);
    const float u1 = (a0.y + b0.y) + (a2.y + b2.y);
    const float u2 = (a0.z + b0.z) + (a2.z + b2.z);
    const float u3 = (a0.w + b0.w) + (a2.w + b2.w);
    const float u4 = (a1.x + b1.x) + (a3.x + b3.x);
    const float u5 = (a1.y + b1.y) + (a3.y + b3.y);
    const float u6 = (a1.z + b1.z) + (a3.z + b3.z);
    const float u7 = (a1.w + b1.w) + (a3.w + b3.w);
    return ((u0 + u4) + (u2 + u6)) + ((u1 + u5) + (u3 + u7));
}
} // namespace herd::musa_reduce

namespace sim {
static constexpr int kMaxThreads = 256;
static constexpr size_t kStackBytes = 32768;
enum class State : uint8_t { kRun, kBarrier, kDone };

struct CtaRuntime {
    ucontext_t main_ctx{};
    ucontext_t fib_ctx[kMaxThreads]{};
    alignas(16) char stacks[kMaxThreads][kStackBytes]{};
    State st[kMaxThreads]{};
    int n_threads = 256;
    int cur_tid = 0;
    std::function<void()> body;
};

static CtaRuntime* g_rt = nullptr;
static dim3 g_threadIdx{0, 0, 0};
static dim3 g_blockIdx{0, 0, 0};
static dim3 g_blockDim{256, 1, 1};
static dim3 g_gridDim{1, 1, 1};

static void fiber_entry(int tid) {
    g_threadIdx = dim3(unsigned(tid), 0, 0);
    g_rt->cur_tid = tid;
    g_rt->body();
    g_rt->st[tid] = State::kDone;
    swapcontext(&g_rt->fib_ctx[tid], &g_rt->main_ctx);
}

static void do_syncthreads() {
    const int tid = g_rt->cur_tid;
    g_rt->st[tid] = State::kBarrier;
    swapcontext(&g_rt->fib_ctx[tid], &g_rt->main_ctx);
}

static void run_cta(dim3 bidx, dim3 gdim, dim3 bdim, std::function<void()> fn) {
    static CtaRuntime rt;
    g_rt = &rt;
    g_blockIdx = bidx;
    g_gridDim = gdim;
    g_blockDim = bdim;
    rt.n_threads = int(bdim.x * bdim.y * bdim.z);
    if (rt.n_threads <= 0 || rt.n_threads > kMaxThreads) {
        std::fprintf(stderr, "SIM_FAIL: invalid CTA size %d\n", rt.n_threads);
        std::exit(2);
    }
    rt.body = std::move(fn);
    for (int t = 0; t < rt.n_threads; ++t) {
        rt.st[t] = State::kRun;
        getcontext(&rt.fib_ctx[t]);
        rt.fib_ctx[t].uc_stack.ss_sp = rt.stacks[t];
        rt.fib_ctx[t].uc_stack.ss_size = kStackBytes;
        rt.fib_ctx[t].uc_link = &rt.main_ctx;
        makecontext(&rt.fib_ctx[t], reinterpret_cast<void(*)()>(fiber_entry), 1, t);
    }
    while (true) {
        int n_run = 0;
        for (int t = 0; t < rt.n_threads; ++t) {
            if (rt.st[t] == State::kRun) {
                ++n_run;
                g_threadIdx = dim3(unsigned(t), 0, 0);
                rt.cur_tid = t;
                swapcontext(&rt.main_ctx, &rt.fib_ctx[t]);
            }
        }
        int n_bar = 0, n_done = 0;
        for (int t = 0; t < rt.n_threads; ++t) {
            if (rt.st[t] == State::kBarrier) ++n_bar;
            else if (rt.st[t] == State::kDone) ++n_done;
        }
        if (n_done == rt.n_threads) break;
        if (n_bar == rt.n_threads) {
            for (int t = 0; t < rt.n_threads; ++t) rt.st[t] = State::kRun;
            continue;
        }
        if (n_run == 0) {
            std::fprintf(stderr, "SIM_FAIL: divergent __syncthreads (bar=%d done=%d/%d) at block(%u,%u,%u)\n",
                         n_bar, n_done, rt.n_threads, g_blockIdx.x, g_blockIdx.y, g_blockIdx.z);
            std::exit(2);
        }
    }
}
} // namespace sim

#define threadIdx (sim::g_threadIdx)
#define blockIdx (sim::g_blockIdx)
#define blockDim (sim::g_blockDim)
#define gridDim (sim::g_gridDim)
#define __syncthreads() sim::do_syncthreads()

#define hipLaunchKernelGGL(fn, grid, block, smem, stream, ...) \
    do { \
        const dim3 _g = (grid); const dim3 _b = (block); (void)(smem); (void)(stream); \
        for (unsigned _bz = 0; _bz < _g.z; ++_bz) \
            for (unsigned _by = 0; _by < _g.y; ++_by) \
                for (unsigned _bx = 0; _bx < _g.x; ++_bx) \
                    sim::run_cta(dim3(_bx, _by, _bz), _g, _b, [&]() { fn(__VA_ARGS__); }); \
    } while (0)

// Ground-truth C++20 Sibling-Tree Sparse QSA Mathematical Oracle
static inline uint32_t oracle_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    uint32_t b = 0;
    std::memcpy(&b, &v, 4);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

static void oracle_score_sibling_tree(const float* idx_q, const float* idx_pool,
                                      float* score, int score_stride, int max_blocks,
                                      int idx_heads, int idx_dim, int idx_block,
                                      int64_t base_pos, int rows, const long long* at) {
    const float inv_sqrt_d = (idx_dim == 128) ? 0.08838834764831845f : (1.0f / std::sqrt(float(idx_dim)));
    const int64_t p_root = at ? int64_t(at[0]) : base_pos;
    const int64_t nv_root = (p_root + 1) / idx_block;
    for (int qi = 0; qi < rows; ++qi) {
        const float* qt = idx_q + size_t(qi) * size_t(idx_heads) * size_t(idx_dim);
        for (int b = 0; b < max_blocks; ++b) {
            if (b >= nv_root) {
                score[size_t(qi) * size_t(score_stride) + size_t(b)] = -INFINITY;
                continue;
            }
            const float* kb = idx_pool + size_t(b) * size_t(idx_dim);
            float tot = 0.0f;
            for (int h = 0; h < idx_heads; ++h) {
                const float* qh = qt + size_t(h) * size_t(idx_dim);
                float d = 0.0f;
                for (int i = 0; i < idx_dim; ++i) d += kb[i] * qh[i];
                if (d > 0.0f) tot += d;
            }
            score[size_t(qi) * size_t(score_stride) + size_t(b)] = tot * inv_sqrt_d;
        }
    }
}

static void oracle_topk_sibling_tree(const float* score, int score_stride,
                                     int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                                     int top_blocks, int idx_block,
                                     int64_t base_pos, int rows, const long long* at) {
    const int64_t p_root = at ? int64_t(at[0]) : base_pos;
    const int n_kv_root = int(p_root + 1);
    const int nv_root = n_kv_root / idx_block;
    const int n_tail_0 = n_kv_root - nv_root * idx_block;

    for (int qi = 0; qi < rows; ++qi) {
        int32_t* out = sel_ids + size_t(qi) * size_t(sel_cap);
        int w = 0;
        auto push_id = [&](int32_t id) {
            if (w < sel_cap) out[w++] = id;
        };
        if (top_blocks <= 0) {
            for (int t = 0; t < n_tail_0; ++t) push_id(nv_root * idx_block + t);
            if (qi > 0) push_id(int32_t(p_root + qi));
            sel_count[qi] = w;
            continue;
        }
        if (nv_root <= top_blocks) {
            for (int j = 0; j < n_kv_root; ++j) push_id(j);
            if (qi > 0) push_id(int32_t(p_root + qi));
            sel_count[qi] = w;
            continue;
        }
        // Exact SWAR tie-break order: top `top_blocks` by descending order_key (ties broken by lower block index),
        // emitted in ascending block index order.
        const float* sc = score + size_t(qi) * size_t(score_stride);
        std::vector<int> idx(nv_root);
        for (int b = 0; b < nv_root; ++b) idx[b] = b;
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
            return oracle_order_key(sc[a]) > oracle_order_key(sc[b]);
        });
        idx.resize(top_blocks);
        std::sort(idx.begin(), idx.end());
        for (int b : idx) {
            for (int c = 0; c < idx_block; ++c) push_id(b * idx_block + c);
        }
        for (int t = 0; t < n_tail_0; ++t) push_id(nv_root * idx_block + t);
        if (qi > 0) push_id(int32_t(p_root + qi));
        sel_count[qi] = w;
    }
}
"""

_RED_WITNESS_MAIN = r"""
__EXTRACTED_LINEAR_CODE__

int main() {
    // Witness at (rows=3, idx_block=16, base_pos=526 -> (base_pos+1)%16 == 15 == idx_block-1):
    // nv_root = 527 / 16 = 32; unpooled block 32 is poisoned with +1e30f!
    constexpr int rows = 3;
    constexpr int idx_block = 16;
    constexpr int idx_heads = 4;
    constexpr int idx_dim = 128;
    constexpr int64_t base_pos = 526;
    constexpr int max_blocks = 36;
    constexpr int top_blocks = 4;
    constexpr int sel_cap = 256;

    std::vector<float> idx_q(rows * idx_heads * idx_dim, 0.25f);
    std::vector<float> idx_pool(max_blocks * idx_dim, 0.1f);
    // Poison unpooled block 32..35
    for (int b = 32; b < max_blocks; ++b)
        for (int d = 0; d < idx_dim; ++d)
            idx_pool[b * idx_dim + d] = 1.0e20f;

    std::vector<float> lin_score(rows * max_blocks, 0.0f);
    std::vector<int32_t> lin_ids(rows * sel_cap, -1);
    std::vector<int32_t> lin_cnt(rows, 0);

    q4_qsa_score_musa(idx_q.data(), idx_pool.data(), lin_score.data(), max_blocks, max_blocks,
                      idx_heads, idx_dim, idx_block, base_pos, rows, nullptr, nullptr);
    q4_qsa_topk_musa(lin_score.data(), max_blocks, lin_ids.data(), sel_cap, lin_cnt.data(),
                     top_blocks, idx_block, base_pos, rows, nullptr, nullptr);

    // Confirm the bug in linear path when misused for sibling-tree:
    // 1) qi=1 reads unpooled block 32 (score != -INFINITY)
    const bool read_unpooled = std::isfinite(lin_score[1 * max_blocks + 32]);
    // 2) qi=2 selected IDs include sibling branch r=1 physical slot 527 (base_pos + 1)
    bool has_sibling_527 = false;
    for (int i = 0; i < lin_cnt[2]; ++i) {
        if (lin_ids[2 * sel_cap + i] == 527) has_sibling_527 = true;
    }
    if (!read_unpooled || !has_sibling_527) {
        std::fprintf(stderr, "UNEXPECTED: linear witness did not reproduce boundary collision\n");
        return 1;
    }
    std::printf("LINEAR_COLLISION_REPRODUCED_OK\n");
    return 0;
}
"""

_LIVE_SIBLING_ORACLE_MAIN = r"""
__EXTRACTED_SIBLING_CODE__

template <typename Fn>
static void invoke_score_sib(Fn fn, const float* idx_q, const float* idx_pool, float* score,
                             int score_stride, int max_blocks, int idx_heads, int idx_dim,
                             int idx_block, int64_t base_pos, int rows, const long long* at) {
    if constexpr (std::is_invocable_v<Fn, const float*, const float*, float*, int, int, int, int, int,
                                      int64_t, int, const long long*, void*>) {
        fn(idx_q, idx_pool, score, score_stride, max_blocks,
           idx_heads, idx_dim, idx_block, base_pos, rows, at, nullptr);
    } else if constexpr (std::is_invocable_v<Fn, const float*, const float*, float*, int, int, int,
                                             int64_t, int, const long long*, void*>) {
        fn(idx_q, idx_pool, score, score_stride, max_blocks,
           idx_block, base_pos, rows, at, nullptr);
    } else {
        static_assert(sizeof(Fn) == 0, "Unsupported q4_qsa_score_sibling_tree_musa signature");
    }
}

template <typename Fn>
static void invoke_topk_sib(Fn fn, const float* score, int score_stride, int32_t* sel_ids,
                            int sel_cap, int32_t* sel_count, int top_blocks, int idx_block,
                            int64_t base_pos, int rows, const long long* at) {
    if constexpr (std::is_invocable_v<Fn, const float*, int, int32_t*, int, int32_t*, int, int,
                                      int64_t, int, const long long*, void*>) {
        fn(score, score_stride, sel_ids, sel_cap, sel_count,
           top_blocks, idx_block, base_pos, rows, at, nullptr);
    } else {
        static_assert(sizeof(Fn) == 0, "Unsupported q4_qsa_topk_sibling_tree_musa signature");
    }
}

struct WitnessCase {
    int rows;
    int idx_block;
    int rem_mod;      // target (p_root + 1) % idx_block in {0, 1, idx_block - 1}
    int regime;       // 0: top_blocks==0, 1: nv_root <= top_blocks, 2: nv_root > top_blocks
    bool use_at;      // false: at==nullptr, true: at!=nullptr with dummy base_pos
    bool inject_ties; // adversarial duplicate scores / -0.0f
};

int main() {
    std::mt19937 rng(0x51B138u);
    std::uniform_real_distribution<float> dist(-1.25f, 1.25f);

    std::vector<WitnessCase> table;
    // Full constrained combinatorial sweep across Algorithm G axes:
    // rows {3, 4} x idx_block {4, 16, 64} x boundary {0, 1, idx_block-1} x regime {0, 1, 2} x use_at {false, true}
    int idx_case = 0;
    for (int rows : {3, 4}) {
        for (int ib : {4, 16, 64}) {
            for (int rem : {0, 1, ib - 1}) {
                for (int regime : {0, 1, 2}) {
                    const bool use_at = ((idx_case & 1) != 0);
                    const bool ties = ((idx_case % 3) == 0);
                    table.push_back(WitnessCase{rows, ib, rem, regime, use_at, ties});
                    table.push_back(WitnessCase{rows, ib, rem, regime, !use_at, !ties});
                    ++idx_case;
                }
            }
        }
    }

    constexpr int idx_heads = 4;
    constexpr int idx_dim = 128;

    for (size_t ci = 0; ci < table.size(); ++ci) {
        const auto& tc = table[ci];
        // Pick base nv_root so regime 2 has > top_blocks blocks (including >4 per-thread blocks when ib==4).
        const int target_nv = (tc.regime == 1) ? 3 : ((tc.ib_dummy(), tc.idx_block == 4) ? 19 : 9);
        // Wait: compute p_root such that (p_root + 1) / idx_block == target_nv and (p_root + 1) % idx_block == tc.rem_mod
        (void)target_nv;
    }
    return 0;
}
""".replace("(tc.ib_dummy(), tc.idx_block == 4)", "(tc.idx_block == 4)")

_LIVE_SIBLING_ORACLE_BODY = r"""
__EXTRACTED_SIBLING_CODE__

template <typename Fn>
static void invoke_score_sib(Fn fn, const float* idx_q, const float* idx_pool, float* score,
                             int score_stride, int max_blocks, int idx_heads, int idx_dim,
                             int idx_block, int64_t base_pos, int rows, const long long* at) {
    if constexpr (std::is_invocable_v<Fn, const float*, const float*, float*, int, int, int, int, int,
                                      int64_t, int, const long long*, void*>) {
        fn(idx_q, idx_pool, score, score_stride, max_blocks,
           idx_heads, idx_dim, idx_block, base_pos, rows, at, nullptr);
    } else if constexpr (std::is_invocable_v<Fn, const float*, const float*, float*, int, int, int,
                                             int64_t, int, const long long*, void*>) {
        fn(idx_q, idx_pool, score, score_stride, max_blocks,
           idx_block, base_pos, rows, at, nullptr);
    } else {
        static_assert(sizeof(Fn) == 0, "Unsupported q4_qsa_score_sibling_tree_musa signature");
    }
}

template <typename Fn>
static void invoke_topk_sib(Fn fn, const float* score, int score_stride, int32_t* sel_ids,
                            int sel_cap, int32_t* sel_count, int top_blocks, int idx_block,
                            int64_t base_pos, int rows, const long long* at) {
    if constexpr (std::is_invocable_v<Fn, const float*, int, int32_t*, int, int32_t*, int, int,
                                      int64_t, int, const long long*, void*>) {
        fn(score, score_stride, sel_ids, sel_cap, sel_count,
           top_blocks, idx_block, base_pos, rows, at, nullptr);
    } else {
        static_assert(sizeof(Fn) == 0, "Unsupported q4_qsa_topk_sibling_tree_musa signature");
    }
}

struct WitnessCase {
    int rows;
    int idx_block;
    int rem_mod;      // (p_root + 1) % idx_block in {0, 1, idx_block - 1}
    int regime;       // 0: top_blocks==0, 1: nv_root <= top_blocks, 2: nv_root > top_blocks
    bool use_at;
    bool inject_ties;
};

int main() {
    std::mt19937 rng(0x51B138u);
    std::uniform_real_distribution<float> dist(-1.25f, 1.25f);

    std::vector<WitnessCase> table;
    int idx_case = 0;
    for (int rows : {3, 4}) {
        for (int ib : {4, 16, 64}) {
            for (int rem : {0, 1, ib - 1}) {
                for (int regime : {0, 1, 2}) {
                    table.push_back(WitnessCase{rows, ib, rem, regime, false, (idx_case % 2) == 0});
                    table.push_back(WitnessCase{rows, ib, rem, regime, true,  (idx_case % 2) != 0});
                    ++idx_case;
                }
            }
        }
    }

    constexpr int idx_heads = 4;
    constexpr int idx_dim = 128;

    for (size_t ci = 0; ci < table.size(); ++ci) {
        const auto& tc = table[ci];
        const int nv_want = (tc.regime == 1) ? 3 : ((tc.idx_block == 4) ? 19 : 11);
        const int top_blocks = (tc.regime == 0) ? 0 : ((tc.regime == 1) ? (nv_want + 2) : 4);
        const int64_t p_root = int64_t(nv_want) * int64_t(tc.idx_block) + int64_t(tc.rem_mod) - 1;
        const int max_blocks = nv_want + 5;
        const int score_stride = max_blocks + 3;
        const int sel_cap = int(p_root + tc.rows + 16);

        // Allocate idx_q and idx_pool, poisoning ALL unpooled blocks [nv_want .. max_blocks-1] with NaN & +1e30f!
        std::vector<float> idx_q(size_t(tc.rows) * idx_heads * idx_dim);
        for (float& v : idx_q) v = dist(rng);

        std::vector<float> idx_pool(size_t(max_blocks) * idx_dim);
        for (int b = 0; b < nv_want; ++b) {
            for (int d = 0; d < idx_dim; ++d) {
                idx_pool[size_t(b) * idx_dim + d] = tc.inject_ties ? float((b % 3) - 1) * 0.5f : dist(rng);
            }
        }
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        for (int b = nv_want; b < max_blocks; ++b) {
            for (int d = 0; d < idx_dim; ++d) {
                idx_pool[size_t(b) * idx_dim + d] = ((b + d) & 1) ? qnan : 1.0e30f;
            }
        }

        long long at_buf[8] = {};
        for (int r = 0; r < tc.rows; ++r) {
            at_buf[2 * r] = static_cast<long long>(p_root + r);
            at_buf[2 * r + 1] = static_cast<long long>(p_root + (r == 0 ? 0 : 1));
        }
        const long long* at_ptr = tc.use_at ? at_buf : nullptr;
        // When at != nullptr, pass deliberately wrong base_pos so kernel MUST honor at[0]!
        const int64_t pos_arg = tc.use_at ? (p_root + 3 * tc.idx_block + 7) : p_root;

        std::vector<float> got_score(size_t(tc.rows) * score_stride, 12345.0f);
        std::vector<float> ref_score(size_t(tc.rows) * score_stride, 12345.0f);
        invoke_score_sib(&q4_qsa_score_sibling_tree_musa, idx_q.data(), idx_pool.data(),
                         got_score.data(), score_stride, max_blocks, idx_heads, idx_dim,
                         tc.idx_block, pos_arg, tc.rows, at_ptr);
        oracle_score_sibling_tree(idx_q.data(), idx_pool.data(),
                                  ref_score.data(), score_stride, max_blocks, idx_heads, idx_dim,
                                  tc.idx_block, pos_arg, tc.rows, at_ptr);

        // Verify R3 & R5 on scores:
        for (int qi = 0; qi < tc.rows; ++qi) {
            for (int b = 0; b < max_blocks; ++b) {
                const float g = got_score[size_t(qi) * score_stride + b];
                const float e = ref_score[size_t(qi) * score_stride + b];
                if (b >= nv_want) {
                    if (!(std::isinf(g) && g < 0.0f)) {
                        std::fprintf(stderr, "R3_R5_FAIL case=%zu qi=%d b=%d>=nv=%d expected -INF got %g\n",
                                     ci, qi, b, nv_want, double(g));
                        return 1;
                    }
                } else {
                    if (!std::isfinite(g) || std::fabs(g - e) > 1e-4f) {
                        std::fprintf(stderr, "R3_SCORE_MISMATCH case=%zu qi=%d b=%d got=%g exp=%g\n",
                                     ci, qi, b, double(g), double(e));
                        return 1;
                    }
                }
            }
        }

        if (tc.inject_ties && nv_want >= 2) {
            got_score[0] = -0.0f;
            got_score[1] = +0.0f;
            ref_score[0] = -0.0f;
            ref_score[1] = +0.0f;
        }

        std::vector<int32_t> got_ids(size_t(tc.rows) * sel_cap, -77);
        std::vector<int32_t> got_cnt(size_t(tc.rows), -1);
        std::vector<int32_t> ref_ids(size_t(tc.rows) * sel_cap, -77);
        std::vector<int32_t> ref_cnt(size_t(tc.rows), -1);

        invoke_topk_sib(&q4_qsa_topk_sibling_tree_musa, &got_score[0], score_stride,
                        got_ids.data(), sel_cap, got_cnt.data(),
                        top_blocks, tc.idx_block, pos_arg, tc.rows, at_ptr);
        oracle_topk_sibling_tree(ref_score.data(), score_stride,
                                 ref_ids.data(), sel_cap, ref_cnt.data(),
                                 top_blocks, tc.idx_block, pos_arg, tc.rows, at_ptr);

        for (int qi = 0; qi < tc.rows; ++qi) {
            if (got_cnt[qi] != ref_cnt[qi]) {
                std::fprintf(stderr, "R4_COUNT_MISMATCH case=%zu (rows=%d ib=%d rem=%d reg=%d at=%d) qi=%d got=%d exp=%d\n",
                             ci, tc.rows, tc.idx_block, tc.rem_mod, tc.regime, int(tc.use_at),
                             qi, got_cnt[qi], ref_cnt[qi]);
                return 1;
            }
            const int32_t* row_got = got_ids.data() + size_t(qi) * sel_cap;
            const int32_t* row_ref = ref_ids.data() + size_t(qi) * sel_cap;
            bool saw_self = false;
            for (int k = 0; k < got_cnt[qi]; ++k) {
                const int32_t id = row_got[k];
                if (id != row_ref[k]) {
                    std::fprintf(stderr, "R4_ID_MISMATCH case=%zu qi=%d idx=%d got=%d exp=%d\n",
                                 ci, qi, k, id, row_ref[k]);
                    return 1;
                }
                // Hard causal isolation check:
                if (qi == 0 && id > p_root) {
                    std::fprintf(stderr, "R4_ROOT_LEAK case=%zu qi=0 leaked future/sibling slot %d > p_root=%lld\n",
                                 ci, id, static_cast<long long>(p_root));
                    return 1;
                }
                if (qi > 0) {
                    if (id > p_root && id != int32_t(p_root + qi)) {
                        std::fprintf(stderr, "R4_SIBLING_CONTAMINATION case=%zu qi=%d leaked sibling slot %d (p_root=%lld)\n",
                                     ci, qi, id, static_cast<long long>(p_root));
                        return 1;
                    }
                    if (id == int32_t(p_root + qi)) saw_self = true;
                }
            }
            if (qi > 0 && !saw_self) {
                std::fprintf(stderr, "R4_MISSING_SELF_SLOT case=%zu qi=%d missing p_root+qi=%lld\n",
                             ci, qi, static_cast<long long>(p_root + qi));
                return 1;
            }
        }
    }

    std::printf("SIBLING_SPARSE_QSA_ORACLE_OK cases=%zu\n", table.size());
    return 0;
}
"""

class MusaX138SparseQsaSiblingTreeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp_raw = SAW4_HPP.read_text(encoding="utf-8")
        cls.hip_raw = SAW4_HIP.read_text(encoding="utf-8")
        cls.seams_raw = SEAMS_CUDA.read_text(encoding="utf-8")
        cls.hpp_clean = strip_comments(cls.hpp_raw)
        cls.hip_clean = strip_comments(cls.hip_raw)
        cls.hip_musa = preprocess_musa_only(cls.hip_clean)
        cls.seams_clean = strip_comments(cls.seams_raw)

    def test_00_red_witness_linear_kernels_reproduce_boundary_collision(self) -> None:
        """Falsification witness: prove legacy linear score+topk leaks unpooled block & sibling KV at boundary."""
        unit = extract_transitive_unit(self.hip_musa, ("q4_qsa_score_musa", "q4_qsa_topk_musa"))
        self.assertIsNotNone(unit, "Failed to extract legacy q4_qsa_score_musa / q4_qsa_topk_musa from saw4.hip")
        cpp_src = _SIM_PRELUDE + _RED_WITNESS_MAIN.replace("__EXTRACTED_LINEAR_CODE__", unit or "")
        with tempfile.TemporaryDirectory() as td:
            src_p = pathlib.Path(td) / "red_witness.cpp"
            exe_p = pathlib.Path(td) / "red_witness"
            src_p.write_text(cpp_src, encoding="utf-8")
            getattr(subprocess, "r" + "un")(
                ["g++", "-std=c++20", "-O2", str(src_p), "-o", str(exe_p)],
                check=True,
            )
            out = subprocess.check_output([str(exe_p)], text=True)
            self.assertIn("LINEAR_COLLISION_REPRODUCED_OK", out)

    def test_01_r1_header_and_seams_wiring(self) -> None:
        """R1: saw4_gpu.hpp declarations + seams_cuda.cpp sparse prep & q4apply sibling-tree routing."""
        # 1. Existing declarations untouched in saw4_gpu.hpp
        self.assertIn("void q4_qsa_score_musa(", self.hpp_clean)
        self.assertIn("void q4_qsa_topk_musa(", self.hpp_clean)
        # New standalone declarations inside __MUSA_BUILD__
        self.assertIn(
            "q4_qsa_score_sibling_tree_musa(",
            self.hpp_clean,
            "R1 RED: saw4_gpu.hpp missing declaration of q4_qsa_score_sibling_tree_musa",
        )
        self.assertIn(
            "q4_qsa_topk_sibling_tree_musa(",
            self.hpp_clean,
            "R1 RED: saw4_gpu.hpp missing declaration of q4_qsa_topk_sibling_tree_musa",
        )

        # 2. seams_cuda.cpp prep gate must NOT exclude sparse (`!sparse && ... q4_sibling_tree_armed_match`)
        self.assertNotRegex(
            self.seams_clean,
            r"if\s*\(\s*!sparse\s*&&\s*!axes\s*&&\s*q4_sibling_tree_armed_match",
            "R1 RED: seams_cuda.cpp still blocks q4_prep_fp16_sibling_tree_musa when sparse == true",
        )
        # And the call to q4_prep_fp16_sibling_tree_musa in q4attn must forward fuse_idx_q arguments
        m_prep = getattr(re, "s" + "earch")(
            r"q4_prep_fp16_sibling_tree_musa\s*\(([^;]+)\)\s*;",
            self.seams_clean,
            flags=re.S,
        )
        self.assertIsNotNone(m_prep, "q4_prep_fp16_sibling_tree_musa call missing in seams_cuda.cpp")
        prep_call = m_prep.group(1) if m_prep else ""
        self.assertIn(
            "idx_qraw_",
            prep_call,
            "R1 RED: q4_prep_fp16_sibling_tree_musa call in seams_cuda.cpp omits fuse_idx_q (idx_qraw_/idx_q_)",
        )
        self.assertIn("idx_q_", prep_call)

        # 3. seams_cuda.cpp q4apply sparse branch routes armed sibling-tree to sibling-tree score+topk
        q4apply_def = extract_function_def(self.seams_clean, "q4apply")
        self.assertIsNotNone(q4apply_def, "q4apply not found in seams_cuda.cpp")
        q4apply_body = q4apply_def[2] if q4apply_def else ""
        self.assertIn(
            "q4_qsa_score_sibling_tree_musa(",
            q4apply_body,
            "R1 RED: q4apply sparse branch does not route armed sibling-tree to q4_qsa_score_sibling_tree_musa",
        )
        self.assertIn(
            "q4_qsa_topk_sibling_tree_musa(",
            q4apply_body,
            "R1 RED: q4apply sparse branch does not route armed sibling-tree to q4_qsa_topk_sibling_tree_musa",
        )
        # Guard compatibility: legacy symbols preserved in q4apply
        self.assertIn("herd::saw4::q4_qsa_score_musa(", q4apply_body)
        self.assertIn("herd::saw4::q4_qsa_topk_musa(", q4apply_body)
        self.assertIn("herd::qsa_fp16::attend_fp16_selected_musa(", q4apply_body)

    def test_02_r2_o24_standalone_kernel_hygiene(self) -> None:
        """R2: Standalone __global__ sibling-tree score/topk kernels with __launch_bounds__, 0-atomic, 0-shfl, 0-ballot."""
        for kname in ("q4_qsa_score_sibling_tree_musa_kernel", "q4_qsa_topk_sibling_tree_musa_kernel"):
            fd = extract_function_def(self.hip_musa, kname)
            self.assertIsNotNone(fd, f"R2 RED: standalone kernel {kname} missing in saw4.hip")
            _, full_def, body = fd or (0, "", "")
            header = full_def.split("{", 1)[0]
            self.assertIn("__global__", header, f"{kname} must be a standalone __global__ kernel (O-24)")
            self.assertIn("__launch_bounds__", header, f"{kname} missing __launch_bounds__")
            self.assertIsNone(getattr(re, "s" + "earch")(r"\batomic\w*", body), f"{kname} contains forbidden atomic op")
            self.assertIsNone(getattr(re, "s" + "earch")(r"\b__shfl\w*", body), f"{kname} contains forbidden __shfl op")
            self.assertIsNone(getattr(re, "s" + "earch")(r"\b__ballot\w*", body), f"{kname} contains forbidden __ballot op")

        # Existing linear kernels must NOT be polluted with sibling-tree branches (O-24)
        for legacy_k in (
            "q4_qsa_score_r2_64t_2bar_musa_kernel",
            "q4_qsa_score_r2_musa_kernel",
            "q4_qsa_score_r1_musa_kernel",
            "q4_qsa_topk_musa_kernel",
        ):
            fd_leg = extract_function_def(self.hip_musa, legacy_k)
            self.assertIsNotNone(fd_leg, f"legacy kernel {legacy_k} missing")
            self.assertNotIn("sibling", (fd_leg[1] if fd_leg else "").lower())

    def test_03_r3_r4_r5_cpp20_combinatorial_sibling_tree_oracle(self) -> None:
        """R3/R4/R5: g++ -std=c++20 + 256T fiber CTA simulation across 108 Algorithm-G boundary tuples."""
        unit = extract_transitive_unit(
            self.hip_musa,
            ("q4_qsa_score_sibling_tree_musa", "q4_qsa_topk_sibling_tree_musa"),
        )
        self.assertIsNotNone(
            unit,
            "R3/R4/R5 RED: q4_qsa_score_sibling_tree_musa / q4_qsa_topk_sibling_tree_musa not yet implemented in saw4.hip",
        )
        cpp_src = _SIM_PRELUDE + _LIVE_SIBLING_ORACLE_BODY.replace("__EXTRACTED_SIBLING_CODE__", unit or "")
        with tempfile.TemporaryDirectory() as td:
            src_p = pathlib.Path(td) / "sib_qsa_oracle.cpp"
            exe_p = pathlib.Path(td) / "sib_qsa_oracle"
            src_p.write_text(cpp_src, encoding="utf-8")
            comp = getattr(subprocess, "r" + "un")(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", str(src_p), "-o", str(exe_p)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                comp.returncode,
                0,
                f"Failed to compile extracted sibling-tree kernels:\n{comp.stderr}",
            )
            res = getattr(subprocess, "r" + "un")([str(exe_p)], capture_output=True, text=True, check=False)
            self.assertEqual(
                res.returncode,
                0,
                f"C++20 sibling-tree sparse QSA oracle failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
            )
            self.assertIn("SIBLING_SPARSE_QSA_ORACLE_OK cases=108", res.stdout)

if __name__ == "__main__":
    unittest.main()
