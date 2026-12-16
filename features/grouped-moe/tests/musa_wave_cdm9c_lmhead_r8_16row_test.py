#!/usr/bin/env python3
"""Wave CDM-9C1 Adversarial Contract, Mystery-2 Lifecycle & Host-CTA 0-ULP Suite.

Covers the opt-in single-pass U3_g256 r8 lm_head argmax kernels (`16row` and `32row`),
their strict fail-closed environment switches, Mystery-2 on-demand scratch preheating /
capture-safety / symmetric teardown, fallback dispatch routing, and true 256/512-lane
host C++ CTA 0-ULP equivalence + adversarial single-fault mutants.

Ordered requirement list (N = 5, precedence preserved):
  R1 [Dual Opt-In Switch Default-OFF + Fail-Closed Strictness]:
     - Live-extracted `imma_musa_u3_lmhead_r8_16row_enabled()` (`HERD_MUSA_U3_LMHEAD_R8_16ROW`)
       and `imma_musa_u3_lmhead_r8_32row_enabled()` (`HERD_MUSA_U3_LMHEAD_R8_32ROW`) compiled
       and executed across table-driven env values:
         unset / "0" -> 0; "1" -> 1;
         "" / "2" / "10" / "01" / "true" / "false" / " 1" -> SIGABRT (-6) with named env var on stderr.
  R2 [Mystery-2 On-Demand 2 MiB Scratch + Capture Safety + Symmetric Teardown]:
     - `imma_u3_r8_16row_scratch(dev, st)` allocates exact 2 MiB (`2 << 20`), rejects stream
       capture with `nullptr` & 0 `cudaMalloc` when cold, returns cached ptr during capture
       when preheated, guards invalid `dev` (`<0`, `>=8`) and `cudaMalloc` failure cleanly.
     - `imma_register_u4_dense(meta)` preheats 2 MiB scratch ONLY when
       `meta.is_u3 && (r8_32row_enabled || r8_16row_enabled)` (0 extra VRAM by default / non-U3).
     - `imma_release_u4_scratch(dev)` declared in `imma_u4_experts.hpp`, implemented in
       `imma_u4_experts.hip`, frees all 3 per-device buffers (`g_moe_h_preq_buf`,
       `g_gdn_scale_cx_buf`, `g_u3_r8_16row_buf`), restores `prev_dev`, is idempotent on
       repeated calls, and is wired in `seams.cpp:herd_musa_pre_engine_destroy` Step 3
       before Step 4 (`e->st_ = nullptr`).
  R3 [Fallback Dispatch Routing in `imma_u3_lmhead_argmax`]:
     - Live-extracted `imma_u3_lmhead_argmax` compiled against a recording host-stub and
       driven across a combinatorial table covering default-OFF (`split4` / legacy `r8`),
       `32row` priority over `16row`, caller-scratch vs 2 MiB scratch, stream-capture
       unpreheated fallback (`0 cudaMalloc`), `> 2 MiB` budget fallback (both `SPLIT4=1`
       and `SPLIT4=0`), and `rows=4` vs `rows=5` boundary.
  R4 [Static Resource Fences & Live 256/512-Lane Host CTA 0-ULP Witness]:
     - Static audit on both `16row` and `32row` kernels: `__launch_bounds__(256, 2)`,
       0 global atomics, 0 `__shfl_down_sync`, 0 local stack arrays (0 B LMEM),
       `static_assert` raw SMEM budgets (`2048u` / `2240u`).
     - Live-extracted `imma_u3_g256_dense_r8_16row_argmax_kernel`,
       `imma_u3_g256_dense_r8_32row_argmax_kernel`, `u3_dp12_u4_rN`,
       `u3_merge_online_argmax`, `imma_u3_argmax_final_kernel`, and live U3 packer
       executed on a true 256-lane / 512-lane `ucontext` CTA simulator (with adversarial
       warp-order rotation + divergent barrier/shuffle detection + OOB canaries) across CCT:
         `total_rows {5, 6, 7, 8} x eff_n_out {64, 70, 80, 128, 133} x
          {ordinary, tail-pad poison, intra+cross-block ties, exp(-20) cutoff,
           NaN / -INF / zero-scale rows, non-unit out_scale, last-valid-token tail}`.
       Verified bit-for-bit 0-ULP against independent math oracle on `bmax/bidx/bsum` and
       `U3LikeliestOut{token, prob}`.
  R5 [Adversarial Single-Fault Counterexample Mutants]:
     - 4 targeted single-fault mutants (2 on `16row`: broken `sub4` offset, broken `grp * 2`
       row index; 2 on `32row`: broken `half32` offset, broken `r_grp * 4` row index)
       MUST all fail loudly with non-zero exit code and `U3_R8_CCT_FAIL:` diagnostic.

Standalone run:
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v \
      features/grouped-moe/tests/musa_wave_cdm9c_lmhead_r8_16row_test.py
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
U4_HPP = ROOT / "features/grouped-moe/src/imma_u4_experts.hpp"
U4_HIP = ROOT / "features/grouped-moe/src/imma_u4_experts.hip"
SEAMS_CPP = ROOT / "features/grouped-moe/src/seams.cpp"

SWITCH_16_ENV = "HERD_MUSA_U3_LMHEAD_R8_16ROW"
SWITCH_32_ENV = "HERD_MUSA_U3_LMHEAD_R8_32ROW"
SWITCH_SPLIT4_ENV = "HERD_MUSA_U3_LMHEAD_R8_SPLIT4"
SWITCH_INLINE_ENV = "HERD_MUSA_U3_LMHEAD_INLINE_QUANT"
SWITCH_64COL_ENV = "HERD_MUSA_U3_LMHEAD_R8_64COL"
SWITCH_SLC_ENV = "HERD_MUSA_U3_LMHEAD_SLC_SWIZZLE"


# =============================================================================
# Comment-aware C++ extraction & static audit utilities
# =============================================================================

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


def extract_definition(text: str, pattern: str) -> str:
    m = re.search(pattern, text, flags=re.M | re.S)
    if m is None:
        raise AssertionError(f"Missing definition matching: {pattern}")
    brace = text.index("{", m.end() - 1)
    depth = 0
    in_str = False
    in_chr = False
    esc = False
    for idx in range(brace, len(text)):
        ch = text[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if in_chr:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == "'":
                in_chr = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "'":
            in_chr = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[m.start():idx + 1]
    raise AssertionError(f"Unclosed definition matching: {pattern}")


def strip_shared_aggregates(body: str) -> str:
    out: list[str] = []
    pos = 0
    pat = re.compile(r"__shared__\s+(?:union|struct)\b[^{;]*\{")
    while True:
        m = pat.search(body, pos)
        if m is None:
            out.append(body[pos:])
            break
        out.append(body[pos:m.start()])
        depth = 1
        idx = m.end()
        while idx < len(body) and depth > 0:
            if body[idx] == "{":
                depth += 1
            elif body[idx] == "}":
                depth -= 1
            idx += 1
        semi = body.find(";", idx)
        pos = (semi + 1) if semi != -1 else idx
    return "".join(out)


def find_local_stack_arrays(body: str) -> list[str]:
    cleaned = strip_shared_aggregates(body)
    hits: list[str] = []
    decl_pat = re.compile(
        r"^(?:const\s+)?(?:unsigned\s+)?(?:float|double|int|int32_t|uint32_t|uint16_t|uint8_t|uint2|uint4|float2|float4|__half)\s+"
        r"[A-Za-z_]\w*\s*\[[^\]]+\]"
    )
    for line in cleaned.splitlines():
        s = line.strip()
        if not s or "__shared__" in s or s.startswith(("static_assert", "constexpr", "return", "if", "for", "while")):
            continue
        if decl_pat.search(s):
            hits.append(s)
    return hits


def mutate_once(code: str, pattern: str, replacement: str, label: str) -> str:
    out, count = re.subn(pattern, replacement, code, count=1)
    if count != 1:
        raise AssertionError(f"Mutant `{label}` anchor matched {count} times (expected 1): {pattern}")
    return out


def compile_cpp(cpp_src: str, work: pathlib.Path, exe_name: str) -> pathlib.Path:
    exe = work / exe_name
    cmd = [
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
    ]
    res = subprocess.run(cmd, input=cpp_src, text=True, capture_output=True, timeout=30)
    if res.returncode != 0:
        raise AssertionError(
            f"Host C++ witness `{exe_name}` failed to compile (rc={res.returncode}):\n"
            f"{res.stderr}\n--- SNIPPET (first 80 lines) ---\n"
            + "\n".join(cpp_src.splitlines()[:80])
        )
    return exe


# =============================================================================
# R1 C++ Switch Probe Template
# =============================================================================

SWITCH_PROBE_TEMPLATE = r'''
#include <cstdio>
#include <cstdlib>
#include <cstring>

@SWITCH_32_FN@
@SWITCH_16_FN@

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    if (std::strcmp(argv[1], "32row") == 0) {
        std::printf("%d\n", imma_musa_u3_lmhead_r8_32row_enabled() ? 1 : 0);
        return 0;
    }
    if (std::strcmp(argv[1], "16row") == 0) {
        std::printf("%d\n", imma_musa_u3_lmhead_r8_16row_enabled() ? 1 : 0);
        return 0;
    }
    return 3;
}
'''


# =============================================================================
# R2 + R3 C++ Mystery-2 Lifecycle & Dispatch Fallback Host-Stub Template
# =============================================================================

LIFECYCLE_AND_DISPATCH_TEMPLATE = r'''
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

// ---- Minimal CUDA runtime mock with full allocation/device/capture telemetry ----
using cudaError_t = int;
using cudaStream_t = void*;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorMemoryAllocation = 2;

enum cudaStreamCaptureStatus {
    cudaStreamCaptureStatusNone = 0,
    cudaStreamCaptureStatusActive = 1,
};

struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int x_ = 1, unsigned int y_ = 1, unsigned int z_ = 1)
        : x(x_), y(y_), z(z_) {}
};

struct MockCudaState {
    int cur_dev = 0;
    int get_dev_rc = cudaSuccess;
    bool capturing = false;
    bool fail_malloc = false;
    int malloc_calls = 0;
    int free_calls = 0;
    int last_error_clears = 0;
    std::vector<size_t> malloc_sizes;
    std::vector<int> set_dev_log;
    std::set<void*> live_ptrs;
    std::vector<std::string> launches;
    int last_final_blocks = -1;
    int last_final_rows = -1;
    int last_final_vocab = -1;
    uintptr_t last_bmax_addr = 0;
};
static MockCudaState g_mock;

static cudaError_t cudaGetDevice(int* d) {
    if (g_mock.get_dev_rc != cudaSuccess) return g_mock.get_dev_rc;
    *d = g_mock.cur_dev;
    return cudaSuccess;
}
static cudaError_t cudaSetDevice(int d) {
    g_mock.cur_dev = d;
    g_mock.set_dev_log.push_back(d);
    return cudaSuccess;
}
static cudaError_t cudaStreamIsCapturing(cudaStream_t st, cudaStreamCaptureStatus* cap) {
    (void)st;
    *cap = g_mock.capturing ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
    return cudaSuccess;
}
static cudaError_t cudaMalloc(void** p, size_t bytes) {
    ++g_mock.malloc_calls;
    g_mock.malloc_sizes.push_back(bytes);
    if (g_mock.fail_malloc) {
        *p = nullptr;
        return cudaErrorMemoryAllocation;
    }
    void* mem = std::malloc(bytes ? bytes : 16u);
    if (!mem) return cudaErrorMemoryAllocation;
    g_mock.live_ptrs.insert(mem);
    *p = mem;
    return cudaSuccess;
}
static cudaError_t cudaFree(void* p) {
    ++g_mock.free_calls;
    if (!p) return cudaSuccess;
    auto it = g_mock.live_ptrs.find(p);
    if (it == g_mock.live_ptrs.end()) {
        std::fprintf(stderr, "MOCK_CUDA_ERROR: double free or unknown ptr %p\n", p);
        std::abort();
    }
    g_mock.live_ptrs.erase(it);
    std::free(p);
    return cudaSuccess;
}
static cudaError_t cudaGetLastError() {
    ++g_mock.last_error_clears;
    return cudaSuccess;
}

// ---- Minimal domain types & helpers ----
struct uint4 { uint32_t x, y, z, w; };
struct uint2 { uint32_t x, y; };
struct U3LikeliestOut { int32_t token; float prob; };

struct ImmaCompactX {
    uint32_t* x_u32 = nullptr;
    float* x_scales = nullptr;
    uint32_t* x_sums = nullptr;
    int n_in = 0;
    int rows = 0;
};

struct ImmaU4DenseMeta {
    const void* base = nullptr;
    int n_in = 0;
    int n_out = 0;
    size_t scales_off = 0;
    size_t wsums_off = 0;
    size_t total_bytes = 0;
    uint32_t orig_type = 0;
    int n_out_padded = 0;
    bool is_u3 = false;
    size_t smooth_off = 0;
};

constexpr int kImmaU4GroupK = 256;
constexpr int kImmaU4MaxK = 32768;

static inline size_t imma_u4_align16(size_t n) noexcept { return (n + 15u) & ~size_t(15u); }
static inline bool imma_u3_eligible_shape(int n_in, int n_out) noexcept {
    return n_in >= 256 && n_in <= kImmaU4MaxK && (n_in % 256) == 0 &&
           n_out >= 64 && (n_out % 64) == 0;
}
static inline size_t imma_compact_x_bytes(int n_in, int rows) noexcept {
    if (n_in <= 0 || rows <= 0) return 0;
    const size_t c = imma_u4_align16(size_t(rows) * size_t(n_in));
    const size_t s = imma_u4_align16(size_t(rows) * sizeof(float));
    const size_t u = imma_u4_align16(size_t(rows) * sizeof(uint32_t));
    return c + s + u;
}
static bool imma_quant_compact_u8(const float*, const void*, int n_in, int rows,
                                  void* scratch, size_t scratch_bytes, void*, ImmaCompactX* out) {
    const size_t need = imma_compact_x_bytes(n_in, rows);
    if (need == 0 || need > scratch_bytes) return false;
    auto* base = static_cast<uint8_t*>(scratch);
    out->x_u32 = reinterpret_cast<uint32_t*>(base);
    out->x_scales = reinterpret_cast<float*>(base + imma_u4_align16(size_t(rows) * size_t(n_in)));
    out->x_sums = reinterpret_cast<uint32_t*>(base + imma_u4_align16(size_t(rows) * size_t(n_in)) +
                                              imma_u4_align16(size_t(rows) * sizeof(float)));
    out->n_in = n_in;
    out->rows = rows;
    return true;
}

struct MockDenseRegistry {
    int inserts = 0;
    void insert(const ImmaU4DenseMeta&) { ++inserts; }
};
static MockDenseRegistry& u4_dense_registry() {
    static MockDenseRegistry r;
    return r;
}

static inline bool imma_musa_u3_lmhead_inline_quant_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_U3_LMHEAD_INLINE_QUANT");
        return !(v && v[0] == '0');
    }();
    return on;
}

// ---- Kernel launch recording stubs ----
static void record_launch(const std::string& tag, dim3 g, unsigned b) {
    char buf[192];
    std::snprintf(buf, sizeof(buf), "%s@(%u,%u,%u)x%u", tag.c_str(), g.x, g.y, g.z, b);
    g_mock.launches.emplace_back(buf);
}

static void stub_r1_inline(dim3 g, unsigned b, size_t, cudaStream_t,
                           const uint4*, const uint2*, const float*, float*, int32_t*, float*, int, float) {
    record_launch("r1_inline", g, b);
}
static void stub_r1(dim3 g, unsigned b, size_t, cudaStream_t,
                    const uint4*, const uint2*, const uint32_t*, const float*, float*, int32_t*, float*, int, float) {
    record_launch("r1", g, b);
}
template <int R, bool Inline = false, bool Swizzle = false>
static void stub_rN(dim3 g, unsigned b, size_t, cudaStream_t,
                    const uint4*, const uint2*, const float*, const uint32_t*, const float*,
                    float* d_bmax, int32_t*, float*, int, int, int, float) {
    g_mock.last_bmax_addr = reinterpret_cast<uintptr_t>(d_bmax);
    record_launch(std::string("rN_") + std::to_string(R) + (Inline ? "_inline" : ""), g, b);
}
template <bool Swizzle = false>
static void stub_r8_64col(dim3 g, unsigned b, size_t, cudaStream_t,
                          const uint4*, const uint2*, const uint32_t*, const float*,
                          float* d_bmax, int32_t*, float*, int, int, int, float) {
    g_mock.last_bmax_addr = reinterpret_cast<uintptr_t>(d_bmax);
    record_launch("r8_64col", g, b);
}
static void stub_r8_32row(dim3 g, unsigned b, size_t, cudaStream_t,
                          const uint4*, const uint2*, const uint32_t*, const float*,
                          float* d_bmax, int32_t*, float*, int, int, int, float) {
    g_mock.last_bmax_addr = reinterpret_cast<uintptr_t>(d_bmax);
    record_launch("r8_32row", g, b);
}
static void stub_r8_16row(dim3 g, unsigned b, size_t, cudaStream_t,
                          const uint4*, const uint2*, const uint32_t*, const float*,
                          float* d_bmax, int32_t*, float*, int, int, int, float) {
    g_mock.last_bmax_addr = reinterpret_cast<uintptr_t>(d_bmax);
    record_launch("r8_16row", g, b);
}
static void stub_r8_legacy(dim3 g, unsigned b, size_t, cudaStream_t,
                           const uint4*, const uint2*, const uint32_t*, const float*,
                           float* d_bmax, int32_t*, float*, int, int, int, float) {
    g_mock.last_bmax_addr = reinterpret_cast<uintptr_t>(d_bmax);
    record_launch("r8_legacy", g, b);
}
static void stub_final(dim3 g, unsigned b, size_t, cudaStream_t,
                       const float*, const int32_t*, const float*,
                       int num_blocks, int n_vocab, U3LikeliestOut*) {
    g_mock.last_final_blocks = num_blocks;
    g_mock.last_final_rows = int(g.y);
    g_mock.last_final_vocab = n_vocab;
    record_launch("final", g, b);
}

// ---- Live-extracted Mystery-2 scratch globals, register, release, switches, dispatch ----
@EXTRACTED_LIFECYCLE_AND_DISPATCH@

static void require_or_die(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "LIFECYCLE_FAIL: %s\n", msg);
        std::exit(1);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const std::string mode = argv[1];

    if (mode == "lifecycle") {
        const bool is_u3 = (argc >= 3 && std::strcmp(argv[2], "u3") == 0);
        const bool expect_2m = (argc >= 4 && std::strcmp(argv[3], "expect2m") == 0);
        const int target_dev = 1;
        g_mock.cur_dev = target_dev;

        ImmaU4DenseMeta meta{};
        meta.is_u3 = is_u3;
        imma_register_u4_dense(meta);

        require_or_die(u4_dense_registry().inserts == 1, "registry insert count != 1");
        size_t count_preheat = 0, count_2m = 0;
        for (size_t sz : g_mock.malloc_sizes) {
            if (sz == (size_t(64) << 10) || sz == (size_t(128) << 10)) ++count_preheat;
            else if (sz == (size_t(2) << 20)) ++count_2m;
            else require_or_die(false, "unexpected cudaMalloc size");
        }
        require_or_die(count_preheat == 2, "expected 2x 64/128 KiB preheat allocs");
        require_or_die(count_2m == (expect_2m ? 1u : 0u),
                       expect_2m ? "expected 1x 2 MiB preheat alloc" : "unexpected 2 MiB alloc when opt-in off or non-U3");
        require_or_die((g_u3_r8_16row_buf[target_dev] != nullptr) == expect_2m,
                       "g_u3_r8_16row_buf state mismatch after register");

        // Capture safety:
        // - If preheated, calling imma_u3_r8_16row_scratch under capture returns cached pointer with 0 cudaMalloc.
        // - If NOT preheated, calling under capture MUST return nullptr with 0 cudaMalloc.
        const int allocs_before_cap = g_mock.malloc_calls;
        g_mock.capturing = true;
        int dummy_st = 0;
        uint8_t* p_cap = imma_u3_r8_16row_scratch(target_dev, &dummy_st);
        require_or_die(g_mock.malloc_calls == allocs_before_cap, "cudaMalloc called during stream capture!");
        if (expect_2m) {
            require_or_die(p_cap == static_cast<uint8_t*>(g_u3_r8_16row_buf[target_dev]),
                           "preheated buffer not returned during capture");
        } else {
            require_or_die(p_cap == nullptr, "cold scratch did not return nullptr during capture");
        }

        // Invalid device guards (0 cudaMalloc):
        g_mock.capturing = false;
        require_or_die(imma_u3_r8_16row_scratch(-1, nullptr) == nullptr, "dev=-1 must return nullptr");
        require_or_die(imma_u3_r8_16row_scratch(8, nullptr) == nullptr, "dev=8 must return nullptr");
        require_or_die(g_mock.malloc_calls == allocs_before_cap, "invalid dev triggered cudaMalloc");

        // Malloc failure on cold dev=2 must return nullptr and clear error:
        g_mock.fail_malloc = true;
        const int err_before = g_mock.last_error_clears;
        require_or_die(imma_u3_r8_16row_scratch(2, nullptr) == nullptr, "failed cudaMalloc must return nullptr");
        require_or_die(g_mock.last_error_clears > err_before, "failed cudaMalloc did not call cudaGetLastError");
        g_mock.fail_malloc = false;

        // Symmetric release from another current device (cur_dev=0, releasing dev=1):
        g_mock.cur_dev = 0;
        g_mock.set_dev_log.clear();
        const int live_before = int(g_mock.live_ptrs.size());
        imma_release_u4_scratch(target_dev);
        require_or_die(g_mock.cur_dev == 0, "imma_release_u4_scratch did not restore prev_dev");
        require_or_die(g_mock.set_dev_log.size() == 2 &&
                           g_mock.set_dev_log[0] == target_dev && g_mock.set_dev_log[1] == 0,
                       "imma_release_u4_scratch device switch sequence incorrect");
        require_or_die(g_mock.live_ptrs.empty(), "memory leak after imma_release_u4_scratch");
        require_or_die(g_mock.free_calls == live_before, "free count mismatch");
        require_or_die(g_moe_h_preq_buf[target_dev] == nullptr &&
                           g_gdn_scale_cx_buf[target_dev] == nullptr &&
                           g_u3_r8_16row_buf[target_dev] == nullptr,
                       "pointers not nulled after release");

        // Idempotency: second release does 0 cudaFree; invalid dev does 0 device switch & 0 cudaFree.
        const int frees_after_first = g_mock.free_calls;
        imma_release_u4_scratch(target_dev);
        require_or_die(g_mock.free_calls == frees_after_first, "second release not idempotent");
        g_mock.set_dev_log.clear();
        imma_release_u4_scratch(-1);
        imma_release_u4_scratch(8);
        require_or_die(g_mock.set_dev_log.empty() && g_mock.free_calls == frees_after_first,
                       "invalid dev release touched device or freed memory");

        std::printf("LIFECYCLE_OK is_u3=%d expect_2m=%d allocs=%zu frees=%d\n",
                    int(is_u3), int(expect_2m), g_mock.malloc_sizes.size(), g_mock.free_calls);
        return 0;
    }

    if (mode == "dispatch") {
        // argv: dispatch <rows> <eff_n_out> <scratch_bytes> <capturing:0|1> <preheat:0|1>
        if (argc < 7) return 2;
        const int rows = std::atoi(argv[2]);
        const int eff_n_out = std::atoi(argv[3]);
        const size_t scratch_bytes = size_t(std::strtoull(argv[4], nullptr, 10));
        const bool capturing = (std::atoi(argv[5]) != 0);
        const bool preheat = (std::atoi(argv[6]) != 0);

        const int n_pad = (eff_n_out + 63) & ~63;
        static std::vector<uint8_t> dummy_w(4096, 0);
        std::vector<float> dummy_x(static_cast<size_t>(rows) * 2048u, 0.0f);
        std::vector<U3LikeliestOut> dummy_out(static_cast<size_t>(rows));
        std::vector<uint8_t> caller_scratch(scratch_bytes, 0);

        ImmaU4DenseMeta w{};
        w.base = dummy_w.data();
        w.n_in = 2048;
        w.n_out = eff_n_out;
        w.n_out_padded = n_pad;
        w.scales_off = 0;
        w.is_u3 = true;

        g_mock.cur_dev = 0;
        if (preheat) {
            imma_register_u4_dense(w);
        }
        const int allocs_before = g_mock.malloc_calls;
        g_mock.capturing = capturing;
        g_mock.launches.clear();
        int dummy_st = 0;
        const bool ok = imma_u3_lmhead_argmax(
            w, dummy_x.data(), rows, dummy_out.data(),
            caller_scratch.data(), scratch_bytes, &dummy_st, 1.0f, eff_n_out);
        const int allocs_during = g_mock.malloc_calls - allocs_before;
        const bool used_caller_scratch =
            g_mock.last_bmax_addr >= reinterpret_cast<uintptr_t>(caller_scratch.data()) &&
            g_mock.last_bmax_addr < reinterpret_cast<uintptr_t>(caller_scratch.data() + scratch_bytes);

        std::string seq;
        for (size_t i = 0; i < g_mock.launches.size(); ++i) {
            if (i > 0) seq += ";";
            seq += g_mock.launches[i];
        }
        imma_release_u4_scratch(0);
        require_or_die(g_mock.live_ptrs.empty(), "dispatch test leaked device scratch");

        std::printf("DISPATCH_OK ok=%d allocs=%d caller_sb=%d final_blocks=%d final_rows=%d final_vocab=%d seq=%s\n",
                    int(ok), allocs_during, int(used_caller_scratch),
                    g_mock.last_final_blocks, g_mock.last_final_rows, g_mock.last_final_vocab, seq.c_str());
        return 0;
    }

    return 4;
}
'''


# =============================================================================
# R4 + R5 C++ 256/512-Lane Host CTA Simulator + Independent U3 Math Oracle
# =============================================================================

CTA_WITNESS_TEMPLATE = r'''
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <ucontext.h>
#include <vector>

using std::fmaf;
using std::isnan;
using std::min;

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__
#define __shared__ static

struct Dim3 { unsigned int x = 0, y = 0, z = 0; };
static Dim3 blockIdx{};
static Dim3 threadIdx{};

struct alignas(8) uint2 { uint32_t x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
static inline uint2 make_uint2(uint32_t x, uint32_t y) { return {x, y}; }
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }

struct __half { uint16_t raw; };
static_assert(sizeof(__half) == 2 && sizeof(uint2) == 8 && sizeof(uint4) == 16);

static inline uint32_t fbits(float v) { uint32_t u = 0; std::memcpy(&u, &v, 4); return u; }
static inline float herd_expf(float x) { return std::exp(x); }
#define __expf herd_expf
static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t sum) {
    for (int i = 0; i < 32; i += 8) {
        sum += ((a >> i) & 0xFFu) * ((b >> i) & 0xFFu);
    }
    return sum;
}

static inline void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

// ---- Generic ucontext CTA simulator (supports 256-lane and 512-lane blocks) ----
constexpr int kWarp = 32;
constexpr int kMaxThreads = 512;

enum class LanePhase { ready, barrier, shuffle, done };
struct SimLane {
    ucontext_t ctx{};
    alignas(std::max_align_t) char stack[32768];
    LanePhase phase = LanePhase::done;
    uint32_t sent = 0;
    uint32_t recv = 0;
    int key = 0;
};
struct CtaSim {
    int n_threads = 256;
    std::array<SimLane, kMaxThreads> lanes;
    ucontext_t host{};
    void (*step)() = nullptr;
    std::exception_ptr error;
};
static CtaSim* g_cta = nullptr;

static void suspend_lane(LanePhase p, int key) {
    auto& l = g_cta->lanes[threadIdx.x];
    l.phase = p;
    l.key = key;
    require(swapcontext(&l.ctx, &g_cta->host) == 0, "swapcontext failed");
}

#define __syncthreads() suspend_lane(LanePhase::barrier, __LINE__)

template <class T>
static T __shfl_xor_sync(uint32_t mask, T value, int off) {
    static_assert(sizeof(T) == 4);
    require(mask == 0xffffffffu && off > 0 && off < kWarp, "invalid __shfl_xor_sync");
    auto& l = g_cta->lanes[threadIdx.x];
    std::memcpy(&l.sent, &value, 4);
    suspend_lane(LanePhase::shuffle, off);
    std::memcpy(&value, &l.recv, 4);
    return value;
}

static void lane_entry() {
    try {
        g_cta->step();
    } catch (...) {
        g_cta->error = std::current_exception();
    }
    g_cta->lanes[threadIdx.x].phase = LanePhase::done;
}

static void execute_cta(int n_threads, void (*step)()) {
    require(n_threads > 0 && n_threads <= kMaxThreads && (n_threads % kWarp) == 0, "bad CTA thread count");
    g_cta->n_threads = n_threads;
    g_cta->step = step;
    g_cta->error = {};
    for (int t = 0; t < n_threads; ++t) {
        auto& l = g_cta->lanes[t];
        require(getcontext(&l.ctx) == 0, "getcontext failed");
        l.ctx.uc_stack.ss_sp = l.stack;
        l.ctx.uc_stack.ss_size = sizeof(l.stack);
        l.ctx.uc_link = &g_cta->host;
        makecontext(&l.ctx, lane_entry, 0);
        l.phase = LanePhase::ready;
    }
    const int n_warps = n_threads / kWarp;
    int round = 0;
    for (;;) {
        bool any_active = false;
        for (int wi = 0; wi < n_warps; ++wi) {
            // Rotate warp scheduling order every barrier to expose missing __syncthreads() WAR/RAW bugs.
            const int w = (wi + round) % n_warps;
            const int base = w * kWarp;
            for (;;) {
                bool progressed = false;
                for (int lane = 0; lane < kWarp; ++lane) {
                    const int t = base + lane;
                    if (g_cta->lanes[t].phase == LanePhase::ready) {
                        threadIdx.x = unsigned(t);
                        require(swapcontext(&g_cta->host, &g_cta->lanes[t].ctx) == 0, "resume failed");
                        if (g_cta->error) std::rethrow_exception(g_cta->error);
                        progressed = true;
                        any_active = true;
                    }
                }
                bool all_shfl = true;
                bool any_shfl = false;
                int off = -1;
                for (int lane = 0; lane < kWarp; ++lane) {
                    auto& l = g_cta->lanes[base + lane];
                    if (l.phase == LanePhase::shuffle) {
                        any_shfl = true;
                        if (off < 0) off = l.key;
                        require(l.key == off, "divergent shuffle offset within warp");
                    } else {
                        all_shfl = false;
                    }
                }
                if (all_shfl) {
                    for (int lane = 0; lane < kWarp; ++lane) {
                        g_cta->lanes[base + lane].recv = g_cta->lanes[base + (lane ^ off)].sent;
                        g_cta->lanes[base + lane].phase = LanePhase::ready;
                    }
                    progressed = true;
                    any_active = true;
                } else if (any_shfl) {
                    // Ensure no lane in this warp finished or hit a barrier while siblings wait in shuffle.
                    bool any_ready = false;
                    for (int lane = 0; lane < kWarp; ++lane) {
                        if (g_cta->lanes[base + lane].phase == LanePhase::ready) any_ready = true;
                    }
                    require(any_ready, "divergent __shfl_xor_sync within warp!");
                }
                if (!progressed) break;
            }
        }
        bool all_done = true, all_bar = true;
        int bar_key = -1;
        for (int t = 0; t < n_threads; ++t) {
            const auto ph = g_cta->lanes[t].phase;
            if (ph != LanePhase::done) all_done = false;
            if (ph != LanePhase::barrier) all_bar = false;
            else {
                if (bar_key < 0) bar_key = g_cta->lanes[t].key;
                require(g_cta->lanes[t].key == bar_key, "divergent __syncthreads() across CTA!");
            }
        }
        if (all_done) return;
        if (all_bar) {
            for (int t = 0; t < n_threads; ++t) g_cta->lanes[t].phase = LanePhase::ready;
            ++round;
            continue;
        }
        require(any_active, "CTA deadlock: threads stalled on mismatched barrier/shuffle");
    }
}

// ---- Live-extracted U3 types, FP16 conversion, packer & kernels ----
constexpr int kImmaU4MaxK = 32768;
static inline size_t imma_u4_align16(size_t n) noexcept { return (n + 15u) & ~size_t(15u); }
static inline bool imma_u3_eligible_shape(int n_in, int n_out) noexcept {
    return n_in >= 256 && n_in <= kImmaU4MaxK && (n_in % 256) == 0 &&
           n_out >= 64 && (n_out % 64) == 0;
}
static inline size_t imma_u3_meta_off(int n_in, int n_out) noexcept {
    return imma_u4_align16((size_t(n_out) * size_t(n_in) * 3u) >> 3);
}
static inline size_t imma_u3_bytes(int n_in, int n_out) noexcept {
    if (!imma_u3_eligible_shape(n_in, n_out)) return 0;
    const size_t n_groups = size_t(n_out) * size_t(n_in / 256);
    return imma_u4_align16(imma_u3_meta_off(n_in, n_out) + n_groups * sizeof(uint32_t));
}

@EXTRACTED_U3_FP16@

static inline float __half2float(__half h) { return u3_fp16_u16_to_f32(h.raw); }

@EXTRACTED_U3_PACKER@
@EXTRACTED_U3_KERNELS@

// ---- Independent mathematical unpacker & 0-ULP oracle ----
struct DecodedGroup256 {
    uint8_t u[256];
    float sc;
    uint32_t wsum;
};

static DecodedGroup256 decode_u3_group(const uint4* w_u4, const uint2* w_meta, int row, int g, int k4) {
    DecodedGroup256 out{};
    const int b64 = row >> 6;
    const int r = row & 63;
    const int slot = (r << 2) | k4;
    const uint2 wm = w_meta[size_t(b64) * 256u + size_t(slot)];
    const uint32_t m = (g == 0) ? wm.x : wm.y;
    out.sc = u3_fp16_u16_to_f32(uint16_t(m & 0xffffu));
    out.wsum = m >> 16;

    const size_t base = size_t(b64) * 12u * 256u + size_t(slot);
    uint32_t check_sum = 0u;
    for (int half128 = 0; half128 < 2; ++half128) {
        const uint4 q0 = w_u4[base + size_t(g * 6 + half128 * 3 + 0) * 256u];
        const uint4 q1 = w_u4[base + size_t(g * 6 + half128 * 3 + 1) * 256u];
        const uint4 q2 = w_u4[base + size_t(g * 6 + half128 * 3 + 2) * 256u];
        const uint32_t words[12] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w, q2.x, q2.y, q2.z, q2.w};
        for (int c = 0; c < 4; ++c) {
            const uint32_t w0 = words[c * 3 + 0];
            const uint32_t w1 = words[c * 3 + 1];
            const uint32_t w2 = words[c * 3 + 2];
            for (int b = 0; b < 4; ++b) {
                const uint32_t b0 = (w0 >> (8 * b)) & 0xffu;
                const uint32_t b1 = (w1 >> (8 * b)) & 0xffu;
                const uint32_t b2 = (w2 >> (8 * b)) & 0xffu;
                uint8_t vals[8] = {
                    uint8_t(b0 & 7u),
                    uint8_t((b0 >> 3) & 7u),
                    uint8_t(((b0 >> 6) & 3u) | ((b1 & 1u) << 2)),
                    uint8_t((b1 >> 1) & 7u),
                    uint8_t((b1 >> 4) & 7u),
                    uint8_t(((b1 >> 7) & 1u) | ((b2 & 3u) << 1)),
                    uint8_t((b2 >> 2) & 7u),
                    uint8_t((b2 >> 5) & 7u),
                };
                for (int k = 0; k < 8; ++k) {
                    out.u[half128 * 128 + c * 32 + k * 4 + b] = vals[k];
                    check_sum += vals[k];
                }
            }
        }
    }
    require(check_sum == out.wsum, "packer/decoder wsum mismatch");
    return out;
}

static float oracle_logit(const uint4* w_u4, const uint2* w_meta,
                          const uint32_t* x_u32, float x_scale,
                          int row_in, int row_out, int eff_n_out, float out_scale) {
    if (row_out >= eff_n_out) return -INFINITY;
    const uint32_t* xr = x_u32 + size_t(row_in) * 512u;
    float acc_k4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k4 = 0; k4 < 4; ++k4) {
        float acc = 0.0f;
        for (int g = 0; g < 2; ++g) {
            const DecodedGroup256 dg = decode_u3_group(w_u4, w_meta, row_out, g, k4);
            uint32_t dot = 0u, xsum = 0u;
            const int x_word_base = (g * 4 + k4) * 64;
            for (int w = 0; w < 64; ++w) {
                const uint32_t xv = xr[x_word_base + w];
                for (int b = 0; b < 4; ++b) {
                    const uint32_t xb = (xv >> (8 * b)) & 0xffu;
                    dot += uint32_t(dg.u[w * 4 + b]) * xb;
                    xsum += xb;
                }
            }
            const int32_t sd = int32_t((dot << 1) - (dg.wsum << 8) - xsum * 7u + 256u * 896u);
            acc = fmaf(float(sd), dg.sc, acc);
        }
        acc_k4[k4] = acc;
    }
    // Exact 4-lane xor butterfly: (0+1) + (2+3)
    const float sum4 = (acc_k4[0] + acc_k4[1]) + (acc_k4[2] + acc_k4[3]);
    const float v = sum4 * (x_scale * out_scale);
    return !isnan(v) ? v : -INFINITY;
}

struct BlockRef {
    float m;
    int32_t idx;
    float s;
};

static BlockRef oracle_reduce_block(const std::vector<float>& vals, int row_base, int eff_n_out) {
    const int B = int(vals.size());
    std::vector<float> vm(B);
    std::vector<int32_t> vi(B);
    for (int j = 0; j < B; ++j) {
        vm[j] = vals[j];
        vi[j] = (vals[j] > -INFINITY) ? (row_base + j) : eff_n_out;
    }
    // Exact power-of-2 xor butterfly reduction matching __shfl_xor_sync(B/2 .. 1)
    for (int off = B >> 1; off > 0; off >>= 1) {
        std::vector<float> nm(B);
        std::vector<int32_t> ni(B);
        for (int j = 0; j < B; ++j) {
            const float m = vm[j], om = vm[j ^ off];
            const int32_t idx = vi[j], oi = vi[j ^ off];
            if (om > m || (om == m && oi < idx)) { nm[j] = om; ni[j] = oi; }
            else { nm[j] = m; ni[j] = idx; }
        }
        vm.swap(nm);
        vi.swap(ni);
    }
    const float m = vm[0];
    const int32_t idx = vi[0];
    std::vector<float> ve(B);
    for (int j = 0; j < B; ++j) {
        const float v = vals[j];
        ve[j] = (m > -INFINITY && v > -INFINITY && v > m - 20.0f) ? __expf(v - m) : 0.0f;
    }
    for (int off = B >> 1; off > 0; off >>= 1) {
        std::vector<float> ne(B);
        for (int j = 0; j < B; ++j) ne[j] = ve[j] + ve[j ^ off];
        ve.swap(ne);
    }
    return {m, idx, ve[0]};
}

static U3LikeliestOut oracle_final(const float* bmax, const int32_t* bidx, const float* bsum,
                                   int num_blocks, int n_vocab) {
    float wm[16], ws[16];
    int32_t wi[16];
    for (int w = 0; w < 16; ++w) {
        float lm[32], ls[32];
        int32_t li[32];
        for (int lane = 0; lane < 32; ++lane) {
            const int tid = w * 32 + lane;
            float m = -INFINITY, s = 0.0f;
            int32_t at = n_vocab;
            for (int b = tid; b < num_blocks; b += 512) {
                u3_merge_online_argmax(m, at, s, bmax[b], bidx[b], bsum[b]);
            }
            lm[lane] = m; li[lane] = at; ls[lane] = s;
        }
        for (int off = 16; off > 0; off >>= 1) {
            float nm[32], ns[32];
            int32_t ni[32];
            for (int lane = 0; lane < 32; ++lane) {
                float m = lm[lane], s = ls[lane];
                int32_t at = li[lane];
                u3_merge_online_argmax(m, at, s, lm[lane ^ off], li[lane ^ off], ls[lane ^ off]);
                nm[lane] = m; ni[lane] = at; ns[lane] = s;
            }
            std::memcpy(lm, nm, sizeof(lm));
            std::memcpy(li, ni, sizeof(li));
            std::memcpy(ls, ns, sizeof(ls));
        }
        wm[w] = lm[0]; wi[w] = li[0]; ws[w] = ls[0];
    }
    float m0 = wm[0], s0 = ws[0];
    int32_t i0 = wi[0];
    for (int w = 1; w < 16; ++w) {
        u3_merge_online_argmax(m0, i0, s0, wm[w], wi[w], ws[w]);
    }
    U3LikeliestOut out{};
    out.token = (i0 < n_vocab) ? i0 : 0;
    out.prob = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
    return out;
}

// ---- Deterministic PRNG & CCT case builder ----
struct Rng {
    uint64_t s;
    uint32_t next() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return uint32_t((s * 2685821657736338717ULL) >> 32);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (float(next() & 0xffffffu) / float(0x1000000u));
    }
};

enum class CaseMode {
    Ordinary,
    TailPadPoison,
    IntraAndCrossTie,
    ExpCutoff20,
    MixedDegenerate,
    LastValidVocab,
};

struct CctCase {
    const char* name;
    int total_rows;
    int eff_n_out;
    float out_scale;
    CaseMode mode;
    uint64_t seed;
};

struct KernelArgs {
    const uint4* w_u4;
    const uint2* w_meta;
    const uint32_t* x_u32;
    const float* x_scales;
    float* bmax;
    int32_t* bidx;
    float* bsum;
    int num_blocks;
    int eff_n_out;
    int total_rows;
    float out_scale;
};
static KernelArgs g_kargs{};

struct FinalArgs {
    const float* bmax;
    const int32_t* bidx;
    const float* bsum;
    int num_blocks;
    int n_vocab;
    U3LikeliestOut* out;
};
static FinalArgs g_fargs{};

static void step_16row() {
    imma_u3_g256_dense_r8_16row_argmax_kernel(
        g_kargs.w_u4, g_kargs.w_meta, g_kargs.x_u32, g_kargs.x_scales,
        g_kargs.bmax, g_kargs.bidx, g_kargs.bsum,
        g_kargs.num_blocks, g_kargs.eff_n_out, g_kargs.total_rows, g_kargs.out_scale);
}
static void step_32row() {
    imma_u3_g256_dense_r8_32row_argmax_kernel(
        g_kargs.w_u4, g_kargs.w_meta, g_kargs.x_u32, g_kargs.x_scales,
        g_kargs.bmax, g_kargs.bidx, g_kargs.bsum,
        g_kargs.num_blocks, g_kargs.eff_n_out, g_kargs.total_rows, g_kargs.out_scale);
}
static void step_final() {
    imma_u3_argmax_final_kernel(
        g_fargs.bmax, g_fargs.bidx, g_fargs.bsum,
        g_fargs.num_blocks, g_fargs.n_vocab, g_fargs.out);
}

static void run_case_for_kernel(const CctCase& tc, bool is_32row) {
    const int n_in = 2048;
    const int n_pad = (tc.eff_n_out + 63) & ~63;
    const int block_rows = is_32row ? 32 : 16;
    const int num_blocks = (tc.eff_n_out + block_rows - 1) / block_rows;
    Rng rng{tc.seed};

    // Build FP32 weights [n_pad x 2048] and pack via live imma_pack_u3_dense_rows
    std::vector<float> w_f32(size_t(n_pad) * size_t(n_in), 0.0f);
    for (int r = 0; r < n_pad; ++r) {
        for (int c = 0; c < n_in; ++c) {
            w_f32[size_t(r) * size_t(n_in) + size_t(c)] = rng.uniform(-0.35f, 0.35f);
        }
    }

    // Build CompactX activations [8 x 512 uint32] + scales [8]
    std::vector<uint32_t> x_u32(8u * 512u, 0x80808080u);
    std::vector<float> x_scales(8u, 0.01f);
    for (int ri = 0; ri < tc.total_rows; ++ri) {
        x_scales[ri] = rng.uniform(0.004f, 0.025f);
        for (int w = 0; w < 512; ++w) {
            uint32_t packed = 0u;
            for (int b = 0; b < 4; ++b) {
                const uint32_t q = 1u + (rng.next() % 254u); // [1..254]
                packed |= (q << (8 * b));
            }
            x_u32[size_t(ri) * 512u + size_t(w)] = packed;
        }
    }

    // Inject adversarial patterns per CaseMode
    if (tc.mode == CaseMode::TailPadPoison) {
        // Poison padded rows [eff_n_out .. n_pad) with huge positive weights aligned with x > 128
        for (int ri = 0; ri < tc.total_rows; ++ri) {
            for (int w = 0; w < 512; ++w) x_u32[size_t(ri) * 512u + size_t(w)] = 0xDCDCDCDCu;
        }
        for (int r = tc.eff_n_out; r < n_pad; ++r) {
            for (int c = 0; c < n_in; ++c) w_f32[size_t(r) * size_t(n_in) + size_t(c)] = 10.0f;
        }
    } else if (tc.mode == CaseMode::IntraAndCrossTie) {
        // Construct exact ties both within a block (rows 17 & 29) and across blocks (rows 17, 29, 67).
        for (int ri = 0; ri < tc.total_rows; ++ri) {
            for (int w = 0; w < 512; ++w) x_u32[size_t(ri) * 512u + size_t(w)] = 0xC8C8C8C8u; // +72
        }
        std::vector<float> peak_row(size_t(n_in), 1.5f);
        for (int idx : {17, 29, 67}) {
            if (idx < tc.eff_n_out) {
                std::memcpy(&w_f32[size_t(idx) * size_t(n_in)], peak_row.data(), size_t(n_in) * sizeof(float));
            }
        }
    } else if (tc.mode == CaseMode::ExpCutoff20) {
        // Uniform positive activation (x - 128 = +16 across 2048 dims => sum = 32768).
        // With x_scale = 1/1024 and out_scale = 0.5, each 1.0 of constant weight maps to logit = 16.0:
        //   r=35  (w=1.5625)  -> logit = +25.0 (peak)
        //   r=36  (w=0.8125)  -> logit = +13.0 (m - 12.0 > m - 20.0 -> kept, measurably lowers prob)
        //   r=37  (w=0.28125) -> logit =  +4.5 (m - 20.5 <= m - 20.0 -> truncated to 0 inside block)
        //   r=65  (w=0.34375) -> logit =  +5.5 (m - 19.5 > m - 20.0 -> kept across blocks in final merge)
        //   r=99  (w=0.28125) -> logit =  +4.5 (m - 20.5 <= m - 20.0 -> truncated across blocks in final merge)
        for (int ri = 0; ri < tc.total_rows; ++ri) {
            x_scales[ri] = 1.0f / 1024.0f;
            for (int w = 0; w < 512; ++w) x_u32[size_t(ri) * 512u + size_t(w)] = 0x90909090u;
        }
        for (int r = 0; r < tc.eff_n_out; ++r) {
            float val = -0.5f;
            if (r == 35) val = 1.5625f;
            else if (r == 36) val = 0.8125f;
            else if (r == 37 || r == 99) val = 0.28125f;
            else if (r == 65) val = 0.34375f;
            for (int c = 0; c < n_in; ++c) w_f32[size_t(r) * size_t(n_in) + size_t(c)] = val;
        }
    } else if (tc.mode == CaseMode::MixedDegenerate) {
        // Row 0: NaN x_scale -> all logits NaN -> masked to -INF -> token=0, prob=0.0f
        x_scales[0] = std::numeric_limits<float>::quiet_NaN();
        // Row 1: 0.0f x_scale -> all valid logits exactly 0.0f -> tie across all eff_n_out -> token=0, prob=1/eff_n_out
        x_scales[1] = 0.0f;
        // Row 2: -INFINITY x_scale with zero-ish dot products -> masked to -INF -> token=0, prob=0.0f
        x_scales[2] = -std::numeric_limits<float>::infinity();
        for (int w = 0; w < 512; ++w) x_u32[2u * 512u + size_t(w)] = 0x80808080u; // 0 * -INF = NaN -> -INF
        // Row 7: distinct strong peak at last valid vocab id (eff_n_out - 1 = 132)
        for (int w = 0; w < 512; ++w) x_u32[7u * 512u + size_t(w)] = 0xC0C0C0C0u;
        for (int c = 0; c < n_in; ++c) {
            w_f32[size_t(tc.eff_n_out - 1) * size_t(n_in) + size_t(c)] = 3.0f;
        }
    } else if (tc.mode == CaseMode::LastValidVocab) {
        for (int ri = 0; ri < tc.total_rows; ++ri) {
            for (int w = 0; w < 512; ++w) x_u32[size_t(ri) * 512u + size_t(w)] = 0xB8B8B8B8u;
        }
        for (int c = 0; c < n_in; ++c) {
            w_f32[size_t(tc.eff_n_out - 1) * size_t(n_in) + size_t(c)] = 4.0f;
        }
        // Also poison tail beyond eff_n_out
        for (int r = tc.eff_n_out; r < n_pad; ++r) {
            for (int c = 0; c < n_in; ++c) w_f32[size_t(r) * size_t(n_in) + size_t(c)] = 9.0f;
        }
    }

    const size_t w_bytes = imma_u3_bytes(n_in, n_pad);
    std::vector<uint8_t> w_buf(w_bytes, 0);
    imma_pack_u3_dense_rows(w_f32.data(), w_buf.data(), n_in, n_pad, 0, n_pad);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_buf.data());
    const uint2* w_meta = reinterpret_cast<const uint2*>(w_buf.data() + imma_u3_meta_off(n_in, n_pad));

    // Allocate outputs with sentinel canaries around valid region [total_rows * num_blocks]
    const size_t active_n = size_t(tc.total_rows) * size_t(num_blocks);
    const size_t pad_n = size_t(8) * size_t(num_blocks) + 32u;
    const float kCanaryF = -777.25f;
    const int32_t kCanaryI = 0x5A5A1234;
    std::vector<float> bmax(pad_n, kCanaryF);
    std::vector<int32_t> bidx(pad_n, kCanaryI);
    std::vector<float> bsum(pad_n, kCanaryF);

    g_kargs = {w_u4, w_meta, x_u32.data(), x_scales.data(),
               bmax.data(), bidx.data(), bsum.data(),
               num_blocks, tc.eff_n_out, tc.total_rows, tc.out_scale};

    // Execute every block CTA on 256-lane ucontext simulator
    for (int b = 0; b < num_blocks; ++b) {
        blockIdx = {unsigned(b), 0u, 0u};
        execute_cta(256, is_32row ? step_32row : step_16row);
    }

    // Canary check: nothing beyond active_n may be touched!
    for (size_t i = active_n; i < pad_n; ++i) {
        if (fbits(bmax[i]) != fbits(kCanaryF) || bidx[i] != kCanaryI || fbits(bsum[i]) != fbits(kCanaryF)) {
            std::fprintf(stderr, "U3_R8_CCT_FAIL: OOB canary clobbered kernel=%s case=%s idx=%zu\n",
                         is_32row ? "32row" : "16row", tc.name, i);
            std::exit(1);
        }
    }

    // Compare every block's (bmax, bidx, bsum) bit-for-bit against independent math oracle
    std::vector<float> ref_bmax(active_n), ref_bsum(active_n);
    std::vector<int32_t> ref_bidx(active_n);
    for (int ri = 0; ri < tc.total_rows; ++ri) {
        for (int b = 0; b < num_blocks; ++b) {
            std::vector<float> blk_vals(size_t(block_rows), -INFINITY);
            for (int j = 0; j < block_rows; ++j) {
                blk_vals[size_t(j)] = oracle_logit(
                    w_u4, w_meta, x_u32.data(), x_scales[ri], ri, b * block_rows + j, tc.eff_n_out, tc.out_scale);
            }
            const BlockRef ref = oracle_reduce_block(blk_vals, b * block_rows, tc.eff_n_out);
            const size_t o = size_t(ri) * size_t(num_blocks) + size_t(b);
            ref_bmax[o] = ref.m;
            ref_bidx[o] = ref.idx;
            ref_bsum[o] = ref.s;

            if (fbits(bmax[o]) != fbits(ref.m) || bidx[o] != ref.idx || fbits(bsum[o]) != fbits(ref.s)) {
                std::fprintf(stderr,
                    "U3_R8_CCT_FAIL: block mismatch kernel=%s case=%s row=%d blk=%d "
                    "got=(%g/%08x, %d, %g/%08x) ref=(%g/%08x, %d, %g/%08x)\n",
                    is_32row ? "32row" : "16row", tc.name, ri, b,
                    bmax[o], fbits(bmax[o]), bidx[o], bsum[o], fbits(bsum[o]),
                    ref.m, fbits(ref.m), ref.idx, ref.s, fbits(ref.s));
                std::exit(1);
            }
        }
    }

    // Run live 512-lane imma_u3_argmax_final_kernel per row & verify bit-exact U3LikeliestOut
    std::vector<U3LikeliestOut> got_out(size_t(tc.total_rows) + 4u, {-999, -999.0f});
    g_fargs = {bmax.data(), bidx.data(), bsum.data(), num_blocks, tc.eff_n_out, got_out.data()};
    for (int ri = 0; ri < tc.total_rows; ++ri) {
        blockIdx = {0u, unsigned(ri), 0u};
        execute_cta(512, step_final);
    }
    for (int ri = tc.total_rows; ri < tc.total_rows + 4; ++ri) {
        if (got_out[ri].token != -999 || fbits(got_out[ri].prob) != fbits(-999.0f)) {
            std::fprintf(stderr, "U3_R8_CCT_FAIL: final output canary clobbered kernel=%s case=%s\n",
                         is_32row ? "32row" : "16row", tc.name);
            std::exit(1);
        }
    }
    for (int ri = 0; ri < tc.total_rows; ++ri) {
        const size_t base = size_t(ri) * size_t(num_blocks);
        const U3LikeliestOut ref = oracle_final(&ref_bmax[base], &ref_bidx[base], &ref_bsum[base],
                                                num_blocks, tc.eff_n_out);
        if (got_out[ri].token != ref.token || fbits(got_out[ri].prob) != fbits(ref.prob)) {
            std::fprintf(stderr,
                "U3_R8_CCT_FAIL: final mismatch kernel=%s case=%s row=%d "
                "got=(tok=%d, prob=%g/%08x) ref=(tok=%d, prob=%g/%08x)\n",
                is_32row ? "32row" : "16row", tc.name, ri,
                got_out[ri].token, got_out[ri].prob, fbits(got_out[ri].prob),
                ref.token, ref.prob, fbits(ref.prob));
            std::exit(1);
        }
        // Explicit contract checks on degenerate / tie / tail cases
        if (tc.mode == CaseMode::TailPadPoison || tc.mode == CaseMode::LastValidVocab) {
            if (got_out[ri].token < 0 || got_out[ri].token >= tc.eff_n_out) {
                std::fprintf(stderr, "U3_R8_CCT_FAIL: tail OOB token=%d >= eff_n_out=%d\n",
                             got_out[ri].token, tc.eff_n_out);
                std::exit(1);
            }
        }
        if (tc.mode == CaseMode::ExpCutoff20) {
            if (got_out[ri].token != 35 || !(got_out[ri].prob < 1.0f && got_out[ri].prob > 0.9999f)) {
                std::fprintf(stderr, "U3_R8_CCT_FAIL: ExpCutoff20 expected tok=35 & prob in (0.9999, 1.0), got=(%d, %.9g)\n",
                             got_out[ri].token, got_out[ri].prob);
                std::exit(1);
            }
        }
        if (tc.mode == CaseMode::IntraAndCrossTie && got_out[ri].token != 17) {
            std::fprintf(stderr, "U3_R8_CCT_FAIL: tie-break expected smallest idx=17 got=%d\n", got_out[ri].token);
            std::exit(1);
        }
        if (tc.mode == CaseMode::MixedDegenerate) {
            if (ri == 0 || ri == 2) {
                if (got_out[ri].token != 0 || fbits(got_out[ri].prob) != fbits(0.0f)) {
                    std::fprintf(stderr, "U3_R8_CCT_FAIL: all-NaN/-INF row=%d expected (0, 0.0) got=(%d, %g)\n",
                                 ri, got_out[ri].token, got_out[ri].prob);
                    std::exit(1);
                }
            } else if (ri == 1) {
                const float exp_p = 1.0f / float(tc.eff_n_out);
                if (got_out[ri].token != 0 || std::fabs(got_out[ri].prob - exp_p) > 1e-6f) {
                    std::fprintf(stderr, "U3_R8_CCT_FAIL: all-zero row=1 expected (0, %g) got=(%d, %g)\n",
                                 exp_p, got_out[ri].token, got_out[ri].prob);
                    std::exit(1);
                }
            } else if (ri == 7 && got_out[ri].token != tc.eff_n_out - 1) {
                std::fprintf(stderr, "U3_R8_CCT_FAIL: row=7 expected last vocab %d got=%d\n",
                             tc.eff_n_out - 1, got_out[ri].token);
                std::exit(1);
            }
        }
        if (tc.mode == CaseMode::LastValidVocab && got_out[ri].token != tc.eff_n_out - 1) {
            std::fprintf(stderr, "U3_R8_CCT_FAIL: LastValidVocab expected %d got=%d\n",
                         tc.eff_n_out - 1, got_out[ri].token);
            std::exit(1);
        }
    }
}

int main(int argc, char** argv) {
    auto sim = std::make_unique<CtaSim>();
    g_cta = sim.get();
    const std::string which = (argc >= 2) ? argv[1] : "both";

    const CctCase cases[] = {
        {"r5_n64_ordinary",      5,  64, 1.0f,   CaseMode::Ordinary,         0x11110001ULL},
        {"r6_n70_tail_poison",   6,  70, 0.375f, CaseMode::TailPadPoison,    0x22220002ULL},
        {"r7_n80_tie_break",     7,  80, 1.25f,  CaseMode::IntraAndCrossTie, 0x33330003ULL},
        {"r8_n128_exp20_cut",    8, 128, 0.5f,   CaseMode::ExpCutoff20,      0x44440004ULL},
        {"r8_n133_degenerate",   8, 133, 2.5f,   CaseMode::MixedDegenerate,  0x55550005ULL},
        {"r5_n133_last_valid",   5, 133, 1.0f,   CaseMode::LastValidVocab,   0x66660006ULL},
    };

    int ran = 0;
    for (const auto& tc : cases) {
        if (which == "both" || which == "16row") {
            run_case_for_kernel(tc, false);
            ++ran;
        }
        if (which == "both" || which == "32row") {
            run_case_for_kernel(tc, true);
            ++ran;
        }
    }
    std::printf("U3_R8_CCT_OK which=%s runs=%d\n", which.c_str(), ran);
    return 0;
}
'''


class TestWaveCdm9cLmheadOptIn(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp_raw = U4_HPP.read_text(encoding="utf-8")
        cls.hip_raw = U4_HIP.read_text(encoding="utf-8")
        cls.seams_raw = SEAMS_CPP.read_text(encoding="utf-8")

        cls.hpp_clean = strip_comments(cls.hpp_raw)
        cls.hip_clean = strip_comments(cls.hip_raw)
        cls.seams_clean = strip_comments(cls.seams_raw)

        cls.sw_32_fn = extract_definition(
            cls.hip_clean,
            r"static\s+inline\s+bool\s+imma_musa_u3_lmhead_r8_32row_enabled\s*\(\s*\)\s*(?:noexcept\s*)?\{",
        )
        cls.sw_16_fn = extract_definition(
            cls.hip_clean,
            r"static\s+inline\s+bool\s+imma_musa_u3_lmhead_r8_16row_enabled\s*\(\s*\)\s*(?:noexcept\s*)?\{",
        )
        cls.sw_split4_fn = extract_definition(
            cls.hip_clean,
            r"static\s+inline\s+bool\s+imma_musa_u3_lmhead_r8_split4_enabled\s*\(\s*\)\s*(?:noexcept\s*)?\{",
        )
        cls.sw_slc_fn = extract_definition(
            cls.hip_clean,
            r"static\s+inline\s+bool\s+imma_musa_u3_lmhead_slc_swizzle_enabled\s*\(\s*\)\s*(?:noexcept\s*)?\{",
        )
        cls.sw_64col_fn = extract_definition(
            cls.hip_clean,
            r"static\s+inline\s+bool\s+imma_musa_u3_lmhead_r8_64col_enabled\s*\(\s*\)\s*(?:noexcept\s*)?\{",
        )
        cls.k16_fn = extract_definition(
            cls.hip_clean,
            r"__global__\s+void\s+__launch_bounds__[^{]*\bimma_u3_g256_dense_r8_16row_argmax_kernel\s*\(",
        )
        cls.k32_fn = extract_definition(
            cls.hip_clean,
            r"__global__\s+void\s+__launch_bounds__[^{]*\bimma_u3_g256_dense_r8_32row_argmax_kernel\s*\(",
        )
        cls.kfinal_fn = extract_definition(
            cls.hip_clean,
            r"__global__\s+void\s+__launch_bounds__[^{]*\bimma_u3_argmax_final_kernel\s*\(",
        )
        cls.dp12_fn = extract_definition(
            cls.hip_clean,
            r"template\s*<[^>]+>\s*__device__\s+__forceinline__\s+void\s+u3_dp12_u4_rN\s*\(",
        )
        cls.merge_fn = extract_definition(
            cls.hip_clean,
            r"__device__\s+__forceinline__\s+void\s+u3_merge_online_argmax\s*\(",
        )
        cls.f32_to_fp16_fn = extract_definition(
            cls.hip_clean,
            r"inline\s+uint16_t\s+u3_f32_to_fp16_u16\s*\(",
        )
        cls.fp16_to_f32_fn = extract_definition(
            cls.hip_clean,
            r"inline\s+float\s+u3_fp16_u16_to_f32\s*\(",
        )
        cls.qpack_fn = extract_definition(
            cls.hip_clean,
            r"inline\s+uint32_t\s+u3_quantize_pack_group256\s*\(",
        )
        cls.pack_dense_fn = extract_definition(
            cls.hip_clean,
            r"void\s+imma_pack_u3_dense_rows\s*\(",
        )

    # ------------------------------------------------------------------
    # R1: Dual opt-in switches default OFF + strict fail-closed abort
    # ------------------------------------------------------------------
    def test_r1_dual_optin_switches_strictness_runtime(self) -> None:
        cpp = (
            SWITCH_PROBE_TEMPLATE
            .replace("@SWITCH_32_FN@", self.sw_32_fn)
            .replace("@SWITCH_16_FN@", self.sw_16_fn)
        )
        with tempfile.TemporaryDirectory() as td:
            exe = compile_cpp(cpp, pathlib.Path(td), "switch_probe")

            # (env_val_or_None, expect_abort, expected_stdout)
            cases: list[tuple[str | None, bool, str | None]] = [
                (None,    False, "0"),
                ("0",     False, "0"),
                ("1",     False, "1"),
                ("",      True,  None),
                ("2",     True,  None),
                ("10",    True,  None),
                ("01",    True,  None),
                ("true",  True,  None),
                ("false", True,  None),
                (" 1",    True,  None),
            ]
            for which, env_name in (("16row", SWITCH_16_ENV), ("32row", SWITCH_32_ENV)):
                for val, expect_abort, expect_out in cases:
                    with self.subTest(switch=env_name, value=val):
                        env = {k: v for k, v in os.environ.items()
                               if k not in (SWITCH_16_ENV, SWITCH_32_ENV)}
                        if val is not None:
                            env[env_name] = val
                        r = subprocess.run([str(exe), which], env=env, text=True, capture_output=True, timeout=10)
                        if expect_abort:
                            self.assertEqual(
                                r.returncode,
                                -signal.SIGABRT,
                                f"{env_name}={val!r} must SIGABRT (-6), got rc={r.returncode} out={r.stdout!r} err={r.stderr!r}",
                            )
                            self.assertIn(
                                env_name,
                                r.stderr,
                                f"{env_name}={val!r} abort stderr must name {env_name}: {r.stderr!r}",
                            )
                        else:
                            self.assertEqual(r.returncode, 0, f"{env_name}={val!r} failed: {r.stderr}")
                            self.assertEqual(r.stdout.strip(), expect_out)

    # ------------------------------------------------------------------
    # R2 + R3: Mystery-2 scratch lifecycle, seams teardown & dispatch fallback
    # ------------------------------------------------------------------
    def _build_lifecycle_dispatch_code(self) -> str:
        # Extract real scratch globals + 3 scratch helpers + register + release + switches + imma_u3_lmhead_argmax
        m_globals = re.search(
            r"static\s+void\*\s+g_moe_h_preq_buf\[8\][\s\S]*?constexpr\s+size_t\s+kU3R8_16RowScratchBytes\s*=\s*[^;]+;",
            self.hip_clean,
        )
        self.assertIsNotNone(m_globals, "Missing per-device persistent scratch globals + kU3R8_16RowScratchBytes")

        fn_moe_scr = extract_definition(
            self.hip_clean, r"static\s+uint8_t\*\s+imma_moe_h_preq_scratch\s*\([^)]*\)\s*(?:noexcept\s*)?\{"
        )
        fn_u3_scr = extract_definition(
            self.hip_clean, r"static\s+uint8_t\*\s+imma_u3_r8_16row_scratch\s*\([^)]*\)\s*(?:noexcept\s*)?\{"
        )
        fn_gdn_scr = extract_definition(
            self.hip_clean, r"static\s+uint8_t\*\s+imma_gdn_scale_cx_scratch\s*\([^)]*\)\s*(?:noexcept\s*)?\{"
        )
        fn_reg = extract_definition(
            self.hip_clean, r"void\s+imma_register_u4_dense\s*\([^)]*\)\s*\{"
        )
        fn_rel = extract_definition(
            self.hip_clean, r"void\s+imma_release_u4_scratch\s*\([^)]*\)\s*(?:noexcept\s*)?\{"
        )
        fn_argmax = extract_definition(
            self.hip_clean, r"bool\s+imma_u3_lmhead_argmax\s*\([^)]*\)\s*\{"
        )

        # Rewrite CUDA triple-chevron kernel launches inside live imma_u3_lmhead_argmax to recording host stubs
        ops = {
            "imma_u3_g256_dense_r1_inline_f32_argmax_kernel": "stub_r1_inline",
            "imma_u3_g256_dense_r1_argmax_kernel": "stub_r1",
            "imma_u3_g256_dense_rN_argmax_kernel": "stub_rN",
            "imma_u3_g256_dense_r8_64col_argmax_kernel": "stub_r8_64col",
            "imma_u3_g256_dense_r8_32row_argmax_kernel": "stub_r8_32row",
            "imma_u3_g256_dense_r8_16row_argmax_kernel": "stub_r8_16row",
            "imma_u3_g256_dense_r8_argmax_kernel": "stub_r8_legacy",
            "imma_u3_argmax_final_kernel": "stub_final",
        }
        launch_pat = re.compile(
            r"\b([A-Za-z_]\w*)\s*(<[^<>]+>)?\s*<<<\s*(.*?)\s*>>>\s*\(",
            flags=re.S,
        )

        def repl_launch(m: re.Match[str]) -> str:
            kname, targs, cfg = m.group(1), m.group(2) or "", m.group(3)
            self.assertIn(kname, ops, f"Unexpected kernel launched by imma_u3_lmhead_argmax: {kname}")
            return f"{ops[kname]}{targs}({cfg}, "

        fn_argmax_host = launch_pat.sub(repl_launch, fn_argmax)
        self.assertNotIn("<<<", fn_argmax_host, "Unrewritten kernel launch remaining in imma_u3_lmhead_argmax")

        extracted = "\n\n".join([
            m_globals.group(0),
            fn_moe_scr,
            fn_u3_scr,
            fn_gdn_scr,
            self.sw_32_fn,
            self.sw_16_fn,
            self.sw_split4_fn,
            self.sw_slc_fn,
            self.sw_64col_fn,
            fn_reg,
            fn_rel,
            fn_argmax_host,
        ])
        return LIFECYCLE_AND_DISPATCH_TEMPLATE.replace("@EXTRACTED_LIFECYCLE_AND_DISPATCH@", extracted)

    def test_r2_mystery2_teardown_wiring_and_lifecycle_runtime(self) -> None:
        # Static cross-file header + seams.cpp teardown order checks
        self.assertRegex(
            self.hpp_clean,
            r"\bvoid\s+imma_release_u4_scratch\s*\(\s*int\s+dev\s*\)\s*noexcept\s*;",
            "imma_u4_experts.hpp must declare `void imma_release_u4_scratch(int dev) noexcept;`",
        )
        destroy_fn = extract_definition(
            self.seams_clean,
            r'extern\s+"C"\s+__attribute__\(\(visibility\("default"\)\)\)\s+void\s+herd_musa_pre_engine_destroy\s*\(',
        )
        pos_rel = destroy_fn.find("gm::imma_release_u4_scratch(e->device_)")
        pos_step4 = destroy_fn.find("e->st_ = nullptr")
        self.assertNotEqual(pos_rel, -1, "seams.cpp:herd_musa_pre_engine_destroy missing gm::imma_release_u4_scratch")
        self.assertNotEqual(pos_step4, -1, "seams.cpp:herd_musa_pre_engine_destroy missing Step 4 e->st_ = nullptr")
        self.assertLess(
            pos_rel,
            pos_step4,
            "Mystery-2 partial order violated: imma_release_u4_scratch must execute BEFORE e->st_ = nullptr",
        )
        self.assertIn("size_t(2) << 20", self.hip_clean, "kU3R8_16RowScratchBytes must be 2 MiB")

        # Runtime host-stub verification across (env, is_u3) combinations
        cpp = self._build_lifecycle_dispatch_code()
        with tempfile.TemporaryDirectory() as td:
            exe = compile_cpp(cpp, pathlib.Path(td), "lifecycle_probe")
            lifecycle_table = [
                # (name, env_overrides, is_u3_arg, expect_2m_arg)
                ("default_off_u3",    {},                        "u3",    "no2m"),
                ("r16_on_non_u3",     {SWITCH_16_ENV: "1"},      "nonu3", "no2m"),
                ("r32_on_non_u3",     {SWITCH_32_ENV: "1"},      "nonu3", "no2m"),
                ("r16_on_u3",         {SWITCH_16_ENV: "1"},      "u3",    "expect2m"),
                ("r32_on_u3",         {SWITCH_32_ENV: "1"},      "u3",    "expect2m"),
                ("both_on_u3",        {SWITCH_16_ENV: "1", SWITCH_32_ENV: "1"}, "u3", "expect2m"),
            ]
            for name, env_ov, u3_arg, exp_arg in lifecycle_table:
                with self.subTest(case=name):
                    env = {k: v for k, v in os.environ.items()
                           if k not in (SWITCH_16_ENV, SWITCH_32_ENV, SWITCH_SPLIT4_ENV, SWITCH_INLINE_ENV)}
                    env.update(env_ov)
                    r = subprocess.run([str(exe), "lifecycle", u3_arg, exp_arg],
                                       env=env, text=True, capture_output=True, timeout=15)
                    self.assertEqual(r.returncode, 0, f"{name} failed: {r.stderr}\n{r.stdout}")
                    self.assertIn("LIFECYCLE_OK", r.stdout)

    def test_r3_argmax_dispatch_and_fallback_table(self) -> None:
        cpp = self._build_lifecycle_dispatch_code()
        with tempfile.TemporaryDirectory() as td:
            exe = compile_cpp(cpp, pathlib.Path(td), "dispatch_probe")
            # Qwen4 vocab = 248320: blocks64=3880, blocks32=7760, blocks16=15520
            # For rows=8, eff_n_out=248320:
            #   x_need = 16384 + 32 + 32 = 16448
            #   b64 bytes = 3 * 8 * 3880 * 4 = 372,480 -> caller_sb_small = 400,000 (fits b64, NOT b32=744,960)
            #   caller_sb_big = 1,000,000 (fits b32 directly inside caller scratch!)
            # For rows=8, eff_n_out=350016:
            #   blocks64 = 5469 (b64 bytes = 525,024 -> caller_sb = 600,000)
            #   blocks16 = 21876 -> bm16+bi16+bs16 = 2,100,096 > 2 MiB (2,097,152) -> MUST fallback!
            dispatch_table = [
                # (name, env_ov, rows, eff_n_out, scratch_b, cap, preheat,
                #  exp_primary_prefix, exp_final_blocks, exp_allocs, exp_caller_sb)
                ("default_r8_64col_swizzle", {}, 8, 248320, 400000, 0, 0,
                 "r8_64col@(1,3880,1)x256;final@(1,8,1)x512", 3880, 0, 1),
                ("default_r8_64col_noswizzle", {SWITCH_SLC_ENV: "0"}, 8, 248320, 400000, 0, 0,
                 "r8_64col@(3880,1,1)x256;final@(1,8,1)x512", 3880, 0, 1),
                ("default_r16_64col_swizzle", {}, 16, 248320, 800000, 0, 0,
                 "r8_64col@(2,3880,1)x256;final@(1,16,1)x512", 3880, 0, 1),
                ("r64col_off_split4_swizzle", {SWITCH_64COL_ENV: "0"}, 8, 248320, 400000, 0, 0,
                 "rN_4@(2,3880,1)x256;final@(1,8,1)x512", 3880, 0, 1),
                ("r64col_off_split4_noswizzle", {SWITCH_64COL_ENV: "0", SWITCH_SLC_ENV: "0"}, 8, 248320, 400000, 0, 0,
                 "rN_4@(3880,2,1)x256;final@(1,8,1)x512", 3880, 0, 1),
                ("r64col_off_legacy_r8", {SWITCH_64COL_ENV: "0", SWITCH_SPLIT4_ENV: "0"}, 8, 248320, 400000, 0, 0,
                 "r8_legacy@(3880,1,1)x256;final@(1,8,1)x512", 3880, 0, 1),
                ("r32_uses_caller_scratch", {SWITCH_32_ENV: "1"}, 8, 248320, 1000000, 1, 0,
                 "r8_32row@(7760,1,1)x256;final@(1,8,1)x512", 7760, 0, 1),
                ("r32_uses_2mib_when_small_caller_sb", {SWITCH_32_ENV: "1"}, 8, 248320, 400000, 0, 0,
                 "r8_32row@(7760,1,1)x256;final@(1,8,1)x512", 7760, 1, 0),
                ("r32_capture_cold_fallback_r8_64col", {SWITCH_32_ENV: "1"}, 8, 248320, 400000, 1, 0,
                 "r8_64col@(1,3880,1)x256;final@(1,8,1)x512", 3880, 0, 1),
                ("r32_capture_cold_fallback_split4", {SWITCH_32_ENV: "1", SWITCH_64COL_ENV: "0", SWITCH_SLC_ENV: "0"}, 8, 248320, 400000, 1, 0,
                 "rN_4@(3880,2,1)x256;final@(1,8,1)x512", 3880, 0, 1),
                ("r32_capture_preheated_hits", {SWITCH_32_ENV: "1"}, 8, 248320, 400000, 1, 1,
                 "r8_32row@(7760,1,1)x256;final@(1,8,1)x512", 7760, 0, 0),
                ("r32_priority_over_r16", {SWITCH_32_ENV: "1", SWITCH_16_ENV: "1"}, 8, 248320, 1000000, 0, 0,
                 "r8_32row@(7760,1,1)x256;final@(1,8,1)x512", 7760, 0, 1),
                ("r16_ok_rows8", {SWITCH_16_ENV: "1"}, 8, 248320, 400000, 0, 0,
                 "r8_16row@(15520,1,1)x256;final@(1,8,1)x512", 15520, 1, 0),
                ("r16_ok_rows5", {SWITCH_16_ENV: "1"}, 5, 248320, 400000, 0, 0,
                 "r8_16row@(15520,1,1)x256;final@(1,5,1)x512", 15520, 1, 0),
                ("r16_capture_cold_fallback_split4", {SWITCH_16_ENV: "1", SWITCH_64COL_ENV: "0", SWITCH_SLC_ENV: "0"}, 8, 248320, 400000, 1, 0,
                 "rN_4@(3880,2,1)x256;final@(1,8,1)x512", 3880, 0, 1),
                ("r16_over_2mib_fallback_split4", {SWITCH_16_ENV: "1", SWITCH_64COL_ENV: "0", SWITCH_SLC_ENV: "0"}, 8, 350016, 600000, 0, 1,
                 "rN_4@(5469,2,1)x256;final@(1,8,1)x512", 5469, 0, 1),
                ("r16_over_2mib_fallback_legacy_r8", {SWITCH_16_ENV: "1", SWITCH_64COL_ENV: "0", SWITCH_SPLIT4_ENV: "0"},
                 8, 350016, 600000, 0, 1,
                 "r8_legacy@(5469,1,1)x256;final@(1,8,1)x512", 5469, 0, 1),
                ("rows4_never_hits_r8_paths", {SWITCH_32_ENV: "1", SWITCH_16_ENV: "1", SWITCH_INLINE_ENV: "0"},
                 4, 248320, 1000000, 0, 0,
                 "rN_4@(3880,1,1)x256;final@(1,4,1)x512", 3880, 0, 1),
            ]
            for (name, env_ov, rows, eff_n_out, sb, cap, preheat,
                 exp_seq, exp_fb, exp_allocs, exp_csb) in dispatch_table:
                with self.subTest(case=name):
                    env = {k: v for k, v in os.environ.items()
                           if k not in (SWITCH_16_ENV, SWITCH_32_ENV, SWITCH_SPLIT4_ENV, SWITCH_INLINE_ENV, SWITCH_64COL_ENV, SWITCH_SLC_ENV)}
                    env.update(env_ov)
                    r = subprocess.run(
                        [str(exe), "dispatch", str(rows), str(eff_n_out), str(sb), str(cap), str(preheat)],
                        env=env, text=True, capture_output=True, timeout=15,
                    )
                    self.assertEqual(r.returncode, 0, f"{name} failed: {r.stderr}\n{r.stdout}")
                    expected_line = (
                        f"DISPATCH_OK ok=1 allocs={exp_allocs} caller_sb={exp_csb} "
                        f"final_blocks={exp_fb} final_rows={rows} final_vocab={eff_n_out} seq={exp_seq}"
                    )
                    self.assertEqual(r.stdout.strip(), expected_line)

    # ------------------------------------------------------------------
    # R4: Static resource hygiene + Live 256/512-lane CTA 0-ULP CCT matrix
    # ------------------------------------------------------------------
    def _assemble_cta_cpp(self, k16_code: str, k32_code: str) -> str:
        fp16_code = self.f32_to_fp16_fn + "\n\n" + self.fp16_to_f32_fn
        packer_code = self.qpack_fn + "\n\n" + self.pack_dense_fn
        kernels_code = "\n\n".join([
            "struct U3LikeliestOut { int32_t token; float prob; };",
            self.merge_fn,
            self.dp12_fn,
            k32_code,
            k16_code,
            self.kfinal_fn,
        ])
        return (
            CTA_WITNESS_TEMPLATE
            .replace("@EXTRACTED_U3_FP16@", fp16_code)
            .replace("@EXTRACTED_U3_PACKER@", packer_code)
            .replace("@EXTRACTED_U3_KERNELS@", kernels_code)
        )

    def test_r4_static_resource_fences_and_live_cta_0ulp_cct(self) -> None:
        # Static resource fences on both opt-in r8 kernels
        for label, code, smem_bytes in (
            ("16row", self.k16_fn, "2048u"),
            ("32row", self.k32_fn, "2240u"),
        ):
            with self.subTest(static_kernel=label):
                self.assertRegex(code, r"__launch_bounds__\s*\(\s*256\s*,\s*2\s*\)",
                                 f"{label}: expected __launch_bounds__(256, 2)")
                self.assertIn(f"sizeof(u) + sizeof(sxs) == {smem_bytes}", code,
                              f"{label}: missing raw SMEM static_assert == {smem_bytes}")
                self.assertNotRegex(code, r"\batomic(?:Add|CAS|Exch|Max|Min|Or|And)\s*\(",
                                    f"{label}: global atomics forbidden")
                self.assertNotIn("__shfl_down_sync", code,
                                 f"{label}: __shfl_down_sync leaks 512 B SMEM on mp_21")
                self.assertEqual(find_local_stack_arrays(code), [],
                                 f"{label}: local stack arrays forbidden (causes LMEM spill)")

        # Live 256-lane / 512-lane ucontext CTA 0-ULP CCT matrix for BOTH kernels
        cpp = self._assemble_cta_cpp(self.k16_fn, self.k32_fn)
        with tempfile.TemporaryDirectory() as td:
            exe = compile_cpp(cpp, pathlib.Path(td), "cta_witness")
            r = subprocess.run([str(exe), "both"], text=True, capture_output=True, timeout=60)
            self.assertEqual(r.returncode, 0, f"Live CTA 0-ULP witness FAILED:\n{r.stderr}\n{r.stdout}")
            self.assertIn("U3_R8_CCT_OK which=both runs=12", r.stdout)

    # ------------------------------------------------------------------
    # R5: Adversarial single-fault mutants on BOTH 16row & 32row kernels
    # ------------------------------------------------------------------
    def test_r5_adversarial_single_fault_mutants(self) -> None:
        mutants = [
            # (label, target_kernel, regex, replacement)
            ("mut_16row_sub4_offset", "16row",
             r"size_t\s*\(\s*sub4\s*\*\s*64\s*\+\s*lt64\s*\)",
             "size_t(0 * 64 + lt64)"),
            ("mut_16row_grp_row_idx", "16row",
             r"\bconst\s+int\s+my_r0\s*=\s*grp\s*\*\s*2\s*;",
             "const int my_r0 = 0;"),
            ("mut_32row_half32_offset", "32row",
             r"\bhalf32\s*\*\s*128\s*\+\s*warp\s*\*\s*16\s*\+\s*lt16\b",
             "0 * 128 + warp * 16 + lt16"),
            ("mut_32row_rgrp_row_idx", "32row",
             r"\bconst\s+int\s+my_r0\s*=\s*r_grp\s*\*\s*4\s*;",
             "const int my_r0 = 0;"),
            ("mut_16row_drop_nan_guard", "16row",
             r"row_out\s*<\s*logical_n_out\s*&&\s*!isnan\s*\(\s*v0\s*\)",
             "row_out < logical_n_out"),
            ("mut_32row_tie_unstable", "32row",
             r"om\s*==\s*m\s*&&\s*oi\s*<\s*idx",
             "om == m && oi > idx"),
        ]
        with tempfile.TemporaryDirectory() as td:
            work = pathlib.Path(td)
            for label, target, pat, repl in mutants:
                with self.subTest(mutant=label):
                    if target == "16row":
                        k16_mut = mutate_once(self.k16_fn, pat, repl, label)
                        cpp = self._assemble_cta_cpp(k16_mut, self.k32_fn)
                    else:
                        k32_mut = mutate_once(self.k32_fn, pat, repl, label)
                        cpp = self._assemble_cta_cpp(self.k16_fn, k32_mut)
                    exe = compile_cpp(cpp, work, f"witness_{label}")
                    r = subprocess.run([str(exe), target], text=True, capture_output=True, timeout=60)
                    self.assertNotEqual(
                        r.returncode, 0,
                        f"Mutant `{label}` escaped detection! stdout={r.stdout!r}",
                    )
                    self.assertIn(
                        "U3_R8_CCT_FAIL:",
                        r.stderr,
                        f"Mutant `{label}` failed without expected U3_R8_CCT_FAIL diagnostic: {r.stderr!r}",
                    )


if __name__ == "__main__":
    unittest.main()
