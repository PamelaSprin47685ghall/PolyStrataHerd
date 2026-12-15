#!/usr/bin/env python3
"""Wave X10-C1 Independent Adversarial TDD RED/GREEN Verification Suite.

Targets the DO_MOE=false 64-CTA 0-shfl fused prep+down kernel
(`imma_gr_fused_prep_down_64cta_rN_kernel`) paired with Wave X10-A's 128-CTA
0-shfl finish+up kernel (`imma_gr_finish_up_0shfl_128cta_rN_kernel`), collapsing
all 40 hc_ffn + Layer 0/Draft GR groups from 4 kernels down to 2 kernels while
STRICTLY forbidding cross-CTA `r_io` WAR/RAW data races.

Ordered Requirement List (N = 5):
  R1_STATIC_SMEM_0SHFL_SFU_AND_ENV_FAIL_CLOSED
  R2_FUSED_PREP_DOWN_64CTA_256T_EXACT_AND_NO_WAW_RACE
  R3_END2END_2LAUNCH_DISPATCH_AND_FALLBACK_CCT
  R4_CROSS_CTA_RIO_RACE_AND_PROT_READ_IMMUNITY
  R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS

Pure CPU (g++ -std=c++20 256-fiber ucontext + Byte-Granular Guarded SMEM +
mmap PROT_READ/PROT_NONE hardware traps + isolated subprocess env abort checks).
Never modifies source files and never touches remote GPUs.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import os
import pathlib
import re
import subprocess
import tempfile
import threading
import unittest
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
REPACK_SRC_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
REPACK_HDR_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hpp"
FAST_MATH_HDR_DIR = REPO_ROOT / "features" / "musa-compat" / "include"

K_FUSED_PD = "imma_gr_fused_prep_down_64cta_rN_kernel"
K_FINISH_UP = "imma_gr_finish_up_0shfl_128cta_rN_kernel"
K_DOWN_64 = "imma_gr_down_prequant_64cta_rN_kernel"
K_PREP = "imma_gr_prep_norm_quant_kernel"
FN_ENV_MODE = "imma_musa_gr_fuse_prep_down_mode"
FN_LAUNCHER_64 = "imma_gr_64cta_fused_norm_down_and_up_gate_mean"
FN_LEGACY_4LAUNCH = "imma_gr_fused_norm_down_and_up_gate_mean"
K_LEGACY_R2 = "imma_gr_fused_norm_down_20x4x256_r2_kernel"
K_LEGACY_R4 = "imma_gr_fused_norm_down_20x4x256_r4_kernel"

ORDERED_REQS = (
    "R1_STATIC_SMEM_0SHFL_SFU_AND_ENV_FAIL_CLOSED",
    "R2_FUSED_PREP_DOWN_64CTA_256T_EXACT_AND_NO_WAW_RACE",
    "R3_END2END_2LAUNCH_DISPATCH_AND_FALLBACK_CCT",
    "R4_CROSS_CTA_RIO_RACE_AND_PROT_READ_IMMUNITY",
    "R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS",
)

MUSA_DEV_MACROS: Dict[str, Optional[int]] = {
    "__MUSA_BUILD__": 1,
    "__MUSA_ARCH__": 210,
    "__MUSACC__": 1,
    "__CUDA_ARCH__": None,
    "__HIP_DEVICE_COMPILE__": None,
}
MUSA_HOST_MACROS: Dict[str, Optional[int]] = {
    "__MUSA_BUILD__": 1,
    "__MUSA_ARCH__": None,
    "__MUSACC__": None,
    "__CUDA_ARCH__": None,
    "__HIP_DEVICE_COMPILE__": None,
}
NON_MUSA_MACROS: Dict[str, Optional[int]] = {
    "__MUSA_BUILD__": None,
    "__MUSA_ARCH__": None,
    "__MUSACC__": None,
    "__CUDA_ARCH__": None,
    "__HIP_DEVICE_COMPILE__": None,
}

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x10c1_hc_ffn_2kernel_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)

SHFL_RE = re.compile(r"\b__shfl(?:_sync|_up_sync|_down_sync|_xor_sync|_up|_down|_xor)?\s*\(")
BALLOT_RE = re.compile(r"\b__(?:ballot|all|any)(?:_sync)?\s*\(")
ATOMIC_RE = re.compile(r"\batomic(?:Add|Sub|Max|Min|Exch|CAS|And|Or|Xor|Inc|Dec)\s*\(")
MUSA_INTRINSIC_RE = re.compile(r"\b__musa_[A-Za-z0-9_]+\b")
PLUS_R_RE = re.compile(r'"\+R"')
RAW_EXP_RE = re.compile(r"(?<![A-Za-z0-9_:.])(?:__)?expf\s*\(")
RAW_RSQRT_RE = re.compile(r"(?<![A-Za-z0-9_:.])rsqrtf\s*\(")

# Env test matrix for HERD_MUSA_GR_FUSE_PREP_DOWN:
# (label, env_value_or_None, expected_mode_or_None_if_abort)
ENV_MATRIX: Tuple[Tuple[str, Optional[str], Optional[int]], ...] = (
    ("unset",      None,    0),
    ("empty",      "",      0),
    ("zero",       "0",     0),
    ("one_r2",     "1",     1),
    ("two_r2r4",   "2",     2),
    ("bad_3",      "3",     None),
    ("bad_neg1",   "-1",    None),
    ("bad_yes",    "yes",   None),
    ("bad_true",   "true",  None),
    ("bad_01",     "01",    None),
    ("bad_space1", " 1",    None),
    ("bad_1x",     "1x",    None),
)


# =============================================================================
# Section 1: Comment Stripping, Preprocessor View Slicing & AST Extraction
# =============================================================================

def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        if c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                    continue
                if ch == q:
                    break
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, macros: Dict[str, Optional[int]]) -> bool:
    s = strip_comments(expr).strip()

    def repl_def(m: re.Match[str]) -> str:
        nm = m.group(1) or m.group(2)
        return "1" if macros.get(nm) is not None else "0"

    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_def, s)

    def repl_id(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        v = macros.get(tok)
        return "0" if v is None else str(v)

    s = re.sub(r"\b[A-Za-z_]\w*\b", repl_id, s)
    s = s.replace("&&", " and ").replace("||", " or ").replace("!", " not ")
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))  # noqa: S307
    except Exception:
        return False


def preprocess_view(src: str, macros: Dict[str, Optional[int]]) -> str:
    lines = src.splitlines(keepends=True)
    out: List[str] = []
    # stack items: [parent_active, branch_taken, cur_active]
    stack: List[List[bool]] = []
    for ln in lines:
        s = ln.lstrip()
        if s.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$", s)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent_act = stack[-1][2] if stack else True
                if kw == "ifdef":
                    name = rest.split()[0] if rest.split() else ""
                    cond = macros.get(name) is not None
                    cur = parent_act and cond
                    stack.append([parent_act, cur, cur])
                    out.append("\n")
                    continue
                if kw == "ifndef":
                    name = rest.split()[0] if rest.split() else ""
                    cond = macros.get(name) is None
                    cur = parent_act and cond
                    stack.append([parent_act, cur, cur])
                    out.append("\n")
                    continue
                if kw == "if":
                    cond = _eval_pp_expr(rest, macros) if parent_act else False
                    cur = parent_act and cond
                    stack.append([parent_act, cur, cur])
                    out.append("\n")
                    continue
                if kw == "elif":
                    if stack:
                        p_act, taken, _ = stack[-1]
                        cond = (not taken) and p_act and _eval_pp_expr(rest, macros)
                        stack[-1][1] = taken or cond
                        stack[-1][2] = cond
                    out.append("\n")
                    continue
                if kw == "else":
                    if stack:
                        p_act, taken, _ = stack[-1]
                        cur = p_act and (not taken)
                        stack[-1][1] = True
                        stack[-1][2] = cur
                    out.append("\n")
                    continue
                if kw == "endif":
                    if stack:
                        stack.pop()
                    out.append("\n")
                    continue
        if not stack or stack[-1][2]:
            out.append(ln)
        else:
            out.append("\n")
    return "".join(out)


def find_matching(text: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i = open_pos
    n = len(text)
    while i < n:
        c = text[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"Unmatched {open_ch} at {open_pos}")


def extract_function_span(src: str, func_name: str) -> Optional[Tuple[int, int, str]]:
    """Extract full definition (including leading template<...>/__global__/return type) of `func_name`."""
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(src):
        # Verify not a call site: check token before func_name is whitespace/newline/ptr/ref/type
        pre = src[max(0, m.start() - 120) : m.start()]
        if re.search(r"(?:\.|->|return\s*|&&\s*|\|\|\s*|,\s*|\(\s*|!\s*|=)\s*$", pre):
            continue
        try:
            p_close = find_matching(src, m.end() - 1, "(", ")")
        except ValueError:
            continue
        tail = src[p_close + 1 : p_close + 120]
        m_brace = re.match(r"\s*(?:noexcept\s*)?(?:const\s*)?\{", tail)
        if not m_brace:
            continue
        brace_open = p_close + 1 + m_brace.end() - 1
        brace_close = find_matching(src, brace_open, "{", "}")
        # Walk backward to start of declaration (template<...> / __global__ / static inline / return type)
        line_start = src.rfind("\n", 0, m.start()) + 1
        start = line_start
        for _ in range(6):
            prev_nl = src.rfind("\n", 0, max(0, start - 1))
            prev_line = src[prev_nl + 1 : start].strip()
            if not prev_line:
                break
            if re.match(
                r"^(?:template\s*<|__global__|__device__|__forceinline__|static\b|inline\b|bool\b|int\b|void\b|float\b|uint32_t\b|unsigned\b|extern\b)",
                prev_line,
            ):
                start = prev_nl + 1
                if prev_line.startswith("template"):
                    break
            else:
                break
        return (start, brace_close + 1, src[start : brace_close + 1])
    return None


def extract_definition(src: str, func_name: str) -> Optional[str]:
    sp = extract_function_span(src, func_name)
    return sp[2] if sp else None


def find_local_stack_arrays(func_src: str) -> List[str]:
    """Detect non-__shared__, non-static, non-constexpr local C arrays that risk LMEM spill."""
    clean = strip_comments(func_src)
    hits: List[str] = []
    # Strip __shared__ declarations (including multi-line union/struct bodies)
    cleaned_lines: List[str] = []
    i = 0
    n = len(clean)
    while i < n:
        m = re.match(r"__shared__\b", clean[i:])
        if m:
            j = i + m.end()
            while j < n and clean[j] not in "{;":
                j += 1
            if j < n and clean[j] == "{":
                j = find_matching(clean, j, "{", "}") + 1
            while j < n and clean[j] != ";":
                j += 1
            i = j + 1
            continue
        cleaned_lines.append(clean[i])
        i += 1
    no_smem = "".join(cleaned_lines)
    # Only scan inside function body
    b_open = no_smem.find("{")
    if b_open < 0:
        return []
    body = no_smem[b_open + 1 :]
    arr_re = re.compile(
        r"\b(?:const\s+)?(?:float|double|int|int32_t|int64_t|uint8_t|uint16_t|uint32_t|uint64_t|unsigned\s+int|float4|uint4)\s+"
        r"([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]"
    )
    for am in arr_re.finditer(body):
        line_s = body.rfind("\n", 0, am.start()) + 1
        prefix = body[line_s : am.start()]
        if re.search(r"\b(?:static|constexpr|__shared__|using|typedef)\b", prefix):
            continue
        hits.append(f"{am.group(1)}[{am.group(2).strip()}]")
    return hits


def extract_shared_decls(func_src: str) -> List[Tuple[str, str]]:
    """Extract all `__shared__ ... ;` declarations as (decl_without_shared, var_name)."""
    clean = strip_comments(func_src)
    b_open = clean.find("{")
    if b_open < 0:
        return []
    body = clean[b_open + 1 :]
    out: List[Tuple[str, str]] = []
    i = 0
    n = len(body)
    while i < n:
        m = re.search(r"\b__shared__\b", body[i:])
        if not m:
            break
        start = i + m.start()
        j = i + m.end()
        while j < n and body[j] not in "{;":
            j += 1
        if j < n and body[j] == "{":
            j = find_matching(body, j, "{", "}") + 1
        while j < n and body[j] != ";":
            j += 1
        decl = body[i + m.end() : j + 1].strip()
        # Extract variable name just before `;` or `[`
        vm = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)*;$", decl)
        vname = vm.group(1) if vm else f"smem_{len(out)}"
        out.append((decl, vname))
        i = j + 1
    return out


_COMPILE_LOCKS_GUARD = threading.Lock()
_COMPILE_LOCKS: Dict[str, threading.Lock] = {}


def compile_cpp(cpp_src: str, tag: str) -> pathlib.Path:
    h = hashlib.sha256(cpp_src.encode("utf-8")).hexdigest()[:16]
    key = f"{tag}_{h}"
    bin_path = BUILD_CACHE / key
    if bin_path.exists():
        return bin_path
    with _COMPILE_LOCKS_GUARD:
        lock = _COMPILE_LOCKS.setdefault(key, threading.Lock())
    with lock:
        if bin_path.exists():
            return bin_path
        tid = threading.get_ident()
        src_path = BUILD_CACHE / f"{key}.cpp"
        tmp_src = BUILD_CACHE / f"{key}.{os.getpid()}.{tid}.cpp"
        tmp_bin = BUILD_CACHE / f"{key}.tmp.{os.getpid()}.{tid}"
        tmp_src.write_text(cpp_src, encoding="utf-8")
        os.replace(tmp_src, src_path)
        cmd = [
            "g++", "-std=c++20", "-O2",
            f"-I{FAST_MATH_HDR_DIR}",
            str(src_path), "-o", str(tmp_bin), "-lm",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            tmp_bin.unlink(missing_ok=True)
            raise AssertionError(
                f"g++ compilation failed for {tag} (rc={res.returncode}):\n"
                f"CMD: {' '.join(cmd)}\nSTDERR:\n{res.stderr[:4000]}"
            )
        os.replace(tmp_bin, bin_path)
        return bin_path


def run_bin(bin_path: pathlib.Path, args: Sequence[str] = (), env: Optional[Dict[str, Optional[str]]] = None) -> subprocess.CompletedProcess[str]:
    run_env = os.environ.copy()
    if env is not None:
        for k, v in env.items():
            if v is None:
                run_env.pop(k, None)
            else:
                run_env[k] = v
    return subprocess.run([str(bin_path), *args], capture_output=True, text=True, env=run_env, timeout=60)


# =============================================================================
# Section 2: Byte-Granular Guarded SMEM + 256-Fiber ucontext C++20 Runtime
# =============================================================================

CPP_FIBER_PRELUDE = r"""
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <type_traits>
#include <ucontext.h>
#include <unistd.h>
#include <vector>

#ifndef __device__
#define __device__
#endif
#ifndef __global__
#define __global__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif
#ifndef __restrict__
#define __restrict__
#endif
#ifndef __shared__
#define __shared__ static
#endif

// MUSA fast math emulated cleanly on CPU for exact 0-ULP contract verification
namespace herd::musa_math {
inline float sigmoidf_fast(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float rsqrtf_fast(float x) { return 1.0f / std::sqrt(x); }
inline float expf_fast(float x) { return std::exp(x); }
} // namespace herd::musa_math

struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct float4 { float x, y, z, w; };
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
using cudaStream_t = void*;

inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

// Minimal IEEE-754 binary16 (__half) for SmoothQuant imma_apply_smooth_f4
struct __half { uint16_t raw; };
inline float __half2float(__half h) {
    uint32_t s = (uint32_t(h.raw >> 15)) << 31;
    uint32_t e = (h.raw >> 10) & 0x1Fu;
    uint32_t m = h.raw & 0x3FFu;
    uint32_t f = 0;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}
inline uint16_t float2half_bits(float v) {
    uint32_t f;
    std::memcpy(&f, &v, sizeof(f));
    uint32_t s = (f >> 16) & 0x8000u;
    int32_t e = int32_t((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = f & 0x7FFFFFu;
    if (e <= 0) return uint16_t(s);
    if (e >= 31) return uint16_t(s | 0x7C00u);
    return uint16_t(s | (uint32_t(e) << 10) | ((m + 0x1000u) >> 13));
}

inline int __float2int_rn(float x) { return int(std::nearbyint(x)); }
inline float __expf(float x) { return std::exp(x); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
using std::min;
using std::max;
using std::fminf;
using std::fmaxf;
using std::fabsf;
using std::fmaf;
using std::expf;

// Unsigned 8-bit x 8-bit dp4a matching MUSA/CUDA unsigned overload
inline unsigned int __dp4a(unsigned int a, unsigned int b, unsigned int c) {
    unsigned int acc = c;
    for (int i = 0; i < 4; ++i) {
        unsigned int ba = (a >> (i * 8)) & 0xFFu;
        unsigned int bb = (b >> (i * 8)) & 0xFFu;
        acc += ba * bb;
    }
    return acc;
}
inline int __dp4a(int a, int b, int c) {
    int acc = c;
    for (int i = 0; i < 4; ++i) {
        int8_t ba = static_cast<int8_t>((a >> (i * 8)) & 0xFF);
        int8_t bb = static_cast<int8_t>((b >> (i * 8)) & 0xFF);
        acc += int(ba) * int(bb);
    }
    return acc;
}

// =============================================================================
// 256-Fiber Cooperative CTA Scheduler + Byte-Granular Guarded SMEM Arena
// =============================================================================

struct FiberRuntime {
    static constexpr int kThreads = 256;
    static constexpr size_t kStackSize = 64 * 1024;
    enum class WarpSched { Forward = 0, Reverse = 1, Interleaved = 2 };

    dim3 blockIdx{0, 0, 0};
    dim3 threadIdx{0, 0, 0};
    dim3 blockDim{256, 1, 1};
    dim3 gridDim{1, 1, 1};

    ucontext_t main_ctx{};
    ucontext_t fiber_ctx[kThreads]{};
    std::vector<char> stacks;
    bool finished[kThreads]{};
    bool at_barrier[kThreads]{};
    int cur_tid = 0;
    int epoch = 1;
    int barrier_count = 0;
    bool diverged_barrier = false;
    std::string race_err;
    WarpSched sched = WarpSched::Reverse;
    std::function<void()> body;

    // Byte-granular race detector over up to 8192 B of SMEM per CTA
    static constexpr size_t kMaxArena = 8192;
    alignas(16) uint8_t arena_mem[kMaxArena]{};
    int w_epoch[kMaxArena]{};
    int w_tid[kMaxArena]{};
    int r_epoch[kMaxArena]{};
    int r_tid[kMaxArena]{};
    bool initialized[kMaxArena]{};
    size_t arena_used = 0;

    FiberRuntime() : stacks(size_t(kThreads) * kStackSize) {}

    void reset_arena() {
        std::memset(arena_mem, 0xCC, sizeof(arena_mem));
        std::memset(w_epoch, 0, sizeof(w_epoch));
        std::memset(w_tid, -1, sizeof(w_tid));
        std::memset(r_epoch, 0, sizeof(r_epoch));
        std::memset(r_tid, -1, sizeof(r_tid));
        std::memset(initialized, 0, sizeof(initialized));
        arena_used = 0;
        epoch = 1;
        barrier_count = 0;
        diverged_barrier = false;
        race_err.clear();
    }

    size_t alloc_arena(size_t bytes, size_t align = 16) {
        size_t off = (arena_used + align - 1) & ~(align - 1);
        if (off + bytes > kMaxArena) {
            throw std::runtime_error("SMEM_ARENA_OVERFLOW");
        }
        arena_used = off + bytes;
        return off;
    }

    void note_race(const std::string& msg) {
        if (race_err.empty()) race_err = msg;
    }

    void check_read(size_t off, size_t sz, const char* name) {
        if (off + sz > arena_used) {
            note_race(std::string("SMEM_OOB_READ:") + name);
            return;
        }
        for (size_t i = 0; i < sz; ++i) {
            size_t p = off + i;
            if (!initialized[p]) {
                note_race(std::string("SMEM_UNINIT_READ:") + name + "@" + std::to_string(p));
                return;
            }
            if (w_epoch[p] == epoch && w_tid[p] != cur_tid) {
                note_race(std::string("SMEM_RAW_RACE:") + name + "@epoch=" + std::to_string(epoch) +
                          " w_tid=" + std::to_string(w_tid[p]) + " r_tid=" + std::to_string(cur_tid));
                return;
            }
            if (r_epoch[p] != epoch) {
                r_epoch[p] = epoch;
                r_tid[p] = cur_tid;
            } else if (r_tid[p] != cur_tid) {
                r_tid[p] = -2; // multiple readers in this epoch
            }
        }
    }

    void check_write(size_t off, size_t sz, const char* name) {
        if (off + sz > arena_used) {
            note_race(std::string("SMEM_OOB_WRITE:") + name);
            return;
        }
        for (size_t i = 0; i < sz; ++i) {
            size_t p = off + i;
            if (w_epoch[p] == epoch && w_tid[p] != cur_tid) {
                note_race(std::string("SMEM_WAW_RACE:") + name + "@epoch=" + std::to_string(epoch) +
                          " w1=" + std::to_string(w_tid[p]) + " w2=" + std::to_string(cur_tid));
                return;
            }
            if (r_epoch[p] == epoch && (r_tid[p] == -2 || r_tid[p] != cur_tid)) {
                note_race(std::string("SMEM_WAR_RACE:") + name + "@epoch=" + std::to_string(epoch) +
                          " r_tid=" + std::to_string(r_tid[p]) + " w_tid=" + std::to_string(cur_tid));
                return;
            }
            initialized[p] = true;
            w_epoch[p] = epoch;
            w_tid[p] = cur_tid;
        }
    }

    void syncthreads() {
        at_barrier[cur_tid] = true;
        swapcontext(&fiber_ctx[cur_tid], &main_ctx);
    }

    static void fiber_entry();

    void run_cta(dim3 bidx, dim3 gdim, std::function<void()> fn, WarpSched ws = WarpSched::Reverse) {
        reset_arena();
        blockIdx = bidx;
        gridDim = gdim;
        blockDim = dim3(kThreads, 1, 1);
        sched = ws;
        body = std::move(fn);

        for (int t = 0; t < kThreads; ++t) {
            finished[t] = false;
            at_barrier[t] = false;
            getcontext(&fiber_ctx[t]);
            fiber_ctx[t].uc_stack.ss_sp = stacks.data() + size_t(t) * kStackSize;
            fiber_ctx[t].uc_stack.ss_size = kStackSize;
            fiber_ctx[t].uc_link = nullptr;
            makecontext(&fiber_ctx[t], fiber_entry, 0);
        }

        // Build deterministic adversarial thread execution order per epoch
        auto make_order = [&](int ep) {
            std::array<int, kThreads> ord{};
            if (ws == WarpSched::Forward) {
                for (int i = 0; i < kThreads; ++i) ord[i] = i;
            } else if (ws == WarpSched::Reverse) {
                for (int i = 0; i < kThreads; ++i) ord[i] = kThreads - 1 - i;
            } else {
                // Rotate warp order every epoch and reverse lanes on odd epochs
                int w_rot = (ep * 3) & 7;
                int k = 0;
                for (int wi = 0; wi < 8; ++wi) {
                    int w = (wi + w_rot) & 7;
                    for (int li = 0; li < 32; ++li) {
                        int lane = (ep & 1) ? (31 - li) : li;
                        ord[k++] = w * 32 + lane;
                    }
                }
            }
            return ord;
        };

        while (true) {
            auto ord = make_order(epoch);
            int n_fin = 0, n_bar = 0;
            for (int t : ord) {
                if (finished[t]) { ++n_fin; continue; }
                cur_tid = t;
                threadIdx = dim3(unsigned(t), 0, 0);
                at_barrier[t] = false;
                swapcontext(&main_ctx, &fiber_ctx[t]);
                if (finished[t]) ++n_fin;
                else if (at_barrier[t]) ++n_bar;
            }
            if (!race_err.empty()) {
                throw std::runtime_error(race_err);
            }
            if (n_fin == kThreads) break;
            if (n_bar == kThreads) {
                ++barrier_count;
                ++epoch;
                continue;
            }
            diverged_barrier = true;
            throw std::runtime_error("SMEM_DIVERGENT_BARRIER: finished=" + std::to_string(n_fin) +
                                     " at_barrier=" + std::to_string(n_bar));
        }
    }
};

static FiberRuntime g_rt;
#define blockIdx  (g_rt.blockIdx)
#define threadIdx (g_rt.threadIdx)
#define blockDim  (g_rt.blockDim)
#define gridDim   (g_rt.gridDim)
inline void __syncthreads() { g_rt.syncthreads(); }

void FiberRuntime::fiber_entry() {
    g_rt.body();
    g_rt.finished[g_rt.cur_tid] = true;
    setcontext(&g_rt.main_ctx);
}

// Tracked element & pointer proxies backed by g_rt.arena_mem (byte-granular!)
template <typename T>
struct TrackedRef {
    size_t off;
    const char* name;
    operator T() const {
        g_rt.check_read(off, sizeof(T), name);
        T v;
        std::memcpy(&v, g_rt.arena_mem + off, sizeof(T));
        return v;
    }
    TrackedRef& operator=(const T& v) {
        g_rt.check_write(off, sizeof(T), name);
        std::memcpy(g_rt.arena_mem + off, &v, sizeof(T));
        return *this;
    }
    TrackedRef& operator=(const TrackedRef& rhs) {
        T v = static_cast<T>(rhs);
        return (*this = v);
    }
    TrackedRef& operator+=(const T& v) {
        T cur = static_cast<T>(*this);
        cur += v;
        return (*this = cur);
    }
};

template <typename T>
struct TrackedPtr {
    size_t base_off;
    const char* name;
    TrackedRef<T> operator[](ptrdiff_t idx) const {
        return TrackedRef<T>{size_t(ptrdiff_t(base_off) + idx * ptrdiff_t(sizeof(T))), name};
    }
    TrackedPtr operator+(ptrdiff_t idx) const {
        return TrackedPtr{size_t(ptrdiff_t(base_off) + idx * ptrdiff_t(sizeof(T))), name};
    }
};

template <typename T, size_t N>
struct TrackedArr1D {
    size_t base_off;
    const char* name;
    TrackedArr1D() : base_off(0), name("arr1d") {}
    void bind(size_t off, const char* nm) { base_off = off; name = nm; }
    TrackedRef<T> operator[](ptrdiff_t idx) const {
        return TrackedRef<T>{size_t(ptrdiff_t(base_off) + idx * ptrdiff_t(sizeof(T))), name};
    }
    TrackedPtr<T> operator+(ptrdiff_t idx) const {
        return TrackedPtr<T>{size_t(ptrdiff_t(base_off) + idx * ptrdiff_t(sizeof(T))), name};
    }
    operator TrackedPtr<T>() const { return TrackedPtr<T>{base_off, name}; }
};

template <typename T, size_t R, size_t C>
struct TrackedArr2D {
    size_t base_off;
    const char* name;
    TrackedArr2D() : base_off(0), name("arr2d") {}
    void bind(size_t off, const char* nm) { base_off = off; name = nm; }
    TrackedPtr<T> operator[](ptrdiff_t r) const {
        return TrackedPtr<T>{size_t(ptrdiff_t(base_off) + r * ptrdiff_t(C * sizeof(T))), name};
    }
};

// Guarded mmap buffer: supports PROT_READ toggling and trailing PROT_NONE guard page!
struct GuardedBuf {
    uint8_t* raw = nullptr;
    size_t data_pages_bytes = 0;
    size_t total_bytes = 0;
    size_t elem_offset = 0; // right-aligned to PROT_NONE boundary if right_guard=true

    void alloc(size_t n_bytes, bool right_guard = false) {
        free_buf();
        size_t ps = size_t(sysconf(_SC_PAGESIZE));
        size_t data_pages = ((n_bytes + ps - 1) / ps) * ps;
        if (data_pages == 0) data_pages = ps;
        size_t total = data_pages + ps;
        void* p = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw std::runtime_error("mmap failed");
        if (mprotect(static_cast<uint8_t*>(p) + data_pages, ps, PROT_NONE) != 0) {
            munmap(p, total);
            throw std::runtime_error("mprotect PROT_NONE failed");
        }
        raw = static_cast<uint8_t*>(p);
        data_pages_bytes = data_pages;
        total_bytes = total;
        if (right_guard) {
            size_t aligned_n = (n_bytes + 15u) & ~size_t(15u);
            elem_offset = (aligned_n <= data_pages) ? (data_pages - aligned_n) : 0;
        } else {
            elem_offset = 0;
        }
    }

    void set_prot(int prot) {
        if (!raw) return;
        if (mprotect(raw, data_pages_bytes, prot) != 0) {
            throw std::runtime_error("mprotect toggle failed");
        }
    }

    template <typename T> T* ptr() { return reinterpret_cast<T*>(raw + elem_offset); }
    template <typename T> const T* cptr() const { return reinterpret_cast<const T*>(raw + elem_offset); }

    void free_buf() {
        if (raw) { munmap(raw, total_bytes); raw = nullptr; }
    }
    ~GuardedBuf() { free_buf(); }
    GuardedBuf() = default;
    GuardedBuf(const GuardedBuf&) = delete;
    GuardedBuf& operator=(const GuardedBuf&) = delete;
};

// Tracked 4-lane reductions matching imma_repack.hip (overloaded for TrackedPtr<uint32_t>)
inline void imma_reduce4_u32_smem(unsigned int& v, TrackedPtr<uint32_t> s256) {
    const int tid = int(threadIdx.x);
    s256[tid] = v;
    __syncthreads();
    if ((tid & 3) == 0) {
        v = (uint32_t(s256[tid]) + uint32_t(s256[tid + 1]))
          + (uint32_t(s256[tid + 2]) + uint32_t(s256[tid + 3]));
    }
    __syncthreads();
}

inline void imma_reduce4_u32_pair_smem(unsigned int& a, unsigned int& b, TrackedPtr<uint32_t> s512) {
    const int tid = int(threadIdx.x);
    s512[tid] = a;
    s512[256 + tid] = b;
    __syncthreads();
    if ((tid & 3) == 0) {
        a = (uint32_t(s512[tid]) + uint32_t(s512[tid + 1]))
          + (uint32_t(s512[tid + 2]) + uint32_t(s512[tid + 3]));
        const int o = 256 + tid;
        b = (uint32_t(s512[o]) + uint32_t(s512[o + 1]))
          + (uint32_t(s512[o + 2]) + uint32_t(s512[o + 3]));
    }
    __syncthreads();
}

// Raw pointer overloads for reference / unmodified kernels
inline void imma_reduce4_u32_smem(unsigned int& v, uint32_t* s256) {
    const int tid = int(threadIdx.x);
    s256[tid] = v;
    __syncthreads();
    if ((tid & 3) == 0) {
        v = (s256[tid] + s256[tid + 1]) + (s256[tid + 2] + s256[tid + 3]);
    }
    __syncthreads();
}

inline void imma_reduce4_u32_pair_smem(unsigned int& a, unsigned int& b, uint32_t* s512) {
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

// Mirror of imma_repack.hip helpers
inline uint32_t pack4_u8_from_f4(float4 v, float inv, uint32_t& lsum) {
    int q0 = __float2int_rn(v.x * inv); q0 = max(-127, min(127, q0));
    int q1 = __float2int_rn(v.y * inv); q1 = max(-127, min(127, q1));
    int q2 = __float2int_rn(v.z * inv); q2 = max(-127, min(127, q2));
    int q3 = __float2int_rn(v.w * inv); q3 = max(-127, min(127, q3));
    const uint32_t u0 = uint32_t(q0 + 128);
    const uint32_t u1 = uint32_t(q1 + 128);
    const uint32_t u2 = uint32_t(q2 + 128);
    const uint32_t u3 = uint32_t(q3 + 128);
    lsum += u0 + u1 + u2 + u3;
    return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
}

inline float4 imma_apply_smooth_f4(float4 x, const uint16_t* sm_ptr, int idx4) {
    const uint2 p = reinterpret_cast<const uint2*>(sm_ptr)[idx4];
    const uint16_t h0 = uint16_t(p.x & 0xffffu);
    const uint16_t h1 = uint16_t(p.x >> 16);
    const uint16_t h2 = uint16_t(p.y & 0xffffu);
    const uint16_t h3 = uint16_t(p.y >> 16);
    return {x.x * __half2float(__half{h0}),
            x.y * __half2float(__half{h1}),
            x.z * __half2float(__half{h2}),
            x.w * __half2float(__half{h3})};
}

inline size_t imma_align16(size_t b) { return (b + 15u) & ~size_t(15u); }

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

struct ImmaGrFusedMoeCombine {
    const float* fo = nullptr;
    const float* sg = nullptr;
    const float* d = nullptr;
    const float* w = nullptr;
    const float* inject = nullptr;
    int n_used = 0;
};

static inline int ulp_diff(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return 1000000;
    if (a == b) return 0;
    int32_t ia, ib;
    std::memcpy(&ia, &a, 4);
    std::memcpy(&ib, &b, 4);
    if (ia < 0) ia = int32_t(0x80000000u) - ia;
    if (ib < 0) ib = int32_t(0x80000000u) - ib;
    int64_t d = std::llabs(int64_t(ia) - int64_t(ib));
    return (d > 1000000) ? 1000000 : int(d);
}
"""


# =============================================================================
# Section 3: Clean Reference Wave X10-C1 Implementation (Meta-QA 0-FP & Mutants)
# =============================================================================
# Used ONLY by R5 when the live repo has not yet landed Wave X10-C1 (TDD RED).
# Once DevOps lands Wave X10-C1 cleanly, R5 mutates live `imma_repack.hip` directly!

REFERENCE_CLEAN_X10C1_SRC = r"""
static inline int imma_musa_gr_fuse_prep_down_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GR_FUSE_PREP_DOWN");
        if (!v || !v[0] || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '2' && v[1] == '\0') return 2;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_FUSE_PREP_DOWN='%s' (expected '0', '1', or '2')\n", v);
        std::abort();
    }();
    return mode;
}

// Wave X10-C1: DO_MOE=false 64-CTA 0-shfl Fused Prep + Down (R in {2, 4}).
// Poka-yoke: r_io is strictly READ-ONLY during Launch 1 when WRITE_PREV=true
// (WRITE_R_INPLACE=false); deferred coalesced `r_io += gw * block_out` executes
// race-free in Launch 2 (`imma_gr_finish_up_0shfl_128cta_rN_kernel<R, IS_U4_UP, true>`).
template <int R, bool IS_U4, bool WRITE_PREV, bool WRITE_R_INPLACE = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_prep_down_64cta_rN_kernel(const uint4* __restrict__ w,
                                        float* __restrict__ r_io,
                                        const float* __restrict__ block_out,
                                        const float* __restrict__ prev_inj,
                                        const float* __restrict__ w_norm,
                                        const uint16_t* __restrict__ w_smooth,
                                        float* __restrict__ gr_xn,
                                        float* __restrict__ partials,
                                        int n_in, int n_out_padded, int rows,
                                        float eps, int inj_row_base) {
    static_assert(R == 2 || R == 4);
    static_assert(!(WRITE_PREV && WRITE_R_INPLACE),
                  "WRITE_R_INPLACE in 64-CTA fused_prep_down would race across sub_g CTAs on r_io!");
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;

    constexpr int kSxWords = (R == 2) ? 512 : 1024;
    __shared__ union {
        uint32_t sx[kSxWords];
        unsigned int sr_a[R][64];
    } sm;
    __shared__ union {
        float red_f[128];
        uint32_t red_u[128];
        struct {
            unsigned int sr_w[64];
            unsigned int sr_inj[R][16];
            unsigned int sr_inj_w[16];
        } k;
    } aux;
    __shared__ float s_sc[R];
    __shared__ uint32_t s_su[R];
    static_assert(
        (R == 2 && sizeof(sm) + sizeof(aux) + sizeof(s_sc) + sizeof(s_su) <= 2656u) ||
        (R == 4 && sizeof(sm) + sizeof(aux) + sizeof(s_sc) + sizeof(s_su) <= 4704u),
        "gr_fused_prep_down_64cta SMEM budget exceeded");

    // 0-shfl 256T sum/max tree reductions over aux.red_f[128] / aux.red_u[128] (0-warp-assumption race-free!)
    auto block_sum_f_0shfl = [&](float v) -> float {
        if (tid < 128) aux.red_f[tid] = v;
        __syncthreads();
        if (tid >= 128) aux.red_f[tid - 128] += v;
        __syncthreads();
        float acc = 0.0f;
        if (tid < 8) {
            acc = aux.red_f[tid * 16];
#pragma unroll
            for (int j = 1; j < 16; ++j) acc += aux.red_f[tid * 16 + j];
        }
        __syncthreads();
        if (tid < 8) aux.red_f[tid] = acc;
        __syncthreads();
        float tot = ((aux.red_f[0] + aux.red_f[1]) + (aux.red_f[2] + aux.red_f[3]))
                  + ((aux.red_f[4] + aux.red_f[5]) + (aux.red_f[6] + aux.red_f[7]));
        __syncthreads();
        return tot;
    };
    auto block_max_f_0shfl = [&](float v) -> float {
        if (tid < 128) aux.red_f[tid] = v;
        __syncthreads();
        if (tid >= 128) aux.red_f[tid - 128] = fmaxf(aux.red_f[tid - 128], v);
        __syncthreads();
        float m = 0.0f;
        if (tid < 8) {
            m = aux.red_f[tid * 16];
#pragma unroll
            for (int j = 1; j < 16; ++j) m = fmaxf(m, aux.red_f[tid * 16 + j]);
        }
        __syncthreads();
        if (tid < 8) aux.red_f[tid] = m;
        __syncthreads();
        float am = fmaxf(fmaxf(fmaxf(aux.red_f[0], aux.red_f[1]), fmaxf(aux.red_f[2], aux.red_f[3])),
                         fmaxf(fmaxf(aux.red_f[4], aux.red_f[5]), fmaxf(aux.red_f[6], aux.red_f[7])));
        __syncthreads();
        return am;
    };
    auto block_sum_u_0shfl = [&](uint32_t v) -> uint32_t {
        if (tid < 128) aux.red_u[tid] = v;
        __syncthreads();
        if (tid >= 128) aux.red_u[tid - 128] += v;
        __syncthreads();
        uint32_t acc = 0u;
        if (tid < 8) {
            acc = aux.red_u[tid * 16];
#pragma unroll
            for (int j = 1; j < 16; ++j) acc += aux.red_u[tid * 16 + j];
        }
        __syncthreads();
        if (tid < 8) aux.red_u[tid] = acc;
        __syncthreads();
        uint32_t tot = ((aux.red_u[0] + aux.red_u[1]) + (aux.red_u[2] + aux.red_u[3]))
                     + ((aux.red_u[4] + aux.red_u[5]) + (aux.red_u[6] + aux.red_u[7]));
        __syncthreads();
        return tot;
    };

    // Phase 1: Per-stream RMSNorm + optional SmoothQuant + Compact U8 Quantize for rows [0..R-1].
    // Pass 0 (low 1024 dims) goes directly into sm.sx[ri * 256 + tid]; Pass 1 (high 1024 dims)
    // stays in 2 (R=2) or 4 (R=4) scalar registers q_hi0..q_hi3.
    uint32_t q_hi0 = 0x80808080u, q_hi1 = 0x80808080u;
    uint32_t q_hi2 = 0x80808080u, q_hi3 = 0x80808080u;
    const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);
    const uint16_t* smooth_s = w_smooth ? (w_smooth + size_t(ks) * 2048u) : nullptr;

#pragma unroll 1
    for (int ri = 0; ri < R; ++ri) {
        if (ri >= rows) {
            sm.sx[ri * 256 + tid] = 0x80808080u;
            if (tid == 0) { s_sc[ri] = 0.0f; s_su[ri] = 0u; }
            continue;
        }
        const size_t stream_off = (size_t(ri) * 4u + size_t(ks)) * 2048u;
        float4 f0, f1;
        if constexpr (WRITE_PREV) {
#if defined(__MUSA_ARCH__)
            const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(ri) * 4u + size_t(ks)] * 0.25f);
#else
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(ri) * 4u + size_t(ks)] * 0.25f)));
#endif
            const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
            const float4* b4 = reinterpret_cast<const float4*>(block_out + size_t(ri) * 2048u);
            const float4 r0 = r4[tid]; const float4 b0 = b4[tid];
            const float4 r1 = r4[256 + tid]; const float4 b1 = b4[256 + tid];
            f0 = {fmaf(b0.x, gw, r0.x), fmaf(b0.y, gw, r0.y), fmaf(b0.z, gw, r0.z), fmaf(b0.w, gw, r0.w)};
            f1 = {fmaf(b1.x, gw, r1.x), fmaf(b1.y, gw, r1.y), fmaf(b1.z, gw, r1.z), fmaf(b1.w, gw, r1.w)};
        } else {
            const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
            f0 = r4[tid];
            f1 = r4[256 + tid];
        }
        const float ss = (f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w)
                       + (f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w);
        const float ss_tot = block_sum_f_0shfl(ss);
#if defined(__MUSA_ARCH__)
        const float inv = herd::musa_math::rsqrtf_fast(ss_tot * (1.0f / 2048.0f) + eps);
#else
        const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
#endif
        {
            const float4 w0 = wn4[tid];
            f0 = {(f0.x * inv) * w0.x, (f0.y * inv) * w0.y, (f0.z * inv) * w0.z, (f0.w * inv) * w0.w};
            if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = f0;
        }
        {
            const float4 w1 = wn4[256 + tid];
            f1 = {(f1.x * inv) * w1.x, (f1.y * inv) * w1.y, (f1.z * inv) * w1.z, (f1.w * inv) * w1.w};
            if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = f1;
        }
        if (smooth_s) {
            f0 = imma_apply_smooth_f4(f0, smooth_s, tid);
            f1 = imma_apply_smooth_f4(f1, smooth_s, 256 + tid);
        }
        float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
        const float amax = block_max_f_0shfl(am);
        const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint32_t lsum = 0u;
        uint32_t v_lo = 0x80808080u;
        uint32_t v_hi = 0x80808080u;
        if (amax > 0.0f) {
            v_lo = pack4_u8_from_f4(f0, qinv, lsum);
            v_hi = pack4_u8_from_f4(f1, qinv, lsum);
        } else {
            lsum = 8u * 128u;
        }
        sm.sx[ri * 256 + tid] = v_lo;
        if (ri == 0) q_hi0 = v_hi;
        else if (ri == 1) q_hi1 = v_hi;
        else if constexpr (R == 4) {
            if (ri == 2) q_hi2 = v_hi;
            else q_hi3 = v_hi;
        }
        const uint32_t xsu = block_sum_u_0shfl(lsum);
        if (tid == 0) {
            s_sc[ri] = xsc;
            s_su[ri] = xsu;
        }
    }

    // Retire aux.red before initializing aux.k (sr_inj/sr_inj_w) & starting 2-Pass Down GEMV
    __syncthreads();
    if (inj_row_base > 0 && sub_g < 4 && tid < 16) {
        aux.k.sr_inj_w[tid] = 0u;
#pragma unroll
        for (int ri = 0; ri < R; ++ri) aux.k.sr_inj[ri][tid] = 0u;
    }
    __syncthreads();

    constexpr int kStride = 256;
    constexpr int kPasses = 2;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int wsum = 0u;

    auto swap_to_pass1 = [&]() {
        __syncthreads();
        sm.sx[0 * 256 + tid] = q_hi0;
        sm.sx[1 * 256 + tid] = q_hi1;
        if constexpr (R == 4) {
            sm.sx[2 * 256 + tid] = q_hi2;
            sm.sx[3 * 256 + tid] = q_hi3;
        }
        __syncthreads();
    };

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int k_p = k128_seg / kPasses; // 8
        const int kt_beg = ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp0[0 * kStride], acc0);
            acc1 = __dp4a(lo, xp0[1 * kStride], acc1);
            if constexpr (R == 4) {
                acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
                acc3 = __dp4a(lo, xp0[3 * kStride], acc3);
            }
            wsum = __dp4a(lo, 0x01010101u, wsum);
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(hi, xp0[0 * kStride + 4], acc0);
            acc1 = __dp4a(hi, xp0[1 * kStride + 4], acc1);
            if constexpr (R == 4) {
                acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
                acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
            }
            wsum = __dp4a(hi, 0x01010101u, wsum);
        };
        uint4 wv = wp[0];
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 4) {
                uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                if (kt + 4 < k_p) { wp += 1024u; wv_nxt = wp[0]; }
                else if (p + 1 < kPasses) { wp += size_t(k_p + k_sub - kt) * 256u; wv_nxt = wp[0]; }
                const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                dp_u4_w(wv.x, xp0 + 0);
                dp_u4_w(wv.y, xp0 + 8);
                dp_u4_w(wv.z, xp0 + 16);
                dp_u4_w(wv.w, xp0 + 24);
                wv = wv_nxt;
            }
            if (inj_row_base > 0 && sub_g < 4 && lane64 < 4) {
                const int slot16 = k_sub * 4 + k4;
                const uint4* wp_i_base = w + size_t(inj_row_base >> 6) * size_t(k128) * 256u
                                           + size_t(sub_g * 4 + k4)
                                           + size_t(kt_beg + p * k_p) * 256u;
                unsigned int wsum_i = aux.k.sr_inj_w[slot16];
                auto dp_inj_u4 = [&](uint32_t ww, const uint32_t* xpi) {
                    const uint32_t lo = ww & 0x0F0F0F0Fu;
                    const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                    wsum_i = __dp4a(lo, 0x01010101u, wsum_i);
                    wsum_i = __dp4a(hi, 0x01010101u, wsum_i);
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        unsigned int ia = aux.k.sr_inj[ri][slot16];
                        ia = __dp4a(lo, xpi[ri * kStride], ia);
                        ia = __dp4a(hi, xpi[ri * kStride + 4], ia);
                        aux.k.sr_inj[ri][slot16] = ia;
                    }
                };
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 4) {
                    const uint4 wvi = wp_i_base[size_t(kt) * 256u];
                    const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                    dp_inj_u4(wvi.x, xp0 + 0);
                    dp_inj_u4(wvi.y, xp0 + 8);
                    dp_inj_u4(wvi.z, xp0 + 16);
                    dp_inj_u4(wvi.w, xp0 + 24);
                }
                aux.k.sr_inj_w[slot16] = wsum_i;
            }
            if (p + 1 < kPasses) swap_to_pass1();
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int k_p = k64_seg / kPasses; // 16
        const int kt_beg = ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp0) {
            acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
            acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
            if constexpr (R == 4) {
                acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
                acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
            }
            wsum = __dp4a(ww, 0x01010101u, wsum);
        };
        uint4 wv = wp[0];
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 4) {
                uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                if (kt + 4 < k_p) { wp += 1024u; wv_nxt = wp[0]; }
                else if (p + 1 < kPasses) { wp += size_t(k_p + k_sub - kt) * 256u; wv_nxt = wp[0]; }
                const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                dp_u8_w(wv.x, xp0 + 0);
                dp_u8_w(wv.y, xp0 + 4);
                dp_u8_w(wv.z, xp0 + 8);
                dp_u8_w(wv.w, xp0 + 12);
                wv = wv_nxt;
            }
            if (inj_row_base > 0 && sub_g < 4 && lane64 < 4) {
                const int slot16 = k_sub * 4 + k4;
                const uint4* wp_i_base = w + size_t(inj_row_base >> 6) * size_t(k64) * 256u
                                           + size_t(sub_g * 4 + k4)
                                           + size_t(kt_beg + p * k_p) * 256u;
                unsigned int wsum_i = aux.k.sr_inj_w[slot16];
                auto dp_inj_u8 = [&](uint32_t ww, const uint32_t* xpi) {
                    wsum_i = __dp4a(ww, 0x01010101u, wsum_i);
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        aux.k.sr_inj[ri][slot16] = __dp4a(ww, xpi[ri * kStride], aux.k.sr_inj[ri][slot16]);
                    }
                };
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 4) {
                    const uint4 wvi = wp_i_base[size_t(kt) * 256u];
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    dp_inj_u8(wvi.x, xp0 + 0);
                    dp_inj_u8(wvi.y, xp0 + 4);
                    dp_inj_u8(wvi.z, xp0 + 8);
                    dp_inj_u8(wvi.w, xp0 + 12);
                }
                aux.k.sr_inj_w[slot16] = wsum_i;
            }
            if (p + 1 < kPasses) swap_to_pass1();
        }
    }

    __syncthreads();
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if constexpr (R == 4) { imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx); }
    imma_reduce4_u32_smem(wsum, sm.sx);

    if (k4 == 0) {
        const int rslot = k_sub * 16 + (lane64 >> 2);
        sm.sr_a[0][rslot] = acc0;
        sm.sr_a[1][rslot] = acc1;
        if constexpr (R == 4) {
            sm.sr_a[2][rslot] = acc2;
            sm.sr_a[3][rslot] = acc3;
        }
        aux.k.sr_w[rslot] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        const uint32_t ws_u = aux.k.sr_w[tid] + aux.k.sr_w[16 + tid]
                            + aux.k.sr_w[32 + tid] + aux.k.sr_w[48 + tid];
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            if (ri < rows) {
                const uint32_t dot_u = sm.sr_a[ri][tid] + sm.sr_a[ri][16 + tid]
                                     + sm.sr_a[ri][32 + tid] + sm.sr_a[ri][48 + tid];
                const uint32_t xsu_r = s_su[ri];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] =
                    float(sd) * s_sc[ri];
            }
        }
    } else if (tid == 16 && inj_row_base > 0 && sub_g < 4) {
        uint32_t ws_u = 0u;
#pragma unroll
        for (int s = 0; s < 16; ++s) ws_u += aux.k.sr_inj_w[s];
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            if (ri < rows) {
                uint32_t dot_u = 0u;
#pragma unroll
                for (int s = 0; s < 16; ++s) dot_u += aux.k.sr_inj[ri][s];
                const uint32_t xsu_r = s_su[ri];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(inj_row_base + sub_g)] =
                    float(sd) * s_sc[ri];
            }
        }
    }
}
"""

REFERENCE_CLEAN_FINISH_UP_UPDATE_R_PATCH = r"""
template <int R, bool IS_U4_UP, bool UPDATE_R = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_0shfl_128cta_rN_kernel(const float* __restrict__ partials,
                                         const float* __restrict__ wd_scales,
                                         float down_out_scale, int down_n_pad,
                                         float* __restrict__ gr_lo,
                                         float* __restrict__ out_inj, bool fused_inj,
                                         const uint4* __restrict__ w_up,
                                         const float* __restrict__ wu_scales,
                                         const uint32_t* __restrict__ wu_sums,
                                         const float* __restrict__ gr_xn,
                                         float* __restrict__ out_mixed,
                                         float up_out_scale, int hc_lr, int rows,
                                         float* __restrict__ r_io = nullptr,
                                         const float* __restrict__ upd_ao = nullptr,
                                         const float* __restrict__ upd_inj = nullptr) {
"""

REFERENCE_CLEAN_LAUNCHER_BODY = r"""
bool imma_gr_64cta_fused_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                                    float* r_io, const float* block_out, const float* prev_inj,
                                                    const float* w_norm, float* gr_xn, float* gr_lo,
                                                    float* out_inj, float* out_mixed,
                                                    int hc_lr, int n_embd, int hc, int rows, float eps,
                                                    bool write_prev, bool fused_inj,
                                                    const ImmaGrFusedMoeCombine* moe_combine,
                                                    void* work_scratch, size_t work_bytes, void* stream) {
    if (!w_down.base || !w_up.base || !r_io || !w_norm || !gr_xn || !out_mixed || !work_scratch || !stream)
        return false;
    if (hc != 4 || n_embd != 2048 || rows < 2 || rows > 8) return false;
    if (w_down.n_in != 8192 || hc_lr < 128 || hc_lr > 256 || (hc_lr & 127) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != 8192) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (n_pad < w_down.n_out || (n_pad & 63) != 0) return false;
    if (fused_inj && w_down.n_out < hc_lr + 4) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn)) & 15u) != 0u) return false;
    if (gr_lo != nullptr && (reinterpret_cast<uintptr_t>(gr_lo) & 15u) != 0u) return false;

    const bool do_moe = (moe_combine != nullptr);
    if (do_moe) {
        if (write_prev || !moe_combine->fo || !moe_combine->sg || !moe_combine->d ||
            !moe_combine->w || !moe_combine->inject || moe_combine->n_used < 1 || moe_combine->n_used > 16)
            return false;
        if (((reinterpret_cast<uintptr_t>(moe_combine->fo) | reinterpret_cast<uintptr_t>(moe_combine->d)) & 15u) != 0u)
            return false;
        if (fused_inj && out_inj && moe_combine->inject == out_inj) return false;
    } else if (write_prev) {
        if (!block_out || !prev_inj) return false;
        if ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u) return false;
        if (block_out == out_mixed) return false;
        if (fused_inj && out_inj && prev_inj == out_inj) return false;
    }

    const int fuse_pd_mode = imma_musa_gr_fuse_prep_down_mode();
    const bool use_2launch = !do_moe && (
        (fuse_pd_mode == 1 && rows == 2) ||
        (fuse_pd_mode >= 2 && rows <= 4));

    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(n_pad) * sizeof(float));
    const size_t seg_u32_b = use_2launch ? 0u : imma_align16(4u * 8u * 512u * sizeof(uint32_t));
    const size_t seg_meta_b = use_2launch ? 0u : imma_align16(4u * 8u * (sizeof(float) + sizeof(uint32_t)));
    if (part_b + seg_u32_b + seg_meta_b > work_bytes) return false;

    auto* sb = static_cast<uint8_t*>(work_scratch);
    auto* partials = reinterpret_cast<float*>(sb);
    auto* fast_seg_u32 = reinterpret_cast<uint32_t*>(sb + part_b);
    auto* fast_seg_sc = reinterpret_cast<float*>(sb + part_b + seg_u32_b);
    auto* fast_seg_su = reinterpret_cast<uint32_t*>(sb + part_b + seg_u32_b + 32u * sizeof(float));

    const auto* wdb = static_cast<const uint8_t*>(w_down.base);
    const auto* wd_u4 = reinterpret_cast<const uint4*>(wdb);
    const auto* wd_sc = reinterpret_cast<const float*>(wdb + w_down.scales_off);
    const auto* wd_sm = (w_down.is_u4 && w_down.smooth_off != 0u)
                            ? reinterpret_cast<const uint16_t*>(wdb + w_down.smooth_off)
                            : nullptr;
    const auto* wub = static_cast<const uint8_t*>(w_up.base);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wub);
    const auto* wu_sc = reinterpret_cast<const float*>(wub + w_up.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(wub + w_up.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    const dim3 dgrid(unsigned(hc_lr >> 4), 4u, 1u);
    const int inj_row_base = fused_inj ? hc_lr : 0;

    if (use_2launch) {
        auto launch_2k = [&](auto r_tag) {
            constexpr int R = decltype(r_tag)::value;
            if (write_prev) {
                if (w_down.is_u4) {
                    imma_gr_fused_prep_down_64cta_rN_kernel<R, true, true, false><<<dgrid, 256, 0, s>>>(
                        wd_u4, r_io, block_out, prev_inj, w_norm, wd_sm, gr_xn, partials,
                        w_down.n_in, n_pad, rows, eps, inj_row_base);
                } else {
                    imma_gr_fused_prep_down_64cta_rN_kernel<R, false, true, false><<<dgrid, 256, 0, s>>>(
                        wd_u4, r_io, block_out, prev_inj, w_norm, wd_sm, gr_xn, partials,
                        w_down.n_in, n_pad, rows, eps, inj_row_base);
                }
                if (w_up.is_u4) {
                    imma_gr_finish_up_0shfl_128cta_rN_kernel<R, true, true><<<128u, 256, 0, s>>>(
                        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                        wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows,
                        r_io, block_out, prev_inj);
                } else {
                    imma_gr_finish_up_0shfl_128cta_rN_kernel<R, false, true><<<128u, 256, 0, s>>>(
                        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                        wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows,
                        r_io, block_out, prev_inj);
                }
            } else {
                if (w_down.is_u4) {
                    imma_gr_fused_prep_down_64cta_rN_kernel<R, true, false, false><<<dgrid, 256, 0, s>>>(
                        wd_u4, r_io, nullptr, nullptr, w_norm, wd_sm, gr_xn, partials,
                        w_down.n_in, n_pad, rows, eps, inj_row_base);
                } else {
                    imma_gr_fused_prep_down_64cta_rN_kernel<R, false, false, false><<<dgrid, 256, 0, s>>>(
                        wd_u4, r_io, nullptr, nullptr, w_norm, wd_sm, gr_xn, partials,
                        w_down.n_in, n_pad, rows, eps, inj_row_base);
                }
                if (w_up.is_u4) {
                    imma_gr_finish_up_0shfl_128cta_rN_kernel<R, true, false><<<128u, 256, 0, s>>>(
                        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                        wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
                } else {
                    imma_gr_finish_up_0shfl_128cta_rN_kernel<R, false, false><<<128u, 256, 0, s>>>(
                        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                        wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
                }
            }
        };
        if (rows >= 3) launch_2k(std::integral_constant<int, 4>{});
        else launch_2k(std::integral_constant<int, 2>{});
        return true;
    }

    const dim3 prep_grid(4u, unsigned(rows));
    if (do_moe) {
        imma_gr_prep_norm_quant_kernel<true, false, true><<<prep_grid, 256, 0, s>>>(
            r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
            moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
    } else if (write_prev) {
        imma_gr_prep_norm_quant_kernel<false, true, true><<<prep_grid, 256, 0, s>>>(
            r_io, block_out, nullptr, nullptr, nullptr, nullptr,
            prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
    } else {
        imma_gr_prep_norm_quant_kernel<false, false, false><<<prep_grid, 256, 0, s>>>(
            r_io, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
    }
    auto launch_down_up = [&](auto r_tag) {
        constexpr int R = decltype(r_tag)::value;
        if (w_down.is_u4) {
            imma_gr_down_prequant_64cta_rN_kernel<R, true><<<dgrid, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials,
                w_down.n_in, n_pad, rows, inj_row_base);
        } else {
            imma_gr_down_prequant_64cta_rN_kernel<R, false><<<dgrid, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials,
                w_down.n_in, n_pad, rows, inj_row_base);
        }
        if (w_up.is_u4) {
            imma_gr_finish_up_0shfl_128cta_rN_kernel<R, true, false><<<128u, 256, 0, s>>>(
                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
        } else {
            imma_gr_finish_up_0shfl_128cta_rN_kernel<R, false, false><<<128u, 256, 0, s>>>(
                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
        }
    };
    if (rows >= 5) launch_down_up(std::integral_constant<int, 8>{});
    else if (rows >= 3) launch_down_up(std::integral_constant<int, 4>{});
    else launch_down_up(std::integral_constant<int, 2>{});
    return true;
}
"""


def build_reference_clean_repack_src(live_repack: str) -> str:
    """Splice REFERENCE_CLEAN_X10C1 into live imma_repack.hip for Meta-QA 0-FP & mutant checks."""
    out = live_repack
    # 0. Remove any existing live K_FUSED_PD / FN_ENV_MODE so reference definitions are unique
    for existing_nm in (K_FUSED_PD, FN_ENV_MODE):
        sp_ex = extract_function_span(out, existing_nm)
        if sp_ex is not None:
            out = out[: sp_ex[0]] + "\n" + out[sp_ex[1] :]

    # 1. Upgrade finish_up_0shfl_128cta signature + add coalesced deferred r_io update inside k4==0
    sp_fu = extract_function_span(out, K_FINISH_UP)
    assert sp_fu is not None, f"Missing {K_FINISH_UP} in live imma_repack.hip"
    fu_src = sp_fu[2]
    # Strip any live deferred r_io_upd / UPDATE_R tail if live already added it
    fu_src = re.sub(
        r"\n\s*(?://[^\n]*\n\s*)*(?:if\s+constexpr\s*\(\s*UPDATE_R\s*\)|if\s*\(\s*r_io_upd\b)[\s\S]*?(?=\n\}\s*$)",
        "",
        fu_src,
        count=1,
    )
    fu_upgraded = re.sub(
        r"template\s*<[^>]+>\s*__global__\s+void\s+__launch_bounds__\(256,\s*4\)\s*"
        r"imma_gr_finish_up_0shfl_128cta_rN_kernel\s*\([^)]*\)\s*\{",
        REFERENCE_CLEAN_FINISH_UP_UPDATE_R_PATCH.strip(),
        fu_src,
        count=1,
        flags=re.DOTALL,
    )
    assert fu_upgraded != fu_src, "Failed to upgrade finish_up reference signature"
    upd_tail = r"""
    if constexpr (UPDATE_R) {
        if (k4 == 0) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r < rows) {
#if defined(__MUSA_ARCH__)
                    const float gw = 2.0f * herd::musa_math::sigmoidf_fast(upd_inj[size_t(r) * 4u + size_t(c)] * 0.25f);
#else
                    const float gw = 2.0f * (1.0f / (1.0f + expf(-upd_inj[size_t(r) * 4u + size_t(c)] * 0.25f)));
#endif
                    const size_t roff = (size_t(r) * 4u + size_t(c)) * 2048u + size_t(d);
                    r_io[roff] = fmaf(upd_ao[size_t(r) * 2048u + size_t(d)], gw, r_io[roff]);
                }
            }
        }
    }
}"""
    fu_upgraded = fu_upgraded[:-1] + upd_tail
    out = out[: sp_fu[0]] + REFERENCE_CLEAN_X10C1_SRC + "\n" + fu_upgraded + out[sp_fu[1] :]
    # 2. Replace launcher with 2-launch capable reference launcher
    sp_l = extract_function_span(out, FN_LAUNCHER_64)
    assert sp_l is not None, f"Missing {FN_LAUNCHER_64} in live imma_repack.hip"
    out = out[: sp_l[0]] + REFERENCE_CLEAN_LAUNCHER_BODY + out[sp_l[1] :]
    return out


# =============================================================================
# Section 4: R1 Static / Three-View / sizeof SMEM / Subprocess Env Auditors
# =============================================================================

def audit_r1_static_and_smem(repack_src: str, tag: str = "live") -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    dev_src = strip_comments(preprocess_view(repack_src, MUSA_DEV_MACROS))
    host_src = strip_comments(preprocess_view(repack_src, MUSA_HOST_MACROS))
    non_musa_src = strip_comments(preprocess_view(repack_src, NON_MUSA_MACROS))

    # Legacy kernels & 4-launch entry MUST remain untouched
    for legacy_nm in (K_LEGACY_R2, K_LEGACY_R4, FN_LEGACY_4LAUNCH):
        if extract_definition(dev_src, legacy_nm) is None:
            errs.append(("R1_LEGACY_REMOVED", f"Legacy symbol `{legacy_nm}` missing!"))

    # Env helper check
    env_fn = extract_definition(dev_src, FN_ENV_MODE)
    if env_fn is None:
        errs.append(("R1_ENV_FN_MISSING", f"Missing `{FN_ENV_MODE}()` in imma_repack.hip"))
    else:
        if "HERD_MUSA_GR_FUSE_PREP_DOWN" not in env_fn:
            errs.append(("R1_ENV_VAR_NAME", f"{FN_ENV_MODE} does not read HERD_MUSA_GR_FUSE_PREP_DOWN"))
        if "abort(" not in env_fn:
            errs.append(("R1_ENV_NO_ABORT", f"{FN_ENV_MODE} missing fail-closed std::abort()"))

    # Fused prep+down kernel static & 3-view audit
    k_dev = extract_definition(dev_src, K_FUSED_PD)
    if k_dev is None:
        errs.append(("R1_FUSED_KERNEL_MISSING", f"Missing `{K_FUSED_PD}` in imma_repack.hip"))
        return errs

    if "__launch_bounds__(256, 4)" not in k_dev:
        errs.append(("R1_FUSED_LAUNCH_BOUNDS", f"{K_FUSED_PD} missing __launch_bounds__(256, 4)"))
    if not re.search(r"static_assert\s*\(\s*R\s*==\s*2\s*\|\|\s*R\s*==\s*4\s*\)", k_dev):
        errs.append(("R1_FUSED_R_ASSERT", f"{K_FUSED_PD} must static_assert(R == 2 || R == 4)"))
    if SHFL_RE.search(k_dev):
        errs.append(("R1_FUSED_SHFL_FORBIDDEN", f"{K_FUSED_PD} contains forbidden __shfl*"))
    if BALLOT_RE.search(k_dev):
        errs.append(("R1_FUSED_BALLOT_FORBIDDEN", f"{K_FUSED_PD} contains forbidden __ballot/__all/__any"))
    if ATOMIC_RE.search(k_dev):
        errs.append(("R1_FUSED_ATOMIC_FORBIDDEN", f"{K_FUSED_PD} contains forbidden atomic*"))
    if "herd::musa_math::sigmoidf_fast" not in k_dev:
        errs.append(("R1_FUSED_SFU_SIGMOID", f"{K_FUSED_PD} MUSA view must use herd::musa_math::sigmoidf_fast"))
    if "herd::musa_math::rsqrtf_fast" not in k_dev:
        errs.append(("R1_FUSED_SFU_RSQRT", f"{K_FUSED_PD} MUSA view must use herd::musa_math::rsqrtf_fast"))
    if RAW_EXP_RE.search(k_dev):
        errs.append(("R1_FUSED_RAW_EXP_FORBIDDEN", f"{K_FUSED_PD} MUSA view contains raw expf/__expf"))
    if RAW_RSQRT_RE.search(k_dev):
        errs.append(("R1_FUSED_RAW_RSQRT_FORBIDDEN", f"{K_FUSED_PD} MUSA view contains raw rsqrtf"))

    larr = find_local_stack_arrays(k_dev)
    if larr:
        errs.append(("R1_FUSED_LOCAL_ARRAY_LMEM", f"{K_FUSED_PD} local stack array(s) risk LMEM: {larr}"))

    for vtag, vsrc in (("musa_host", host_src), ("non_musa", non_musa_src)):
        kv = extract_definition(vsrc, K_FUSED_PD)
        if kv is not None:
            if MUSA_INTRINSIC_RE.search(kv):
                errs.append(("R1_FUSED_HOST_MUSA_LEAK", f"{vtag} view leaks raw __musa_* intrinsic"))
            if PLUS_R_RE.search(kv):
                errs.append(("R1_FUSED_HOST_PLUS_R_LEAK", f"{vtag} view leaks +R inline asm"))

    # Also verify finish_up_0shfl_128cta stays 0-shfl / 0-ballot / 0-atomic / 0-LMEM / SFU
    fu_dev = extract_definition(dev_src, K_FINISH_UP)
    if fu_dev is None:
        errs.append(("R1_FINISH_UP_MISSING", f"Missing {K_FINISH_UP}"))
    else:
        if SHFL_RE.search(fu_dev):
            errs.append(("R1_FINISH_UP_SHFL", f"{K_FINISH_UP} contains forbidden __shfl*"))
        if BALLOT_RE.search(fu_dev):
            errs.append(("R1_FINISH_UP_BALLOT", f"{K_FINISH_UP} contains forbidden __ballot*"))
        if ATOMIC_RE.search(fu_dev):
            errs.append(("R1_FINISH_UP_ATOMIC", f"{K_FINISH_UP} contains forbidden atomic*"))
        if find_local_stack_arrays(fu_dev):
            errs.append(("R1_FINISH_UP_LMEM", f"{K_FINISH_UP} has local stack arrays"))

    # Compile-time g++ sizeof measurement of all __shared__ declarations in K_FUSED_PD for R=2 and R=4
    sh_decls = extract_shared_decls(k_dev)
    if not sh_decls:
        errs.append(("R1_FUSED_NO_SMEM", f"{K_FUSED_PD} has no __shared__ declarations"))
    else:
        # Grab any constexpr ints right before the first __shared__
        b_open = k_dev.find("{")
        first_sh = k_dev.find("__shared__", b_open)
        pre_sh = k_dev[b_open + 1 : first_sh]
        cexprs = "\n".join(re.findall(r"constexpr\s+[^;]+;", pre_sh))
        decls_code = "\n".join(f"    {d}" for d, _ in sh_decls)
        sizes_sum = " + ".join(f"sizeof({vn})" for _, vn in sh_decls)
        sizeof_cpp = f"""
#include <cstdint>
#include <cstdio>
template <int R>
size_t measure_smem() {{
    {cexprs}
{decls_code}
    return {sizes_sum};
}}
int main() {{
    std::printf("%zu %zu\\n", measure_smem<2>(), measure_smem<4>());
    return 0;
}}
"""
        try:
            b = compile_cpp(sizeof_cpp, f"x10c1_smem_{tag}")
            r = run_bin(b)
            if r.returncode != 0:
                errs.append(("R1_SMEM_RUN_FAIL", f"sizeof probe failed: {r.stderr}"))
            else:
                s2, s4 = [int(x) for x in r.stdout.strip().split()]
                if s2 > 2656:
                    errs.append(("R1_SMEM_R2_EXCEEDED", f"R=2 SMEM {s2} B > 2656 B"))
                if s4 > 4704:
                    errs.append(("R1_SMEM_R4_EXCEEDED", f"R=4 SMEM {s4} B > 4704 B"))
        except AssertionError as exc:
            errs.append(("R1_SMEM_COMPILE_FAIL", str(exc)[:600]))

    # Subprocess execution of ENV_MATRIX against extracted imma_musa_gr_fuse_prep_down_mode()
    if env_fn is not None:
        env_cpp = f"""
#include <cstdio>
#include <cstdlib>
{env_fn}
int main() {{
    std::printf("%d\\n", imma_musa_gr_fuse_prep_down_mode());
    return 0;
}}
"""
        try:
            eb = compile_cpp(env_cpp, f"x10c1_env_{tag}")
            for label, val, exp in ENV_MATRIX:
                r = run_bin(eb, env={"HERD_MUSA_GR_FUSE_PREP_DOWN": val})
                if exp is None:
                    if r.returncode == 0:
                        errs.append(("R1_ENV_NO_ABORT_ON_INVALID", f"[{label}={val!r}] returned 0 (stdout={r.stdout!r}) instead of aborting!"))
                    elif not r.stderr.strip():
                        errs.append(("R1_ENV_NO_STDERR", f"[{label}={val!r}] aborted without stderr diagnostic"))
                else:
                    if r.returncode != 0 or r.stdout.strip() != str(exp):
                        errs.append(("R1_ENV_WRONG_MODE", f"[{label}={val!r}] expected {exp}, got rc={r.returncode} out={r.stdout!r}"))
        except AssertionError as exc:
            errs.append(("R1_ENV_COMPILE_FAIL", str(exc)[:600]))

    return errs


# =============================================================================
# Section 5: Generic Guarded-SMEM Instrumentation & Live 256-Fiber Harness
# =============================================================================

def instrument_fused_pd_kernel(kern_src: str) -> Tuple[str, int]:
    """Rewrite `__shared__` blocks in `imma_gr_fused_prep_down_64cta_rN_kernel` to use ByteArena proxies.

    Also supports arbitrary 3- or 4-template-parameter forms (`WRITE_R_INPLACE` optional).
    """
    # Detect template parameter count
    m_tpl = re.match(r"\s*template\s*<([^>]+)>", kern_src)
    assert m_tpl is not None, "Missing template header on K_FUSED_PD"
    tparams = [p.strip() for p in m_tpl.group(1).split(",") if p.strip()]
    n_tparams = len(tparams)

    # For byte-granular Guarded SMEM, rewrite `__shared__` declarations into arena-backed views
    # that share exact byte offsets for unions while checking every read/write against g_rt!
    body_open = kern_src.find("{")
    hdr = kern_src[: body_open + 1]
    body = kern_src[body_open + 1 :]

    # Replace `__shared__` inside the kernel with arena-allocated Tracked proxy structs/arrays.
    # For clean generality across any DevOps SMEM layout, translate:
    #   1) `__shared__ union { ... } name;` -> proxy struct whose union fields share base_off
    #   2) `__shared__ T name[N];` -> TrackedArr1D<T, N>
    #   3) `__shared__ T name[R][C];` -> TrackedArr2D<T, R, C>
    #   4) Any `reinterpret_cast` / `const uint32_t* xp0 = sm.sx + ...` -> `auto xp0 = sm.sx + ...`
    def rewrite_shared_in_body(b: str) -> str:
        out: List[str] = []
        tracked_vars: List[str] = []
        i = 0
        n = len(b)
        uid = 0
        while i < n:
            m = re.search(r"\b__shared__\b", b[i:])
            if not m:
                out.append(b[i:])
                break
            out.append(b[i : i + m.start()])
            j = i + m.end()
            while j < n and b[j].isspace():
                j += 1
            if b[j:].startswith("union"):
                brace = b.find("{", j)
                end_brace = find_matching(b, brace, "{", "}")
                semi = b.find(";", end_brace)
                ubody = b[brace + 1 : end_brace]
                uname = b[end_brace + 1 : semi].strip()
                tracked_vars.append(uname)
                uid += 1
                out.append(_emit_tracked_union(ubody, uname, uid))
                i = semi + 1
            else:
                semi = b.find(";", j)
                decl = b[j:semi].strip()
                m_nm = re.search(r"\b([A-Za-z_]\w*)\s*\[", decl)
                if m_nm:
                    tracked_vars.append(m_nm.group(1))
                uid += 1
                out.append(_emit_tracked_plain(decl, uid))
                i = semi + 1
        res = "".join(out)
        # Allow `const T* p = <tracked_smem_var>...` to bind TrackedPtr<T> without bypassing Guarded SMEM!
        if tracked_vars:
            v_pat = "|".join(re.escape(v) for v in tracked_vars)
            res = re.sub(
                rf"\bconst\s+(?:float|uint32_t|int32_t|int|unsigned\s+int)\s*\*\s*(\w+)\s*=\s*((?:{v_pat})(?:\.[A-Za-z_]\w*)*\b)",
                r"auto \1 = \2",
                res,
            )
        # Allow internal helper lambdas `[...](... const T* p ...)` to accept TrackedPtr<T> without bypassing Guarded SMEM!
        res = re.sub(
            r"(\[[^\]]*\]\s*\([^)]*?)\bconst\s+(?:float|uint32_t|int32_t|int|unsigned\s+int)\s*\*\s*(\w+)",
            r"\1auto \2",
            res,
        )
        res = re.sub(r"const\s+uint32_t\s*\*\s*(xp\w*)", r"auto \1", res)
        return res

    def _emit_tracked_plain(decl: str, uid: int) -> str:
        m2 = re.match(r"(.+?)\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]\s*\[\s*([^\]]+)\s*\]$", decl)
        if m2:
            ty, nm, d1, d2 = m2.group(1).strip(), m2.group(2), m2.group(3).strip(), m2.group(4).strip()
            return (
                f"TrackedArr2D<{ty}, size_t({d1}), size_t({d2})> {nm}; "
                f"static size_t _off_{nm}_{uid} = 0; "
                f"if (threadIdx.x == 0) _off_{nm}_{uid} = g_rt.alloc_arena(sizeof({ty}) * size_t({d1}) * size_t({d2})); "
                f"{nm}.bind(_off_{nm}_{uid}, \"{nm}\");"
            )
        m1 = re.match(r"(.+?)\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]$", decl)
        if m1:
            ty, nm, d1 = m1.group(1).strip(), m1.group(2), m1.group(3).strip()
            return (
                f"TrackedArr1D<{ty}, size_t({d1})> {nm}; "
                f"static size_t _off_{nm}_{uid} = 0; "
                f"if (threadIdx.x == 0) _off_{nm}_{uid} = g_rt.alloc_arena(sizeof({ty}) * size_t({d1})); "
                f"{nm}.bind(_off_{nm}_{uid}, \"{nm}\");"
            )
        return f"static {decl};"

    def _emit_tracked_union(ubody: str, uname: str, uid: int) -> str:
        """Emit a struct mimicking union byte-aliasing on g_rt.arena_mem (supports nested structs!)."""
        # Compute real union byte size via a real hidden union type
        real_ty = f"_RealUnion_{uname}_{uid}"
        lines: List[str] = [f"union {real_ty} {{ {ubody} }};"]
        proxy_ty = f"_ProxyUnion_{uname}_{uid}"
        lines.append(f"struct {proxy_ty} {{")
        # Parse top-level members of ubody
        binds: List[str] = []
        idx = 0
        n = len(ubody)
        sub_id = 0
        while idx < n:
            while idx < n and ubody[idx].isspace():
                idx += 1
            if idx >= n:
                break
            if ubody[idx:].startswith("struct"):
                br = ubody.find("{", idx)
                ebr = find_matching(ubody, br, "{", "}")
                sm = ubody.find(";", ebr)
                sbody = ubody[br + 1 : ebr]
                sname = ubody[ebr + 1 : sm].strip()
                sub_id += 1
                # Emit nested struct with sequential field offsets from base
                lines.append(f"  struct _Sub_{sub_id} {{")
                sbinds: List[str] = []
                off_expr = "base"
                for fdecl in [x.strip() for x in sbody.split(";") if x.strip()]:
                    m2 = re.match(r"(.+?)\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]\s*\[\s*([^\]]+)\s*\]$", fdecl)
                    m1 = re.match(r"(.+?)\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]$", fdecl)
                    if m2:
                        ty, fnm, d1, d2 = m2.group(1).strip(), m2.group(2), m2.group(3).strip(), m2.group(4).strip()
                        lines.append(f"    TrackedArr2D<{ty}, size_t({d1}), size_t({d2})> {fnm};")
                        sbinds.append(f"    {fnm}.bind({off_expr}, \"{uname}.{sname}.{fnm}\");")
                        off_expr = f"({off_expr} + sizeof({ty}) * size_t({d1}) * size_t({d2}))"
                    elif m1:
                        ty, fnm, d1 = m1.group(1).strip(), m1.group(2), m1.group(3).strip()
                        lines.append(f"    TrackedArr1D<{ty}, size_t({d1})> {fnm};")
                        sbinds.append(f"    {fnm}.bind({off_expr}, \"{uname}.{sname}.{fnm}\");")
                        off_expr = f"({off_expr} + sizeof({ty}) * size_t({d1}))"
                lines.append("    void bind(size_t base) {")
                lines.extend(sbinds)
                lines.append("    }")
                lines.append(f"  }} {sname};")
                binds.append(f"    {sname}.bind(base);")
                idx = sm + 1
            else:
                sm = ubody.find(";", idx)
                if sm < 0:
                    break
                fdecl = ubody[idx:sm].strip()
                idx = sm + 1
                m2 = re.match(r"(.+?)\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]\s*\[\s*([^\]]+)\s*\]$", fdecl)
                m1 = re.match(r"(.+?)\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]$", fdecl)
                if m2:
                    ty, fnm, d1, d2 = m2.group(1).strip(), m2.group(2), m2.group(3).strip(), m2.group(4).strip()
                    lines.append(f"  TrackedArr2D<{ty}, size_t({d1}), size_t({d2})> {fnm};")
                    binds.append(f"    {fnm}.bind(base, \"{uname}.{fnm}\");")
                elif m1:
                    ty, fnm, d1 = m1.group(1).strip(), m1.group(2), m1.group(3).strip()
                    lines.append(f"  TrackedArr1D<{ty}, size_t({d1})> {fnm};")
                    binds.append(f"    {fnm}.bind(base, \"{uname}.{fnm}\");")
        lines.append("  void bind(size_t base) {")
        lines.extend(binds)
        lines.append("  }")
        lines.append("};")
        lines.append(f"{proxy_ty} {uname};")
        lines.append(f"static size_t _off_{uname}_{uid} = 0;")
        lines.append(f"if (threadIdx.x == 0) _off_{uname}_{uid} = g_rt.alloc_arena(sizeof({real_ty}));")
        lines.append(f"{uname}.bind(_off_{uname}_{uid});")
        return "\n".join(lines)

    # Also strip sizeof(sm)/sizeof(aux) static_assert inside the instrumented copy (already checked in R1!)
    body_no_sa = re.sub(r"static_assert\s*\([^;]*sizeof\s*\([^;]*;", "", body, flags=re.DOTALL)
    # Note: threadIdx.x == 0 allocates offsets on first thread; ensure ALL 256 threads get the SAME offsets
    # by pre-allocating deterministically in FiberRuntime before fibers run? Even better:
    # Make `_off_*` reset cleanly on first thread in the CTA via `static int _gen = -1;`!
    # Actually in Reverse warp order, tid=255 runs BEFORE tid=0! Catch that bug right now!
    # -> Allocate on ANY first fiber that enters (`if (_off_gen != g_cta_gen)`)!
    inst_body = rewrite_shared_in_body(body_no_sa)
    inst_body = re.sub(
        r"static size_t (_off_\w+) = 0;\s*if \(threadIdx\.x == 0\) \1 = (g_rt\.alloc_arena\([^;]+\));",
        r"static size_t \1 = 0; static int \1_gen = -1; if (\1_gen != g_cta_gen) { \1 = \2; \1_gen = g_cta_gen; }",
        inst_body,
    )
    return hdr + inst_body, n_tparams


def rewrite_launcher_calls(launcher_src: str) -> str:
    """Rewrite CUDA `kernel<...><<<grid, block, shmem, stream>>>(args)` to `LAUNCH_K(kernel<...>, grid, args)`."""
    out: List[str] = []
    i = 0
    n = len(launcher_src)
    pat = re.compile(r"\b([A-Za-z_]\w*(?:\s*<[^;()\n>]+>)?)\s*<<<")
    while i < n:
        m = pat.search(launcher_src, i)
        if not m:
            out.append(launcher_src[i:])
            break
        out.append(launcher_src[i : m.start()])
        kname = m.group(1).strip()
        gt3 = launcher_src.find(">>>", m.end())
        cfg = launcher_src[m.end() : gt3].strip()
        # First argument of <<<grid, block, ...>>>
        depth = 0
        comma_pos = -1
        for ci, ch in enumerate(cfg):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "," and depth == 0:
                comma_pos = ci
                break
        grid_expr = cfg[:comma_pos].strip() if comma_pos >= 0 else cfg
        p_open = launcher_src.find("(", gt3 + 3)
        p_close = find_matching(launcher_src, p_open, "(", ")")
        args_str = launcher_src[p_open + 1 : p_close]
        base_nm = kname.split("<")[0].strip()
        out.append(f'dispatch_grid("{base_nm}", to_dim3({grid_expr}), [&]() {{ {kname}({args_str}); }})')
        i = p_close + 1
    return "".join(out)


# =============================================================================
# Section 6: Executable Live C++20 Test Harness (R2, R3, R4)
# =============================================================================

HARNESS_MAIN_CPP = r"""
static int g_cta_gen = 0;
static bool g_subg0_first = true;
static bool g_prot_read_subg_gt0 = true;
static FiberRuntime::WarpSched g_warp_sched = FiberRuntime::WarpSched::Reverse;
static GuardedBuf* g_active_rio_buf = nullptr;
static GuardedBuf* g_active_grxn_buf = nullptr;

struct LaunchRec {
    std::string name;
    unsigned gx, gy, gz;
};
static std::vector<LaunchRec> g_launches;

static inline dim3 to_dim3(unsigned x) { return dim3(x, 1, 1); }
static inline dim3 to_dim3(dim3 d) { return d; }

template <typename Fn>
static void dispatch_grid(const char* kname, dim3 gd, Fn&& body) {
    g_launches.push_back({kname, gd.x, gd.y, gd.z});
    const bool is_fused_pd = (std::strcmp(kname, "imma_gr_fused_prep_down_64cta_rN_kernel") == 0);
    const bool is_finish_up = (std::strcmp(kname, "imma_gr_finish_up_0shfl_128cta_rN_kernel") == 0);

    if (is_fused_pd) {
        // Adversarial CTA ordering: either sub_g==0 FIRST (exposes cross-CTA r_io WAR race!)
        // or sub_g==0 LAST (reverses order to verify 0-ULP order invariance).
        for (unsigned ky = 0; ky < gd.y; ++ky) {
            std::vector<unsigned> order;
            if (g_subg0_first) {
                for (unsigned gx = 0; gx < gd.x; ++gx) order.push_back(gx);
            } else {
                for (int gx = int(gd.x) - 1; gx >= 0; --gx) order.push_back(unsigned(gx));
            }
            for (unsigned gx : order) {
                ++g_cta_gen;
                // Hardware PROT_READ enforcement on sub_g > 0 for BOTH gr_xn and r_io!
                if (g_prot_read_subg_gt0 && gx > 0) {
                    if (g_active_grxn_buf) g_active_grxn_buf->set_prot(PROT_READ);
                    if (g_active_rio_buf) g_active_rio_buf->set_prot(PROT_READ);
                }
                g_rt.run_cta(dim3(gx, ky, 0), gd, body, g_warp_sched);
                if (g_prot_read_subg_gt0 && gx > 0) {
                    if (g_active_grxn_buf) g_active_grxn_buf->set_prot(PROT_READ | PROT_WRITE);
                    if (g_active_rio_buf) g_active_rio_buf->set_prot(PROT_READ | PROT_WRITE);
                }
            }
        }
        return;
    }

    if (is_finish_up) {
        // Reverse CTA order b16 = 127..0 so b16==0 executes last
        for (int gx = int(gd.x) - 1; gx >= 0; --gx) {
            ++g_cta_gen;
            g_rt.run_cta(dim3(unsigned(gx), 0, 0), gd, body, g_warp_sched);
        }
        return;
    }

    for (unsigned gz = 0; gz < gd.z; ++gz)
        for (unsigned gy = 0; gy < gd.y; ++gy)
            for (unsigned gx = 0; gx < gd.x; ++gx) {
                ++g_cta_gen;
                g_rt.run_cta(dim3(gx, gy, gz), gd, body, g_warp_sched);
            }
}

#define LAUNCH_KERNEL(name_str, kexpr, grid_expr, args_paren) \
    dispatch_grid(name_str, to_dim3(grid_expr), [&]() { kexpr args_paren; })

// Deterministic PRNG for reproducible tests
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint32_t next_u32() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return uint32_t((z ^ (z >> 31)) & 0xFFFFFFFFu);
    }
    float next_f(float lo, float hi) {
        return lo + (hi - lo) * (float(next_u32() & 0xFFFFFFu) / float(0x1000000u));
    }
};

// Build exact packed IMMA U4 or U8 weight tensor (matching imma_gr_down_prequant_64cta_rN_kernel layout)
struct PackedWeight {
    std::vector<uint8_t> buf;
    ImmaGrMatDesc desc{};
    // Raw unbiased integer weights [n_out_padded][n_in] for exact independent golden reference!
    std::vector<int8_t> raw_w;
    std::vector<float> scales;
    std::vector<uint32_t> wsums;
    std::vector<uint16_t> smooth;
};

static PackedWeight make_packed_weight(int n_in, int n_out, bool is_u4, bool with_smooth,
                                       float out_scale, uint64_t seed, int extra_pad = 0) {
    Rng rng(seed);
    PackedWeight pw;
    const int n_pad = ((n_out + 63) & ~63) + extra_pad;
    const int n_b64 = n_pad >> 6;
    pw.raw_w.assign(size_t(n_pad) * size_t(n_in), 0);
    pw.scales.assign(size_t(n_pad), 0.0f);
    pw.wsums.assign(size_t(n_pad), 0u);

    const size_t w_uint4s = is_u4
        ? size_t(n_b64) * size_t(n_in >> 7) * 256u
        : size_t(n_b64) * size_t(n_in >> 6) * 256u;
    const size_t w_bytes = imma_align16(w_uint4s * sizeof(uint4));
    const size_t sc_bytes = imma_align16(size_t(n_pad) * sizeof(float));
    const size_t su_bytes = imma_align16(size_t(n_pad) * sizeof(uint32_t));
    const size_t sm_bytes = with_smooth ? imma_align16(size_t(n_in) * sizeof(uint16_t)) : 0u;
    pw.buf.assign(w_bytes + sc_bytes + su_bytes + sm_bytes, 0u);
    auto* w_u4 = reinterpret_cast<uint4*>(pw.buf.data());

    for (int r = 0; r < n_out; ++r) {
        pw.scales[r] = rng.next_f(0.01f, 0.08f);
        uint32_t ws = 0u;
        for (int k = 0; k < n_in; ++k) {
            int q = is_u4 ? (int(rng.next_u32() % 15u) + 1) : (int(rng.next_u32() % 255u) + 1);
            pw.raw_w[size_t(r) * size_t(n_in) + size_t(k)] = int8_t(is_u4 ? (q - 8) : (q - 128));
            ws += uint32_t(q);
        }
        pw.wsums[r] = ws;
    }

    // Pack into exact Contig64 uint4 layout expected by GR down/up kernels
    if (is_u4) {
        const int k128 = n_in >> 7;
        for (int b64 = 0; b64 < n_b64; ++b64) {
            for (int kt = 0; kt < k128; ++kt) {
                for (int r64 = 0; r64 < 64; ++r64) {
                    const int row = b64 * 64 + r64;
                    for (int k4 = 0; k4 < 4; ++k4) {
                        uint32_t words[4] = {0u, 0u, 0u, 0u};
                        for (int wi = 0; wi < 4; ++wi) {
                            uint32_t w32 = 0u;
                            for (int b = 0; b < 4; ++b) {
                                int klo = kt * 128 + wi * 32 + k4 * 4 + b;
                                int khi = klo + 16;
                                uint32_t vlo = uint32_t(int(pw.raw_w[size_t(row) * size_t(n_in) + size_t(klo)]) + 8) & 0xFu;
                                uint32_t vhi = uint32_t(int(pw.raw_w[size_t(row) * size_t(n_in) + size_t(khi)]) + 8) & 0xFu;
                                w32 |= (vlo | (vhi << 4)) << (b * 8);
                            }
                            words[wi] = w32;
                        }
                        const size_t idx = (size_t(b64) * size_t(k128) + size_t(kt)) * 256u + size_t(r64 * 4 + k4);
                        w_u4[idx] = make_uint4(words[0], words[1], words[2], words[3]);
                    }
                }
            }
        }
    } else {
        const int k64 = n_in >> 6;
        for (int b64 = 0; b64 < n_b64; ++b64) {
            for (int kt = 0; kt < k64; ++kt) {
                for (int r64 = 0; r64 < 64; ++r64) {
                    const int row = b64 * 64 + r64;
                    for (int k4 = 0; k4 < 4; ++k4) {
                        uint32_t words[4] = {0u, 0u, 0u, 0u};
                        for (int wi = 0; wi < 4; ++wi) {
                            uint32_t w32 = 0u;
                            for (int b = 0; b < 4; ++b) {
                                int k = kt * 64 + wi * 16 + k4 * 4 + b;
                                uint32_t v = uint32_t(int(pw.raw_w[size_t(row) * size_t(n_in) + size_t(k)]) + 128) & 0xFFu;
                                w32 |= v << (b * 8);
                            }
                            words[wi] = w32;
                        }
                        const size_t idx = (size_t(b64) * size_t(k64) + size_t(kt)) * 256u + size_t(r64 * 4 + k4);
                        w_u4[idx] = make_uint4(words[0], words[1], words[2], words[3]);
                    }
                }
            }
        }
    }

    std::memcpy(pw.buf.data() + w_bytes, pw.scales.data(), size_t(n_pad) * sizeof(float));
    std::memcpy(pw.buf.data() + w_bytes + sc_bytes, pw.wsums.data(), size_t(n_pad) * sizeof(uint32_t));
    if (with_smooth) {
        pw.smooth.resize(size_t(n_in));
        for (int i = 0; i < n_in; ++i) pw.smooth[i] = float2half_bits(rng.next_f(0.5f, 1.8f));
        std::memcpy(pw.buf.data() + w_bytes + sc_bytes + su_bytes, pw.smooth.data(), size_t(n_in) * sizeof(uint16_t));
    }
    pw.desc.base = pw.buf.data();
    pw.desc.scales_off = w_bytes;
    pw.desc.wsums_off = w_bytes + sc_bytes;
    pw.desc.n_in = n_in;
    pw.desc.n_out = n_out;
    pw.desc.n_out_padded = n_pad;
    pw.desc.is_u4 = is_u4;
    pw.desc.out_scale = out_scale;
    pw.desc.is_u3 = false;
    pw.desc.smooth_off = with_smooth ? (w_bytes + sc_bytes + su_bytes) : 0u;
    return pw;
}

// Independent serial golden model for DO_MOE=false GR (prep + down + finish_lo + up_gate_mean)
struct GoldenGrResult {
    std::vector<float> r_io;
    std::vector<float> gr_xn;
    std::vector<float> partials;
    std::vector<float> gr_lo;
    std::vector<float> out_inj;
    std::vector<float> out_mixed;
};

static GoldenGrResult run_golden_gr(
    const PackedWeight& wd, const PackedWeight& wu,
    const std::vector<float>& r_in, const std::vector<float>& block_out,
    const std::vector<float>& prev_inj, const std::vector<float>& w_norm,
    int hc_lr, int rows, float eps, bool write_prev, bool fused_inj) {
    GoldenGrResult g;
    const int n_pad = wd.desc.n_out_padded;
    g.r_io = r_in;
    g.gr_xn.assign(size_t(rows) * 4u * 2048u, 0.0f);
    g.partials.assign(size_t(rows) * 4u * size_t(n_pad), 0.0f);
    g.gr_lo.assign(size_t(rows) * size_t(hc_lr), 0.0f);
    g.out_inj.assign(size_t(rows) * 4u, 0.0f);
    g.out_mixed.assign(size_t(rows) * 2048u, 0.0f);

    // 1. Prep + RMSNorm + Quant + Down partials
    std::vector<int> qseg(2048);
    for (int r = 0; r < rows; ++r) {
        for (int ks = 0; ks < 4; ++ks) {
            const size_t soff = (size_t(r) * 4u + size_t(ks)) * 2048u;
            std::vector<float> fv(2048);
            double ss = 0.0;
            float gw = 0.0f;
            if (write_prev) gw = 2.0f / (1.0f + std::exp(-prev_inj[size_t(r) * 4u + size_t(ks)] * 0.25f));
            for (int d = 0; d < 2048; ++d) {
                float x = write_prev ? std::fmaf(block_out[size_t(r) * 2048u + size_t(d)], gw, r_in[soff + size_t(d)])
                                     : r_in[soff + size_t(d)];
                if (write_prev) g.r_io[soff + size_t(d)] = x;
                fv[d] = x;
                ss += double(x) * double(x);
            }
            float inv = 1.0f / std::sqrt(float(ss) * (1.0f / 2048.0f) + eps);
            float amax = 0.0f;
            for (int d = 0; d < 2048; ++d) {
                float y = (fv[d] * inv) * w_norm[size_t(ks) * 2048u + size_t(d)];
                g.gr_xn[soff + size_t(d)] = y;
                if (wd.desc.is_u4 && !wd.smooth.empty()) y *= __half2float(__half{wd.smooth[size_t(ks) * 2048u + size_t(d)]});
                fv[d] = y;
                amax = std::fmax(amax, std::fabs(y));
            }
            float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            for (int d = 0; d < 2048; ++d) {
                int q = (amax > 0.0f) ? std::max(-127, std::min(127, int(std::nearbyint(fv[d] * qinv)))) : 0;
                qseg[d] = q;
            }
            const int n_eval = fused_inj ? (hc_lr + 4) : hc_lr;
            for (int m = 0; m < n_eval; ++m) {
                int64_t dot = 0;
                for (int d = 0; d < 2048; ++d) {
                    dot += int64_t(wd.raw_w[size_t(m) * 8192u + size_t(ks) * 2048u + size_t(d)]) * int64_t(qseg[d]);
                }
                g.partials[(size_t(r) * 4u + size_t(ks)) * size_t(n_pad) + size_t(m)] = float(dot) * xsc;
            }
        }
    }

    // 2. Finish lo quant + Up gate mean
    for (int r = 0; r < rows; ++r) {
        const size_t pbase = size_t(r) * 4u * size_t(n_pad);
        if (fused_inj) {
            for (int j = 0; j < 4; ++j) {
                const int m = hc_lr + j;
                float s4 = ((g.partials[pbase + 0u * size_t(n_pad) + size_t(m)]
                           + g.partials[pbase + 1u * size_t(n_pad) + size_t(m)])
                           + g.partials[pbase + 2u * size_t(n_pad) + size_t(m)])
                           + g.partials[pbase + 3u * size_t(n_pad) + size_t(m)];
                g.out_inj[size_t(r) * 4u + size_t(j)] = s4 * (wd.scales[m] * wd.desc.out_scale);
            }
        }
        float row_amax = 0.0f;
        for (int m = 0; m < hc_lr; ++m) {
            float s4 = ((g.partials[pbase + 0u * size_t(n_pad) + size_t(m)]
                       + g.partials[pbase + 1u * size_t(n_pad) + size_t(m)])
                       + g.partials[pbase + 2u * size_t(n_pad) + size_t(m)])
                       + g.partials[pbase + 3u * size_t(n_pad) + size_t(m)];
            float v = (s4 * (wd.scales[m] * wd.desc.out_scale)) * 0.25f;
            float y = v / (1.0f + std::exp(-v));
            g.gr_lo[size_t(r) * size_t(hc_lr) + size_t(m)] = y;
            row_amax = std::fmax(row_amax, std::fabs(y));
        }
        float lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * wu.desc.out_scale;
        float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        std::vector<int> qlo(size_t(hc_lr), 0);
        for (int m = 0; m < hc_lr; ++m) {
            qlo[m] = (row_amax > 0.0f) ? std::max(-127, std::min(127, int(std::nearbyint(g.gr_lo[size_t(r) * size_t(hc_lr) + size_t(m)] * lo_inv)))) : 0;
        }
        for (int d = 0; d < 2048; ++d) {
            float mh[4];
            for (int c = 0; c < 4; ++c) {
                int mr = c * 2048 + d;
                int64_t dot = 0;
                for (int m = 0; m < hc_lr; ++m) {
                    dot += int64_t(wu.raw_w[size_t(mr) * size_t(hc_lr) + size_t(m)]) * int64_t(qlo[m]);
                }
                float gate = float(dot) * (wu.scales[mr] * lo_sc);
                float sig = 1.0f / (1.0f + std::exp(-gate));
                mh[c] = g.gr_xn[(size_t(r) * 4u + size_t(c)) * 2048u + size_t(d)] * sig;
            }
            g.out_mixed[size_t(r) * 2048u + size_t(d)] = ((mh[0] + mh[1]) + (mh[2] + mh[3])) * 0.25f;
        }
    }
    return g;
}

@EXTRACTED_KERNELS_AND_LAUNCHER@

// =============================================================================
// Mode 1: R2 + R4 Direct 256-Fiber Fused Prep+Down Kernel Matrix (14 Witnesses)
// =============================================================================

struct R2Case {
    const char* name;
    int R;
    int rows;
    int hc_lr;
    bool is_u4;
    bool write_prev;
    bool fused_inj;
    bool with_smooth;
    bool all_zero_row0;
    bool single_impulse_last;
    int extra_pad;
    FiberRuntime::WarpSched sched;
    uint64_t seed;
};

static uint64_t fnv1a_floats(const float* p, size_t n) {
    uint64_t h = 14695981039346656037ull;
    const auto* b = reinterpret_cast<const uint8_t*>(p);
    const size_t nb = n * sizeof(float);
    for (size_t i = 0; i < nb; ++i) {
        h ^= uint64_t(b[i]);
        h *= 1099511628211ull;
    }
    return h;
}

static int run_r2_suite(int beg = 0, int end = 16) {
    const R2Case cases[] = {
        {"p01_r2_u8_wp_inj_256_rev",     2, 2, 256, false, true,  true,  false, false, false, 0,  FiberRuntime::WarpSched::Reverse,     101},
        {"p02_r2_u4_wp_inj_sm_256_int",  2, 2, 256, true,  true,  true,  true,  false, false, 0,  FiberRuntime::WarpSched::Interleaved, 102},
        {"p03_r2_u8_ro_noinj_128_fwd",   2, 2, 128, false, false, false, false, false, false, 0,  FiberRuntime::WarpSched::Forward,     103},
        {"p04_r2_u4_wp_noinj_128_rev",   2, 2, 128, true,  true,  false, true,  false, false, 0,  FiberRuntime::WarpSched::Reverse,     104},
        {"p05_r2_zero_row0_u8_wp",       2, 2, 256, false, true,  true,  false, true,  false, 0,  FiberRuntime::WarpSched::Reverse,     105},
        {"p06_r2_zero_row0_u4_ro",       2, 2, 256, true,  false, true,  true,  true,  false, 0,  FiberRuntime::WarpSched::Interleaved, 106},
        {"p07_r4_rows3_u8_wp_inj_256",   4, 3, 256, false, true,  true,  false, false, false, 0,  FiberRuntime::WarpSched::Reverse,     107},
        {"p08_r4_rows4_u8_wp_inj_256",   4, 4, 256, false, true,  true,  false, false, false, 0,  FiberRuntime::WarpSched::Interleaved, 108},
        {"p09_r4_rows4_u4_wp_sm_256",    4, 4, 256, true,  true,  true,  true,  false, false, 0,  FiberRuntime::WarpSched::Reverse,     109},
        {"p10_r4_rows3_u4_ro_noinj_128", 4, 3, 128, true,  false, false, false, false, false, 0,  FiberRuntime::WarpSched::Forward,     110},
        {"p11_r4_rows4_zero_u8_wp",      4, 4, 256, false, true,  true,  false, true,  false, 0,  FiberRuntime::WarpSched::Reverse,     111},
        {"p12_r4_rows2_padded_u4_ro",    4, 2, 256, true,  false, true,  true,  false, false, 0,  FiberRuntime::WarpSched::Interleaved, 112},
        {"p13_r4_rows4_u8_ro_inj_128",   4, 4, 128, false, false, true,  false, false, false, 0,  FiberRuntime::WarpSched::Reverse,     113},
        {"p14_r2_u4_ro_inj_256_fwd",     2, 2, 256, true,  false, true,  false, false, false, 0,  FiberRuntime::WarpSched::Forward,     114},
        {"p15_r2_impulse_d2047_u8_wp",   2, 2, 256, false, true,  true,  false, false, true,  0,  FiberRuntime::WarpSched::Reverse,     115},
        {"p16_r4_rows3_u4_wp_extrapad",  4, 3, 256, true,  true,  true,  false, false, false, 64, FiberRuntime::WarpSched::Interleaved, 116},
    };
    const int n_cases = int(sizeof(cases) / sizeof(cases[0]));
    if (beg < 0) beg = 0;
    if (end > n_cases) end = n_cases;

    constexpr float kSentinel = -98765.25f;
    for (int ci = beg; ci < end; ++ci) {
        const auto& tc = cases[ci];
        Rng rng(tc.seed);
        const int n_out = tc.fused_inj ? (tc.hc_lr + 4) : tc.hc_lr;
        auto wd = make_packed_weight(8192, n_out, tc.is_u4, tc.with_smooth, 1.0f, tc.seed * 7 + 1, tc.extra_pad);
        auto wu = make_packed_weight(tc.hc_lr, 8192, false, false, 1.0f, tc.seed * 7 + 2);
        const int n_pad = wd.desc.n_out_padded;
        const size_t r_elems = size_t(tc.rows) * 4u * 2048u;
        const size_t b_elems = size_t(tc.rows) * 2048u;
        const size_t p_elems = size_t(tc.rows) * 4u * size_t(n_pad);

        std::vector<float> r_init(r_elems), b_out(b_elems), prev_inj(size_t(tc.rows) * 4u), w_norm(4u * 2048u);
        for (size_t i = 0; i < r_elems; ++i) r_init[i] = rng.next_f(-2.5f, 2.5f);
        for (size_t i = 0; i < b_elems; ++i) b_out[i] = rng.next_f(-1.5f, 1.5f);
        for (size_t i = 0; i < prev_inj.size(); ++i) prev_inj[i] = rng.next_f(-3.0f, 3.0f);
        for (size_t i = 0; i < w_norm.size(); ++i) w_norm[i] = rng.next_f(0.4f, 1.6f);
        if (tc.all_zero_row0) {
            for (size_t i = 0; i < 4u * 2048u; ++i) r_init[i] = 0.0f;
            for (size_t i = 0; i < 2048u; ++i) b_out[i] = 0.0f;
        }
        if (tc.single_impulse_last) {
            std::fill(r_init.begin(), r_init.end(), 0.0f);
            std::fill(b_out.begin(), b_out.end(), 0.0f);
            for (int r = 0; r < tc.rows; ++r) {
                for (int ks = 0; ks < 4; ++ks) {
                    r_init[(size_t(r) * 4u + size_t(ks)) * 2048u + 2047u] = (r == 0 ? 3.5f : -2.25f) * float(ks + 1);
                }
                b_out[size_t(r) * 2048u + 2047u] = 1.75f;
            }
        }
        const float eps = 1e-6f;
        auto gold = run_golden_gr(wd, wu, r_init, b_out, prev_inj, w_norm, tc.hc_lr, tc.rows, eps, tc.write_prev, tc.fused_inj);

        // Run TWICE: pass 0 = SubG0First (exposes cross-CTA r_io WAR race!), pass 1 = SubG0Last
        std::vector<float> part_first, grxn_first;
        for (int ord_pass = 0; ord_pass < 2; ++ord_pass) {
            GuardedBuf rio_buf, grxn_buf, b_buf, w_buf, part_buf;
            rio_buf.alloc(r_elems * sizeof(float), false);
            grxn_buf.alloc(r_elems * sizeof(float), false);
            b_buf.alloc(b_elems * sizeof(float), true);
            w_buf.alloc(wd.buf.size(), true);
            part_buf.alloc(p_elems * sizeof(float), false);

            std::memcpy(rio_buf.ptr<float>(), r_init.data(), r_elems * sizeof(float));
            std::fill_n(grxn_buf.ptr<float>(), r_elems, kSentinel);
            std::memcpy(b_buf.ptr<float>(), b_out.data(), b_elems * sizeof(float));
            std::memcpy(w_buf.ptr<uint8_t>(), wd.buf.data(), wd.buf.size());
            std::fill_n(part_buf.ptr<float>(), p_elems, kSentinel);

            g_active_rio_buf = &rio_buf;
            g_active_grxn_buf = &grxn_buf;
            g_subg0_first = (ord_pass == 0);
            g_prot_read_subg_gt0 = true;
            g_warp_sched = tc.sched;

            const dim3 gd(unsigned(tc.hc_lr >> 4), 4u, 1u);
            const uint16_t* sm_p = tc.with_smooth ? reinterpret_cast<const uint16_t*>(w_buf.cptr<uint8_t>() + wd.desc.smooth_off) : nullptr;
            const int inj_base = tc.fused_inj ? tc.hc_lr : 0;

            auto exec = [&](auto r_tag, auto u4_tag, auto wp_tag) {
                constexpr int RR = decltype(r_tag)::value;
                constexpr bool UU = decltype(u4_tag)::value;
                constexpr bool WP = decltype(wp_tag)::value;
                dispatch_grid("imma_gr_fused_prep_down_64cta_rN_kernel", gd, [&]() {
                    imma_gr_fused_prep_down_64cta_rN_kernel@FUSED_PD_TARGS@(
                        w_buf.cptr<uint4>(), rio_buf.ptr<float>(),
                        WP ? b_buf.cptr<float>() : nullptr,
                        WP ? prev_inj.data() : nullptr,
                        w_norm.data(), sm_p,
                        grxn_buf.ptr<float>(), part_buf.ptr<float>(),
                        8192, n_pad, tc.rows, eps, inj_base);
                });
            };
            if (tc.R == 2) {
                if (tc.is_u4) { if (tc.write_prev) exec(std::integral_constant<int,2>{}, std::true_type{}, std::true_type{}); else exec(std::integral_constant<int,2>{}, std::true_type{}, std::false_type{}); }
                else          { if (tc.write_prev) exec(std::integral_constant<int,2>{}, std::false_type{}, std::true_type{}); else exec(std::integral_constant<int,2>{}, std::false_type{}, std::false_type{}); }
            } else {
                if (tc.is_u4) { if (tc.write_prev) exec(std::integral_constant<int,4>{}, std::true_type{}, std::true_type{}); else exec(std::integral_constant<int,4>{}, std::true_type{}, std::false_type{}); }
                else          { if (tc.write_prev) exec(std::integral_constant<int,4>{}, std::false_type{}, std::true_type{}); else exec(std::integral_constant<int,4>{}, std::false_type{}, std::false_type{}); }
            }
            g_active_rio_buf = nullptr;
            g_active_grxn_buf = nullptr;

            // 1. CRITICAL: r_io MUST remain bit-identical to r_init during Launch 1!
            // (If sub_g==0 mutated r_io in place, sub_g>0 would double-add gw*block_out!)
            if (std::memcmp(rio_buf.cptr<float>(), r_init.data(), r_elems * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL [%s pass=%d]: CROSS_CTA_RIO_WAR_RACE: Launch 1 mutated r_io in-place!\n", tc.name, ord_pass);
                return 11;
            }

            // 2. Check gr_xn exactness vs golden (<= 2 ULP for 0-shfl tree reduction vs serial FP64)
            const float* gx = grxn_buf.cptr<float>();
            for (size_t i = 0; i < r_elems; ++i) {
                float diff = std::fabs(gx[i] - gold.gr_xn[i]);
                float tol = std::fmax(2e-6f, 2e-6f * std::fabs(gold.gr_xn[i]));
                if (diff > tol) {
                    std::fprintf(stderr, "FAIL [%s pass=%d]: gr_xn mismatch at %zu: got=%.7f gold=%.7f\n",
                                 tc.name, ord_pass, i, gx[i], gold.gr_xn[i]);
                    return 12;
                }
            }

            // 3. Check partials exactness (hc_lr + optional 4 inj rows) & sentinel outside
            const float* pt = part_buf.cptr<float>();
            const int n_eval = tc.fused_inj ? (tc.hc_lr + 4) : tc.hc_lr;
            for (int r = 0; r < tc.rows; ++r) {
                for (int ks = 0; ks < 4; ++ks) {
                    const size_t base = (size_t(r) * 4u + size_t(ks)) * size_t(n_pad);
                    for (int m = 0; m < n_pad; ++m) {
                        if (m < n_eval) {
                            float diff = std::fabs(pt[base + size_t(m)] - gold.partials[base + size_t(m)]);
                            // Quantization rounding boundary on ~1e-7 rms delta can shift a single q by +/-1;
                            // verify tight relative accuracy & strict 0-ULP order invariance below!
                            float tol = std::fmax(5e-3f, 2e-3f * std::fabs(gold.partials[base + size_t(m)]));
                            if (tc.all_zero_row0 && r == 0 && pt[base + size_t(m)] != 0.0f) {
                                std::fprintf(stderr, "FAIL [%s]: zero row produced non-zero partial=%.7f at ks=%d m=%d\n",
                                             tc.name, pt[base + size_t(m)], ks, m);
                                return 13;
                            }
                            if (diff > tol) {
                                std::fprintf(stderr, "FAIL [%s pass=%d]: partial mismatch r=%d ks=%d m=%d got=%.6f gold=%.6f\n",
                                             tc.name, ord_pass, r, ks, m, pt[base + size_t(m)], gold.partials[base + size_t(m)]);
                                return 14;
                            }
                        } else {
                            if (pt[base + size_t(m)] != kSentinel) {
                                std::fprintf(stderr, "FAIL [%s]: OOB partial write at r=%d ks=%d m=%d (n_eval=%d) val=%.4f\n",
                                             tc.name, r, ks, m, n_eval, pt[base + size_t(m)]);
                                return 15;
                            }
                        }
                    }
                }
            }

            if (ord_pass == 0) {
                part_first.assign(pt, pt + p_elems);
                grxn_first.assign(gx, gx + r_elems);
            } else {
                // SubG0First vs SubG0Last MUST be bit-exact 0-ULP!
                if (std::memcmp(part_first.data(), pt, p_elems * sizeof(float)) != 0 ||
                    std::memcmp(grxn_first.data(), gx, r_elems * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL [%s]: CROSS_CTA_ORDER_NON_DETERMINISM (SubG0First != SubG0Last)!\n", tc.name);
                    return 16;
                }
            }
        }
    }
    std::printf("R2_FUSED_PD_OK range=%d..%d\n", beg, end);
    return 0;
}

// =============================================================================
// Mode 2: R3 End-to-End 2-Launch vs 3-Launch Dispatch + Output Exactness CCT
// =============================================================================

struct R3Case {
    const char* name;
    int rows;
    int hc_lr;
    bool do_moe;
    bool write_prev;
    bool u4_dn;
    bool smooth_dn; // Independent axis from u4_dn (Algorithm G de-aliased!)
    bool u4_up;
    bool fused_inj;
    bool pass_gr_lo;
    bool pass_ro_inj_when_off;
    int extra_pad;
    int exp_mode0_n; // expected total launches for mode=0
    int exp_mode1_n;
    int exp_mode2_n;
    uint64_t seed;
};

static int run_r3_suite(int env_mode, int beg = 0, int end = 13, bool run_guards = true) {
    const R3Case cases[] = {
        {"d01_r2_hcffn_wp_u8u8_256",           2, 256, false, true,  false, false, false, true,  true,  false, 0,  3, 2, 2, 201},
        {"d02_r2_hcffn_wp_u4sm_u4_256",        2, 256, false, true,  true,  true,  true,  true,  false, false, 0,  3, 2, 2, 202},
        {"d03_r2_hcffn_ro_u8u4_128",           2, 128, false, false, false, false, true,  false, true,  true,  0,  3, 2, 2, 203},
        {"d04_r3_hcffn_wp_u8u8_256",           3, 256, false, true,  false, false, false, true,  true,  false, 0,  3, 3, 2, 204},
        {"d05_r4_hcffn_wp_u8u8_256",           4, 256, false, true,  false, false, false, true,  true,  false, 0,  3, 3, 2, 205},
        {"d06_r4_hcffn_wp_u4sm_u4_256",        4, 256, false, true,  true,  true,  true,  true,  false, false, 0,  3, 3, 2, 206},
        {"d07_r4_hcffn_ro_u4sm_u8_128",        4, 128, false, false, true,  true,  false, true,  true,  false, 0,  3, 3, 2, 207},
        {"d08_r5_hcffn_wp_must_3k",            5, 256, false, true,  false, false, false, true,  true,  false, 0,  3, 3, 3, 208},
        {"d09_r8_hcffn_wp_must_3k",            8, 256, false, true,  false, false, false, true,  false, false, 0,  3, 3, 3, 209},
        {"d10_r2_domoe_must_3k",               2, 256, true,  false, false, false, false, true,  true,  false, 0,  3, 3, 3, 210},
        {"d11_r4_domoe_must_3k",               4, 256, true,  false, true,  true,  true,  true,  false, false, 0,  3, 3, 3, 211},
        {"d12_r2_hcffn_wp_u4_nosmooth_pad384", 2, 256, false, true,  true,  false, true,  true,  true,  false, 64, 3, 2, 2, 212},
        {"d13_r4_hcffn_ro_u8_ign_smooth_pad",  4, 128, false, false, false, true,  false, false, false, true,  64, 3, 3, 2, 213},
    };
    const int n_cases = int(sizeof(cases) / sizeof(cases[0]));
    if (beg < 0) beg = 0;
    if (end > n_cases) end = n_cases;

    for (int ci = beg; ci < end; ++ci) {
        const auto& tc = cases[ci];
        Rng rng(tc.seed);
        const int n_out = tc.fused_inj ? (tc.hc_lr + 4) : tc.hc_lr;
        auto wd = make_packed_weight(8192, n_out, tc.u4_dn, tc.smooth_dn, 0.9f, tc.seed * 11 + 1, tc.extra_pad);
        auto wu = make_packed_weight(tc.hc_lr, 8192, tc.u4_up, false, 1.1f, tc.seed * 11 + 2);

        const size_t r_elems = size_t(tc.rows) * 4u * 2048u;
        const size_t b_elems = size_t(tc.rows) * 2048u;
        std::vector<float> r_init(r_elems), b_out(b_elems), prev_inj(size_t(tc.rows) * 4u), w_norm(4u * 2048u);
        for (size_t i = 0; i < r_elems; ++i) r_init[i] = rng.next_f(-2.0f, 2.0f);
        for (size_t i = 0; i < b_elems; ++i) b_out[i] = rng.next_f(-1.2f, 1.2f);
        for (size_t i = 0; i < prev_inj.size(); ++i) prev_inj[i] = rng.next_f(-2.5f, 2.5f);
        for (size_t i = 0; i < w_norm.size(); ++i) w_norm[i] = rng.next_f(0.5f, 1.5f);

        // MoE combine buffers when do_moe=true
        std::vector<float> m_fo(b_elems, 0.25f), m_sg(size_t(tc.rows), 0.5f);
        std::vector<float> m_d(size_t(tc.rows) * 2u * 2048u, 0.1f), m_w(size_t(tc.rows) * 2u, 0.5f);
        ImmaGrFusedMoeCombine mc{m_fo.data(), m_sg.data(), m_d.data(), m_w.data(), prev_inj.data(), 2};

        GuardedBuf rio_buf, grxn_buf, grlo_buf, out_inj_buf, out_mixed_buf, scratch_buf, bout_buf;
        rio_buf.alloc(r_elems * sizeof(float), false);
        grxn_buf.alloc(r_elems * sizeof(float), false);
        grlo_buf.alloc(size_t(tc.rows) * size_t(tc.hc_lr) * sizeof(float), false);
        out_inj_buf.alloc(size_t(tc.rows) * 4u * sizeof(float), false);
        out_mixed_buf.alloc(b_elems * sizeof(float), false);
        bout_buf.alloc(b_elems * sizeof(float), false);
        const size_t part_b = imma_align16(size_t(tc.rows) * 4u * size_t(wd.desc.n_out_padded) * sizeof(float));
        const size_t work_bytes = 256u * 1024u;
        scratch_buf.alloc(work_bytes, false);

        std::memcpy(rio_buf.ptr<float>(), r_init.data(), r_elems * sizeof(float));
        std::memcpy(bout_buf.ptr<float>(), b_out.data(), b_elems * sizeof(float));
        std::memset(grxn_buf.ptr<float>(), 0, r_elems * sizeof(float));
        std::memset(grlo_buf.ptr<float>(), 0, size_t(tc.rows) * size_t(tc.hc_lr) * sizeof(float));
        std::memset(out_inj_buf.ptr<float>(), 0, size_t(tc.rows) * 4u * sizeof(float));
        std::memset(out_mixed_buf.ptr<float>(), 0, b_elems * sizeof(float));
        // Fill fast_seg canary beyond part_b to assert 0-touch in 2-launch mode!
        std::memset(scratch_buf.ptr<uint8_t>(), 0xA5, work_bytes);

        const bool rio_strict_ro = (!tc.write_prev && !tc.do_moe);
        if (rio_strict_ro) rio_buf.set_prot(PROT_READ);
        if (!tc.fused_inj && tc.pass_ro_inj_when_off) out_inj_buf.set_prot(PROT_READ);

        g_launches.clear();
        // When rio_strict_ro, keep r_io hardware PROT_READ across ALL launches (never restore RW!).
        g_active_rio_buf = rio_strict_ro ? nullptr : &rio_buf;
        g_active_grxn_buf = &grxn_buf;
        g_subg0_first = true;
        g_prot_read_subg_gt0 = true;
        g_warp_sched = FiberRuntime::WarpSched::Reverse;

        float* inj_arg = tc.fused_inj ? out_inj_buf.ptr<float>()
                                      : (tc.pass_ro_inj_when_off ? out_inj_buf.ptr<float>() : nullptr);

        int dummy_stream = 1;
        bool ok = imma_gr_64cta_fused_norm_down_and_up_gate_mean(
            wd.desc, wu.desc,
            rio_buf.ptr<float>(),
            tc.write_prev ? bout_buf.cptr<float>() : nullptr,
            tc.write_prev ? prev_inj.data() : nullptr,
            w_norm.data(),
            grxn_buf.ptr<float>(),
            tc.pass_gr_lo ? grlo_buf.ptr<float>() : nullptr,
            inj_arg,
            out_mixed_buf.ptr<float>(),
            tc.hc_lr, 2048, 4, tc.rows, 1e-6f,
            tc.write_prev, tc.fused_inj,
            tc.do_moe ? &mc : nullptr,
            scratch_buf.ptr<uint8_t>(), work_bytes, &dummy_stream);
        g_active_rio_buf = nullptr;
        g_active_grxn_buf = nullptr;

        if (!ok) {
            std::fprintf(stderr, "FAIL [%s mode=%d]: launcher returned false unexpectedly!\n", tc.name, env_mode);
            return 21;
        }
        const int exp_n = (env_mode == 0) ? tc.exp_mode0_n : (env_mode == 1 ? tc.exp_mode1_n : tc.exp_mode2_n);
        if (int(g_launches.size()) != exp_n) {
            std::fprintf(stderr, "FAIL [%s mode=%d]: expected %d launches, got %zu (",
                         tc.name, env_mode, exp_n, g_launches.size());
            for (const auto& l : g_launches) std::fprintf(stderr, "%s ", l.name.c_str());
            std::fprintf(stderr, ")\n");
            return 22;
        }
        // Verify exact kernel identities, grid dims, and 2-launch fast_seg 0-touch canary
        if (exp_n == 2) {
            if (g_launches[0].name != "imma_gr_fused_prep_down_64cta_rN_kernel" ||
                g_launches[0].gx != unsigned(tc.hc_lr >> 4) || g_launches[0].gy != 4u ||
                g_launches[1].name != "imma_gr_finish_up_0shfl_128cta_rN_kernel" ||
                g_launches[1].gx != 128u) {
                std::fprintf(stderr, "FAIL [%s mode=%d]: wrong 2-launch sequence: %s(%u,%u) -> %s(%u)\n",
                             tc.name, env_mode,
                             g_launches[0].name.c_str(), g_launches[0].gx, g_launches[0].gy,
                             g_launches[1].name.c_str(), g_launches[1].gx);
                return 23;
            }
            const uint8_t* sb_ro = scratch_buf.cptr<uint8_t>();
            for (size_t off = part_b; off < work_bytes; ++off) {
                if (sb_ro[off] != 0xA5u) {
                    std::fprintf(stderr, "FAIL [%s mode=%d]: 2-launch touched fast_seg scratch at byte %zu (got 0x%02x)\n",
                                 tc.name, env_mode, off, unsigned(sb_ro[off]));
                    return 230;
                }
            }
        } else {
            if (g_launches[0].name != "imma_gr_prep_norm_quant_kernel" ||
                g_launches[1].name != "imma_gr_down_prequant_64cta_rN_kernel" ||
                g_launches[2].name != "imma_gr_finish_up_0shfl_128cta_rN_kernel") {
                std::fprintf(stderr, "FAIL [%s mode=%d]: wrong 3-launch sequence: %s -> %s -> %s\n",
                             tc.name, env_mode,
                             g_launches[0].name.c_str(), g_launches[1].name.c_str(), g_launches[2].name.c_str());
                return 24;
            }
        }

        // For DO_MOE=false, verify ALL 5 end-to-end outputs against independent golden!
        if (!tc.do_moe) {
            auto gold = run_golden_gr(wd, wu, r_init, b_out, prev_inj, w_norm,
                                      tc.hc_lr, tc.rows, 1e-6f, tc.write_prev, tc.fused_inj);
            // 1. r_io: MUST be bit-exact <= 1 ULP! Catches both missing UPDATE_R and double-add race!
            const float* got_r = rio_buf.cptr<float>();
            for (size_t i = 0; i < r_elems; ++i) {
                if (ulp_diff(got_r[i], gold.r_io[i]) > 1) {
                    std::fprintf(stderr, "FAIL [%s mode=%d]: r_io mismatch at %zu: got=%.7f gold=%.7f init=%.7f\n",
                                 tc.name, env_mode, i, got_r[i], gold.r_io[i], r_init[i]);
                    return 25;
                }
            }
            // 2. gr_xn: MUST match golden within <= 2e-6 relative!
            const float* got_xn = grxn_buf.cptr<float>();
            for (size_t i = 0; i < r_elems; ++i) {
                float tol = std::fmax(2e-6f, 2e-6f * std::fabs(gold.gr_xn[i]));
                if (std::fabs(got_xn[i] - gold.gr_xn[i]) > tol) {
                    std::fprintf(stderr, "FAIL [%s mode=%d]: gr_xn mismatch at %zu: got=%.7f gold=%.7f\n",
                                 tc.name, env_mode, i, got_xn[i], gold.gr_xn[i]);
                    return 255;
                }
            }
            // 3. out_inj
            if (tc.fused_inj) {
                const float* got_inj = out_inj_buf.cptr<float>();
                for (size_t i = 0; i < size_t(tc.rows) * 4u; ++i) {
                    float tol = std::fmax(5e-3f, 2e-3f * std::fabs(gold.out_inj[i]));
                    if (std::fabs(got_inj[i] - gold.out_inj[i]) > tol) {
                        std::fprintf(stderr, "FAIL [%s mode=%d]: out_inj mismatch at %zu: got=%.6f gold=%.6f\n",
                                     tc.name, env_mode, i, got_inj[i], gold.out_inj[i]);
                        return 26;
                    }
                }
            }
            // 4. gr_lo
            if (tc.pass_gr_lo) {
                const float* got_lo = grlo_buf.cptr<float>();
                for (size_t i = 0; i < size_t(tc.rows) * size_t(tc.hc_lr); ++i) {
                    float tol = std::fmax(5e-3f, 2e-3f * std::fabs(gold.gr_lo[i]));
                    if (std::fabs(got_lo[i] - gold.gr_lo[i]) > tol) {
                        std::fprintf(stderr, "FAIL [%s mode=%d]: gr_lo mismatch at %zu: got=%.6f gold=%.6f\n",
                                     tc.name, env_mode, i, got_lo[i], gold.gr_lo[i]);
                        return 27;
                    }
                }
            }
            // 5. out_mixed
            const float* got_mix = out_mixed_buf.cptr<float>();
            for (size_t i = 0; i < b_elems; ++i) {
                float tol = std::fmax(1e-2f, 5e-3f * std::fabs(gold.out_mixed[i]));
                if (std::fabs(got_mix[i] - gold.out_mixed[i]) > tol) {
                    std::fprintf(stderr, "FAIL [%s mode=%d]: out_mixed mismatch at %zu: got=%.6f gold=%.6f\n",
                                 tc.name, env_mode, i, got_mix[i], gold.out_mixed[i]);
                    return 28;
                }
            }
            // Emit exact bit-level hashes so Python verifies 0-ULP cross-mode invariance on r_io (and observes gr_xn/out_mixed!)
            const uint64_t h_r = fnv1a_floats(got_r, r_elems);
            const uint64_t h_xn = fnv1a_floats(got_xn, r_elems);
            const uint64_t h_lo = tc.pass_gr_lo ? fnv1a_floats(grlo_buf.cptr<float>(), size_t(tc.rows) * size_t(tc.hc_lr)) : 0ull;
            const uint64_t h_inj = tc.fused_inj ? fnv1a_floats(out_inj_buf.cptr<float>(), size_t(tc.rows) * 4u) : 0ull;
            const uint64_t h_mix = fnv1a_floats(got_mix, b_elems);
            std::printf("HASH %s rio=%016llx grxn=%016llx grlo=%016llx inj=%016llx mix=%016llx\n",
                        tc.name, (unsigned long long)h_r, (unsigned long long)h_xn,
                        (unsigned long long)h_lo, (unsigned long long)h_inj, (unsigned long long)h_mix);
        } else {
            // DO_MOE=true fallback sanity: finite outputs & r_io updated by MoE combine
            const float* got_r = rio_buf.cptr<float>();
            const float* got_mix = out_mixed_buf.cptr<float>();
            bool any_r_changed = false;
            for (size_t i = 0; i < r_elems; ++i) {
                if (!std::isfinite(got_r[i])) return 29;
                if (got_r[i] != r_init[i]) any_r_changed = true;
            }
            for (size_t i = 0; i < b_elems; ++i) {
                if (!std::isfinite(got_mix[i])) return 30;
            }
            if (!any_r_changed) {
                std::fprintf(stderr, "FAIL [%s mode=%d]: DO_MOE=true left r_io unchanged!\n", tc.name, env_mode);
                return 30;
            }
        }
    }

    // Fail-closed guard checks (rows=1, unaligned gr_lo, prev_inj==out_inj, block_out==out_mixed)
    if (run_guards) {
        auto wd = make_packed_weight(8192, 260, false, false, 1.0f, 999);
        auto wu = make_packed_weight(256, 8192, false, false, 1.0f, 998);
        alignas(16) float dummy[4 * 4 * 2048]{};
        alignas(16) uint8_t sb[256 * 1024]{};
        int st = 1;
        auto chk_reject = [&](const char* tag, int rows, float* gr_lo, float* prev_inj, float* out_inj,
                              float* blk_out, float* out_mix, size_t wb) -> bool {
            g_launches.clear();
            bool r = imma_gr_64cta_fused_norm_down_and_up_gate_mean(
                wd.desc, wu.desc, dummy, blk_out, prev_inj, dummy, dummy, gr_lo, out_inj, out_mix,
                256, 2048, 4, rows, 1e-6f, true, true, nullptr, sb, wb, &st);
            if (r || !g_launches.empty()) {
                std::fprintf(stderr, "FAIL [guard_%s]: expected reject + 0 launches, got ok=%d launches=%zu\n",
                             tag, int(r), g_launches.size());
                return false;
            }
            return true;
        };
        if (!chk_reject("rows1", 1, nullptr, dummy, dummy + 16, dummy, dummy + 32, sizeof(sb))) return 31;
        if (!chk_reject("rows9", 9, nullptr, dummy, dummy + 16, dummy, dummy + 32, sizeof(sb))) return 32;
        if (!chk_reject("unaligned_grlo", 2, dummy + 1, dummy, dummy + 16, dummy, dummy + 32, sizeof(sb))) return 33;
        if (!chk_reject("alias_inj", 2, nullptr, dummy, dummy, dummy, dummy + 32, sizeof(sb))) return 34;
        if (!chk_reject("alias_bout_mix", 2, nullptr, dummy, dummy + 16, dummy, dummy, sizeof(sb))) return 35;
        if (!chk_reject("tiny_scratch", 2, nullptr, dummy, dummy + 16, dummy, dummy + 32, 16)) return 36;
    }
    std::printf("R3_E2E_OK mode=%d range=%d..%d\n", env_mode, beg, end);
    return 0;
}

int main(int argc, char** argv) {
    std::string mode = (argc >= 2) ? argv[1] : "r2";
    int beg = (argc >= 4) ? std::atoi(argv[2]) : 0;
    int end = (argc >= 4) ? std::atoi(argv[3]) : 999;
    if (mode == "r2") return run_r2_suite(beg, end);
    if (mode == "r3") {
        int em = imma_musa_gr_fuse_prep_down_mode();
        return run_r3_suite(em, beg, end, beg == 0);
    }
    return 99;
}
"""


def build_live_harness_binary(repack_src: str, tag: str) -> pathlib.Path:
    """Extract real Wave X10-C1 kernels & launcher from `repack_src` and compile 256-fiber binary."""
    # Use MUSA host view (__MUSA_BUILD__=1, __MUSA_ARCH__=undef) since imma_repack.hip is wrapped in #if defined(__MUSA_BUILD__)
    clean_src = preprocess_view(repack_src, MUSA_HOST_MACROS)

    env_fn = extract_definition(clean_src, FN_ENV_MODE)
    k_fused = extract_definition(clean_src, K_FUSED_PD)
    k_fu = extract_definition(clean_src, K_FINISH_UP)
    k_dn64 = extract_definition(clean_src, K_DOWN_64)
    k_prep = extract_definition(clean_src, K_PREP)
    launcher = extract_definition(clean_src, FN_LAUNCHER_64)

    missing = [nm for nm, val in (
        (FN_ENV_MODE, env_fn), (K_FUSED_PD, k_fused), (K_FINISH_UP, k_fu),
        (K_DOWN_64, k_dn64), (K_PREP, k_prep), (FN_LAUNCHER_64, launcher),
    ) if val is None]
    if missing:
        raise AssertionError(f"Missing required Wave X10-C1 symbol(s) in imma_repack.hip: {missing}")

    assert env_fn and k_fused and k_fu and k_dn64 and k_prep and launcher

    # Instrument K_FUSED_PD with byte-granular Guarded SMEM!
    k_fused_inst, n_tparams = instrument_fused_pd_kernel(k_fused)
    # Strip any residual non-MUSA __host__/__device__ qualifiers if present
    _ = n_tparams

    # For k_prep (legacy 3-launch fallback), provide minimal CPU __shfl_xor_sync emulation
    # ONLY for k_prep (k_fused and k_fu are statically audited to have ZERO __shfl*!)
    shfl_shim = r"""
template <typename T>
inline T _cpu_shfl_xor_sync_for_legacy_prep(unsigned, T v, int mask) {
    static T buf[256];
    const int tid = int(threadIdx.x);
    buf[tid] = v;
    __syncthreads();
    T res = buf[tid ^ mask];
    __syncthreads();
    return res;
}
inline float imma_block_max_256_shfl(float v, float* sw) {
    const int tid = int(threadIdx.x);
    v = fmaxf(v, _cpu_shfl_xor_sync_for_legacy_prep(0xffffffffu, v, 16));
    v = fmaxf(v, _cpu_shfl_xor_sync_for_legacy_prep(0xffffffffu, v, 8));
    v = fmaxf(v, _cpu_shfl_xor_sync_for_legacy_prep(0xffffffffu, v, 4));
    v = fmaxf(v, _cpu_shfl_xor_sync_for_legacy_prep(0xffffffffu, v, 2));
    v = fmaxf(v, _cpu_shfl_xor_sync_for_legacy_prep(0xffffffffu, v, 1));
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    return fmaxf(fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3])),
                 fmaxf(fmaxf(sw[4], sw[5]), fmaxf(sw[6], sw[7])));
}
inline uint32_t imma_block_sum_u_256_shfl(uint32_t v, uint32_t* sw) {
    const int tid = int(threadIdx.x);
    v += _cpu_shfl_xor_sync_for_legacy_prep(0xffffffffu, v, 16);
    v += _cpu_shfl_xor_sync_for_legacy_prep(0xffffffffu, v, 8);
    v += _cpu_shfl_xor_sync_for_legacy_prep(0xffffffffu, v, 4);
    v += _cpu_shfl_xor_sync_for_legacy_prep(0xffffffffu, v, 2);
    v += _cpu_shfl_xor_sync_for_legacy_prep(0xffffffffu, v, 1);
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    return ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
}
"""
    k_prep_cpu = k_prep.replace("__shfl_xor_sync", "_cpu_shfl_xor_sync_for_legacy_prep")
    launcher_cpu = rewrite_launcher_calls(launcher)

    extracted = "\n\n".join([
        shfl_shim,
        env_fn,
        k_prep_cpu,
        k_dn64,
        k_fused_inst,
        k_fu,
        launcher_cpu,
    ])
    targs = "<RR, UU, WP, false>" if n_tparams >= 4 else "<RR, UU, WP>"
    full_cpp = (
        CPP_FIBER_PRELUDE
        + HARNESS_MAIN_CPP
        .replace("@EXTRACTED_KERNELS_AND_LAUNCHER@", extracted)
        .replace("@FUSED_PD_TARGS@", targs)
    )
    return compile_cpp(full_cpp, f"x10c1_harness_{tag}")


def run_r2_r4_live(repack_src: str, tag: str, parallel: bool = True) -> List[Tuple[str, str]]:
    try:
        b = build_live_harness_binary(repack_src, tag)
    except AssertionError as exc:
        return [("R2_BUILD_FAIL", str(exc)[:600])]
    if not parallel:
        r = run_bin(b, ["r2"])
        if r.returncode != 0 or "R2_FUSED_PD_OK" not in r.stdout:
            return [("R2_FUSED_PD_FAIL", f"rc={r.returncode} out={r.stdout.strip()} err={r.stderr.strip()[:500]}")]
        return []
    shards = [(0, 4), (4, 8), (8, 12), (12, 16)]
    errs: List[Tuple[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(shards)) as ex:
        futs = {ex.submit(run_bin, b, ["r2", str(lo), str(hi)]): (lo, hi) for lo, hi in shards}
        for fut in concurrent.futures.as_completed(futs):
            lo, hi = futs[fut]
            r = fut.result()
            if r.returncode != 0 or "R2_FUSED_PD_OK" not in r.stdout:
                errs.append((f"R2_SHARD_{lo}_{hi}_FAIL", f"rc={r.returncode} out={r.stdout.strip()} err={r.stderr.strip()[:500]}"))
    return errs


def _parse_r3_hashes(stdout: str) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    for line in stdout.splitlines():
        if line.startswith("HASH "):
            parts = line.split()
            cname = parts[1]
            kv = dict(p.split("=", 1) for p in parts[2:] if "=" in p)
            out[cname] = kv
    return out


def run_r3_e2e_live(
    repack_src: str, tag: str, parallel: bool = True, fail_fast: bool = False
) -> List[Tuple[str, str]]:
    try:
        b = build_live_harness_binary(repack_src, tag)
    except AssertionError as exc:
        return [("R3_BUILD_FAIL", str(exc)[:600])]
    errs: List[Tuple[str, str]] = []
    mode_hashes: Dict[int, Dict[str, Dict[str, str]]] = {0: {}, 1: {}, 2: {}}
    if not parallel:
        order = (2, 1, 0) if fail_fast else (0, 1, 2)
        for em in order:
            r = run_bin(b, ["r3"], env={"HERD_MUSA_GR_FUSE_PREP_DOWN": str(em)})
            if r.returncode != 0 or f"R3_E2E_OK mode={em}" not in r.stdout:
                errs.append((f"R3_E2E_MODE{em}_FAIL", f"rc={r.returncode} out={r.stdout.strip()} err={r.stderr.strip()[:500]}"))
                if fail_fast:
                    return errs
            else:
                mode_hashes[em].update(_parse_r3_hashes(r.stdout))
    else:
        jobs = [(em, lo, hi) for em in (0, 1, 2) for (lo, hi) in ((0, 7), (7, 13))]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as ex:
            futs = {
                ex.submit(run_bin, b, ["r3", str(lo), str(hi)], {"HERD_MUSA_GR_FUSE_PREP_DOWN": str(em)}): (em, lo, hi)
                for em, lo, hi in jobs
            }
            for fut in concurrent.futures.as_completed(futs):
                em, lo, hi = futs[fut]
                r = fut.result()
                if r.returncode != 0 or f"R3_E2E_OK mode={em}" not in r.stdout:
                    errs.append((f"R3_E2E_MODE{em}_{lo}_{hi}_FAIL", f"rc={r.returncode} out={r.stdout.strip()} err={r.stderr.strip()[:500]}"))
                else:
                    mode_hashes[em].update(_parse_r3_hashes(r.stdout))

    # Cross-mode bit-exact 0-ULP invariance check on r_io (mode=0 3-launch vs mode=1/2 2-launch!)
    if not errs and mode_hashes[0]:
        for em in (1, 2):
            for cname, h0 in mode_hashes[0].items():
                hm = mode_hashes[em].get(cname)
                if hm is None:
                    errs.append((f"R3_HASH_MISSING_M{em}", f"Missing hash for {cname} in mode={em}"))
                elif hm.get("rio") != h0.get("rio"):
                    errs.append((
                        f"R3_RIO_0ULP_DRIFT_M{em}",
                        f"[{cname}] mode={em} r_io hash {hm.get('rio')} != mode=0 3-launch hash {h0.get('rio')}",
                    ))
    return errs


# =============================================================================
# Section 7: Unittest Suite (R1..R5 + 16 Surgical Single-Fault Mutants)
# =============================================================================

class TestWaveX10c1HcFfn2Kernel(unittest.TestCase):
    repack_src: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.repack_src = REPACK_SRC_PATH.read_text(encoding="utf-8")

    def _assert_no_errs(self, errs: List[Tuple[str, str]], label: str) -> None:
        if errs:
            msg = "\n".join(f"  - [{k}] {v}" for k, v in errs)
            self.fail(f"{label} failed with {len(errs)} violation(s):\n{msg}")

    def test_r1_static_smem_0shfl_sfu_and_env_fail_closed(self) -> None:
        """{R1}: Static 3-view audit, g++ sizeof SMEM limits, legacy preserved, subprocess env matrix."""
        errs = audit_r1_static_and_smem(self.repack_src, tag="live")
        self._assert_no_errs(errs, "R1_STATIC_SMEM_0SHFL_SFU_AND_ENV_FAIL_CLOSED")

    def test_r2_r4_fused_prep_down_64cta_256t_exact_and_no_waw_race(self) -> None:
        """{R1, R2, R4}: 16 Algorithm G 256-fiber Guarded SMEM witnesses + PROT_READ + SubG0First race trap."""
        errs = run_r2_r4_live(self.repack_src, tag="live")
        self._assert_no_errs(errs, "R2_R4_FUSED_PREP_DOWN_64CTA_256T")

    def test_r3_r4_end2end_2launch_dispatch_and_fallback_cct(self) -> None:
        """{R1, R2, R3, R4}: 39-run (13 CCT rows x 3 env modes) + 6 fail-closed guards end-to-end 256-fiber."""
        errs = run_r3_e2e_live(self.repack_src, tag="live")
        self._assert_no_errs(errs, "R3_END2END_2LAUNCH_DISPATCH_AND_FALLBACK_CCT")

    def test_r5_adversarial_single_fault_mutants(self) -> None:
        """{R1, R2, R3, R4, R5}: 0-FP clean reference baseline + 20/20 surgical single-fault mutants killed."""
        base_src = build_reference_clean_repack_src(self.repack_src)

        # Sanity: clean baseline MUST achieve 0 false positives across R1, R2/R4, and R3 (run concurrently)!
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            f_r1 = ex.submit(audit_r1_static_and_smem, base_src, "ref_clean")
            f_r2 = ex.submit(run_r2_r4_live, base_src, "ref_clean", True)
            f_r3 = ex.submit(run_r3_e2e_live, base_src, "ref_clean", True, False)
            self._assert_no_errs(f_r1.result(), "Clean baseline R1")
            self._assert_no_errs(f_r2.result(), "Clean baseline R2/R4")
            self._assert_no_errs(f_r3.result(), "Clean baseline R3")

        def mutate_in_fn(src: str, fname: str, pat: str, repl: str, mname: str) -> str:
            sp = extract_function_span(src, fname)
            self.assertIsNotNone(sp, f"[{mname}] function `{fname}` not found")
            assert sp is not None
            new_fn, n = re.subn(pat, repl, sp[2], count=1, flags=re.DOTALL)
            self.assertEqual(n, 1, f"[{mname}] pattern did not match once in `{fname}`: {pat!r}")
            return src[: sp[0]] + new_fn + src[sp[1] :]

        # Table-driven 16 surgical single-fault mutants: (name, fn_name, pattern, replacement, checker)
        # checker in {"r1", "r2", "r3"}
        mutants: List[Tuple[str, str, str, str, str]] = [
            # M01: Cross-CTA r_io in-place write in Launch 1 (sub_g==0 mutates r_io -> sub_g>0 double-adds!)
            (
                "M01_cross_cta_rio_inplace_war_race",
                K_FUSED_PD,
                r"f1 = \{fmaf\(b1\.x, gw, r1\.x\), fmaf\(b1\.y, gw, r1\.y\), fmaf\(b1\.z, gw, r1\.z\), fmaf\(b1\.w, gw, r1\.w\)\};",
                "f1 = {fmaf(b1.x, gw, r1.x), fmaf(b1.y, gw, r1.y), fmaf(b1.z, gw, r1.z), fmaf(b1.w, gw, r1.w)};\n"
                "            if (sub_g == 0) { reinterpret_cast<float4*>(r_io + stream_off)[tid] = f0; reinterpret_cast<float4*>(r_io + stream_off)[256 + tid] = f1; }",
                "r2",
            ),
            # M02: sub_g > 0 writes gr_xn -> trapped by hardware PROT_READ SIGSEGV!
            (
                "M02_subg_gt0_writes_gr_xn_waw",
                K_FUSED_PD,
                r"if\s*\(\s*sub_g\s*==\s*0\s*\)\s*reinterpret_cast<float4\*>\(gr_xn \+ stream_off\)\[tid\]\s*=\s*f0;",
                "reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = f0;",
                "r2",
            ),
            # M03: Launch 2 omits UPDATE_R when write_prev=true -> r_io left stale!
            (
                "M03_missing_update_r_in_launch2",
                FN_LAUNCHER_64,
                r"imma_gr_finish_up_0shfl_128cta_rN_kernel<R,\s*false,\s*true>",
                "imma_gr_finish_up_0shfl_128cta_rN_kernel<R, false, false>",
                "r3",
            ),
            # M04: Delete barrier in 0-shfl RMS tree sum -> Guarded SMEM RAW/WAR race!
            (
                "M04_missing_rms_tree_barrier",
                K_FUSED_PD,
                r"if\s*\(\s*tid\s*<\s*128\s*\)\s*aux\.red_f\[tid\]\s*=\s*v;\s*__syncthreads\(\);",
                "if (tid < 128) aux.red_f[tid] = v;",
                "r2",
            ),
            # M05: Delete barrier in 0-shfl amax tree max -> Guarded SMEM RAW/WAR race!
            (
                "M05_missing_amax_tree_barrier",
                K_FUSED_PD,
                r"if\s*\(\s*tid\s*>=\s*128\s*\)\s*aux\.red_f\[tid - 128\]\s*=\s*fmaxf\(aux\.red_f\[tid - 128\],\s*v\);\s*__syncthreads\(\);",
                "if (tid >= 128) aux.red_f[tid - 128] = fmaxf(aux.red_f[tid - 128], v);",
                "r2",
            ),
            # M06: Delete barrier in 0-shfl xsu tree sum -> Guarded SMEM RAW/WAR race!
            (
                "M06_missing_xsu_tree_barrier",
                K_FUSED_PD,
                r"if\s*\(\s*tid\s*<\s*128\s*\)\s*aux\.red_u\[tid\]\s*=\s*v;\s*__syncthreads\(\);",
                "if (tid < 128) aux.red_u[tid] = v;",
                "r2",
            ),
            # M07: Inject forbidden __shfl_xor_sync into fused_prep_down
            (
                "M07_inject_shfl_xor",
                K_FUSED_PD,
                r"const int k4 = tid & 3;",
                "const int k4 = tid & 3; (void)__shfl_xor_sync(0xffffffffu, k4, 1);",
                "r1",
            ),
            # M08: Replace MUSA sigmoidf_fast with raw expf
            (
                "M08_raw_expf_in_musa",
                K_FUSED_PD,
                r"herd::musa_math::sigmoidf_fast\(([^)]+)\)",
                r"(1.0f / (1.0f + expf(-(\1))))",
                "r1",
            ),
            # M09: Inject local stack array risking LMEM spill
            (
                "M09_local_stack_array_lmem",
                K_FUSED_PD,
                r"const int k4 = tid & 3;",
                "const int k4 = tid & 3; float tmp_spill[8]; tmp_spill[k4] = 0.0f; (void)tmp_spill;",
                "r1",
            ),
            # M10: Bloat R=2 SMEM beyond 2656 B
            (
                "M10_smem_exceeds_budget_r2",
                K_FUSED_PD,
                r"__shared__\s+float\s+s_sc\[R\];",
                "__shared__ float s_sc[R]; __shared__ float s_bloat[256];",
                "r1",
            ),
            # M11: Env invalid value returns 0 instead of std::abort()
            (
                "M11_env_invalid_no_abort",
                FN_ENV_MODE,
                r"std::abort\s*\(\s*\)\s*;",
                "return 0;",
                "r1",
            ),
            # M12: Launcher forgets `!do_moe` guard and routes DO_MOE=true into 2-launch
            (
                "M12_route_do_moe_into_2launch",
                FN_LAUNCHER_64,
                r"const\s+bool\s+use_2launch\s*=\s*!do_moe\s*&&",
                "const bool use_2launch =",
                "r3",
            ),
            # M13: Launcher forgets `rows <= 4` and routes rows=5 into 2-launch
            (
                "M13_route_rows5_into_2launch",
                FN_LAUNCHER_64,
                r"fuse_pd_mode\s*>=\s*2\s*&&\s*rows\s*<=\s*4",
                "fuse_pd_mode >= 2 && rows <= 5",
                "r3",
            ),
            # M14: mode==1 erroneously routes rows=4 into 2-launch (should be rows==2 only)
            (
                "M14_mode1_routes_rows4",
                FN_LAUNCHER_64,
                r"fuse_pd_mode\s*==\s*1\s*&&\s*rows\s*==\s*2",
                "fuse_pd_mode == 1 && rows <= 4",
                "r3",
            ),
            # M15: Classic quantization bug `xsc = 1.0f / qinv` on all-zero row (`amax == 0`) -> 0 * Inf = NaN!
            (
                "M15_zero_row_xsc_rcp_qinv_nan",
                K_FUSED_PD,
                r"const float xsc = \(amax > 0\.0f\) \? \(amax \* \(1\.0f / 127\.0f\)\) : 0\.0f;",
                "const float xsc = 1.0f / ((amax > 0.0f) ? (127.0f / amax) : 0.0f);",
                "r2",
            ),
            # M16: out_inj piggyback drops `sub_g < 4` guard -> OOB write into partials!
            (
                "M16_inj_missing_subg_lt4",
                K_FUSED_PD,
                r"else\s+if\s*\(\s*tid\s*==\s*16\s*&&\s*inj_row_base\s*>\s*0\s*&&\s*sub_g\s*<\s*4\s*\)",
                "else if (tid == 16 && inj_row_base > 0 && sub_g < 5)",
                "r2",
            ),
            # M17: write_prev=false erroneously passes UPDATE_R=true in Launch 2 -> hardware PROT_READ SIGSEGV!
            (
                "M17_write_prev_false_mutates_rio_in_launch2",
                FN_LAUNCHER_64,
                r"imma_gr_finish_up_0shfl_128cta_rN_kernel<R,\s*true,\s*false><<<128u,\s*256,\s*0,\s*s>>>\(([^;]+)\);",
                r"imma_gr_finish_up_0shfl_128cta_rN_kernel<R, true, true><<<128u, 256, 0, s>>>(\1, r_io, r_io, r_io);",
                "r3",
            ),
            # M18: Launcher drops `w_down.is_u4 &&` on SmoothQuant -> U8 with smooth_off!=0 corrupted!
            (
                "M18_u8_applies_smooth_off",
                FN_LAUNCHER_64,
                r"const auto\* wd_sm = \(w_down\.is_u4 && w_down\.smooth_off != 0u\)",
                "const auto* wd_sm = (w_down.smooth_off != 0u)",
                "r3",
            ),
            # M19: U4 unbiased compensation copy-pastes U8 shift (`xsu_r << 7` instead of `xsu_r << 3`)!
            (
                "M19_u4_unbias_shift_bug",
                K_FUSED_PD,
                r"sd = int32_t\(dot_u - \(ws_u << 7\) - \(xsu_r << 3\) \+ \(2048u << 10\)\);",
                "sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 7) + (2048u << 10));",
                "r2",
            ),
            # M20: Off-by-one in 0-shfl RMS tree reduction drops last lane (d=2047) -> killed by p15 impulse!
            (
                "M20_rms_tree_off_by_one_drops_d2047",
                K_FUSED_PD,
                r"for \(int j = 1; j < 16; \+\+j\) acc \+= aux\.red_f\[tid \* 16 \+ j\];",
                "for (int j = 1; j < 15; ++j) acc += aux.red_f[tid * 16 + j];",
                "r2",
            ),
        ]

        def _eval_mutant(spec: Tuple[str, str, str, str, str]) -> Tuple[str, bool]:
            mname, fn_nm, pat, repl, chk = spec
            msrc = mutate_in_fn(base_src, fn_nm, pat, repl, mname)
            if chk == "r1":
                merrs = audit_r1_static_and_smem(msrc, tag=mname)
            elif chk == "r2":
                merrs = run_r2_r4_live(msrc, tag=mname, parallel=False)
            else:
                merrs = run_r3_e2e_live(msrc, tag=mname, parallel=False, fail_fast=True)
            return mname, bool(merrs)

        survived: List[str] = []
        workers = min(10, os.cpu_count() or 4)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for mname, killed in ex.map(_eval_mutant, mutants):
                if not killed:
                    survived.append(mname)

        self.assertEqual(
            survived,
            [],
            f"Adversarial mutant(s) SURVIVED Wave X10-C1 test suite: {survived}",
        )


if __name__ == "__main__":
    unittest.main()
