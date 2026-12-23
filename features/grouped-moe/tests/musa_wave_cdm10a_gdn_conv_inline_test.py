#!/usr/bin/env python3
"""Adversarial CCT + live 256-lane ucontext CTA + MMU-trapped + single-fault mutant suite for Wave CDM-10A-2.

Targets `features/grouped-moe/src/imma_repack.hip`:
  - Two-pass streaming Strategy 1A inline 2048 FP32->Compact-U8 quantization inside
    `imma_mixed2_u4u8_inline_gdn_conv_r2_kernel` (eliminating 30x 2-CTA `fast_quant_compact_u8_kernel`).
  - Strict fail-closed `HERD_MUSA_GDN_INLINE_R2` env toggle (default ON "1", "0" fallback, abort on invalid),
    coexisting cleanly with `HERD_MUSA_GDN_PREQUANT_R2` (preserving Wave CDM-9E contract).
"""

from __future__ import annotations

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

INLINE_KERNEL = "imma_mixed2_u4u8_inline_gdn_conv_r2_kernel"
INLINE_WRAPPER = "imma_mixed2_u4u8_inline_gdn_conv_r2"
PREQUANT_KERNEL = "imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel"
PXSUM_KERNEL = "imma_mixed2_u4u8_prequant_gdn_conv_pxsum_r2_kernel"
SMEMRED_KERNEL = "imma_mixed2_u4u8_prequant_gdn_conv_smemred_r2_kernel"
PMAX_INLINE_KERNEL = "imma_mixed2_u4u8_pmax_inline_gdn_conv_r2_kernel"
PREQUANT_WRAPPER = "imma_mixed2_u4u8_prequant_gdn_conv_r2"
DISPATCH_FN = "imma_mixed2_gdn_conv_gates_r2"
PREQ_SWITCH_FN = "imma_musa_gdn_prequant_r2_enabled"
PXSUM_SMEMRED_SWITCH_FN = "imma_musa_gdn_pxsum_smem_reduce_r2_enabled"
PMAX_INLINE_SWITCH_FN = "imma_musa_gdn_inline_pmax_r2_enabled"
FAST_QUANT_KERNEL = "fast_quant_compact_u8_kernel"

INLINE_ENV = "HERD_MUSA_GDN_INLINE_R2"
PREQ_ENV = "HERD_MUSA_GDN_PREQUANT_R2"
PXSUM_SMEMRED_ENV = "HERD_MUSA_GDN_PXSUM_SMEM_REDUCE_R2"
PMAX_INLINE_ENV = "HERD_MUSA_GDN_INLINE_PMAX_R2"

ORDERED_REQS = (
    "R1_ENV_DISPATCH",
    "R2_SMEM_STRATEGY1A",
    "R3_CTA256_0ULP_RACE",
    "R4_MUTANTS",
)

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_cdm10a_gdn_inline_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Source Extraction & Generic Instrumentation Helpers
# ---------------------------------------------------------------------------

def strip_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL)
    code = re.sub(r"//[^\n]*", "", code)
    return code


def extract_definition(text: str, name: str, required: bool = True) -> str | None:
    """Extract a complete C++/CUDA function or kernel definition (including template header)."""
    ret_tok = (
        r"(?:__device__|__global__|__forceinline__|__launch_bounds__\s*\([^)]*\)|"
        r"static|inline|bool|void|float|float4|size_t|uint32_t|int)"
    )
    pat = re.compile(
        rf"(?m)^(?:template\s*<[^\n]+>\s*\n)?(?:{ret_tok}\s+)+\b{re.escape(name)}\b\s*\("
    )
    pos = 0
    while True:
        m = pat.search(text, pos)
        if m is None:
            if required:
                raise AssertionError(f"Missing definition in {SRC.name}: {name}")
            return None
        # Walk balanced parentheses of parameter list.
        i = m.end() - 1
        paren = 0
        while i < len(text):
            ch = text[i]
            if ch == "(":
                paren += 1
            elif ch == ")":
                paren -= 1
                if paren == 0:
                    i += 1
                    break
            i += 1
        # Skip trailing qualifiers (noexcept, const, whitespace) to find '{' vs ';'.
        m_tail = re.match(r"[\s\w()]*(\{|;)", text[i:])
        if m_tail is None or m_tail.group(1) == ";":
            pos = i + 1
            continue
        brace_open = i + m_tail.start(1)
        depth = 1
        end_idx = brace_open + 1
        while end_idx < len(text) and depth > 0:
            ch = text[end_idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            end_idx += 1
        if depth != 0:
            raise AssertionError(f"Unclosed definition brace for: {name}")
        return text[m.start():end_idx]


def find_inline_env_provider(text: str) -> tuple[str, str]:
    """Locate either a dedicated helper function or an in-function static bool for HERD_MUSA_GDN_INLINE_R2.

    Returns (kind, snippet) where kind in {"func", "decl"}.
    """
    # 1. Check for a dedicated static inline bool helper containing getenv("HERD_MUSA_GDN_INLINE_R2").
    pat_fn = re.compile(
        r"(?m)^static\s+(?:inline\s+)?bool\s+([A-Za-z_]\w*)\s*\(\s*\)\s*(?:noexcept\s*)?\{"
    )
    for m in pat_fn.finditer(text):
        depth = 1
        i = m.end()
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        body = text[m.start():i]
        if f'"{INLINE_ENV}"' in body and "getenv" in body:
            return ("func", body)

    # 2. Fallback: static const bool inside dispatcher or wrapper.
    for fn_name in (DISPATCH_FN, INLINE_WRAPPER):
        fn_src = extract_definition(text, fn_name, required=False)
        if not fn_src:
            continue
        m = re.search(
            r"static\s+(?:const\s+)?bool\s+[A-Za-z_]\w*\s*=\s*\[\]\s*\([^)]*\)[^{]*\{",
            fn_src,
        )
        while m is not None:
            depth = 1
            i = m.end()
            while i < len(fn_src) and depth > 0:
                if fn_src[i] == "{":
                    depth += 1
                elif fn_src[i] == "}":
                    depth -= 1
                i += 1
            semi = fn_src.find(";", i)
            if semi < 0:
                break
            decl = fn_src[m.start():semi + 1]
            if f'"{INLINE_ENV}"' in decl and "getenv" in decl:
                return ("decl", decl)
            m = re.search(
                r"static\s+(?:const\s+)?bool\s+[A-Za-z_]\w*\s*=\s*\[\]\s*\([^)]*\)[^{]*\{",
                fn_src[semi + 1:],
            )
    raise AssertionError(
        f"Missing fail-closed {INLINE_ENV} switch helper or static bool initializer in {SRC.name}"
    )


def extract_shared_decls_raw(kernel_src: str) -> list[str]:
    """Return every raw `__shared__ ...;` declaration (without leading `__shared__`) in kernel_src."""
    clean = strip_comments(kernel_src)
    decls: list[str] = []
    pos = 0
    for m in re.finditer(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+", clean):
        if m.start() < pos:
            continue
        i = m.end()
        brace = 0
        while i < len(clean):
            ch = clean[i]
            if ch == "{":
                brace += 1
            elif ch == "}":
                brace -= 1
            elif ch == ";" and brace == 0:
                decls.append(clean[m.end():i + 1].strip())
                pos = i + 1
                break
            i += 1
    if not decls:
        raise AssertionError("No __shared__ declarations found in target kernel")
    return decls


def rewrite_launches_to_mock(host_src: str) -> str:
    """Rewrite CUDA `kernel<<<grid, block, ...>>>(...)` calls into mock launch records."""
    out: list[str] = []
    i = 0
    pat = re.compile(r"\b([A-Za-z_]\w*)(?:\s*<([^>]+)>)?\s*<<<")
    while i < len(host_src):
        m = pat.search(host_src, i)
        if not m:
            out.append(host_src[i:])
            break
        out.append(host_src[i:m.start()])
        kname = m.group(1)
        targs = (m.group(2) or "").strip()
        j = m.end()
        paren = 0
        chev = -1
        while j < len(host_src) - 2:
            c = host_src[j]
            if c == "(":
                paren += 1
            elif c == ")":
                paren -= 1
            elif paren == 0 and host_src[j:j + 3] == ">>>":
                chev = j
                break
            j += 1
        if chev < 0:
            raise AssertionError(f"Unclosed <<< launch for {kname}")
        cfg = host_src[m.end():chev]
        parts: list[str] = []
        cur: list[str] = []
        dp = 0
        for c in cfg:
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
        rest = host_src[chev + 3:].lstrip()
        ws = len(host_src[chev + 3:]) - len(rest)
        if not rest.startswith("("):
            raise AssertionError(f"Expected '(' after >>> for {kname}")
        targs_esc = targs.replace('"', '\\"')
        out.append(
            f'(record_launch_meta("{kname}", "{targs_esc}", dim3({grid_expr}), unsigned({blk_expr})), &mock_{kname})('
        )
        i = chev + 3 + ws + 1
    return "".join(out)


def parse_simple_field(decl: str) -> tuple[str, str, list[str]]:
    """Parse `<type> <name>[D1][D2];` into (type, name, dims)."""
    d = decl.strip().rstrip(";").strip()
    d = re.sub(r"^alignas\s*\([^)]*\)\s*", "", d)
    m = re.match(r"^(unsigned\s+int|uint32_t|int32_t|float|int)\s+([A-Za-z_]\w*)((?:\s*\[[^\]]+\])*)$", d)
    if not m:
        raise AssertionError(f"Unsupported __shared__ field declaration in CTA instrumenter: {decl!r}")
    ty = m.group(1)
    name = m.group(2)
    dims = re.findall(r"\[([^\]]+)\]", m.group(3))
    return ty, name, [x.strip() for x in dims]


def instrument_shared_for_tracked_cta(src_blob: str) -> str:
    """Instrument EVERY `__shared__` declaration in extracted kernels with TrackedArena proxies.

    - A `__shared__ union { A; B; } u;` aliases A and B onto the SAME TrackedArena (base slot 0),
      so missing WAR/WAW barriers across union members fail immediately under adversarial warp order.
    - Independent `__shared__` declarations get distinct TrackedArena instances.
    - `__shared__ struct { ... } s;` places members at disjoint offsets in one TrackedArena.
    - Static assertions on `sizeof(sm)` etc. are stripped from the instrumented CTA build
      (exact `sizeof` is verified independently in R2 against the untouched declarations).
    """
    s = strip_comments(src_blob)
    s = re.sub(r"(?m)^\s*#pragma\s+unroll[^\n]*\n", "", s)
    s = re.sub(r"static_assert\s*\([^;]*sizeof[^;]*\)\s*;", "", s)

    # Template-ize block reduce helper pointer parameters so TrackedPtr<T> binds seamlessly.
    s = re.sub(
        r"__device__\s+__forceinline__\s+float\s+imma_block_max_256_shfl\s*\(\s*float\s+v\s*,\s*float\s*\*\s*sw\s*\)",
        "template <typename SwPtr>\n__device__ __forceinline__ float imma_block_max_256_shfl(float v, SwPtr sw)",
        s,
    )
    s = re.sub(
        r"__device__\s+__forceinline__\s+uint32_t\s+imma_block_sum_u_256_shfl\s*\(\s*uint32_t\s+v\s*,\s*uint32_t\s*\*\s*sw\s*\)",
        "template <typename SwPtr>\n__device__ __forceinline__ uint32_t imma_block_sum_u_256_shfl(uint32_t v, SwPtr sw)",
        s,
    )
    s = re.sub(
        r"__device__\s+__forceinline__\s+uint32_t\s+imma_tree32_sum_u\s*\(\s*const\s+uint32_t\s*\*\s*p\s*\)",
        "template <typename SwPtr>\n__device__ __forceinline__ uint32_t imma_tree32_sum_u(SwPtr p)",
        s,
    )
    s = re.sub(
        r"__device__\s+__forceinline__\s+void\s+imma_reduce4_u32_smem\s*\(\s*unsigned\s+int&\s*v\s*,\s*uint32_t\s*\*\s*s256\s*\)",
        "template <typename SwPtr>\n__device__ __forceinline__ void imma_reduce4_u32_smem(unsigned int& v, SwPtr s256)",
        s,
    )
    s = re.sub(
        r"__device__\s+__forceinline__\s+void\s+imma_reduce4_u32_pair_smem\s*\(\s*unsigned\s+int&\s*a\s*,\s*unsigned\s+int&\s*b\s*,\s*uint32_t\s*\*\s*s512\s*\)",
        "template <typename SwPtr>\n__device__ __forceinline__ void imma_reduce4_u32_pair_smem(unsigned int& a, unsigned int& b, SwPtr s512)",
        s,
    )

    arena_id = 0
    out: list[str] = []
    pos = 0
    for m in re.finditer(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+", s):
        if m.start() < pos:
            continue
        out.append(s[pos:m.start()])
        i = m.end()
        brace = 0
        while i < len(s):
            ch = s[i]
            if ch == "{":
                brace += 1
            elif ch == "}":
                brace -= 1
            elif ch == ";" and brace == 0:
                raw_decl = s[m.end():i + 1].strip()
                pos = i + 1
                break
            i += 1
        else:
            raise AssertionError("Unterminated __shared__ declaration")

        arena_id += 1
        m_comp = re.match(r"^(union|struct)\s*(?:[A-Za-z_]\w*\s*)?\{(.*)\}\s*([A-Za-z_]\w*)\s*;$", raw_decl, flags=re.DOTALL)
        if m_comp:
            kind, body, var_name = m_comp.group(1), m_comp.group(2), m_comp.group(3)
            fields = [f.strip() for f in body.split(";") if f.strip()]
            parsed = [parse_simple_field(f + ";") for f in fields]
            st_name = f"_TrackedProxy_{arena_id}"
            members: list[str] = []
            inits: list[str] = []
            off_exprs: list[str] = ["0"]
            size_exprs: list[str] = []
            cur_off = "0"
            for ty, fname, dims in parsed:
                if len(dims) == 0:
                    members.append(f"TrackedScalar<{ty}> {fname};")
                    inits.append(f"{fname}(ar, size_t({cur_off}))")
                    f_slots = "1"
                elif len(dims) == 1:
                    members.append(f"TrackedArray1D<{ty}> {fname};")
                    inits.append(f"{fname}(ar, size_t({cur_off}), size_t({dims[0]}))")
                    f_slots = f"({dims[0]})"
                elif len(dims) == 2:
                    members.append(f"TrackedArray2D<{ty}> {fname};")
                    inits.append(f"{fname}(ar, size_t({cur_off}), size_t({dims[0]}), size_t({dims[1]}))")
                    f_slots = f"(({dims[0]}) * ({dims[1]}))"
                else:
                    raise AssertionError(f"Unsupported >2D __shared__ member: {fname}{dims}")
                size_exprs.append(f"size_t({f_slots})")
                if kind == "struct":
                    cur_off = f"({cur_off} + {f_slots})"
                    off_exprs.append(cur_off)
            if kind == "union":
                total_expr = "std::max({" + ", ".join(size_exprs) + "})"
            else:
                total_expr = f"size_t({cur_off})"
            code = (
                f"struct {st_name} {{\n"
                + "\n".join("  " + ml for ml in members)
                + f"\n  explicit {st_name}(TrackedArena* ar) : "
                + ", ".join(inits)
                + " {}\n};\n"
                + f"{st_name} {var_name}(cta->arena({arena_id}, {total_expr}));\n"
            )
            out.append(code)
        else:
            ty, fname, dims = parse_simple_field(raw_decl)
            if len(dims) == 0:
                code = f"TrackedScalar<{ty}> {fname}(cta->arena({arena_id}, 1u), 0u);\n"
            elif len(dims) == 1:
                code = f"TrackedArray1D<{ty}> {fname}(cta->arena({arena_id}, size_t({dims[0]})), 0u, size_t({dims[0]}));\n"
            elif len(dims) == 2:
                code = (
                    f"TrackedArray2D<{ty}> {fname}(cta->arena({arena_id}, size_t({dims[0]}) * size_t({dims[1]})), "
                    f"0u, size_t({dims[0]}), size_t({dims[1]}));\n"
                )
            else:
                raise AssertionError(f"Unsupported >2D __shared__ array: {raw_decl}")
            out.append(code)
    out.append(s[pos:])
    return "".join(out)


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
            "-Wno-unused-parameter",
            "-Wno-unused-function",
            "-Werror=return-type",
            str(cpp_path),
            "-o",
            str(tmp_exe),
        ],
        text=True,
        capture_output=True,
    )
    if res.returncode != 0:
        raise AssertionError(f"g++ compile failed for {tag} ({cpp_path}):\n{res.stderr}")
    tmp_exe.replace(exe)
    return exe


def mutate_once(text: str, pattern: str, repl: str, desc: str) -> str:
    out, cnt = re.subn(pattern, repl, text, count=1, flags=re.MULTILINE | re.DOTALL)
    if cnt != 1:
        raise AssertionError(f"Mutant anchor '{desc}' matched {cnt} times (expected 1)")
    return out


# ---------------------------------------------------------------------------
# C++ Harnesses: Env Probe, Host Dispatcher, Live 256-lane ucontext CTA + MMU
# ---------------------------------------------------------------------------

COMMON_PRELUDE_CPP = r"""
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__ __restrict

static inline float my_fmaxf(float a, float b) { return std::fmax(a, b); }
#define fmaxf my_fmaxf
using std::expf;
using std::fabsf;
using std::fmaf;
using std::logf;
using std::max;
using std::min;

static inline float __fmul_rn(float a, float b) { volatile float r = a * b; return r; }
#define __expf(x) (std::exp(x))
static inline int __float2int_rn(float x) { return int(std::nearbyint(x)); }
static inline int __popc(unsigned int x) { return __builtin_popcount(x); }

struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) uint2 { uint32_t x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
static inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }
static inline uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return {a, b, c, d}; }

using __half = uint16_t;
static inline float __half2float(__half h) {
    const uint32_t s = (uint32_t(h) & 0x8000u) << 16;
    const uint32_t e = (uint32_t(h) >> 10) & 0x1fu;
    const uint32_t m = uint32_t(h) & 0x3ffu;
    uint32_t u = 0u;
    if (e == 0u) {
        if (m == 0u) u = s;
        else {
            float v = float(m) * (1.0f / 16777216.0f);
            return (s != 0u) ? -v : v;
        }
    } else if (e == 31u) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}
static inline __half __low2half(uint32_t x) { return uint16_t(x & 0xFFFFu); }
struct block_q8_1 { uint32_t ds; int8_t qs[32]; };

struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int ax = 1, unsigned int ay = 1, unsigned int az = 1) : x(ax), y(ay), z(az) {}
};
using cudaStream_t = void*;
"""


def build_dispatch_harness_cpp(src_text: str, hdr_text: str, mutant: str | None = None) -> str:
    """Build standalone host-dispatcher binary using real extracted `imma_mixed2_gdn_conv_gates_r2`."""
    work_src = src_text
    if mutant == "M7_drop_16b_align_guard":
        # Strip the 16B alignment check guarding inline kernel launch.
        disp_only = extract_definition(work_src, DISPATCH_FN)
        wrap_only = extract_definition(work_src, INLINE_WRAPPER, required=False) or ""
        align_expr = r"(?:reinterpret_cast<\s*uintptr_t\s*>\s*\(\s*x\s*\)|uintptr_t\s*\(\s*x\s*\)|\(\s*uintptr_t\s*\)\s*x)"
        align_pat = rf"\(\s*{align_expr}\s*&\s*(?:15u?|0x[fF]u?)\s*\)\s*==\s*0u?"
        if re.search(align_pat, disp_only):
            mut_disp, n_sub = re.subn(align_pat, "true", disp_only)
            assert n_sub >= 1, "M7_disp_align matched 0 times"
            work_src = work_src.replace(disp_only, mut_disp, 1)
        elif re.search(align_pat, wrap_only):
            mut_wrap = mutate_once(wrap_only, align_pat, "true", "M7_wrap_align")
            work_src = work_src.replace(wrap_only, mut_wrap, 1)
        else:
            raise AssertionError("M7 anchor missing: no 16B alignment check on `x` in dispatcher or inline wrapper")

    preq_sw = extract_definition(work_src, PREQ_SWITCH_FN)
    pxsum_smemred_sw = extract_definition(work_src, PXSUM_SMEMRED_SWITCH_FN)
    pmax_inline_sw = extract_definition(work_src, PMAX_INLINE_SWITCH_FN)
    preq_wrap = rewrite_launches_to_mock(extract_definition(work_src, PREQUANT_WRAPPER))
    disp_fn = rewrite_launches_to_mock(extract_definition(work_src, DISPATCH_FN))

    inline_sw_kind, inline_sw_code = find_inline_env_provider(work_src)
    extra_defs = ""
    if inline_sw_kind == "func":
        extra_defs += inline_sw_code + "\n"
    inline_wrap_raw = extract_definition(work_src, INLINE_WRAPPER, required=False)
    if inline_wrap_raw:
        extra_defs += rewrite_launches_to_mock(inline_wrap_raw) + "\n"

    # Extract ImmaCompactX and ImmaGrMatDesc structs verbatim from header.
    m_cx = re.search(r"struct\s+ImmaCompactX\s*\{[^}]+\};", hdr_text)
    m_gr = re.search(r"struct\s+ImmaGrMatDesc\s*\{[^}]+\};", hdr_text)
    assert m_cx and m_gr, "Failed to extract structs from imma_repack.hpp"

    # The extracted dispatcher keeps its production __MUSA_BUILD__ claim branch.
    # Parser stubs below keep that opt-in branch disabled in this legacy matrix.
    harness = "#define __MUSA_BUILD__ 1\n" + COMMON_PRELUDE_CPP + "\n" + m_cx.group(0) + "\n" + m_gr.group(0) + r"""
struct LaunchEvent {
    std::string k;
    std::string t;
    dim3 g;
    unsigned blk;
    unsigned snaps;
    uintptr_t x_addr;
};
static std::vector<LaunchEvent> g_events;
static std::string g_cur_k, g_cur_t;
static dim3 g_cur_g;
static unsigned g_cur_blk = 0;
static bool g_mock_scratch_ok = true;
static bool g_mock_serp_ok = true;
static uint32_t g_dummy_u32[4] = {0};
static float g_dummy_sc[4] = {0};
static uint32_t g_dummy_su[4] = {0};

static void record_launch_meta(const char* k, const char* t, dim3 g, unsigned blk) {
    g_cur_k = k; g_cur_t = t; g_cur_g = g; g_cur_blk = blk;
}

static inline int imma_musa_gdn_inline_0shfl_mode() noexcept { return 0; }

static constexpr int cudaSuccess = 0;
static inline int cudaGetDevice(int* dev) {
    if (dev) *dev = 0;
    return cudaSuccess;
}
static const float* g_last_pmax_x_ptr[8] = {};
static int g_last_pmax_rows[8] = {};
static int g_last_pmax_n[8] = {};
static void* g_last_pmax_stream[8] = {};
alignas(64) static float g_dummy_partial_amax[256] = {};
static float* imma_gr_pmax_buf(int dev, cudaStream_t) {
    return (dev >= 0 && dev < 8) ? g_dummy_partial_amax : nullptr;
}

static void mock_imma_mixed2_u4u8_inline_gdn_conv_192_0shfl_r2_kernel(
    const float* x,
    const void*, size_t, size_t, int, int, float,
    const void*, size_t, size_t, int, float,
    float*, const float*, float*, float*, const float*, const float*,
    float*, float*, int, int, float*, size_t, unsigned snaps) {
    g_events.push_back({g_cur_k, g_cur_t, g_cur_g, g_cur_blk, snaps, reinterpret_cast<uintptr_t>(x)});
}

static void mock_imma_mixed2_u4u8_inline_gdn_conv_r2_kernel(
    const float* x,
    const void*, size_t, size_t, int, int, float,
    const void*, size_t, size_t, int, float,
    float*, const float*, float*, float*, const float*, const float*,
    float*, float*, int, int, float*, size_t, unsigned snaps) {
    g_events.push_back({g_cur_k, g_cur_t, g_cur_g, g_cur_blk, snaps, reinterpret_cast<uintptr_t>(x)});
}

static void mock_imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel(
    const uint32_t*, const float*, const uint32_t*,
    const void*, size_t, size_t, int, int, float,
    const void*, size_t, size_t, int, float,
    float*, const float*, float*, float*, const float*, const float*,
    float*, float*, int, int, float*, size_t, unsigned snaps) {
    g_events.push_back({g_cur_k, g_cur_t, g_cur_g, g_cur_blk, snaps, 0u});
}

static void mock_imma_mixed2_u4u8_prequant_gdn_conv_pxsum_r2_kernel(
    const uint32_t*, const float*, const uint32_t*,
    const void*, size_t, size_t, int, int, float,
    const void*, size_t, size_t, int, float,
    float*, const float*, float*, float*, const float*, const float*,
    float*, float*, int, int, float*, size_t, unsigned snaps) {
    g_events.push_back({g_cur_k, g_cur_t, g_cur_g, g_cur_blk, snaps, 0u});
}

static void mock_imma_mixed2_u4u8_prequant_gdn_conv_smemred_r2_kernel(
    const uint32_t*, const float*, const uint32_t*,
    const void*, size_t, size_t, int, int, float,
    const void*, size_t, size_t, int, float,
    float*, const float*, float*, float*, const float*, const float*,
    float*, float*, int, int, float*, size_t, unsigned snaps) {
    g_events.push_back({g_cur_k, g_cur_t, g_cur_g, g_cur_blk, snaps, 0u});
}

static void mock_imma_mixed2_u4u8_pmax_inline_gdn_conv_r2_kernel(
    const float* x, const float*,
    const void*, size_t, size_t, int, int, float,
    const void*, size_t, size_t, int, float,
    float*, const float*, float*, float*, const float*, const float*,
    float*, float*, int, int, float*, size_t, unsigned snaps) {
    g_events.push_back({g_cur_k, g_cur_t, g_cur_g, g_cur_blk, snaps, reinterpret_cast<uintptr_t>(x)});
}

static void mock_imma_mixed2_gdn_conv_gates_r2_kernel(
    const float* x,
    const void*, size_t, size_t, int, float,
    const void*, size_t, size_t, int, int, float,
    float*, const float*, float*, float*, const float*, const float*,
    float*, float*, int, int, float*, size_t, unsigned snaps) {
    g_events.push_back({g_cur_k, g_cur_t, g_cur_g, g_cur_blk, snaps, reinterpret_cast<uintptr_t>(x)});
}

static bool imma_quant_compact_u8_gdn_scratch(const float* x, int n_in, int rows, void*, ImmaCompactX* cx) {
    g_events.push_back({"imma_quant_compact_u8_gdn_scratch", "", dim3(unsigned(rows), 1, 1), 256u, 0u, reinterpret_cast<uintptr_t>(x)});
    if (!g_mock_scratch_ok) return false;
    cx->x_u32 = g_dummy_u32; cx->x_scales = g_dummy_sc; cx->x_sums = g_dummy_su;
    cx->n_in = n_in; cx->rows = rows;
    return true;
}

static bool imma_launch_gdn_mixed2_conv_gates_serp_r2(
    const ImmaGrMatDesc&, const ImmaGrMatDesc&, int nb_wqkv,
    const float* x, float*, const float*, float*, float*,
    const float*, const float*, float*, float*, int, int,
    float*, size_t, unsigned snaps, cudaStream_t) {
    g_events.push_back({"serp_r2", "", dim3(unsigned(nb_wqkv), 1, 1), 256u, snaps, reinterpret_cast<uintptr_t>(x)});
    return g_mock_serp_ok;
}
""" + "\n" + preq_sw + "\n" + pxsum_smemred_sw + "\n" + pmax_inline_sw + "\n" + extra_defs + "\n" + preq_wrap + "\n" + disp_fn + r"""
int main(int argc, char** argv) {
    // args: x_align scratch_ok serp_ok snaps snap_past_nonnull n_in ba_np mode_flag
    // mode_flag: 0=normal(stream!=null), 1=default_stream(stream==null), 2=null_x, 3=wqkv_not_u4
    if (argc < 9) return 2;
    const size_t x_align = size_t(std::atoi(argv[1]));
    g_mock_scratch_ok = (std::atoi(argv[2]) != 0);
    g_mock_serp_ok = (std::atoi(argv[3]) != 0);
    const unsigned snaps = unsigned(std::atoi(argv[4]));
    const bool has_snap = (std::atoi(argv[5]) != 0);
    const int n_in = std::atoi(argv[6]);
    const int ba_np = std::atoi(argv[7]);
    const int mode_flag = std::atoi(argv[8]);

    alignas(64) uint8_t xbuf[256] = {};
    const float* x_ptr = (mode_flag == 2) ? nullptr : reinterpret_cast<const float*>(xbuf + x_align);
    uint8_t dummy_w[64] = {};
    float dummy_f[16] = {};
    int dummy_st = 1;

    ImmaGrMatDesc wqkv{};
    wqkv.base = dummy_w; wqkv.n_in = n_in; wqkv.n_out = 12288; wqkv.n_out_padded = 12288;
    wqkv.is_u4 = (mode_flag != 3); wqkv.out_scale = 1.0f;
    ImmaGrMatDesc ba{};
    ba.base = dummy_w; ba.n_in = n_in; ba.n_out = 64; ba.n_out_padded = ba_np; ba.is_u4 = false; ba.out_scale = 1.0f;

    const bool ret = imma_mixed2_gdn_conv_gates_r2(
        wqkv, ba, x_ptr, dummy_f, dummy_f, dummy_f, dummy_f,
        dummy_f, dummy_f, dummy_f, dummy_f,
        /*k_heads=*/16, /*v_heads=*/32,
        has_snap ? dummy_f : nullptr, 96u, snaps,
        (mode_flag == 1) ? nullptr : static_cast<void*>(&dummy_st));

    std::printf("{\"ret\":%d,\"events\":[", ret ? 1 : 0);
    for (size_t i = 0; i < g_events.size(); ++i) {
        const auto& e = g_events[i];
        std::printf("%s{\"k\":\"%s\",\"g\":[%u,%u,%u],\"blk\":%u,\"snaps\":%u,\"align\":%u}",
                    i ? "," : "", e.k.c_str(), e.g.x, e.g.y, e.g.z, e.blk, e.snaps, unsigned(e.x_addr & 15u));
    }
    std::printf("]}\n");
    return 0;
}
"""
    return harness


CTA_SIM_CORE_CPP = COMMON_PRELUDE_CPP + r"""
// ---------------------------------------------------------------------------
// Live 256-lane ucontext CTA Simulator with Adversarial Out-of-Order Warp
// Scheduling, Exact SIMT Warp Shuffles, Epoch-Tracked SMEM Race Detector,
// and mmap/mprotect Hardware Memory Guard Pages.
// ---------------------------------------------------------------------------

struct LaneMask {
    uint64_t w[4] = {0, 0, 0, 0};
    void set(int tid) { w[tid >> 6] |= (uint64_t(1) << (tid & 63)); }
    void clear() { w[0] = w[1] = w[2] = w[3] = 0; }
    bool any_other(int tid) const {
        uint64_t b = uint64_t(1) << (tid & 63);
        int idx = tid >> 6;
        for (int i = 0; i < 4; ++i) {
            uint64_t v = (i == idx) ? (w[i] & ~b) : w[i];
            if (v) return true;
        }
        return false;
    }
};

struct TrackedArena {
    std::vector<uint32_t> data;
    std::vector<bool> init;
    std::vector<int> write_epoch;
    std::vector<int> write_tid;
    std::vector<int> read_epoch;
    std::vector<LaneMask> readers;

    explicit TrackedArena(size_t n_slots)
        : data(n_slots, 0xDEADBEEFu), init(n_slots, false),
          write_epoch(n_slots, -1), write_tid(n_slots, -1),
          read_epoch(n_slots, -1), readers(n_slots) {}

    void reset(size_t n_slots) {
        data.assign(n_slots, 0xDEADBEEFu);
        init.assign(n_slots, false);
        write_epoch.assign(n_slots, -1);
        write_tid.assign(n_slots, -1);
        read_epoch.assign(n_slots, -1);
        readers.assign(n_slots, LaneMask{});
    }

    uint32_t load_u32(size_t slot, int tid, int epoch) {
        if (slot >= data.size()) throw std::runtime_error("SMEM_OOB_READ");
        if (!init[slot]) throw std::runtime_error("SMEM_UNINIT_READ");
        if (write_epoch[slot] == epoch && write_tid[slot] != tid) {
            throw std::runtime_error("SMEM_RAW_RACE");
        }
        if (read_epoch[slot] != epoch) {
            read_epoch[slot] = epoch;
            readers[slot].clear();
        }
        readers[slot].set(tid);
        return data[slot];
    }

    void store_u32(size_t slot, uint32_t v, int tid, int epoch) {
        if (slot >= data.size()) throw std::runtime_error("SMEM_OOB_WRITE");
        if (write_epoch[slot] == epoch && write_tid[slot] != tid) {
            throw std::runtime_error("SMEM_WAW_RACE");
        }
        if (read_epoch[slot] == epoch && readers[slot].any_other(tid)) {
            throw std::runtime_error("SMEM_WAR_RACE");
        }
        data[slot] = v;
        init[slot] = true;
        write_epoch[slot] = epoch;
        write_tid[slot] = tid;
    }
};

struct CtaRuntime {
    static constexpr int kThreads = 256;
    static constexpr int kWarps = 8;
    static constexpr size_t kStackBytes = 64 * 1024;

    dim3 cur_blockIdx{0, 0, 0};
    dim3 cur_gridDim{1, 1, 1};
    dim3 cur_blockDim{256, 1, 1};

    int cur_tid = 0;
    int epoch = 0;
    std::function<void()> fn;
    std::string exc_msg;
    bool has_exc = false;

    ucontext_t sched_ctx{};
    ucontext_t lane_ctx[kThreads]{};
    std::vector<uint8_t> stacks;
    bool lane_done[kThreads]{};
    bool lane_at_bar[kThreads]{};
    bool lane_at_shfl[kThreads]{};
    uint32_t shfl_in[kWarps][32]{};
    uint32_t shfl_out[kWarps][32]{};
    int shfl_mask_lane[kWarps]{};

    std::unordered_map<int, std::unique_ptr<TrackedArena>> arenas;

    CtaRuntime() : stacks(size_t(kThreads) * kStackBytes) {}

    TrackedArena* arena(int id, size_t slots) {
        auto& p = arenas[id];
        if (!p) p = std::make_unique<TrackedArena>(slots);
        else if (p->data.size() < slots) p->reset(slots);
        return p.get();
    }

    void reset_arenas() { arenas.clear(); }

    static void trampoline(int tid);

    void yield_barrier() {
        lane_at_bar[cur_tid] = true;
        swapcontext(&lane_ctx[cur_tid], &sched_ctx);
    }

    uint32_t yield_shfl_xor(uint32_t val, int lane_mask) {
        const int w = cur_tid >> 5;
        const int l = cur_tid & 31;
        shfl_in[w][l] = val;
        shfl_mask_lane[w] = lane_mask;
        lane_at_shfl[cur_tid] = true;
        swapcontext(&lane_ctx[cur_tid], &sched_ctx);
        return shfl_out[w][l];
    }

    void run(dim3 bidx, dim3 gdim, std::function<void()> f) {
        cur_blockIdx = bidx;
        cur_gridDim = gdim;
        cur_blockDim = dim3(kThreads, 1, 1);
        fn = std::move(f);
        epoch = 0;
        has_exc = false;
        exc_msg.clear();
        reset_arenas();
        for (int t = 0; t < kThreads; ++t) {
            lane_done[t] = false;
            lane_at_bar[t] = false;
            lane_at_shfl[t] = false;
            getcontext(&lane_ctx[t]);
            lane_ctx[t].uc_stack.ss_sp = stacks.data() + size_t(t) * kStackBytes;
            lane_ctx[t].uc_stack.ss_size = kStackBytes;
            lane_ctx[t].uc_link = &sched_ctx;
            makecontext(&lane_ctx[t], reinterpret_cast<void(*)()>(trampoline), 1, t);
        }

        // Adversarial warp schedules rotating every barrier epoch to expose RAW/WAW/WAR immediately.
        static const int kSchedules[4][kWarps] = {
            {7, 6, 5, 4, 3, 2, 1, 0},
            {1, 3, 5, 7, 0, 2, 4, 6},
            {4, 5, 6, 7, 0, 1, 2, 3},
            {6, 2, 7, 3, 5, 1, 4, 0},
        };

        while (true) {
            const int* worder = kSchedules[epoch & 3];
            int done_cnt = 0;
            int bar_cnt = 0;
            for (int wi = 0; wi < kWarps; ++wi) {
                const int w = worder[wi];
                // Advance all 32 lanes of warp `w` in lockstep across warp shuffles until they hit CTA barrier or finish.
                while (true) {
                    int w_done = 0, w_bar = 0, w_shfl = 0;
                    for (int l = 0; l < 32; ++l) {
                        const int t = (w << 5) | l;
                        if (lane_done[t]) { ++w_done; continue; }
                        if (lane_at_bar[t]) { ++w_bar; continue; }
                        if (lane_at_shfl[t]) { ++w_shfl; continue; }
                        cur_tid = t;
                        swapcontext(&sched_ctx, &lane_ctx[t]);
                        if (has_exc) throw std::runtime_error(exc_msg);
                        if (lane_done[t]) ++w_done;
                        else if (lane_at_bar[t]) ++w_bar;
                        else if (lane_at_shfl[t]) ++w_shfl;
                    }
                    if (w_shfl > 0) {
                        // Complete SIMT warp shuffle exchange.
                        const int lm = shfl_mask_lane[w];
                        for (int l = 0; l < 32; ++l) {
                            shfl_out[w][l] = shfl_in[w][l ^ lm];
                            lane_at_shfl[(w << 5) | l] = false;
                        }
                        continue;
                    }
                    if (w_done + w_bar == 32) break;
                }
            }
            for (int t = 0; t < kThreads; ++t) {
                if (lane_done[t]) ++done_cnt;
                if (lane_at_bar[t]) ++bar_cnt;
            }
            if (done_cnt == kThreads) break;
            if (bar_cnt == kThreads) {
                for (int t = 0; t < kThreads; ++t) lane_at_bar[t] = false;
                ++epoch;
            } else {
                throw std::runtime_error("CTA_DIVERGENT_BARRIER_DEADLOCK");
            }
        }
    }
};

static CtaRuntime* cta = nullptr;

void CtaRuntime::trampoline(int tid) {
    try {
        cta->fn();
    } catch (const std::exception& ex) {
        cta->has_exc = true;
        cta->exc_msg = ex.what();
    }
    cta->lane_done[tid] = true;
}

struct ThreadIdxProxy {
    struct X { operator int() const { return cta->cur_tid; } operator unsigned() const { return unsigned(cta->cur_tid); } } x;
};
struct BlockIdxProxy {
    struct X { operator int() const { return int(cta->cur_blockIdx.x); } operator unsigned() const { return cta->cur_blockIdx.x; } } x;
    struct Y { operator int() const { return int(cta->cur_blockIdx.y); } operator unsigned() const { return cta->cur_blockIdx.y; } } y;
    struct Z { operator int() const { return int(cta->cur_blockIdx.z); } operator unsigned() const { return cta->cur_blockIdx.z; } } z;
};
static ThreadIdxProxy threadIdx;
static BlockIdxProxy blockIdx;

static inline void __syncthreads() { cta->yield_barrier(); }
static inline float __shfl_xor_sync(uint32_t, float v, int mask) {
    uint32_t u = 0; std::memcpy(&u, &v, 4);
    u = cta->yield_shfl_xor(u, mask);
    float r = 0; std::memcpy(&r, &u, 4);
    return r;
}
static inline uint32_t __shfl_xor_sync(uint32_t, uint32_t v, int mask) {
    return cta->yield_shfl_xor(v, mask);
}
static inline unsigned int __dp4a(uint32_t a, uint32_t b, unsigned int c) {
    for (int i = 0; i < 4; ++i) {
        c += ((a >> (i * 8)) & 0xFFu) * ((b >> (i * 8)) & 0xFFu);
    }
    return c;
}

template <typename T>
struct TrackedSlot {
    TrackedArena* ar;
    size_t slot;
    operator T() const {
        uint32_t u = ar->load_u32(slot, cta->cur_tid, cta->epoch);
        T v{}; std::memcpy(&v, &u, sizeof(T));
        return v;
    }
    TrackedSlot& operator=(T v) {
        uint32_t u = 0; std::memcpy(&u, &v, sizeof(T));
        ar->store_u32(slot, u, cta->cur_tid, cta->epoch);
        return *this;
    }
    TrackedSlot& operator=(const TrackedSlot& o) { return (*this = T(o)); }
    TrackedSlot& operator+=(T v) { return (*this = T(*this) + v); }
    friend T operator+(const TrackedSlot& a, const TrackedSlot& b) { return T(a) + T(b); }
    friend T operator+(const TrackedSlot& a, T b) { return T(a) + b; }
    friend T operator+(T a, const TrackedSlot& b) { return a + T(b); }
    friend T operator-(const TrackedSlot& a, const TrackedSlot& b) { return T(a) - T(b); }
    friend T operator-(const TrackedSlot& a, T b) { return T(a) - b; }
    friend T operator-(T a, const TrackedSlot& b) { return a - T(b); }
    friend T operator-(const TrackedSlot& a) { return -T(a); }
    friend T operator*(const TrackedSlot& a, const TrackedSlot& b) { return T(a) * T(b); }
    friend T operator*(const TrackedSlot& a, T b) { return T(a) * b; }
    friend T operator*(T a, const TrackedSlot& b) { return a * T(b); }
};

template <typename T>
struct TrackedPtr {
    TrackedArena* ar;
    size_t base;
    TrackedSlot<T> operator[](ptrdiff_t i) const { return {ar, base + size_t(i)}; }
    TrackedSlot<T> operator*() const { return {ar, base}; }
    TrackedPtr operator+(ptrdiff_t o) const { return {ar, base + size_t(o)}; }
};

template <typename T>
struct TrackedScalar {
    TrackedArena* ar;
    size_t slot;
    TrackedScalar(TrackedArena* a, size_t s) : ar(a), slot(s) {}
    operator T() const { return T(TrackedSlot<T>{ar, slot}); }
    TrackedScalar& operator=(T v) { TrackedSlot<T>{ar, slot} = v; return *this; }
};

template <typename T>
struct TrackedArray1D {
    TrackedArena* ar;
    size_t base;
    size_t len;
    TrackedArray1D(TrackedArena* a, size_t b, size_t n) : ar(a), base(b), len(n) {}
    TrackedSlot<T> operator[](ptrdiff_t i) const {
        if (i < 0 || size_t(i) >= len) throw std::runtime_error("SMEM_1D_OOB");
        return {ar, base + size_t(i)};
    }
    TrackedPtr<T> operator+(ptrdiff_t o) const { return {ar, base + size_t(o)}; }
    operator TrackedPtr<T>() const { return {ar, base}; }
};

template <typename T>
struct TrackedArray2D {
    TrackedArena* ar;
    size_t base;
    size_t rows, cols;
    TrackedArray2D(TrackedArena* a, size_t b, size_t r, size_t c) : ar(a), base(b), rows(r), cols(c) {}
    TrackedArray1D<T> operator[](ptrdiff_t r) const {
        if (r < 0 || size_t(r) >= rows) throw std::runtime_error("SMEM_2D_OOB");
        return TrackedArray1D<T>(ar, base + size_t(r) * cols, cols);
    }
};

// Hardware MMU-protected buffer (optional PROT_READ lock or trailing PROT_NONE guard page).
template <typename T>
struct GuardedBuf {
    void* map_base = nullptr;
    size_t map_bytes = 0;
    size_t data_pages = 0;
    T* ptr = nullptr;
    size_t count = 0;

    explicit GuardedBuf(size_t n, bool tail_guard = false) : count(n) {
        const size_t ps = size_t(sysconf(_SC_PAGESIZE));
        const size_t bytes = std::max<size_t>(1, n * sizeof(T));
        data_pages = ((bytes + ps - 1) / ps) * ps;
        map_bytes = data_pages + (tail_guard ? ps : 0);
        map_base = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (map_base == MAP_FAILED) throw std::runtime_error("mmap failed");
        if (tail_guard) {
            if (mprotect(static_cast<uint8_t*>(map_base) + data_pages, ps, PROT_NONE) != 0)
                throw std::runtime_error("mprotect tail guard failed");
            // Align end of array flush with guard page boundary (respecting alignof(T)).
            const size_t end_off = data_pages - ((n * sizeof(T) + alignof(T) - 1) & ~(alignof(T) - 1));
            ptr = reinterpret_cast<T*>(static_cast<uint8_t*>(map_base) + end_off);
        } else {
            ptr = reinterpret_cast<T*>(map_base);
        }
    }
    void lock_readonly() {
        if (mprotect(map_base, data_pages, PROT_READ) != 0) throw std::runtime_error("mprotect PROT_READ failed");
    }
    void lock_noaccess() {
        if (mprotect(map_base, data_pages, PROT_NONE) != 0) throw std::runtime_error("mprotect PROT_NONE failed");
    }
    ~GuardedBuf() { if (map_base && map_base != MAP_FAILED) munmap(map_base, map_bytes); }
    GuardedBuf(const GuardedBuf&) = delete;
    GuardedBuf& operator=(const GuardedBuf&) = delete;
};

static uint32_t hash_u(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
static float det_f(uint32_t seed, float amp) {
    return (float(int32_t(hash_u(seed) & 0xFFFFFFu) - 0x800000) / float(0x800000)) * amp;
}
static bool bit_eq(const float* a, const float* b, size_t n, std::string& err, const char* label) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            char buf[200];
            std::snprintf(buf, sizeof(buf), "%s[%zu] bit mismatch: ref=%.8g(0x%08x) vs tst=%.8g(0x%08x)",
                          label, i, a[i], ua, b[i], ub);
            err = buf;
            return false;
        }
    }
    return true;
}
"""


def build_cta_witness_cpp(src_text: str, mutant: str | None = None) -> str:
    """Compile real extracted baseline + inline GDN conv_r2 kernels in live 256-lane CTA harness."""
    h_max = extract_definition(src_text, "imma_block_max_256_shfl")
    h_sum = extract_definition(src_text, "imma_block_sum_u_256_shfl")
    h_t32u = extract_definition(src_text, "imma_tree32_sum_u", required=False) or ""
    h_r4 = extract_definition(src_text, "imma_reduce4_u32_smem", required=False) or ""
    h_r4p = extract_definition(src_text, "imma_reduce4_u32_pair_smem", required=False) or ""
    h_pack = extract_definition(src_text, "pack4_u8_from_f4")
    h_q81 = extract_definition(src_text, "load_q81_f4")
    h_sm = extract_definition(src_text, "imma_apply_smooth_f4")
    k_fq = extract_definition(src_text, FAST_QUANT_KERNEL)
    k_preq = extract_definition(src_text, PREQUANT_KERNEL)
    k_inl = extract_definition(src_text, INLINE_KERNEL)

    if mutant is not None:
        if mutant == "M2_drop_pass_a_wmax_sync":
            # Drop the publication barrier read by every lane before rmax0/rmax1.
            # Do not take the first textual sync: in this host harness it sits in
            # the inactive __MUSA_ARCH__ branch, while the live shuffle path reads
            # s_meta only after the common post-Pass-A barrier selected here.
            rmax_pos = k_inl.find("const float rmax0")
            assert rmax_pos >= 0, "M2 anchor missing `const float rmax0`"
            syncs = list(re.finditer(r"__syncthreads\s*\(\s*\)\s*;", k_inl[:rmax_pos]))
            assert syncs, "M2 anchor missing Pass A publication __syncthreads()"
            target = syncs[-1]
            k_inl = (
                k_inl[:target.start()]
                + "/* M2 dropped Pass A publication sync */"
                + k_inl[target.end():]
            )
        elif mutant == "M3_drop_wsum_sync":
            # Drop the common publication barrier between the MUSA SMEM tree / host
            # shuffle reductions and the epilogue's reads of s_meta.wsum. Anchor on
            # xsu0 rather than the first `if (k4 == 0)`: the earlier R2 block is in
            # the inactive __MUSA_BUILD__ branch in this host harness.
            m_xsu = re.search(r"const\s+uint32_t\s+xsu0\b", k_inl)
            assert m_xsu is not None, "M3 anchor missing `const uint32_t xsu0`"
            prefix = k_inl[:m_xsu.start()]
            syncs = list(re.finditer(r"__syncthreads\s*\(\s*\)\s*;", prefix))
            assert syncs, "M3 anchor missing publication __syncthreads() before xsu0"
            last_sync = syncs[-1]
            k_inl = k_inl[:last_sync.start()] + "/* M3 dropped wsum sync */" + k_inl[last_sync.end():]
        elif mutant == "M4a_zero_row_lsum_double_copy_paste":
            # Simulate copy-pasting 1-pass `8u * 128u` into 2-pass load_chunk (doubles zero-row lsum -> flips sign to -0.0f!).
            pat_zero = r"(lsum0\s*(?:\+=|=)\s*)(?:4u?\s*\*\s*128u?|512u?|0x200u?)\s*;"
            if re.search(pat_zero, k_inl):
                k_inl = mutate_once(k_inl, pat_zero, r"\g<1>8u * 128u;", "M4a_zero_lsum_double")
            else:
                pat_zero2 = r"(0x80808080u\s*;[^\n]{0,80}?)(?:512u?|4u?\s*\*\s*128u?)"
                k_inl = mutate_once(k_inl, pat_zero2, r"\g<1>(8u * 128u)", "M4a_zero_lsum_double_alt")
        elif mutant == "M4b_drop_zero_row_div0_guard":
            # Drop `rmax0 > 0.0f` div-by-zero guard on inv0 -> 0.0f * Inf = NaN -> wrong clamp/sign on zero row!
            pat_inv = r"const\s+float\s+inv0\s*=\s*\(\s*rmax0\s*>\s*0\.0f\s*\)\s*\?\s*\(\s*127\.0f\s*/\s*rmax0\s*\)\s*:\s*0\.0f\s*;"
            k_inl = mutate_once(k_inl, pat_inv, "const float inv0 = 127.0f / rmax0;", "M4b_div0_guard")
        elif mutant == "M4c_drop_pass1_lsum_accum":
            # Only accumulate lsum0 on pass 0 (forgetting pass 1 -> drops half of xsu0 on nonzero rows!)
            pat_pack = r"pack4_u8_from_f4\(\s*x4_0\[off\]\s*,\s*inv0\s*,\s*lsum0\s*\)"
            k_inl = mutate_once(
                k_inl,
                pat_pack,
                "([&]() { uint32_t _tmp = 0u; return pack4_u8_from_f4(x4_0[off], inv0, (p == 0) ? lsum0 : _tmp); })()",
                "M4c_pass1_lsum",
            )
        elif mutant == "M5_ba_uses_u4_bias":
            # Corrupt `is_ba` U8 bias `((wsu + xsu0) << 7) + 2048u * 16384u` to U4 formula.
            pat_u8 = r"\(\s*\(\s*wsu\s*\+\s*xsu0\s*\)\s*<<\s*7\s*\)\s*\+\s*(?:2048u?\s*\*\s*16384u?|33554432u?|2048u?\s*<<\s*14)"
            k_inl = mutate_once(k_inl, pat_u8, "(wsu << 7) - (xsu0 << 3) + (2048u << 10)", "M5_ba_u4_bias")
        elif mutant == "M6_break_u8_first_mapping":
            pat_map = r"const\s+int\s+blk\s*=\s*\(\s*raw_blk\s*==\s*0\s*\)\s*\?\s*nb_wqkv\s*:\s*\(\s*raw_blk\s*-\s*1\s*\)\s*;"
            k_inl = mutate_once(k_inl, pat_map, "const int blk = raw_blk;", "M6_u8_first")
        elif mutant == "M8_drop_pass_swap_war_sync":
            # Drop the WAR __syncthreads() inside `if (p + 1 < kPasses)` before `load_chunk(p + 1)` in U4 loop.
            pat_swap = r"(if\s*\(\s*p\s*\+\s*1\s*<\s*kPasses\s*\)\s*\{\s*)__syncthreads\s*\(\s*\)\s*;"
            k_inl = mutate_once(k_inl, pat_swap, r"\1/* M8 dropped pass-swap WAR sync */", "M8_pass_war")
        else:
            raise ValueError(f"Unknown CTA mutant: {mutant}")

    dev_blob = "\n\n".join([x for x in (h_max, h_sum, h_t32u, h_r4, h_r4p, h_pack, h_q81, h_sm, k_fq, k_preq, k_inl) if x])
    dev_inst = instrument_shared_for_tracked_cta(dev_blob)

    driver = r"""
struct CctCase {
    const char* name;
    int raw_blk;
    int nb_wqkv;
    int wqkv_n_out;
    int conv_dim;
    int v_heads;
    int ba_n_out;
    unsigned snaps;
    bool has_snap_past;
    int pattern; // 0=normal, 1=row0_zero_row1_extreme, 2=both_zero, 3=neg_extreme
    bool softplus_both_branches;
};

static constexpr CctCase kCctCases[] = {
    // 12 constrained combinatorial rows covering raw_blk segments x snaps x degenerate numerics x tail bounds
    {"c00_ba_normal_softplus_both",    0, 4, 256, 128, 32, 64, 0u, false, 0, true},
    {"c01_ba_row0_zero_row1_extreme",  0, 4, 256, 128, 32, 64, 0u, false, 1, false},
    {"c02_ba_both_zero",               0, 4, 256, 128, 32, 64, 0u, false, 2, false},
    {"c03_ba_partial_vheads_neg_ext",  0, 4, 256, 128, 16, 32, 0u, false, 3, true},
    {"c04_conv_snaps0_nullsnap",       1, 4, 256, 128, 32, 64, 0u, false, 0, false},
    {"c05_conv_snaps1_r0zero_r1ext",   2, 4, 256, 128, 32, 64, 1u, true,  1, false},
    {"c06_conv_snaps2_extremes",       1, 4, 256, 128, 32, 64, 2u, true,  3, false},
    {"c07_conv_snaps3_both_zero",      2, 4, 256, 128, 32, 64, 3u, true,  2, false},
    {"c08_z_segment_normal",           3, 4, 256, 128, 32, 64, 3u, true,  0, false},
    {"c09_z_tail_non_mult64",          4, 4, 212, 128, 32, 64, 0u, false, 1, false},
    {"c10_conv_z_straddle_same_cta",   2, 4, 140, 100, 32, 64, 3u, true,  0, false},
    {"c11_oob_raw_blk_early_return",   5, 4, 256, 128, 32, 64, 3u, true,  0, false},
};

static bool run_cct_case(const CctCase& c, std::string& err) {
    std::fesetround(FE_TONEAREST);
    constexpr int N_IN = 2048;
    constexpr int ROWS = 2;
    const int wqkv_np = c.nb_wqkv * 64;

    // 1. Aligned input X[2, 2048]
    GuardedBuf<float> x_buf(ROWS * N_IN, false);
    for (int r = 0; r < ROWS; ++r) {
        for (int i = 0; i < N_IN; ++i) {
            float v = 0.0f;
            if (c.pattern == 0) v = det_f(uint32_t(r * 10007 + i * 17 + 3), 2.5f);
            else if (c.pattern == 1) v = (r == 0) ? 0.0f : det_f(uint32_t(i * 31 + 11), 4096.0f);
            else if (c.pattern == 2) v = 0.0f;
            else v = -std::fabs(det_f(uint32_t(r * 7919 + i * 29 + 5), 1024.0f)) - 1.0f;
            x_buf.ptr[size_t(r) * N_IN + size_t(i)] = v;
        }
    }
    x_buf.lock_readonly();

    // 2. Pack synthetic U4 wqkv and U8 ba weights (with MMU PROT_NONE isolation for unused weight!)
    const size_t wqkv_u4_words = size_t(c.nb_wqkv) * 16u * 256u; // uint4s
    const size_t wqkv_sc_off = wqkv_u4_words * sizeof(uint4);
    const size_t wqkv_ws_off = wqkv_sc_off + size_t(wqkv_np) * sizeof(float);
    const size_t wqkv_bytes = wqkv_ws_off + size_t(wqkv_np) * sizeof(uint32_t);
    GuardedBuf<uint8_t> wqkv_mem(wqkv_bytes, false);
    {
        auto* wu = reinterpret_cast<uint4*>(wqkv_mem.ptr);
        for (size_t i = 0; i < wqkv_u4_words; ++i) {
            wu[i] = {hash_u(uint32_t(i * 4 + 1)), hash_u(uint32_t(i * 4 + 2)),
                     hash_u(uint32_t(i * 4 + 3)), hash_u(uint32_t(i * 4 + 4))};
        }
        auto* sc = reinterpret_cast<float*>(wqkv_mem.ptr + wqkv_sc_off);
        auto* ws = reinterpret_cast<uint32_t*>(wqkv_mem.ptr + wqkv_ws_off);
        for (int r = 0; r < wqkv_np; ++r) {
            sc[r] = 0.01f + std::fabs(det_f(uint32_t(r * 13 + 7), 0.05f));
            // Span both below and above U4 midpoint (2048 * 8 = 16384) to catch signed zero / bias bugs!
            ws[r] = uint32_t(N_IN) * 5u + (hash_u(uint32_t(r + 99)) % (uint32_t(N_IN) * 6u));
        }
    }

    const size_t ba_u4_words = 32u * 256u; // k64=32, 256 uint4s/kt
    const size_t ba_sc_off = ba_u4_words * sizeof(uint4);
    const size_t ba_ws_off = ba_sc_off + 64u * sizeof(float);
    const size_t ba_bytes = ba_ws_off + 64u * sizeof(uint32_t);
    GuardedBuf<uint8_t> ba_mem(ba_bytes, false);
    {
        auto* wu = reinterpret_cast<uint4*>(ba_mem.ptr);
        for (size_t i = 0; i < ba_u4_words; ++i) {
            wu[i] = {hash_u(uint32_t(i * 4 + 101)), hash_u(uint32_t(i * 4 + 102)),
                     hash_u(uint32_t(i * 4 + 103)), hash_u(uint32_t(i * 4 + 104))};
        }
        auto* sc = reinterpret_cast<float*>(ba_mem.ptr + ba_sc_off);
        auto* ws = reinterpret_cast<uint32_t*>(ba_mem.ptr + ba_ws_off);
        for (int r = 0; r < 64; ++r) {
            sc[r] = 0.005f + std::fabs(det_f(uint32_t(r * 23 + 19), 0.02f));
            ws[r] = uint32_t(N_IN) * 128u + (hash_u(uint32_t(r + 501)) % 1024u);
        }
    }

    std::vector<float> conv_w(size_t(c.conv_dim) * 4u);
    for (size_t i = 0; i < conv_w.size(); ++i) conv_w[i] = det_f(uint32_t(i * 7 + 31), 0.5f);
    std::vector<float> dt(size_t(c.v_heads)), a_vec(size_t(c.v_heads));
    for (int h = 0; h < c.v_heads; ++h) {
        // Trigger both g > 20.0f linear branch and g <= 20.0f log1p(exp(g)) branch.
        dt[size_t(h)] = (c.softplus_both_branches && (h & 1)) ? 25.0f : det_f(uint32_t(h * 11 + 5), 2.0f);
        a_vec[size_t(h)] = -0.1f - std::fabs(det_f(uint32_t(h * 17 + 13), 0.2f));
    }

    const size_t past_n = size_t(c.conv_dim) * 3u;
    const size_t snap_stride = past_n;
    const size_t snap_n = snap_stride * 2u;
    const size_t qkv_out_n = size_t(ROWS) * size_t(c.conv_dim);
    const size_t gate_n = size_t(ROWS) * size_t(c.wqkv_n_out);
    const size_t ba_out_n = size_t(ROWS) * size_t(c.v_heads);

    GuardedBuf<float> past_ref(past_n), past_tst(past_n);
    GuardedBuf<float> snap_ref(snap_n), snap_tst(snap_n);
    GuardedBuf<float> qkv_ref(qkv_out_n), qkv_tst(qkv_out_n);
    GuardedBuf<float> gate_ref(gate_n, /*tail_guard=*/true), gate_tst(gate_n, /*tail_guard=*/true);
    GuardedBuf<float> alpha_ref(ba_out_n, true), alpha_tst(ba_out_n, true);
    GuardedBuf<float> beta_ref(ba_out_n, true), beta_tst(ba_out_n, true);

    for (size_t i = 0; i < past_n; ++i) past_ref.ptr[i] = past_tst.ptr[i] = det_f(uint32_t(i + 700), 1.5f);
    for (size_t i = 0; i < snap_n; ++i) snap_ref.ptr[i] = snap_tst.ptr[i] = -77.5f;
    for (size_t i = 0; i < qkv_out_n; ++i) qkv_ref.ptr[i] = qkv_tst.ptr[i] = -55.25f;
    for (size_t i = 0; i < gate_n; ++i) gate_ref.ptr[i] = gate_tst.ptr[i] = -33.75f;
    for (size_t i = 0; i < ba_out_n; ++i) {
        alpha_ref.ptr[i] = alpha_tst.ptr[i] = -11.5f;
        beta_ref.ptr[i] = beta_tst.ptr[i] = -22.5f;
    }

    // 3. Baseline Reference: real fast_quant_compact_u8_kernel<false>(2048) x2 + prequant_gdn_conv_r2_kernel
    std::vector<uint32_t> x_u32(ROWS * 512, 0u);
    std::vector<float> x_sc(ROWS, 0.0f);
    std::vector<uint32_t> x_su(ROWS, 0u);
    for (int r = 0; r < ROWS; ++r) {
        cta->run(dim3(unsigned(r), 1, 1), dim3(2u, 1, 1), [&]() {
            fast_quant_compact_u8_kernel<false>(
                x_buf.ptr, nullptr, 0u, x_u32.data(), x_sc.data(), x_su.data(), N_IN, nullptr);
        });
    }
    const float wqkv_os = 0.75f;
    const float ba_os = 1.125f;
    if (c.raw_blk == 0) {
        // Wave CDM-15C: prequant_gdn_conv_r2_kernel is 192-CTA (1 ba row per CTA);
        // sweep bi in [0, c.ba_n_out) with conv_dim=0 to assemble exact reference alpha/beta.
        const int nb_ref = std::max(c.nb_wqkv, c.ba_n_out);
        const size_t dummy_u4_words = size_t(nb_ref) * 16u * 256u;
        const size_t dummy_sc_off = dummy_u4_words * sizeof(uint4);
        const size_t dummy_ws_off = dummy_sc_off + size_t(nb_ref * 64) * sizeof(float);
        std::vector<uint8_t> wqkv_dummy(dummy_ws_off + size_t(nb_ref * 64) * sizeof(uint32_t), 0u);
        std::vector<float> gate_dummy(size_t(ROWS) * size_t(nb_ref * 64), 0.0f);
        for (int bi = 0; bi < c.ba_n_out; ++bi) {
            cta->run(dim3(unsigned(bi), 1, 1), dim3(unsigned(nb_ref), 1, 1), [&]() {
                imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel(
                    x_u32.data(), x_sc.data(), x_su.data(),
                    wqkv_dummy.data(), dummy_sc_off, dummy_ws_off, nb_ref * 64, nb_ref, wqkv_os,
                    ba_mem.ptr, ba_sc_off, ba_ws_off, c.ba_n_out, ba_os,
                    gate_dummy.data(), conv_w.data(), past_ref.ptr, qkv_ref.ptr,
                    dt.data(), a_vec.data(), alpha_ref.ptr, beta_ref.ptr,
                    0, c.v_heads,
                    nullptr, snap_stride, 0u);
            });
        }
    } else {
        std::vector<float> alpha_tmp(ba_out_n, 0.0f);
        std::vector<float> beta_tmp(ba_out_n, 0.0f);
        const int blk_ref = c.raw_blk - 1;
        cta->run(dim3(unsigned(blk_ref), 1, 1), dim3(unsigned(c.nb_wqkv), 1, 1), [&]() {
            imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel(
                x_u32.data(), x_sc.data(), x_su.data(),
                wqkv_mem.ptr, wqkv_sc_off, wqkv_ws_off, c.wqkv_n_out, c.nb_wqkv, wqkv_os,
                ba_mem.ptr, ba_sc_off, ba_ws_off, c.ba_n_out, ba_os,
                gate_ref.ptr, conv_w.data(), past_ref.ptr, qkv_ref.ptr,
                dt.data(), a_vec.data(), alpha_tmp.data(), beta_tmp.data(),
                c.conv_dim, c.v_heads,
                c.has_snap_past ? snap_ref.ptr : nullptr, snap_stride, c.has_snap_past ? c.snaps : 0u);
        });
    }

    // 4. Arm hardware MMU traps on outputs/weights that target raw_blk MUST NOT touch!
    const bool is_oob = (c.raw_blk > c.nb_wqkv);
    const bool is_ba = (!is_oob && c.raw_blk == 0);
    if (is_oob) {
        wqkv_mem.lock_noaccess();
        ba_mem.lock_noaccess();
        past_tst.lock_readonly();
        snap_tst.lock_readonly();
        qkv_tst.lock_readonly();
        gate_tst.lock_readonly();
        alpha_tst.lock_readonly();
        beta_tst.lock_readonly();
    } else if (is_ba) {
        wqkv_mem.lock_noaccess();
        past_tst.lock_readonly();
        snap_tst.lock_readonly();
        qkv_tst.lock_readonly();
        gate_tst.lock_readonly();
    } else {
        ba_mem.lock_noaccess();
        alpha_tst.lock_readonly();
        beta_tst.lock_readonly();
        const int blk = c.raw_blk - 1;
        if (blk * 64 >= c.conv_dim) {
            past_tst.lock_readonly();
            snap_tst.lock_readonly();
            qkv_tst.lock_readonly();
        }
        if ((blk + 1) * 64 <= c.conv_dim) {
            gate_tst.lock_readonly();
        }
        if (!c.has_snap_past || c.snaps == 0u) {
            snap_tst.lock_readonly();
        }
    }

    // 5. Run target inline kernel under adversarial out-of-order warp scheduler + TrackedArena
    cta->run(dim3(unsigned(c.raw_blk), 1, 1), dim3(unsigned(c.nb_wqkv + 1), 1, 1), [&]() {
        imma_mixed2_u4u8_inline_gdn_conv_r2_kernel(
            x_buf.ptr,
            wqkv_mem.ptr, wqkv_sc_off, wqkv_ws_off, c.wqkv_n_out, c.nb_wqkv, wqkv_os,
            ba_mem.ptr, ba_sc_off, ba_ws_off, c.ba_n_out, ba_os,
            gate_tst.ptr, conv_w.data(), past_tst.ptr, qkv_tst.ptr,
            dt.data(), a_vec.data(), alpha_tst.ptr, beta_tst.ptr,
            c.conv_dim, c.v_heads,
            c.has_snap_past ? snap_tst.ptr : nullptr, snap_stride, c.has_snap_past ? c.snaps : 0u);
    });

    // 6. Strict 0-ULP bit-for-bit verification + finite checks
    if (!bit_eq(past_ref.ptr, past_tst.ptr, past_n, err, "past")) return false;
    if (!bit_eq(snap_ref.ptr, snap_tst.ptr, snap_n, err, "snap_past")) return false;
    if (!bit_eq(qkv_ref.ptr, qkv_tst.ptr, qkv_out_n, err, "qkv_out")) return false;
    if (!bit_eq(gate_ref.ptr, gate_tst.ptr, gate_n, err, "qkv_gate_out")) return false;
    if (!bit_eq(alpha_ref.ptr, alpha_tst.ptr, ba_out_n, err, "alpha_out")) return false;
    if (!bit_eq(beta_ref.ptr, beta_tst.ptr, ba_out_n, err, "beta_out")) return false;

    for (size_t i = 0; i < ba_out_n; ++i) {
        if (!std::isfinite(alpha_tst.ptr[i]) || !std::isfinite(beta_tst.ptr[i])) {
            err = "Non-finite alpha/beta output (possible 0/0 NaN)";
            return false;
        }
    }
    for (size_t i = 0; i < qkv_out_n; ++i) {
        if (!std::isfinite(qkv_tst.ptr[i])) { err = "Non-finite qkv_out"; return false; }
    }
    for (size_t i = 0; i < gate_n; ++i) {
        if (!std::isfinite(gate_tst.ptr[i])) { err = "Non-finite qkv_gate_out"; return false; }
    }
    return true;
}

int main(int argc, char** argv) {
    auto rt = std::make_unique<CtaRuntime>();
    cta = rt.get();
    const int n = int(sizeof(kCctCases) / sizeof(kCctCases[0]));
    int beg = 0, end = n;
    if (argc >= 2) {
        const int idx = std::atoi(argv[1]);
        if (idx < 0 || idx >= n) return 2;
        beg = idx; end = idx + 1;
    }
    for (int i = beg; i < end; ++i) {
        std::string err;
        try {
            if (!run_cct_case(kCctCases[i], err)) {
                std::fprintf(stderr, "FAIL case[%d] %s: %s\n", i, kCctCases[i].name, err.c_str());
                return 1;
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "EXC case[%d] %s: %s\n", i, kCctCases[i].name, ex.what());
            return 1;
        }
    }
    return 0;
}
"""
    return CTA_SIM_CORE_CPP + "\n" + dev_inst + "\n" + driver


# ---------------------------------------------------------------------------
# Unittest Suite: R1 (Env+Dispatch), R2 (SMEM+Strategy1A), R3 (CTA 0-ULP), R4 (Mutants)
# ---------------------------------------------------------------------------

class TestWaveCdm10aGdnConvInline(unittest.TestCase):
    src_text: str
    hdr_text: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.src_text = SRC.read_text(encoding="utf-8")
        cls.hdr_text = HDR.read_text(encoding="utf-8")

    def _build_env_probe(self, src_text: str, tag: str) -> pathlib.Path:
        kind, snippet = find_inline_env_provider(src_text)
        if kind == "func":
            m_name = re.search(r"bool\s+([A-Za-z_]\w*)\s*\(", snippet)
            assert m_name is not None
            call_expr = f"{m_name.group(1)}()"
            cpp = (
                COMMON_PRELUDE_CPP
                + "\n"
                + snippet
                + f'\nint main() {{ std::printf("%d\\n", {call_expr} ? 1 : 0); return 0; }}\n'
            )
        else:
            m_var = re.search(r"bool\s+([A-Za-z_]\w*)\s*=", snippet)
            assert m_var is not None
            cpp = (
                COMMON_PRELUDE_CPP
                + "\nint main() {\n"
                + snippet
                + f'\n  std::printf("%d\\n", {m_var.group(1)} ? 1 : 0);\n  return 0;\n}}\n'
            )
        return compile_cached_cpp(cpp, tag)

    def _run_env_probe(self, exe: pathlib.Path, val: str | None) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        if val is None:
            env.pop(INLINE_ENV, None)
        else:
            env[INLINE_ENV] = val
        return subprocess.run([str(exe)], env=env, text=True, capture_output=True, timeout=15)

    def _run_dispatch(self, exe: pathlib.Path, env_over: dict[str, str | None], args: list[int]) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        env.pop(INLINE_ENV, None)
        env.pop(PREQ_ENV, None)
        env.pop(PXSUM_SMEMRED_ENV, None)
        env.pop(PMAX_INLINE_ENV, None)
        for k, v in env_over.items():
            if v is not None:
                env[k] = v
        return subprocess.run(
            [str(exe)] + [str(a) for a in args],
            env=env,
            text=True,
            capture_output=True,
            timeout=15,
        )

    def test_r1_env_fail_closed_and_dispatch_cct(self) -> None:
        # Part A: Compact table-driven HERD_MUSA_GDN_INLINE_R2 parser contract (default-OFF opt-in "1", fail-closed)
        env_exe = self._build_env_probe(self.src_text, "env_probe")
        env_table = [
            (None,    "0"),
            ("1",     "1"),
            ("0",     "0"),
            ("",      "ABORT"),
            ("2",     "ABORT"),
            ("true",  "ABORT"),
            ("yes",   "ABORT"),
            ("false", "ABORT"),
            ("01",    "ABORT"),
            ("10",    "ABORT"),
            (" 1",    "ABORT"),
            ("1 ",    "ABORT"),
            ("-1",    "ABORT"),
        ]
        for val, exp in env_table:
            p = self._run_env_probe(env_exe, val)
            if exp == "ABORT":
                self.assertNotEqual(p.returncode, 0, f"Invalid {INLINE_ENV}={val!r} failed to abort")
                self.assertIn(INLINE_ENV, p.stderr, f"Abort stderr missing {INLINE_ENV} for {val!r}: {p.stderr!r}")
            else:
                self.assertEqual(p.returncode, 0, f"Valid {INLINE_ENV}={val!r} failed: {p.stderr}")
                self.assertEqual(p.stdout.strip(), exp, f"{INLINE_ENV}={val!r} -> {p.stdout.strip()!r}, expected {exp!r}")

        # Part B: Constrained Combinatorial Dispatch Matrix
        # args = [x_align, scratch_ok, serp_ok, snaps, has_snap, n_in, ba_np, mode_flag]
        # mode_flag: 0=normal, 1=default_stream(nullptr), 2=null_x, 3=wqkv_not_u4
        # expected = ("ABORT",) or (ret, [(kernel_name, grid_x, block_x, snaps_or_None), ...])
        disp_exe = compile_cached_cpp(build_dispatch_harness_cpp(self.src_text, self.hdr_text), "dispatch_base")
        dispatch_table = [
            ("d01_default_unset_fallback_prequant", (ORDERED_REQS[0],), {}, [0, 1, 1, 1, 1, 2048, 64, 0],
             (1, [("imma_quant_compact_u8_gdn_scratch", 2, 256, None), (PREQUANT_KERNEL, 192, 256, 1)])),
            ("d01b_preq_unset_inline1_aligned_inline", (ORDERED_REQS[0],), {INLINE_ENV: "1"}, [0, 1, 1, 1, 1, 2048, 64, 0],
             (1, [(INLINE_KERNEL, 193, 256, 1)])),
            ("d02_explicit_1_1_aligned_inline", (ORDERED_REQS[0],), {PREQ_ENV: "1", INLINE_ENV: "1"}, [0, 1, 1, 3, 1, 2048, 64, 0],
             (1, [(INLINE_KERNEL, 193, 256, 3)])),
            ("d03_preq_unset_inline0_fallback_prequant", (ORDERED_REQS[0],), {INLINE_ENV: "0"}, [0, 1, 1, 2, 1, 2048, 64, 0],
             (1, [("imma_quant_compact_u8_gdn_scratch", 2, 256, None), (PREQUANT_KERNEL, 192, 256, 2)])),
            ("d04_unaligned4_must_not_inline", (ORDERED_REQS[0],), {PREQ_ENV: "1", INLINE_ENV: "1"}, [4, 1, 1, 1, 1, 2048, 64, 0],
             (1, [("imma_quant_compact_u8_gdn_scratch", 2, 256, None), (PREQUANT_KERNEL, 192, 256, 1)])),
            ("d05_unaligned8_must_not_inline", (ORDERED_REQS[0],), {INLINE_ENV: "1"}, [8, 1, 1, 0, 0, 2048, 64, 0],
             (1, [("imma_quant_compact_u8_gdn_scratch", 2, 256, None), (PREQUANT_KERNEL, 192, 256, 0)])),
            ("d06_unaligned12_scratch_fail_to_serp", (ORDERED_REQS[0],), {INLINE_ENV: "1"}, [12, 0, 1, 1, 1, 2048, 64, 0],
             (1, [("imma_quant_compact_u8_gdn_scratch", 2, 256, None), ("serp_r2", 192, 256, 1)])),
            ("d07_preq0_inline1_preserves_cdm9e_serp", (ORDERED_REQS[0],), {PREQ_ENV: "0", INLINE_ENV: "1"}, [0, 1, 1, 1, 1, 2048, 64, 0],
             (1, [("serp_r2", 192, 256, 1)])),
            ("d08_preq0_serp_fail_fallback_r2_kernel", (ORDERED_REQS[0],), {PREQ_ENV: "0"}, [0, 1, 0, 1, 1, 2048, 64, 0],
             (1, [("serp_r2", 192, 256, 1), ("imma_mixed2_gdn_conv_gates_r2_kernel", 192, 256, 1)])),
            ("d09_preq1_inline0_scratch_fail_to_r2", (ORDERED_REQS[0],), {PREQ_ENV: "1", INLINE_ENV: "0"}, [0, 0, 0, 0, 0, 2048, 64, 0],
             (1, [("imma_quant_compact_u8_gdn_scratch", 2, 256, None), ("serp_r2", 192, 256, 0), ("imma_mixed2_gdn_conv_gates_r2_kernel", 192, 256, 0)])),
            ("d10a_pokayoke_bad_n_in", (ORDERED_REQS[0],), {INLINE_ENV: "1"}, [0, 1, 1, 0, 0, 4096, 64, 0], (0, [])),
            ("d10b_pokayoke_bad_ba_np", (ORDERED_REQS[0],), {INLINE_ENV: "1"}, [0, 1, 1, 0, 0, 2048, 128, 0], (0, [])),
            ("d10c_pokayoke_null_x", (ORDERED_REQS[0],), {INLINE_ENV: "1"}, [0, 1, 1, 0, 0, 2048, 64, 2], (0, [])),
            ("d10d_pokayoke_wqkv_not_u4", (ORDERED_REQS[0],), {INLINE_ENV: "1"}, [0, 1, 1, 0, 0, 2048, 64, 3], (0, [])),
            ("d10e_default_null_stream_allowed", (ORDERED_REQS[0],), {INLINE_ENV: "1"}, [0, 1, 1, 0, 0, 2048, 64, 1],
             (1, [(INLINE_KERNEL, 193, 256, 0)])),
            ("d11_snaps_masked_when_snap_past_null", (ORDERED_REQS[0],), {INLINE_ENV: "1"}, [0, 1, 1, 3, 0, 2048, 64, 0],
             (1, [(INLINE_KERNEL, 193, 256, 0)])),
            ("d12_invalid_inline_env_aborts_in_dispatch", (ORDERED_REQS[0],), {PREQ_ENV: "1", INLINE_ENV: "2"}, [0, 1, 1, 0, 0, 2048, 64, 0],
             ("ABORT",)),
        ]
        for cid, _, env_over, args, exp in dispatch_table:
            p = self._run_dispatch(disp_exe, env_over, args)
            if exp[0] == "ABORT":
                self.assertNotEqual(p.returncode, 0, f"[{cid}] expected SIGABRT")
                self.assertIn(INLINE_ENV, p.stderr, f"[{cid}] stderr missing {INLINE_ENV}")
                continue
            self.assertEqual(p.returncode, 0, f"[{cid}] dispatch harness failed: {p.stderr}")
            got = json.loads(p.stdout.strip())
            exp_ret, exp_ev = exp
            self.assertEqual(got["ret"], exp_ret, f"[{cid}] ret mismatch: {got}")
            evs = got["events"]
            self.assertEqual(len(evs), len(exp_ev), f"[{cid}] event count mismatch: {evs}")
            for idx, (ev, (ek, egx, eblk, esnaps)) in enumerate(zip(evs, exp_ev)):
                self.assertEqual(ev["k"], ek, f"[{cid}] step {idx} kernel mismatch: {ev}")
                self.assertEqual(ev["g"][0], egx, f"[{cid}] step {idx} grid.x mismatch: {ev}")
                self.assertEqual(ev["blk"], eblk, f"[{cid}] step {idx} block.x mismatch: {ev}")
                if esnaps is not None:
                    self.assertEqual(ev["snaps"], esnaps, f"[{cid}] step {idx} snaps mismatch: {ev}")

    def test_r2_smem_cliff_and_strategy1a_static_invariants(self) -> None:
        ksrc = extract_definition(self.src_text, INLINE_KERNEL)
        clean = strip_comments(ksrc)

        # 1. Launch bounds, zero atomics, U8-first mapping, raw_blk guard
        self.assertIn("__launch_bounds__(256, 4)", clean, f"{INLINE_KERNEL} missing __launch_bounds__(256, 4)")
        self.assertIsNone(re.search(r"\batomic[A-Za-z0-9_]*\s*\(", clean), f"{INLINE_KERNEL} must have 0 atomics")
        self.assertRegex(
            clean,
            r"if\s*\(\s*raw_blk\s*>\s*nb_wqkv\s*\)\s*return\s*;",
            f"{INLINE_KERNEL} missing `if (raw_blk > nb_wqkv) return;` guard",
        )
        self.assertRegex(
            clean,
            r"const\s+int\s+blk\s*=\s*\(\s*raw_blk\s*==\s*0\s*\)\s*\?\s*nb_wqkv\s*:\s*\(\s*raw_blk\s*-\s*1\s*\)\s*;",
            f"{INLINE_KERNEL} must preserve U8-first block mapping",
        )

        # 2. Strategy 1A anti-spill check: zero non-__shared__ local stack arrays
        no_shared = re.sub(
            r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+(?:(?:union|struct)\s*[^{]*\{[^}]*\}\s*\w+|[^;]+)\s*;",
            "",
            clean,
            flags=re.DOTALL,
        )
        local_arrs = re.findall(
            r"\b(?:const\s+)?(?:float4|float|uint4|uint2|uint32_t|int32_t|int)\s+[A-Za-z_]\w*\s*\[[^\]]+\]\s*(?:=|;)",
            no_shared,
        )
        self.assertEqual(local_arrs, [], f"{INLINE_KERNEL} violates Strategy 1A (local array spill risk): {local_arrs}")
        # Also forbid serp_r2-style resident q0_hi / q1_hi registers
        self.assertNotRegex(clean, r"\bq[01]_hi\b", f"{INLINE_KERNEL} must use 2-pass streaming, not resident q0_hi/q1_hi")

        # 3. Real g++ sizeof of all extracted __shared__ declarations <= 2,112 B (<= 2,672 B <= 3,072 B ELF cliff)
        shared_decls = extract_shared_decls_raw(ksrc)
        probe_cpp = (
            "#include <cstddef>\n#include <cstdint>\n#include <cstdio>\n"
            "struct InlineSmemLayout {\n"
            + "\n".join("  " + d for d in shared_decls)
            + "\n};\n"
            'int main() { std::printf("%zu\\n", sizeof(InlineSmemLayout)); return 0; }\n'
        )
        exe = compile_cached_cpp(probe_cpp, "smem_sizeof")
        ran = subprocess.run([str(exe)], text=True, capture_output=True, check=True)
        smem_bytes = int(ran.stdout.strip())
        self.assertLessEqual(smem_bytes, 2112, f"{INLINE_KERNEL} raw SMEM {smem_bytes} B > 2,112 B budget")
        self.assertLessEqual(smem_bytes + 560, 2672, f"{INLINE_KERNEL} ELF SMEM est {smem_bytes + 560} B > 2,672 B budget")
        self.assertLessEqual(smem_bytes + 560, 3072, f"{INLINE_KERNEL} exceeds 3,072 B 4-Cluster cliff")

    def test_r3_live_cta256_0ulp_and_smem_race_witness(self) -> None:
        cta_exe = compile_cached_cpp(build_cta_witness_cpp(self.src_text, mutant=None), "cta_base")
        for idx in range(12):
            p = subprocess.run([str(cta_exe), str(idx)], text=True, capture_output=True, timeout=30)
            self.assertEqual(
                p.returncode, 0,
                f"CCT case[{idx}] failed on baseline inline kernel (rc={p.returncode}): {p.stderr}",
            )

    def test_r4_adversarial_single_fault_mutants(self) -> None:
        # Mutant 1: Relax HERD_MUSA_GDN_INLINE_R2 abort -> invalid "2" silently succeeds (killed by R1 contract)
        kind, snippet = find_inline_env_provider(self.src_text)
        m1_snippet = mutate_once(snippet, r"std::abort\s*\(\s*\)\s*;", "return true;", "M1_abort")
        m1_src = self.src_text.replace(snippet, m1_snippet, 1)
        m1_exe = self._build_env_probe(m1_src, "mut_M1")
        m1_p = self._run_env_probe(m1_exe, "2")
        self.assertEqual(m1_p.returncode, 0, "M1 must exit 0 to verify R1 catches relaxed env parser")

        # Mutants 2, 3, 4a, 4b, 4c, 5, 6, 8: Live 256-lane CTA + TrackedArena + MMU trap single-fault kills
        # (mutant_name, cct_case_idx, expected_returncodes, expected_stderr_substrs_any)
        cta_mutants = [
            ("M2_drop_pass_a_wmax_sync",            0, {1},                 ("SMEM_UNINIT_READ", "SMEM_RAW_RACE", "SMEM_WAR_RACE", "mismatch")),
            ("M3_drop_wsum_sync",                   0, {1},                 ("SMEM_UNINIT_READ", "SMEM_RAW_RACE", "SMEM_WAR_RACE", "mismatch")),
            ("M4a_zero_row_lsum_double_copy_paste", 9, {1},                 ("qkv_gate_out", "mismatch")), # row0 zero -> -0.0f (0x80000000) != +0.0f
            ("M4b_drop_zero_row_div0_guard",        9, {1},                 ("qkv_gate_out", "mismatch", "Non-finite", "nan")), # row0 zero -> 127/0=Inf -> wrong sign/NaN
            ("M4c_drop_pass1_lsum_accum",           0, {1},                 ("alpha_out", "beta_out", "mismatch")), # nonzero row drops pass1 xsu0
            ("M5_ba_uses_u4_bias",                  0, {1},                 ("alpha_out", "beta_out")),
            ("M6_break_u8_first_mapping",           0, {-signal.SIGSEGV, 1}, ()), # raw_blk=0 with wqkv PROT_NONE -> SIGSEGV!
            ("M8_drop_pass_swap_war_sync",          4, {1},                 ("SMEM_WAR_RACE", "SMEM_RAW_RACE", "mismatch")),
        ]
        for mname, case_idx, exp_rcs, exp_tokens in cta_mutants:
            exe = compile_cached_cpp(build_cta_witness_cpp(self.src_text, mutant=mname), f"mut_{mname}")
            p = subprocess.run([str(exe), str(case_idx)], text=True, capture_output=True, timeout=30)
            self.assertIn(
                p.returncode, exp_rcs,
                f"Mutant {mname} SURVIVED case[{case_idx}]! rc={p.returncode}, expected={exp_rcs}, stderr={p.stderr!r}",
            )
            if exp_tokens:
                self.assertTrue(
                    any(tok in p.stderr for tok in exp_tokens),
                    f"Mutant {mname} failed for unexpected reason (want any of {exp_tokens}): {p.stderr!r}",
                )

        # Mutant 7: Drop 16B alignment guard in dispatcher -> unaligned x_align=4 misroutes to inline float4 kernel!
        m7_exe = compile_cached_cpp(
            build_dispatch_harness_cpp(self.src_text, self.hdr_text, mutant="M7_drop_16b_align_guard"),
            "mut_M7",
        )
        m7_p = self._run_dispatch(m7_exe, {PREQ_ENV: "1", INLINE_ENV: "1"}, [4, 1, 1, 1, 1, 2048, 64, 0])
        self.assertEqual(m7_p.returncode, 0, f"M7 harness crashed unexpectedly: {m7_p.stderr}")
        m7_got = json.loads(m7_p.stdout.strip())
        self.assertEqual(
            [e["k"] for e in m7_got["events"]],
            [INLINE_KERNEL],
            f"M7 mutant expected to misroute unaligned x=4 into {INLINE_KERNEL} (caught by R1 d04): {m7_got}",
        )


if __name__ == "__main__":
    unittest.main()
