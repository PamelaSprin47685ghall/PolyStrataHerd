#!/usr/bin/env python3
"""Wave X39-1a independent adversarial QA: U8 dense rows in [3..8] 4-Cluster SMEM-B Native IMMA.

Ordered requirement list (N=6) & Constrained Combinatorial Testing (CCT):
  R1_ENV          Fail-closed env switch musa_u8_dense_r8_smemb_enabled() for
                  HERD_MUSA_U8_DENSE_R8_SMEMB: unset/""/"1" -> true, "0" -> false,
                  any invalid string prints var name to stderr and calls std::abort();
                  isolated from sibling U8 dense env switches.
  R2_KERNEL_RES   imma_u8_c64_souter_smemb_n8_1_kernel<bool FIXED_FULL> signature,
                  __launch_bounds__(128, 4), __shared__ uint4 s_x[128] (<=2048 B with
                  static_assert), 0-__shfl, 0-atomic, single int32_t acc, 1-deep weight
                  prefetch with unconditional wc=wn, 4-kt-per-pass coalesced LDG.128,
                  XOR swizzle wr_idx=(bx_r<<4)|(bx_q^(bx_r&7)) mathematically 1-way
                  0-bank-conflict on write & read (with 3 negative conflict witnesses),
                  and preservation of existing souter/souter_smemb kernels.
  R3_NUMERIC_SYNC Live-extracted C++20 UBSan 128-fiber dual-mode oracle with 0xA5 SMEM
                  poisoning before every CTA across 3 schedules (Forward/Reverse/Shuffle):
                    (a) Collective hardware m16n8k16 U8xU8 IMMA vs pure scalar ground-truth
                        formula (0-ULP bit-exact memcmp, plus inactive B-slot 0x80808080u
                        zero-poison assertion);
                    (b) Non-commutative lane-sensitive Hash IMMA (zero implicit barrier) vs
                        live imma_u8_c64_souter_decode_n8_kernel<1, FIXED_FULL> (0-ULP +
                        exact IMMA issue count);
                  covering rows {3,4,5,6,7,8} x k {64,128,192,256,320,512,2048,6144} x
                  logical_n_out {64,100,512,2048,2560,12288} x extreme out_scale/patterns.
  R4_OOB_GUARD    Hardware mprotect(PROT_NONE) guard-page proof on all 7 buffers
                  (x_u32, x_scales, x_sums, w64, w_scales, w_sums, y pre+post guards)
                  across degenerate rows<8, k%256!=0, logical_n_out<n_pad combinations,
                  plus positive SIGSEGV witness proving guard pages actually trap OOB.
  R5_HOST_DISPATCH Live-extracted C++20 UBSan host-dispatch harness for
                  imma_u8_decode_prequant verifying precedence BEFORE dense_128cta_on,
                  exact gating (rows 3..8, n_pad&15==0, n_in&63==0, 16B x_u32 align,
                  env switch), rows==8 -> <true>, rows 3..7 -> <false>, grid=n_pad>>4,
                  block=128, single-launch no-fallthrough, rows 1..2 & 9..32 untouched,
                  rows>32 chunked recursion (35=32+3, 40=32+8), and 100% fallback on
                  ENV=0 or misaligned x_u32.
  R6_MUTATION_KILL 19 single-fault static mutants (each killed by exact rule ID) +
                  11 live-compiled single-fault dynamic mutants (WAR barrier removal,
                  broken XOR swizzle, missing q_abs guard, missing nr_safe/rows guard,
                  missing bx_r_safe guard, missing kt+1 weight-prefetch guard,
                  missing mr<logical_n_out guard, dropped 0x80808080u neutral SMEM fill,
                  dropped bias_c, wrong w_sums shift, rows==2 hijack), 100% killed.
"""
import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[3]
U8_SRC = ROOT / "features/grouped-moe/src/imma_repack.hip"

ENV_R8 = "HERD_MUSA_U8_DENSE_R8_SMEMB"
ENV_SOUTER_SMEMB = "HERD_MUSA_U8_DENSE_SOUTER_SMEMB"
ENV_SOUTER = "HERD_MUSA_U8_DENSE_SOUTER"
ENV_128CTA = "HERD_MUSA_DENSE_128CTA"


# ============================================================================
# Comment-aware C++/HIP source slicing & helpers
# ============================================================================
def strip_comments(src: str) -> str:
    out = []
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


def slice_fn(src: str, name: str):
    """Return (header_prefix, full_fn_text, body_text) or (None, None, None)."""
    m = re.search(rf"\b{re.escape(name)}\s*\(", src)
    if not m:
        return None, None, None
    brace = src.find("{", m.end())
    if brace == -1:
        return None, None, None
    depth = 0
    i = brace
    n = len(src)
    in_str = in_chr = esc = False
    while i < n:
        ch = src[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == "'":
                in_chr = False
            i += 1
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
                decl_start = src.rfind("\n", 0, m.start()) + 1
                t_start = decl_start
                win_start = max(0, m.start() - 320)
                pre = src[win_start:m.start()]
                tmatches = list(re.finditer(r"\btemplate\s*<[^>]*>", pre))
                if tmatches and (m.start() - (win_start + tmatches[-1].end())) < 200:
                    t_start = win_start + tmatches[-1].start()
                full = src[t_start:i + 1]
                body = src[brace + 1:i]
                return src[t_start:brace], full, body
        i += 1
    return None, None, None


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def extract_fn(src: str, name: str) -> str:
    _, full, _ = slice_fn(src, name)
    if full is None:
        raise AssertionError(f"missing definition: {name}")
    return full


def _sub_first(src: str, pattern: str, repl: str, flags: int = 0) -> str:
    new, n = re.subn(pattern, repl, src, count=1, flags=flags)
    if n != 1:
        raise AssertionError(f"mutation anchor not found ({n} matches): {pattern!r}")
    return new


def compile_cpp(source: str, out_path: pathlib.Path, *extra_flags: str) -> pathlib.Path:
    res = subprocess.run(
        ["c++", "-std=c++20", "-O1", "-fno-fast-math", "-ffp-contract=off",
         "-fsanitize=undefined", "-fno-sanitize-recover=all", *extra_flags,
         "-x", "c++", "-", "-o", str(out_path)],
        input=source, text=True, capture_output=True, timeout=120,
    )
    if res.returncode != 0:
        raise AssertionError(f"c++ compile failed:\n{res.stderr}")
    return out_path


# ============================================================================
# R1 + R2 + R5 Static Contract & Resource Audit
# ============================================================================
def audit_source(u8: str):
    errs = []

    def add(code: str, msg: str):
        errs.append((code, msg))

    # ---- Env switch R1 ----
    _, env_full, _ = slice_fn(u8, "musa_u8_dense_r8_smemb_enabled")
    if env_full is None:
        add("R1_R8_ENV", "musa_u8_dense_r8_smemb_enabled missing")
    else:
        en = norm(env_full)
        if f'std::getenv("{ENV_R8}")' not in en and f'getenv("{ENV_R8}")' not in en:
            add("R1_R8_ENV", f"env switch must read {ENV_R8}")
        if not re.search(
            r"if\s*\(\s*!\s*v\s*\|\|\s*(?:v\s*\[\s*0\s*\]\s*==\s*'\\0'|!\s*\*\s*v)\s*\)\s*return\s+true\s*;",
            en,
        ):
            add("R1_R8_ENV", "env switch must default true for unset or empty string")
        if re.search(r"if\s*\([^)]*!\s*v[^)]*\)\s*return\s+false\s*;", en):
            add("R1_R8_ENV", "env switch must not default false for unset/empty")
        if not re.search(r"v\s*\[\s*0\s*\]\s*==\s*'1'\s*&&\s*v\s*\[\s*1\s*\]\s*==\s*'\\0'\s*\)\s*return\s+true\s*;", en):
            add("R1_R8_ENV", "env switch must return true strictly for '1'")
        if not re.search(r"v\s*\[\s*0\s*\]\s*==\s*'0'\s*&&\s*v\s*\[\s*1\s*\]\s*==\s*'\\0'\s*\)\s*return\s+false\s*;", en):
            add("R1_R8_ENV", "env switch must return false strictly for '0'")
        if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", en):
            add("R1_R8_ENV", "env switch must call std::abort() on invalid value")
        if "stderr" not in en or ENV_R8 not in en.split("stderr", 1)[-1]:
            add("R1_R8_ENV", f"env switch stderr message must include {ENV_R8}")

    # ---- Kernel contract R2 ----
    hdr, full_k, body_k = slice_fn(u8, "imma_u8_c64_souter_smemb_n8_1_kernel")
    if full_k is None:
        add("R1_R8_KERNEL", "imma_u8_c64_souter_smemb_n8_1_kernel missing")
    else:
        hnorm = norm(hdr or "")
        bnorm = norm(body_k)
        if "template <bool FIXED_FULL>" not in hnorm:
            add("R1_R8_KERNEL", "kernel template must be template <bool FIXED_FULL>")
        if "__launch_bounds__(128, 4)" not in hnorm:
            add("R1_R8_KERNEL", "kernel must declare __launch_bounds__(128, 4)")
        m_sh = re.search(r"__shared__\s+uint4\s+(\w+)\s*\[\s*(\d+)\s*\]\s*;", body_k)
        if not m_sh:
            add("R1_R8_KERNEL", "kernel must declare __shared__ uint4 s_x[128]")
        else:
            arr_name, arr_len = m_sh.group(1), int(m_sh.group(2))
            if arr_len != 128:
                add("R1_R8_KERNEL", f"kernel SMEM array must have 128 uint4 (2048 B), got {arr_len}")
            sa_pat = (
                r"static_assert\s*\(\s*sizeof\s*\(\s*"
                + re.escape(arr_name)
                + r"\s*\)\s*(?:<=|==)\s*2048[uU]?"
            )
            if not re.search(sa_pat, bnorm):
                add("R1_R8_KERNEL", "kernel missing static_assert(sizeof(s_x) <= 2048u)")
        if "__shfl" in body_k:
            add("R1_R8_KERNEL", "kernel must not use __shfl*")
        if re.search(r"\batomic\w*\s*\(", body_k):
            add("R1_R8_KERNEL", "kernel must not use atomics")
        if re.search(r"\bint32_t\s+\w+\s*\[", body_k):
            add("R1_R8_KERNEL", "kernel must use single scalar int32_t acc, not accumulator array")
        if not re.search(r"\bint32_t\s+acc\s*=\s*0\s*;", bnorm):
            add("R1_R8_KERNEL", "kernel missing scalar int32_t acc = 0")
        imma_calls = re.findall(r"\b__musa_imma_m16n8k16_mma\s*\(", body_k)
        if len(imma_calls) != 4:
            add("R1_R8_KERNEL", f"kernel must issue 4 __musa_imma_m16n8k16_mma ops per kt, got {len(imma_calls)}")
        if not re.search(
            r"\(\s*\w+\s*<<\s*4\s*\)\s*\|\s*\(\s*\w+\s*\^\s*\(\s*\w+\s*&\s*7[uU]?\s*\)\s*\)",
            bnorm,
        ):
            add("R1_R8_KERNEL", "kernel must use XOR swizzle (bx_r << 4) | (bx_q ^ (bx_r & 7))")
        syncthreads_cnt = len(re.findall(r"\b__syncthreads\s*\(\s*\)", body_k))
        if syncthreads_cnt < 2:
            add("R1_R8_KERNEL", f"kernel must have WAR + RAW __syncthreads() (>=2), got {syncthreads_cnt}")
        if not re.search(r"\bkt0\s*>\s*0\s*\)\s*__syncthreads\s*\(\s*\)", bnorm):
            add("R1_R8_KERNEL", "kernel missing kt0 > 0 WAR __syncthreads() barrier")
        if not re.search(r"\bq_abs\s*<\s*k_u4\b", bnorm):
            add("R1_R8_KERNEL", "kernel missing q_abs < k_u4 non-256-multiple tail guard")
        if "0x80808080" not in body_k.lower():
            add("R1_R8_KERNEL", "kernel missing 0x80808080u inactive/tail neutral fill")
        if not re.search(r"\b(?:bx_r_safe|r_safe)\b", body_k) or not re.search(r"\bnr_safe\b", body_k):
            add("R1_R8_KERNEL", "kernel missing safe row clamps (bx_r_safe & nr_safe)")
        if not re.search(r"\bwc\s*=\s*wn\s*;", bnorm):
            add("R1_R8_KERNEL", "kernel missing unconditional wc = wn 1-deep weight prefetch merge")
        if not re.search(r"uint32_t\s*\(\s*k\s*\)\s*\*\s*16384[uU]?", bnorm):
            add("R1_R8_KERNEL", "kernel missing bias_c = uint32_t(k) * 16384u")
        if not re.search(r"\(\s*\(\s*wsu\s*\+\s*x_sums\s*\[\s*nr_safe\s*\]\s*\)\s*<<\s*7\s*\)", bnorm):
            add("R1_R8_KERNEL", "kernel missing ((wsu + x_sums[nr_safe]) << 7) epilogue term")

    # ---- Preserved legacy kernels ----
    _, full_smemb, body_smemb = slice_fn(u8, "imma_u8_c64_souter_smemb_decode_n8_kernel")
    if full_smemb is None:
        add("R1_PRESERVED_KERNELS", "existing imma_u8_c64_souter_smemb_decode_n8_kernel missing")
    else:
        if not re.search(r"static_assert\s*\(\s*N8\s*>=\s*2\s*&&\s*N8\s*<=\s*4\b", norm(body_smemb)):
            add("R1_PRESERVED_KERNELS", "existing souter_smemb N8 in [2..4] contract altered")
    _, full_souter, _ = slice_fn(u8, "imma_u8_c64_souter_decode_n8_kernel")
    if full_souter is None:
        add("R1_PRESERVED_KERNELS", "existing imma_u8_c64_souter_decode_n8_kernel missing")

    # ---- Host dispatch contract R5 ----
    _, _, host_body = slice_fn(u8, "imma_u8_decode_prequant")
    if host_body is None:
        add("R1_R8_HOST", "imma_u8_decode_prequant missing")
    else:
        hn = norm(host_body)
        pos_r8 = hn.find("musa_u8_dense_r8_smemb_enabled()")
        pos_128 = hn.find("dense_128cta_on")
        if pos_r8 < 0:
            add("R1_R8_HOST", "imma_u8_decode_prequant missing musa_u8_dense_r8_smemb_enabled() gate")
        else:
            if pos_128 < 0:
                add("R1_R8_HOST", "imma_u8_decode_prequant missing dense_128cta_on fallback block")
            elif pos_r8 > pos_128:
                add("R1_R8_HOST", "r8_smemb dispatch must precede dense_128cta_on")
            start = max(0, pos_r8 - 320)
            end = pos_128 if pos_128 > pos_r8 else min(len(hn), pos_r8 + 900)
            region = hn[start:end]
            for pat, desc in [
                (r"cx\.rows\s*>=\s*3\b", "cx.rows >= 3 (must not hijack rows 1..2)"),
                (r"cx\.rows\s*<=\s*8\b", "cx.rows <= 8 (must not hijack rows 9..32)"),
                (r"\(\s*n_pad\s*&\s*15[uU]?\s*\)\s*==\s*0", "(n_pad & 15) == 0"),
                (r"\(\s*w\.n_in\s*&\s*63[uU]?\s*\)\s*==\s*0", "(w.n_in & 63) == 0"),
                (r"reinterpret_cast\s*<\s*uintptr_t\s*>\s*\(\s*cx\.x_u32\s*\)\s*&\s*15[uU]?",
                 "16B alignment guard on cx.x_u32"),
                (r"blocks_\w+\s*=\s*n_pad\s*(?:>>\s*4|/\s*16)\b", "blocks = n_pad >> 4"),
            ]:
                if not re.search(pat, region):
                    add("R1_R8_HOST", f"host r8_smemb gate missing: {desc}")
            pat_dispatch_seq = (
                r"if\s*\(\s*cx\.rows\s*==\s*8\s*\)\s*\{[^}]*"
                r"imma_u8_c64_souter_smemb_n8_1_kernel\s*<\s*true\s*>\s*<<<\s*blocks_\w+\s*,\s*128\s*,\s*0\s*,\s*s\s*>>>"
                r"[^}]*\}\s*else\s*\{[^}]*"
                r"imma_u8_c64_souter_smemb_n8_1_kernel\s*<\s*false\s*>\s*<<<\s*blocks_\w+\s*,\s*128\s*,\s*0\s*,\s*s\s*>>>"
                r"[^}]*\}\s*return\s+true\s*;"
            )
            if not re.search(pat_dispatch_seq, region):
                add("R1_R8_HOST", "host r8_smemb must dispatch rows==8-><true>, else-><false> with <<<blocks,128,0,s>>> and return true")
        if "imma_u8_c64_souter_smemb_decode_n8_kernel" not in hn:
            add("R1_PRESERVED_KERNELS", "host dispatch for rows 9..32 souter_smemb missing")

    return errs


# ============================================================================
# R2 Mathematical 32-Bank SMEM Conflict & Bijection Proofs
# ============================================================================
def _max_mult(vals):
    return max(Counter(v % 32 for v in vals).values())


def r8_smemb_write_bijection_and_banks(mask_mode: str = "valid"):
    """Verify full 128-lane bijection and 32-bank conflict multiplicity on write."""
    all_slots = []
    max_warp_slot_mult = 0
    max_sub8_bank_mult = 0
    for warp in range(4):
        warp_slots = []
        for sub in range(4):
            sub_banks = []
            for u in range(8):
                lane = warp * 32 + sub * 8 + u
                bx_r = lane >> 4
                bx_q = lane & 15
                if mask_mode == "valid":
                    sw = bx_r & 7
                elif mask_mode == "none":
                    sw = 0
                elif mask_mode == "low2":
                    sw = bx_r & 3
                elif mask_mode == "x38_shift1":
                    sw = (bx_r >> 1) & 3
                else:
                    raise ValueError(mask_mode)
                wr = (bx_r << 4) | (bx_q ^ sw)
                all_slots.append(wr)
                warp_slots.append(wr)
                for word in range(4):
                    sub_banks.append((4 * wr + word) % 32)
            max_sub8_bank_mult = max(max_sub8_bank_mult, _max_mult(sub_banks))
        max_warp_slot_mult = max(max_warp_slot_mult, _max_mult(warp_slots))
    is_bijection = (sorted(all_slots) == list(range(128)))
    return is_bijection, max_warp_slot_mult, max_sub8_bank_mult


def r8_smemb_read_bank_conflicts(mask_mode: str = "valid") -> int:
    """Word-level 32-bank conflict multiplicity across all (ks, j) for 32-lane B-warp."""
    worst = 0
    for ks in range(4):
        q0 = ks << 2
        for j in range(4):
            banks = []
            for lane in range(32):
                b_c8 = lane >> 2
                b_k4 = lane & 3
                if mask_mode == "valid":
                    sw = b_c8 & 7
                elif mask_mode == "none":
                    sw = 0
                elif mask_mode == "low2":
                    sw = b_c8 & 3
                elif mask_mode == "x38_shift1":
                    sw = (b_c8 >> 1) & 3
                else:
                    raise ValueError(mask_mode)
                idx_u32 = (((b_c8 << 4) | ((q0 | j) ^ sw)) << 2) | b_k4
                banks.append(idx_u32 % 32)
            worst = max(worst, _max_mult(banks))
    return worst


# ============================================================================
# R1 Subprocess Env Probe Template
# ============================================================================
ENV_PROBE_TEMPLATE = r'''
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#ifdef __linux__
#include <sys/prctl.h>
#endif

@FN_ENV@

int main() {
#ifdef __linux__
    prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
#endif
    const bool r = musa_u8_dense_r8_smemb_enabled();
    std::printf("%d\n", r ? 1 : 0);
    return 0;
}
'''


# ============================================================================
# R3 + R4 + R6 Dual-Mode 128-Fiber C++20 UBSan Oracle + mprotect OOB + Dynamic Mutants
# ============================================================================
def bind_smem_for_poisoning(kernel_src: str, pool_name: str) -> str:
    """Bind __shared__ uint4 s_x[128] to an external alignas(16) backing array so
    every CTA starts with 0xA5-poisoned shared memory under arbitrary fiber schedules,
    while preserving exact sizeof(s_x) == 2048 for static_assert."""
    def repl(m):
        var = m.group(1)
        return f"uint4 (&{var})[128] = {pool_name};"
    out, n = re.subn(r"__shared__\s+uint4\s+(\w+)\s*\[\s*128\s*\]\s*;", repl, kernel_src, count=1)
    if n != 1:
        raise AssertionError("could not bind __shared__ uint4 s_x[128] for SMEM poisoning")
    return out


ORACLE_PRELUDE = r'''
#define _GNU_SOURCE
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <stdexcept>
#include <ucontext.h>
#include <sys/mman.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static

using std::size_t;

struct Dim3 { int x, y, z; };
static Dim3 threadIdx{0, 0, 0};
static Dim3 blockIdx{0, 0, 0};

struct alignas(16) uint4 {
    uint32_t x, y, z, w;
    uint4() = default;
    uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) : x(a), y(b), z(c), w(d) {}
};
static inline uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return uint4(a, b, c, d);
}

// 2,048 B shared memory pool poisoned to 0xA5 before every CTA launch.
alignas(16) static uint4 g_smem_pool[128];

static constexpr int kFib = 128;
static constexpr size_t kStackSz = 128 * 1024;
struct Fiber {
    ucontext_t ctx;
    char* stack;
    int state; // 0=ready, 1=barrier(__syncthreads), 2=done, 3=imma_rendezvous
};
static Fiber g_fib[kFib];
static ucontext_t g_sched_ctx;
static void (*g_kernel_fn)() = nullptr;
static int g_current_lane = 0;
static long long g_swaps = 0;
static int g_deadlock = 0;
static bool g_stacks_ready = false;

// Dual-mode IMMA engine:
//   g_imma_mode == 0: Non-commutative lane-sensitive hash (NO implicit barrier! catches missing WAR/RAW barriers)
//   g_imma_mode == 1: True 128-lane collective m16n8k16 U8xU8 hardware MMA (catches all math/layout/bias/padding bugs)
static int g_imma_mode = 0;
static long long g_imma_issues = 0;
static int g_check_rows = 8;
static bool g_inactive_b_poison_err = false;
static uint32_t g_imma_a[kFib];
static uint32_t g_imma_b[kFib];
static int32_t* g_imma_out[kFib];
static int32_t g_imma_acc_in[kFib];

static void sched_alloc_stacks() {
    if (g_stacks_ready) return;
    for (int i = 0; i < kFib; ++i) {
        void* p = mmap(nullptr, kStackSz, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) { std::perror("mmap stack"); std::abort(); }
        g_fib[i].stack = static_cast<char*>(p);
    }
    g_stacks_ready = true;
}

static void fiber_entry() {
    const int lane = g_current_lane;
    g_kernel_fn();
    g_fib[lane].state = 2;
    swapcontext(&g_fib[lane].ctx, &g_sched_ctx);
    std::abort();
}

static inline void __syncthreads() {
    const int lane = g_current_lane;
    g_fib[lane].state = 1;
    swapcontext(&g_fib[lane].ctx, &g_sched_ctx);
}

static void execute_collective_m16n8k16() {
    // Hardware layout:
    //   A[r16 in 0..15][k4 in 0..3] from lane_a = (r16 << 2) | k4 (4 u8 bytes LE)
    //   B[c8  in 0..7 ][k4 in 0..3] from lane_b = (c8  << 2) | k4 (4 u8 bytes LE)
    //   C/D[r16, c8] in lane = (r16 << 3) | c8
    for (int c8 = g_check_rows; c8 < 8; ++c8) {
        for (int k4 = 0; k4 < 4; ++k4) {
            if (g_imma_b[(c8 << 2) | k4] != 0x80808080u) {
                g_inactive_b_poison_err = true;
            }
        }
    }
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
            *g_imma_out[lane] = static_cast<int32_t>(uint32_t(g_imma_acc_in[lane]) + dot);
        }
    }
}

static void __musa_imma_m16n8k16_mma(int32_t* out, const int32_t* a, const int32_t* b, int32_t* acc,
                                     int, int, int, bool, int, int) {
    const int lane = threadIdx.x;
    const uint32_t av = static_cast<uint32_t>(*a);
    const uint32_t bv = static_cast<uint32_t>(*b);
    ++g_imma_issues;
    if (g_imma_mode == 0) {
        // Non-commutative lane-sensitive hash with NO implicit barrier (exposes WAR/RAW races!).
        const uint32_t cv = static_cast<uint32_t>(*acc);
        uint32_t h = cv * 0x9e3779b1u + av * 0x85ebca6bu + bv * 0xc2b2ae35u
                   + static_cast<uint32_t>(lane + 1) * 0x27d4eb2fu;
        h ^= h >> 15;
        h *= 0x2c1b3c6du;
        h ^= h >> 12;
        *out = static_cast<int32_t>(h);
        if (lane < 32 && (lane >> 2) >= g_check_rows && bv != 0x80808080u) {
            g_inactive_b_poison_err = true;
        }
        return;
    }
    // Collective hardware m16n8k16 mode
    g_imma_a[lane] = av;
    g_imma_b[lane] = bv;
    g_imma_out[lane] = out;
    g_imma_acc_in[lane] = *acc;
    g_fib[lane].state = 3;
    swapcontext(&g_fib[lane].ctx, &g_sched_ctx);
}

static void run_cta(void (*launcher)(), int bx, int sched_mode, bool poison_smem = true) {
    sched_alloc_stacks();
    if (poison_smem) {
        std::memset(g_smem_pool, 0xA5, sizeof(g_smem_pool));
    }
    g_kernel_fn = launcher;
    g_deadlock = 0;
    g_swaps = 0;
    blockIdx = {bx, 0, 0};
    for (int i = 0; i < kFib; ++i) {
        g_fib[i].state = 0;
        if (getcontext(&g_fib[i].ctx) != 0) { std::perror("getcontext"); std::abort(); }
        g_fib[i].ctx.uc_stack.ss_sp = g_fib[i].stack;
        g_fib[i].ctx.uc_stack.ss_size = kStackSz;
        g_fib[i].ctx.uc_link = &g_sched_ctx;
        makecontext(&g_fib[i].ctx, fiber_entry, 0);
    }
    int phase = 0;
    while (true) {
        int ready = 0, barr = 0, done = 0, imma_wait = 0;
        for (int i = 0; i < kFib; ++i) {
            if (g_fib[i].state == 0) ++ready;
            else if (g_fib[i].state == 1) ++barr;
            else if (g_fib[i].state == 2) ++done;
            else if (g_fib[i].state == 3) ++imma_wait;
        }
        if (done == kFib) break;
        if (g_swaps > 80000000LL) { g_deadlock = 1; break; }
        if (ready == 0) {
            if (barr == kFib) {
                for (int i = 0; i < kFib; ++i) g_fib[i].state = 0;
                ++phase;
                continue;
            }
            if (imma_wait == kFib) {
                execute_collective_m16n8k16();
                for (int i = 0; i < kFib; ++i) g_fib[i].state = 0;
                ++phase;
                continue;
            }
            g_deadlock = 1;
            break;
        }
        int pick = -1;
        if (sched_mode == 0) {
            for (int i = 0; i < kFib; ++i) if (g_fib[i].state == 0) { pick = i; break; }
        } else if (sched_mode == 1) {
            for (int i = kFib - 1; i >= 0; --i) if (g_fib[i].state == 0) { pick = i; break; }
        } else {
            const int start = (phase * 37 + 11) & (kFib - 1);
            for (int k = 0; k < kFib; ++k) {
                const int idx = (start + k * 53) & (kFib - 1);
                if (g_fib[idx].state == 0) { pick = idx; break; }
            }
        }
        if (pick < 0) { g_deadlock = 1; break; }
        g_current_lane = pick;
        threadIdx = {pick, 0, 0};
        swapcontext(&g_sched_ctx, &g_fib[pick].ctx);
        ++g_swaps;
    }
    if (g_deadlock) throw std::runtime_error("fiber barrier/IMMA deadlock (divergent sync)");
}
'''

ORACLE_MAIN = r'''
struct R8Args {
    const uint4* w;
    const float* ws;
    const uint32_t* wsums;
    const uint32_t* x;
    const float* xs;
    const uint32_t* xsums;
    float* y;
    float out_scale;
    int logical_n_out;
    int k;
    int rows;
};
static R8Args g_a{};

template <bool FF>
static void launch_ref_souter() {
    imma_u8_c64_souter_decode_n8_kernel<1, FF>(
        g_a.w, g_a.ws, g_a.wsums, g_a.x, g_a.xs, g_a.xsums,
        g_a.y, g_a.out_scale, g_a.logical_n_out, g_a.k, g_a.rows);
}

template <bool FF>
static void launch_new_r8() {
    imma_u8_c64_souter_smemb_n8_1_kernel<FF>(
        g_a.w, g_a.ws, g_a.wsums, g_a.x, g_a.xs, g_a.xsums,
        g_a.y, g_a.out_scale, g_a.logical_n_out, g_a.k, g_a.rows);
}

// Dynamic mutant launchers (isolated namespaces)
template <bool FF> static void launch_dm_drop_war() {
    dm_drop_war::imma_u8_c64_souter_smemb_n8_1_kernel<FF>(
        g_a.w, g_a.ws, g_a.wsums, g_a.x, g_a.xs, g_a.xsums,
        g_a.y, g_a.out_scale, g_a.logical_n_out, g_a.k, g_a.rows);
}
template <bool FF> static void launch_dm_bad_swizzle() {
    dm_bad_swizzle::imma_u8_c64_souter_smemb_n8_1_kernel<FF>(
        g_a.w, g_a.ws, g_a.wsums, g_a.x, g_a.xs, g_a.xsums,
        g_a.y, g_a.out_scale, g_a.logical_n_out, g_a.k, g_a.rows);
}
template <bool FF> static void launch_dm_drop_q_abs() {
    dm_drop_q_abs::imma_u8_c64_souter_smemb_n8_1_kernel<FF>(
        g_a.w, g_a.ws, g_a.wsums, g_a.x, g_a.xs, g_a.xsums,
        g_a.y, g_a.out_scale, g_a.logical_n_out, g_a.k, g_a.rows);
}
template <bool FF> static void launch_dm_drop_nr_safe() {
    dm_drop_nr_safe::imma_u8_c64_souter_smemb_n8_1_kernel<FF>(
        g_a.w, g_a.ws, g_a.wsums, g_a.x, g_a.xs, g_a.xsums,
        g_a.y, g_a.out_scale, g_a.logical_n_out, g_a.k, g_a.rows);
}
template <bool FF> static void launch_dm_drop_bx_r_safe() {
    dm_drop_bx_r_safe::imma_u8_c64_souter_smemb_n8_1_kernel<FF>(
        g_a.w, g_a.ws, g_a.wsums, g_a.x, g_a.xs, g_a.xsums,
        g_a.y, g_a.out_scale, g_a.logical_n_out, g_a.k, g_a.rows);
}
template <bool FF> static void launch_dm_drop_bias() {
    dm_drop_bias::imma_u8_c64_souter_smemb_n8_1_kernel<FF>(
        g_a.w, g_a.ws, g_a.wsums, g_a.x, g_a.xs, g_a.xsums,
        g_a.y, g_a.out_scale, g_a.logical_n_out, g_a.k, g_a.rows);
}
template <bool FF> static void launch_dm_wrong_wsum() {
    dm_wrong_wsum::imma_u8_c64_souter_smemb_n8_1_kernel<FF>(
        g_a.w, g_a.ws, g_a.wsums, g_a.x, g_a.xs, g_a.xsums,
        g_a.y, g_a.out_scale, g_a.logical_n_out, g_a.k, g_a.rows);
}
template <bool FF> static void launch_dm_drop_kt_next() {
    dm_drop_kt_next::imma_u8_c64_souter_smemb_n8_1_kernel<FF>(
        g_a.w, g_a.ws, g_a.wsums, g_a.x, g_a.xs, g_a.xsums,
        g_a.y, g_a.out_scale, g_a.logical_n_out, g_a.k, g_a.rows);
}
template <bool FF> static void launch_dm_drop_mr_guard() {
    dm_drop_mr_guard::imma_u8_c64_souter_smemb_n8_1_kernel<FF>(
        g_a.w, g_a.ws, g_a.wsums, g_a.x, g_a.xs, g_a.xsums,
        g_a.y, g_a.out_scale, g_a.logical_n_out, g_a.k, g_a.rows);
}
template <bool FF> static void launch_dm_drop_neutral_fill() {
    dm_drop_neutral_fill::imma_u8_c64_souter_smemb_n8_1_kernel<FF>(
        g_a.w, g_a.ws, g_a.wsums, g_a.x, g_a.xs, g_a.xsums,
        g_a.y, g_a.out_scale, g_a.logical_n_out, g_a.k, g_a.rows);
}

static uint32_t g_rng = 0x2468ace1u;
static uint32_t next_u32() {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}
static float next_scale() {
    const uint32_t r = next_u32();
    const float base = 0.0625f + float(r & 0xFFFFu) * (1.0f / 32768.0f);
    return (r & 0x80000000u) ? -base : base;
}

// Pack raw u8[n_pad][k] directly into exact Contig64 layout from imma_repack.hpp.
static void pack_contig64(const std::vector<uint8_t>& w_raw, int n_pad, int k, std::vector<uint4>& w64) {
    const int k64 = k >> 6;
    const size_t total_u4 = size_t(n_pad >> 6) * size_t(k64) * 256u;
    w64.assign(total_u4, make_uint4(0u, 0u, 0u, 0u));
    uint32_t* w_u32 = reinterpret_cast<uint32_t*>(w64.data());
    for (int r = 0; r < n_pad; ++r) {
        const int b64 = r >> 6;
        const int sub = (r >> 4) & 3;
        const int r16 = r & 15;
        const uint8_t* rowp = w_raw.data() + size_t(r) * size_t(k);
        for (int kt = 0; kt < k64; ++kt) {
            for (int ks = 0; ks < 4; ++ks) {
                for (int k4 = 0; k4 < 4; ++k4) {
                    const int c = (kt << 6) | (ks << 4) | (k4 << 2);
                    const uint32_t word = uint32_t(rowp[c + 0])
                                        | (uint32_t(rowp[c + 1]) << 8)
                                        | (uint32_t(rowp[c + 2]) << 16)
                                        | (uint32_t(rowp[c + 3]) << 24);
                    const int lane = (r16 << 2) | k4;
                    const size_t u4_idx = ((size_t(b64) * size_t(k64) + size_t(kt)) * 4u + size_t(sub)) * 64u + size_t(lane);
                    w_u32[u4_idx * 4u + size_t(ks)] = word;
                }
            }
        }
    }
}

struct CaseSpec {
    int rows;
    int k;
    int n_pad;
    int logical_n_out;
    float out_scale;
    int pattern; // 0=random, 1=all_zero_u8(0x80), 2=all_max(0xFF), 3=all_min(0x00), 4=alt_00_FF
    int seed;
    bool sample_ctas; // true for huge shapes (k>=2048 or n_pad>=2048): run first/mid/last CTAs
};

static std::vector<int> select_ctas(int blocks, bool sample) {
    std::vector<int> out;
    if (!sample || blocks <= 8) {
        for (int b = 0; b < blocks; ++b) out.push_back(b);
        return out;
    }
    const int cand[] = {0, 1, 3, 4, blocks / 2 - 1, blocks / 2, blocks - 2, blocks - 1};
    for (int b : cand) {
        if (b >= 0 && b < blocks && std::find(out.begin(), out.end(), b) == out.end()) {
            out.push_back(b);
        }
    }
    return out;
}

static std::string run_dual_oracle_case(
    const CaseSpec& cs,
    void (*fn_true)(),
    void (*fn_false)(),
    bool run_scalar_ground_truth,
    bool run_hash_vs_souter)
{
    const int rows = cs.rows;
    const int k = cs.k;
    const int n_pad = cs.n_pad;
    const int logical = cs.logical_n_out;
    const int k64 = k >> 6;
    const int k_u32 = k >> 2;
    const int blocks = n_pad >> 4;
    const bool ff = (rows == 8);
    const std::vector<int> ctas = select_ctas(blocks, cs.sample_ctas);

    g_rng = 0x2468ace1u ^ uint32_t(cs.seed * 0x9e3779b1u);

    std::vector<uint8_t> w_raw(size_t(n_pad) * size_t(k));
    std::vector<uint8_t> x_raw(size_t(rows) * size_t(k));
    for (size_t i = 0; i < w_raw.size(); ++i) {
        if (cs.pattern == 1) w_raw[i] = 0x80u;
        else if (cs.pattern == 2) w_raw[i] = 0xFFu;
        else if (cs.pattern == 3) w_raw[i] = 0x00u;
        else if (cs.pattern == 4) w_raw[i] = (i & 1u) ? 0xFFu : 0x00u;
        else w_raw[i] = static_cast<uint8_t>(next_u32() & 0xFFu);
    }
    for (size_t i = 0; i < x_raw.size(); ++i) {
        if (cs.pattern == 1) x_raw[i] = 0x80u;
        else if (cs.pattern == 2) x_raw[i] = 0xFFu;
        else if (cs.pattern == 3) x_raw[i] = 0x00u;
        else if (cs.pattern == 4) x_raw[i] = (i & 1u) ? 0x00u : 0xFFu;
        else x_raw[i] = static_cast<uint8_t>(next_u32() & 0xFFu);
    }

    std::vector<uint4> w64;
    pack_contig64(w_raw, n_pad, k, w64);

    std::vector<uint32_t> x_u32(size_t(rows) * size_t(k_u32));
    std::vector<uint32_t> x_sums(rows, 0u);
    for (int r = 0; r < rows; ++r) {
        uint32_t s = 0u;
        for (int c = 0; c < k; c += 4) {
            const uint8_t b0 = x_raw[size_t(r) * size_t(k) + size_t(c + 0)];
            const uint8_t b1 = x_raw[size_t(r) * size_t(k) + size_t(c + 1)];
            const uint8_t b2 = x_raw[size_t(r) * size_t(k) + size_t(c + 2)];
            const uint8_t b3 = x_raw[size_t(r) * size_t(k) + size_t(c + 3)];
            s += uint32_t(b0) + uint32_t(b1) + uint32_t(b2) + uint32_t(b3);
            x_u32[size_t(r) * size_t(k_u32) + size_t(c >> 2)] =
                uint32_t(b0) | (uint32_t(b1) << 8) | (uint32_t(b2) << 16) | (uint32_t(b3) << 24);
        }
        x_sums[r] = s;
    }

    std::vector<uint32_t> w_sums(n_pad, 0u);
    for (int m = 0; m < n_pad; ++m) {
        uint32_t s = 0u;
        for (int c = 0; c < k; ++c) s += uint32_t(w_raw[size_t(m) * size_t(k) + size_t(c)]);
        w_sums[m] = s;
    }

    std::vector<float> w_scales(n_pad), x_scales(rows);
    for (int m = 0; m < n_pad; ++m) w_scales[m] = next_scale();
    for (int r = 0; r < rows; ++r) x_scales[r] = next_scale();

    const size_t y_n = size_t(rows) * size_t(logical);
    const float kCanary = -7.25f;

    // 1. Pure scalar mathematical ground-truth vs collective hardware m16n8k16
    if (run_scalar_ground_truth) {
        std::vector<float> y_scalar(y_n, kCanary);
        for (int bx : ctas) {
            for (int r16 = 0; r16 < 16; ++r16) {
                const int mr = bx * 16 + r16;
                if (mr >= logical) continue;
                const float ws = w_scales[mr] * cs.out_scale;
                for (int nr = 0; nr < rows; ++nr) {
                    int64_t sdot = 0;
                    for (int c = 0; c < k; ++c) {
                        const int64_t wv = int64_t(w_raw[size_t(mr) * size_t(k) + size_t(c)]) - 128;
                        const int64_t xv = int64_t(x_raw[size_t(nr) * size_t(k) + size_t(c)]) - 128;
                        sdot += wv * xv;
                    }
                    const int32_t d = static_cast<int32_t>(sdot);
                    y_scalar[size_t(nr) * size_t(logical) + size_t(mr)] = float(d) * (ws * x_scales[nr]);
                }
            }
        }

        const int n_modes = cs.sample_ctas ? 2 : 3; // Forward + Reverse (plus Shuffle for full cases)
        for (int mode = 0; mode < n_modes; ++mode) {
            std::vector<float> y_got(y_n, kCanary);
            g_imma_mode = 1;
            g_imma_issues = 0;
            g_check_rows = rows;
            g_inactive_b_poison_err = false;
            const long long exp_issues = (long long)ctas.size() * 128LL * 4LL * (long long)k64;
            for (int bx : ctas) {
                g_a = {w64.data(), w_scales.data(), w_sums.data(), x_u32.data(), x_scales.data(), x_sums.data(),
                       y_got.data(), cs.out_scale, logical, k, rows};
                run_cta(ff ? fn_true : fn_false, bx, mode, true);
            }
            if (g_inactive_b_poison_err) {
                return "scalar mode " + std::to_string(mode) + ": inactive B-slot received non-0x80808080 (SMEM poison leak)";
            }
            if (g_imma_issues != exp_issues) {
                return "scalar mode " + std::to_string(mode) + ": issue mismatch got=" +
                       std::to_string(g_imma_issues) + " exp=" + std::to_string(exp_issues);
            }
            if (std::memcmp(y_scalar.data(), y_got.data(), y_n * sizeof(float)) != 0) {
                for (size_t i = 0; i < y_n; ++i) {
                    if (std::memcmp(&y_scalar[i], &y_got[i], sizeof(float)) != 0) {
                        uint32_t u_exp = 0, u_got = 0;
                        std::memcpy(&u_exp, &y_scalar[i], 4);
                        std::memcpy(&u_got, &y_got[i], 4);
                        return "scalar 0-ULP mismatch mode=" + std::to_string(mode) + " idx=" + std::to_string(i) +
                               " exp=" + std::to_string(y_scalar[i]) + "(0x" + std::to_string(u_exp) +
                               ") got=" + std::to_string(y_got[i]) + "(0x" + std::to_string(u_got) + ")";
                    }
                }
                return "scalar 0-ULP mismatch";
            }
        }
    }

    // 2. Non-commutative Hash IMMA (NO implicit barrier) vs live souter_decode_n8_kernel<1, FF>
    if (run_hash_vs_souter) {
        std::vector<float> y_ref(y_n, kCanary);
        g_imma_mode = 0;
        g_imma_issues = 0;
        g_check_rows = rows;
        g_inactive_b_poison_err = false;
        const long long exp_issues = (long long)ctas.size() * 128LL * 4LL * (long long)k64;
        for (int bx : ctas) {
            g_a = {w64.data(), w_scales.data(), w_sums.data(), x_u32.data(), x_scales.data(), x_sums.data(),
                   y_ref.data(), cs.out_scale, logical, k, rows};
            run_cta(ff ? &launch_ref_souter<true> : &launch_ref_souter<false>, bx, 0, false);
        }
        if (g_imma_issues != exp_issues) {
            return "ref souter issue mismatch got=" + std::to_string(g_imma_issues) +
                   " exp=" + std::to_string(exp_issues);
        }
        for (int mode = 0; mode < 3; ++mode) {
            std::vector<float> y_got(y_n, kCanary);
            g_imma_mode = 0;
            g_imma_issues = 0;
            g_check_rows = rows;
            g_inactive_b_poison_err = false;
            for (int bx : ctas) {
                g_a = {w64.data(), w_scales.data(), w_sums.data(), x_u32.data(), x_scales.data(), x_sums.data(),
                       y_got.data(), cs.out_scale, logical, k, rows};
                run_cta(ff ? fn_true : fn_false, bx, mode, true);
            }
            if (g_inactive_b_poison_err) {
                return "hash mode " + std::to_string(mode) + ": inactive B-slot poison leak";
            }
            if (g_imma_issues != exp_issues) {
                return "hash mode " + std::to_string(mode) + ": issue mismatch got=" +
                       std::to_string(g_imma_issues) + " exp=" + std::to_string(exp_issues);
            }
            if (std::memcmp(y_ref.data(), y_got.data(), y_n * sizeof(float)) != 0) {
                for (size_t i = 0; i < y_n; ++i) {
                    if (std::memcmp(&y_ref[i], &y_got[i], sizeof(float)) != 0) {
                        return "hash vs souter mismatch mode=" + std::to_string(mode) +
                               " idx=" + std::to_string(i);
                    }
                }
                return "hash vs souter mismatch";
            }
        }
    }
    return "";
}

struct GuardedBuf {
    char* base = nullptr;
    size_t total = 0;
    void* ptr = nullptr;
    void alloc_tail(size_t bytes, size_t align_bytes) {
        const size_t page = 4096;
        // Ensure (page_end - bytes) satisfies align_bytes by shifting base inside page if needed
        const size_t data_pages = (bytes + page - 1) / page;
        total = (data_pages + 1) * page;
        base = static_cast<char*>(mmap(nullptr, total, PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (base == MAP_FAILED) { std::perror("mmap tail"); std::abort(); }
        char* guard = base + data_pages * page;
        if (mprotect(guard, page, PROT_NONE) != 0) { std::perror("mprotect tail"); std::abort(); }
        char* p = guard - bytes;
        if ((reinterpret_cast<uintptr_t>(p) & (align_bytes - 1)) != 0) {
            std::fprintf(stderr, "alignment invariant violated\n");
            std::abort();
        }
        ptr = p;
    }
    void alloc_both(size_t bytes, size_t align_bytes) {
        // Pre-guard page + data pages + post-guard page (buffer flush against post-guard).
        const size_t page = 4096;
        const size_t data_pages = (bytes + page - 1) / page;
        total = (data_pages + 2) * page;
        base = static_cast<char*>(mmap(nullptr, total, PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (base == MAP_FAILED) { std::perror("mmap both"); std::abort(); }
        if (mprotect(base, page, PROT_NONE) != 0) { std::perror("mprotect pre"); std::abort(); }
        char* post_guard = base + (data_pages + 1) * page;
        if (mprotect(post_guard, page, PROT_NONE) != 0) { std::perror("mprotect post"); std::abort(); }
        char* p = post_guard - bytes;
        if ((reinterpret_cast<uintptr_t>(p) & (align_bytes - 1)) != 0) {
            std::fprintf(stderr, "alignment invariant violated\n");
            std::abort();
        }
        ptr = p;
    }
    ~GuardedBuf() {
        if (base && base != MAP_FAILED) munmap(base, total);
    }
};

static int run_oob_suite(int rows, int k, int n_pad, int logical,
                         void (*fn_true)(), void (*fn_false)(), int mode) {
    const int k64 = k >> 6;
    const int k_u32 = k >> 2;
    const int blocks = n_pad >> 4;
    const bool ff = (rows == 8);

    // Every single input & output buffer is tightly abutted against a PROT_NONE guard page!
    GuardedBuf gb_w, gb_ws, gb_wsu, gb_x, gb_xs, gb_xsu, gb_y;
    const size_t w_n = size_t(n_pad >> 6) * size_t(k64) * 256u;
    gb_w.alloc_tail(w_n * sizeof(uint4), 16);
    gb_ws.alloc_tail(size_t(logical) * sizeof(float), 4);
    gb_wsu.alloc_tail(size_t(logical) * sizeof(uint32_t), 4);
    gb_x.alloc_tail(size_t(rows) * size_t(k_u32) * sizeof(uint32_t), 16);
    gb_xs.alloc_tail(size_t(rows) * sizeof(float), 4);
    gb_xsu.alloc_tail(size_t(rows) * sizeof(uint32_t), 4);
    gb_y.alloc_both(size_t(rows) * size_t(logical) * sizeof(float), 4);

    auto* w = static_cast<uint4*>(gb_w.ptr);
    auto* ws = static_cast<float*>(gb_ws.ptr);
    auto* wsu = static_cast<uint32_t*>(gb_wsu.ptr);
    auto* x = static_cast<uint32_t*>(gb_x.ptr);
    auto* xs = static_cast<float*>(gb_xs.ptr);
    auto* xsu = static_cast<uint32_t*>(gb_xsu.ptr);
    auto* y = static_cast<float*>(gb_y.ptr);

    for (size_t i = 0; i < w_n; ++i) w[i] = make_uint4(0x81828384u, 0x7f7e7d7cu, 0x90919293u, 0x60616263u);
    for (int i = 0; i < logical; ++i) { ws[i] = 0.5f; wsu[i] = uint32_t(k) * 128u; }
    for (size_t i = 0; i < size_t(rows) * size_t(k_u32); ++i) x[i] = 0x81818181u;
    for (int i = 0; i < rows; ++i) { xs[i] = 0.25f; xsu[i] = uint32_t(k) * 129u; }
    for (size_t i = 0; i < size_t(rows) * size_t(logical); ++i) y[i] = 0.0f;

    g_imma_mode = 1;
    g_check_rows = rows;
    g_inactive_b_poison_err = false;
    for (int bx = 0; bx < blocks; ++bx) {
        g_a = {w, ws, wsu, x, xs, xsu, y, 1.0f, logical, k, rows};
        run_cta(ff ? fn_true : fn_false, bx, mode, true);
    }
    if (g_inactive_b_poison_err) {
        std::fprintf(stderr, "OOB test detected inactive B-slot poison\n");
        return 1;
    }
    std::printf("OOB_OK\n");
    return 0;
}

int main(int argc, char** argv) {
#ifdef __linux__
    prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
#endif
    try {
        if (argc >= 2 && std::strcmp(argv[1], "--oob-witness") == 0) {
            // Positive witness: prove mprotect(PROT_NONE) guard page actually raises SIGSEGV on 1-word OOB read.
            GuardedBuf gb;
            gb.alloc_tail(16, 16);
            volatile uint32_t* p = static_cast<volatile uint32_t*>(gb.ptr);
            volatile uint32_t v = p[4]; // 16 bytes past start -> first byte of PROT_NONE guard page!
            (void)v;
            return 0;
        }
        if (argc >= 2 && std::strcmp(argv[1], "--oob") == 0) {
            if (argc < 7) return 2;
            const int rows = std::atoi(argv[2]);
            const int k = std::atoi(argv[3]);
            const int n_pad = std::atoi(argv[4]);
            const int logical = std::atoi(argv[5]);
            const char* which = argv[6];
            if (std::strcmp(which, "live") == 0) {
                return run_oob_suite(rows, k, n_pad, logical, &launch_new_r8<true>, &launch_new_r8<false>, 1);
            } else if (std::strcmp(which, "dm_drop_q_abs") == 0) {
                return run_oob_suite(rows, k, n_pad, logical, &launch_dm_drop_q_abs<true>, &launch_dm_drop_q_abs<false>, 1);
            } else if (std::strcmp(which, "dm_drop_nr_safe") == 0) {
                return run_oob_suite(rows, k, n_pad, logical, &launch_dm_drop_nr_safe<true>, &launch_dm_drop_nr_safe<false>, 1);
            } else if (std::strcmp(which, "dm_drop_bx_r_safe") == 0) {
                return run_oob_suite(rows, k, n_pad, logical, &launch_dm_drop_bx_r_safe<true>, &launch_dm_drop_bx_r_safe<false>, 1);
            } else if (std::strcmp(which, "dm_drop_kt_next") == 0) {
                return run_oob_suite(rows, k, n_pad, logical, &launch_dm_drop_kt_next<true>, &launch_dm_drop_kt_next<false>, 1);
            } else if (std::strcmp(which, "dm_drop_mr_guard") == 0) {
                return run_oob_suite(rows, k, n_pad, logical, &launch_dm_drop_mr_guard<true>, &launch_dm_drop_mr_guard<false>, 1);
            }
            return 2;
        }
        if (argc >= 3 && std::strcmp(argv[1], "--mutant") == 0) {
            const char* m = argv[2];
            if (std::strcmp(m, "dm_drop_war") == 0) {
                // Multi-pass k=320 (k64=5 -> 2 passes) in Hash Mode Reverse/Shuffle must catch missing WAR barrier.
                CaseSpec cs{5, 320, 64, 64, 1.0f, 0, 101, false};
                std::string err = run_dual_oracle_case(cs, &launch_dm_drop_war<true>, &launch_dm_drop_war<false>, false, true);
                if (err.empty()) { std::fprintf(stderr, "SURVIVED dm_drop_war\n"); return 1; }
                std::printf("KILLED dm_drop_war: %s\n", err.c_str());
                return 0;
            }
            if (std::strcmp(m, "dm_bad_swizzle") == 0) {
                CaseSpec cs{7, 192, 64, 64, 1.0f, 0, 102, false};
                std::string err = run_dual_oracle_case(cs, &launch_dm_bad_swizzle<true>, &launch_dm_bad_swizzle<false>, true, false);
                if (err.empty()) { std::fprintf(stderr, "SURVIVED dm_bad_swizzle\n"); return 1; }
                std::printf("KILLED dm_bad_swizzle: %s\n", err.c_str());
                return 0;
            }
            if (std::strcmp(m, "dm_drop_bias") == 0) {
                CaseSpec cs{4, 128, 64, 64, 1.0f, 0, 103, false};
                std::string err = run_dual_oracle_case(cs, &launch_dm_drop_bias<true>, &launch_dm_drop_bias<false>, true, false);
                if (err.empty()) { std::fprintf(stderr, "SURVIVED dm_drop_bias\n"); return 1; }
                std::printf("KILLED dm_drop_bias: %s\n", err.c_str());
                return 0;
            }
            if (std::strcmp(m, "dm_wrong_wsum") == 0) {
                CaseSpec cs{8, 128, 64, 64, 1.0f, 0, 104, false};
                std::string err = run_dual_oracle_case(cs, &launch_dm_wrong_wsum<true>, &launch_dm_wrong_wsum<false>, true, false);
                if (err.empty()) { std::fprintf(stderr, "SURVIVED dm_wrong_wsum\n"); return 1; }
                std::printf("KILLED dm_wrong_wsum: %s\n", err.c_str());
                return 0;
            }
            if (std::strcmp(m, "dm_drop_neutral_fill") == 0) {
                // Skip writing 0x80808080u for inactive rows (rows=3 < 8): 0xA5 SMEM poison MUST be caught!
                CaseSpec cs{3, 128, 64, 64, 1.0f, 0, 105, false};
                std::string err = run_dual_oracle_case(cs, &launch_dm_drop_neutral_fill<true>, &launch_dm_drop_neutral_fill<false>, true, false);
                if (err.empty()) { std::fprintf(stderr, "SURVIVED dm_drop_neutral_fill\n"); return 1; }
                std::printf("KILLED dm_drop_neutral_fill: %s\n", err.c_str());
                return 0;
            }
            return 2;
        }

        // Main CCT matrix covering Algorithm G axes:
        //   rows {3,4,5,6,7,8} x k {64,128,192,256,320,512,2048,6144}
        //   x logical_n_out {64,100,512,2048,2560,12288}
        //   x out_scale & numeric patterns (random, all-0x80, all-0xFF, all-0x00, alt)
        const CaseSpec cases[] = {
            // Non-256-multiple single-pass & multi-pass tails across all rows in [3..8]
            {3,   64,    64,    64,    1.0f,    0,  1, false},
            {4,  128,   128,   100,   -0.75f,   0,  2, false},
            {5,  192,   128,   100,    0.37f,   0,  3, false},
            {6,  256,    64,    64,   -1.75f,   0,  4, false},
            {7,  320,   128,   100,    127.5f,  0,  5, false}, // multi-pass WAR + non-256 tail + logical<n_pad!
            {8,   64,    64,    64,    1e-4f,   0,  6, false}, // FIXED_FULL=true + k=64 tail!
            {8,  192,   128,   100,    0.0f,    0,  7, false}, // FIXED_FULL=true + out_scale==0.0f
            {8,  320,    64,    64,   -1.0f,    0,  8, false}, // FIXED_FULL=true + multi-pass WAR + tail
            // Numeric extremes: all-zero(0x80), all-max(0xFF), all-min(0x00), alternating 0x00/0xFF
            {3,  256,    64,    64,    1.0f,    1,  9, false},
            {5,  320,    64,    64,   -1.25f,   2, 10, false},
            {7,  192,    64,    64,    0.5f,    3, 11, false},
            {8,  512,    64,    64,   -0.25f,   4, 12, false},
            // Production shapes: logical_n_out in {512, 2048, 2560, 12288}, k in {512, 2048, 6144}
            {4,  512,   512,   512,    0.85f,   0, 13, true},
            {6, 2048,  2048,  2048,   -0.65f,   0, 14, true},
            {8, 2048,  2560,  2560,    1.15f,   0, 15, true},
            {3, 6144, 12288, 12288,   -0.45f,   0, 16, true},
            {8, 6144,  2048,  2048,    0.95f,   0, 17, true},
        };
        for (const auto& cs : cases) {
            std::string err = run_dual_oracle_case(
                cs, &launch_new_r8<true>, &launch_new_r8<false>, true, true);
            if (!err.empty()) {
                std::fprintf(stderr, "FAIL rows=%d k=%d n_pad=%d logical=%d scale=%g pat=%d: %s\n",
                             cs.rows, cs.k, cs.n_pad, cs.logical_n_out, cs.out_scale, cs.pattern, err.c_str());
                return 1;
            }
        }
        std::printf("ORACLE_OK\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "exception: %s\n", e.what());
        return 1;
    }
}
'''


# ============================================================================
# R5 Live-Extracted Host Dispatch Harness for imma_u8_decode_prequant
# ============================================================================
def rewrite_launches_for_host_stub(fn_src: str) -> str:
    """Rewrite CUDA/HIP triple-chevron kernel launches inside imma_u8_decode_prequant
    into record_launch(...) calls so the real C++ host dispatcher executes natively on CPU."""
    pat = re.compile(
        r"\b([A-Za-z_]\w*)\s*(<[^;{}()=<>]*>)?\s*<<<\s*([^,]+?)\s*,\s*([^,]+?)\s*,\s*([^,]+?)\s*,\s*([^>]+?)\s*>>>\s*\("
    )

    def repl(m):
        kname = m.group(1)
        targs = re.sub(r"\s+", "", m.group(2) or "")
        grid = m.group(3).strip()
        blk = m.group(4).strip()
        shm = m.group(5).strip()
        st = m.group(6).strip()
        return (
            f'record_launch("{kname}", "{targs}", '
            f'static_cast<int>({grid}), static_cast<int>({blk}), static_cast<int>({shm}), ({st}), '
        )

    out, count = pat.subn(repl, fn_src)
    if count < 10:
        raise AssertionError(f"expected >=10 kernel launches in imma_u8_decode_prequant, rewrote {count}")
    return out


HOST_DISPATCH_TEMPLATE = r'''
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using std::size_t;
using cudaStream_t = void*;

struct alignas(16) uint4 { uint32_t x, y, z, w; };

struct ImmaU8Meta {
    const void* base = nullptr;
    int n_in = 0;
    int n_out = 0;
    size_t scales_off = 0;
    size_t wsums_off = 0;
    size_t total_bytes = 0;
    uint32_t orig_type = 0;
    int n_out_padded = 0;
};

struct ImmaCompactX {
    const uint32_t* x_u32 = nullptr;
    const float* x_scales = nullptr;
    const uint32_t* x_sums = nullptr;
    int n_in = 0;
    int rows = 0;
};

struct LaunchRec {
    std::string name;
    std::string targs;
    int grid;
    int block;
    int shmem;
    void* stream;
    const uint32_t* x_u32;
    const float* x_scales;
    const uint32_t* x_sums;
    float* y;
    int n_out;
    int n_in;
    int rows;
};
static std::vector<LaunchRec> g_launches;

// 11-arg kernel overload (all rN / souter / direct / smemb kernels)
static void record_launch(const char* name, const char* targs, int grid, int block, int shmem, void* stream,
                          const uint4*, const float*, const uint32_t*,
                          const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums,
                          float* y, float, int n_out, int n_in, int rows) {
    g_launches.push_back({name, targs, grid, block, shmem, stream, x_u32, x_scales, x_sums, y, n_out, n_in, rows});
}

// 10-arg kernel overload (imma_u8_c64_fw_r1_kernel without trailing rows)
static void record_launch(const char* name, const char* targs, int grid, int block, int shmem, void* stream,
                          const uint4*, const float*, const uint32_t*,
                          const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums,
                          float* y, float, int n_out, int n_in) {
    g_launches.push_back({name, targs, grid, block, shmem, stream, x_u32, x_scales, x_sums, y, n_out, n_in, 1});
}

@FN_ENV_SOUTER@

@FN_ENV_SOUTER_SMEMB@

@FN_ENV_R8_SMEMB@

@FN_HOST_DISPATCH@

int main(int argc, char** argv) {
    if (argc < 7) return 2;
    const int rows = std::atoi(argv[1]);
    const int n_in = std::atoi(argv[2]);
    const int n_out = std::atoi(argv[3]);
    const int n_pad = std::atoi(argv[4]);
    const int x_misalign_u32 = std::atoi(argv[5]); // 0 -> 16B aligned, 1 -> +4B misaligned, 2 -> +8B misaligned
    const int bad_mode = std::atoi(argv[6]);       // 0=normal, 1=null_base, 2=n_in_mismatch

    alignas(64) static uint8_t dummy_w[4096];
    alignas(64) static uint32_t dummy_x[4096];
    alignas(64) static float dummy_xs[128];
    alignas(64) static uint32_t dummy_xsu[128];
    alignas(64) static float dummy_y[4096];

    ImmaU8Meta w{};
    w.base = (bad_mode == 1) ? nullptr : dummy_w;
    w.n_in = n_in;
    w.n_out = n_out;
    w.n_out_padded = n_pad;
    w.scales_off = 256;
    w.wsums_off = 512;

    ImmaCompactX cx{};
    cx.x_u32 = dummy_x + x_misalign_u32;
    cx.x_scales = dummy_xs;
    cx.x_sums = dummy_xsu;
    cx.n_in = (bad_mode == 2) ? (n_in + 64) : n_in;
    cx.rows = rows;

    int stream_tok = 0;
    g_launches.clear();
    const bool ok = imma_u8_decode_prequant(w, cx, dummy_y, &stream_tok, 1.0f);
    std::printf("OK=%d COUNT=%zu\n", ok ? 1 : 0, g_launches.size());
    for (size_t i = 0; i < g_launches.size(); ++i) {
        const auto& L = g_launches[i];
        const ptrdiff_t x_off = L.x_u32 - cx.x_u32;
        const ptrdiff_t xs_off = L.x_scales - cx.x_scales;
        const ptrdiff_t xsu_off = L.x_sums - cx.x_sums;
        const ptrdiff_t y_off = L.y - dummy_y;
        std::printf("L%zu:%s%s grid=%d blk=%d rows=%d xoff=%td xsoff=%td xsuoff=%td yoff=%td\n",
                    i, L.name.c_str(), L.targs.c_str(), L.grid, L.block, L.rows,
                    x_off, xs_off, xsu_off, y_off);
    }
    return 0;
}
'''


# ============================================================================
# Dynamic Mutant Generators (single-fault mutations on extracted live C++)
# ============================================================================
def build_dynamic_mutant_kernels(live_r8_kernel: str) -> str:
    """Create 10 single-fault live-compiled C++ mutant namespaces from the real kernel."""
    def wrap(ns: str, src: str) -> str:
        return f"namespace {ns} {{\n{src}\n}}\n"

    m_drop_war = _sub_first(
        live_r8_kernel,
        r"if\s*\(\s*kt0\s*>\s*0\s*\)\s*__syncthreads\s*\(\s*\)\s*;",
        "// MUTANT: WAR barrier removed;",
    )
    m_bad_swizzle = _sub_first(
        live_r8_kernel,
        r"(\bwr_idx\s*=\s*\(\s*bx_r\s*<<\s*4\s*\)\s*\|\s*\(\s*bx_q\s*\^\s*\(\s*bx_r\s*&\s*)7([uU]?\s*\)\s*\))",
        r"\g<1>3\g<2>",
    )
    m_drop_q_abs = _sub_first(
        live_r8_kernel,
        r"if\s*\(\s*act_row\s*&&\s*q_abs\s*<\s*k_u4\s*\)",
        "if (act_row)",
    )
    # Remove nr < rows clamp & guard in epilogue so rows < 8 hits x_sums/x_scales/y PROT_NONE guard page!
    m_drop_nr_safe = _sub_first(
        _sub_first(
            live_r8_kernel,
            r"const\s+int\s+nr_safe\s*=\s*FIXED_FULL\s*\?\s*nr\s*:\s*\(\s*\(\s*nr\s*<\s*rows\s*\)\s*\?\s*nr\s*:\s*0\s*\)\s*;",
            "const int nr_safe = nr;",
        ),
        r"if\s*\(\s*mr\s*<\s*logical_n_out\s*&&\s*\(\s*FIXED_FULL\s*\|\|\s*nr\s*<\s*rows\s*\)\s*\)",
        "if (mr < logical_n_out)",
    )
    # Remove bx_r < rows guard so rows < 8 reads x_u32 past tight PROT_NONE guard page!
    m_drop_bx_r_safe = _sub_first(
        live_r8_kernel,
        r"const\s+bool\s+act_row\s*=\s*FIXED_FULL\s*\|\|\s*\(\s*bx_r\s*<\s*rows\s*\)\s*;",
        "const bool act_row = true;",
    )
    m_drop_bias = _sub_first(
        live_r8_kernel,
        r"uint32_t\s*\(\s*k\s*\)\s*\*\s*16384[uU]?",
        "0u",
    )
    m_wrong_wsum = _sub_first(
        live_r8_kernel,
        r"\(\s*\(\s*wsu\s*\+\s*x_sums\s*\[\s*nr_safe\s*\]\s*\)\s*<<\s*7\s*\)",
        "((wsu + x_sums[nr_safe]) << 6)",
    )
    # Remove kt + 1 < k64 weight prefetch guard -> OOB read past w64 tail guard page!
    m_drop_kt_next = _sub_first(
        live_r8_kernel,
        r"if\s*\(\s*kt\s*\+\s*1\s*<\s*k64\s*&&\s*act_a\s*\)",
        "if (act_a)",
    )
    # Remove mr < logical_n_out guard -> OOB read/write past w_scales/w_sums/y guard pages!
    m_drop_mr_guard = _sub_first(
        live_r8_kernel,
        r"if\s*\(\s*mr\s*<\s*logical_n_out\s*&&\s*\(\s*FIXED_FULL\s*\|\|\s*nr\s*<\s*rows\s*\)\s*\)",
        "if (FIXED_FULL || nr < rows)",
    )
    # Skip writing 0x80808080u for inactive rows so 0xA5 SMEM poison leaks into IMMA B operands!
    m_drop_neutral_fill = _sub_first(
        live_r8_kernel,
        r"s_x\s*\[\s*wr_idx\s*\]\s*=\s*xv\s*;",
        "if (act_row && q_abs < k_u4) s_x[wr_idx] = xv;",
    )
    return (
        wrap("dm_drop_war", m_drop_war)
        + wrap("dm_bad_swizzle", m_bad_swizzle)
        + wrap("dm_drop_q_abs", m_drop_q_abs)
        + wrap("dm_drop_nr_safe", m_drop_nr_safe)
        + wrap("dm_drop_bx_r_safe", m_drop_bx_r_safe)
        + wrap("dm_drop_bias", m_drop_bias)
        + wrap("dm_wrong_wsum", m_wrong_wsum)
        + wrap("dm_drop_kt_next", m_drop_kt_next)
        + wrap("dm_drop_mr_guard", m_drop_mr_guard)
        + wrap("dm_drop_neutral_fill", m_drop_neutral_fill)
    )


class TestWaveX39U8R8Smemb(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.u8_raw = U8_SRC.read_text(encoding="utf-8")
        cls.u8_clean = strip_comments(cls.u8_raw)
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmpdir.cleanup)
        td = pathlib.Path(cls.tmpdir.name)

        # Build R1 env probe
        cls.env_exe = None
        cls.env_err = ""
        try:
            env_fn = extract_fn(cls.u8_clean, "musa_u8_dense_r8_smemb_enabled")
            cls.env_exe = compile_cpp(
                ENV_PROBE_TEMPLATE.replace("@FN_ENV@", env_fn),
                td / "env_probe",
            )
        except AssertionError as e:
            cls.env_err = str(e)

        # Build R3 + R4 + R6 128-fiber dual-mode oracle & dynamic mutant binary
        cls.oracle_exe = None
        cls.oracle_err = ""
        try:
            ref_souter = extract_fn(cls.u8_clean, "imma_u8_c64_souter_decode_n8_kernel")
            live_r8_raw = extract_fn(cls.u8_clean, "imma_u8_c64_souter_smemb_n8_1_kernel")
            live_r8 = bind_smem_for_poisoning(live_r8_raw, "g_smem_pool")
            mut_blocks = build_dynamic_mutant_kernels(live_r8)
            oracle_src = (
                ORACLE_PRELUDE
                + "\n" + ref_souter
                + "\n" + live_r8
                + "\n" + mut_blocks
                + "\n" + ORACLE_MAIN
            )
            cls.oracle_exe = compile_cpp(oracle_src, td / "oracle_r8")
        except AssertionError as e:
            cls.oracle_err = str(e)

        # Build R5 host dispatch harness (+ DM07 rows==2 hijack mutant)
        cls.host_exe = None
        cls.host_mut_r2_exe = None
        cls.host_err = ""
        try:
            fn_env_souter = extract_fn(cls.u8_clean, "musa_u8_dense_souter_enabled")
            fn_env_smemb = extract_fn(cls.u8_clean, "musa_u8_dense_souter_smemb_enabled")
            fn_env_r8 = extract_fn(cls.u8_clean, "musa_u8_dense_r8_smemb_enabled")
            fn_host_raw = extract_fn(cls.u8_clean, "imma_u8_decode_prequant")
            fn_host_stub = rewrite_launches_for_host_stub(fn_host_raw)
            host_src = (
                HOST_DISPATCH_TEMPLATE
                .replace("@FN_ENV_SOUTER@", fn_env_souter)
                .replace("@FN_ENV_SOUTER_SMEMB@", fn_env_smemb)
                .replace("@FN_ENV_R8_SMEMB@", fn_env_r8)
                .replace("@FN_HOST_DISPATCH@", fn_host_stub)
            )
            cls.host_exe = compile_cpp(host_src, td / "host_dispatch")

            fn_host_mut_r2 = _sub_first(fn_host_stub, r"cx\.rows\s*>=\s*3\b", "cx.rows >= 2")
            host_mut_src = (
                HOST_DISPATCH_TEMPLATE
                .replace("@FN_ENV_SOUTER@", fn_env_souter)
                .replace("@FN_ENV_SOUTER_SMEMB@", fn_env_smemb)
                .replace("@FN_ENV_R8_SMEMB@", fn_env_r8)
                .replace("@FN_HOST_DISPATCH@", fn_host_mut_r2)
            )
            cls.host_mut_r2_exe = compile_cpp(host_mut_src, td / "host_dispatch_mut_r2")
        except AssertionError as e:
            cls.host_err = str(e)

    # ------------------------------------------------------------------------
    # R1 & R2: Static resource audit + 32-bank XOR swizzle mathematical proofs
    # ------------------------------------------------------------------------
    def test_r1_static_contract_and_bank_conflict_proofs(self):
        errs = audit_source(self.u8_clean)
        if errs:
            self.fail("R1 static violations: " + "; ".join(f"[{c}] {m}" for c, m in errs))

        # Write-side bijection & 32-bank proof (valid vs 3 negative witnesses)
        bij, warp_mult, sub8_mult = r8_smemb_write_bijection_and_banks("valid")
        self.assertTrue(bij, "XOR swizzle wr_idx=(bx_r<<4)|(bx_q^(bx_r&7)) must be a 128-slot bijection")
        self.assertEqual(warp_mult, 1, "Every 32-lane warp must hit 32 distinct uint4 slots")
        self.assertEqual(sub8_mult, 1, "Every 8-lane STS.128 transaction must be 0-bank-conflict (1-way)")

        # Read-side 32-bank conflict table: (mode, expected_max_multiplicity)
        read_table = [
            ("valid",      1),  # Exact 3-bit XOR (bx_r & 7): 0-bank-conflict!
            ("none",       8),  # Negative witness: unswizzled -> 8-way disaster
            ("low2",       2),  # Negative witness: 2-bit (bx_r & 3) -> 2-way conflict
            ("x38_shift1", 2),  # Negative witness: copy-pasted X38 ((bx_r>>1)&3) -> 2-way conflict
        ]
        for mode, exp_mult in read_table:
            with self.subTest(read_swizzle=mode):
                self.assertEqual(r8_smemb_read_bank_conflicts(mode), exp_mult)

    # ------------------------------------------------------------------------
    # R2: Fail-closed env subprocess CCT (valid + cross-env isolation + 13 invalid)
    # ------------------------------------------------------------------------
    def test_r2_fail_closed_env_cct(self):
        if self.env_exe is None:
            self.fail("env probe compile failed:\n" + self.env_err)

        # Table rows: (val, sibling_val, expect_abort, expect_out)
        table = []
        for val, exp in ((None, "1"), ("", "1"), ("1", "1"), ("0", "0")):
            for sib in ("0", "1"):
                table.append((val, sib, False, exp))
        for bad in ("2", "-1", "true", "false", "01", "10", "00", "1 ", " 1", "0 ", " 0", "yes", "abc"):
            table.append((bad, "1", True, None))

        for val, sib, expect_abort, expect_out in table:
            with self.subTest(val=val, sibling=sib):
                env = {k: v for k, v in os.environ.items()
                       if k not in (ENV_R8, ENV_SOUTER_SMEMB, ENV_SOUTER, ENV_128CTA)}
                env[ENV_SOUTER_SMEMB] = sib
                env[ENV_128CTA] = sib
                if val is not None:
                    env[ENV_R8] = val
                r = subprocess.run(
                    [str(self.env_exe)], env=env, text=True, capture_output=True, timeout=10,
                )
                if expect_abort:
                    self.assertEqual(
                        r.returncode, -signal.SIGABRT,
                        f"{ENV_R8}={val!r}: expected SIGABRT, got rc={r.returncode} stderr={r.stderr!r}",
                    )
                    self.assertIn(
                        ENV_R8, r.stderr,
                        f"{ENV_R8}={val!r}: stderr must name {ENV_R8}, got {r.stderr!r}",
                    )
                else:
                    self.assertEqual(r.returncode, 0, f"{ENV_R8}={val!r}: {r.stderr}")
                    self.assertEqual(r.stdout.strip(), expect_out)

    # ------------------------------------------------------------------------
    # R3: 128-fiber UBSan dual-mode 0-ULP oracle (scalar ground truth + live souter)
    # ------------------------------------------------------------------------
    def test_r3_fiber_dual_mode_0ulp_oracle(self):
        if self.oracle_exe is None:
            self.fail("oracle compile failed:\n" + self.oracle_err)
        r = subprocess.run([str(self.oracle_exe)], capture_output=True, text=True, timeout=120)
        self.assertEqual(
            r.returncode, 0,
            f"128-fiber UBSan dual-mode 0-ULP oracle failed (rc={r.returncode}):\n"
            f"STDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}",
        )
        self.assertIn("ORACLE_OK", r.stdout)

    # ------------------------------------------------------------------------
    # R4: Hardware mprotect(PROT_NONE) OOB guard-page proof + SIGSEGV witness
    # ------------------------------------------------------------------------
    def test_r4_oob_guard_pages_and_sigsegv_witness(self):
        if self.oracle_exe is None:
            self.fail("oracle compile failed:\n" + self.oracle_err)

        # Positive witness: prove guard page genuinely raises SIGSEGV on 1-word OOB
        rw = subprocess.run([str(self.oracle_exe), "--oob-witness"], capture_output=True, text=True, timeout=15)
        self.assertEqual(
            rw.returncode, -signal.SIGSEGV,
            f"mprotect guard witness must trap SIGSEGV, got rc={rw.returncode}",
        )

        # Tightly guarded 7-buffer OOB matrix: (rows, k, n_pad, logical_n_out)
        oob_cases = [
            (3,  64,  64,  50),  # min rows=3, min k=64 (<256), logical < n_pad
            (4, 128,  64,  64),  # non-256 multiple k=128
            (5, 192, 128, 100),  # non-256 multiple k=192, logical=100 < n_pad=128
            (7, 320, 128, 115),  # multi-pass WAR + tail k=320, rows=7 < 8
            (8,  64,  64,  64),  # FIXED_FULL=true + k=64 tail
            (8, 192, 128, 100),  # FIXED_FULL=true + k=192 + logical < n_pad
        ]
        for rows, k, n_pad, logical in oob_cases:
            with self.subTest(rows=rows, k=k, n_pad=n_pad, logical=logical):
                r = subprocess.run(
                    [str(self.oracle_exe), "--oob", str(rows), str(k), str(n_pad), str(logical), "live"],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(
                    r.returncode, 0,
                    f"OOB guard failed rows={rows} k={k} n_pad={n_pad} logical={logical}: "
                    f"rc={r.returncode}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}",
                )
                self.assertIn("OOB_OK", r.stdout)

    # ------------------------------------------------------------------------
    # R5: Live-extracted host dispatch CCT (imma_u8_decode_prequant)
    # ------------------------------------------------------------------------
    def _run_host(self, exe, rows, n_in, n_out, n_pad, misalign=0, bad_mode=0, env_overrides=None):
        env = {k: v for k, v in os.environ.items()
               if k not in (ENV_R8, ENV_SOUTER_SMEMB, ENV_SOUTER, ENV_128CTA)}
        if env_overrides:
            env.update(env_overrides)
        r = subprocess.run(
            [str(exe), str(rows), str(n_in), str(n_out), str(n_pad), str(misalign), str(bad_mode)],
            env=env, capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(r.returncode, 0, f"host harness crashed rc={r.returncode}: {r.stderr}")
        lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
        m_hdr = re.match(r"OK=(\d+) COUNT=(\d+)", lines[0])
        self.assertIsNotNone(m_hdr, f"unexpected host output: {r.stdout!r}")
        ok = int(m_hdr.group(1)) == 1
        cnt = int(m_hdr.group(2))
        launches = lines[1:]
        self.assertEqual(len(launches), cnt)
        return ok, launches

    def test_r5_host_dispatch_cct(self):
        if self.host_exe is None:
            self.fail("host dispatch harness compile failed:\n" + self.host_err)

        # Compact table: (desc, rows, n_in, n_out, n_pad, misalign, bad_mode, env, exp_ok, exp_patterns)
        table = [
            # rows in [3..7] -> r8_smemb<false>, grid=n_pad>>4, blk=128, precedes dense_128cta_on!
            ("rows3_128cta_eligible_shape", 3, 2048, 2048, 2048, 0, 0, None, True,
             [r"L0:imma_u8_c64_souter_smemb_n8_1_kernel<false> grid=128 blk=128 rows=3\b"]),
            ("rows4_k64_non1024", 4, 64, 100, 128, 0, 0, None, True,
             [r"L0:imma_u8_c64_souter_smemb_n8_1_kernel<false> grid=8 blk=128 rows=4\b"]),
            ("rows7_k192_large_n", 7, 192, 12288, 12288, 0, 0, None, True,
             [r"L0:imma_u8_c64_souter_smemb_n8_1_kernel<false> grid=768 blk=128 rows=7\b"]),
            # rows == 8 -> r8_smemb<true>, grid=n_pad>>4, blk=128
            ("rows8_fixed_full", 8, 2048, 2560, 2560, 0, 0, None, True,
             [r"L0:imma_u8_c64_souter_smemb_n8_1_kernel<true> grid=160 blk=128 rows=8\b"]),
            # rows 1..2 MUST NOT be hijacked by r8_smemb
            ("rows1_not_hijacked_128cta", 1, 2048, 2048, 2048, 0, 0, None, True,
             [r"L0:imma_u8_c64_prequant_128cta_rN_kernel<2> grid=128 blk=256 rows=1\b"]),
            ("rows2_not_hijacked_128cta", 2, 2048, 2048, 2048, 0, 0, None, True,
             [r"L0:imma_u8_c64_prequant_128cta_rN_kernel<2> grid=128 blk=256 rows=2\b"]),
            ("rows2_not_hijacked_fw", 2, 256, 512, 512, 0, 0, None, True,
             [r"L0:imma_u8_c64_fw_rN_kernel<128,true,2> grid=16 blk=128 rows=2\b"]),
            # rows 9..32 MUST still route to existing souter_smemb_decode_n8_kernel
            ("rows9_still_souter_smemb", 9, 2048, 2048, 2048, 0, 0, None, True,
             [r"L0:imma_u8_c64_souter_smemb_decode_n8_kernel<2,false> grid=128 blk=128 rows=9\b"]),
            ("rows16_still_souter_smemb", 16, 2048, 2048, 2048, 0, 0, None, True,
             [r"L0:imma_u8_c64_souter_smemb_decode_n8_kernel<2,true> grid=128 blk=128 rows=16\b"]),
            ("rows32_still_souter_smemb", 32, 2048, 2048, 2048, 0, 0, None, True,
             [r"L0:imma_u8_c64_souter_smemb_decode_n8_kernel<4,true> grid=128 blk=128 rows=32\b"]),
            # Cross-feature interaction: rows > 32 chunked recursion (35=32+3, 40=32+8)!
            ("rows35_chunk_32_plus_3", 35, 256, 128, 128, 0, 0, None, True,
             [r"L0:imma_u8_c64_souter_smemb_decode_n8_kernel<4,true> grid=8 blk=128 rows=32 xoff=0 xsoff=0 xsuoff=0 yoff=0\b",
              r"L1:imma_u8_c64_souter_smemb_n8_1_kernel<false> grid=8 blk=128 rows=3 xoff=2048 xsoff=32 xsuoff=32 yoff=4096\b"]),
            ("rows40_chunk_32_plus_8", 40, 256, 100, 128, 0, 0, None, True,
             [r"L0:imma_u8_c64_souter_smemb_decode_n8_kernel<4,true> grid=8 blk=128 rows=32 xoff=0 xsoff=0 xsuoff=0 yoff=0\b",
              r"L1:imma_u8_c64_souter_smemb_n8_1_kernel<true> grid=8 blk=128 rows=8 xoff=2048 xsoff=32 xsuoff=32 yoff=3200\b"]),
            # Misaligned x_u32 (+4B / +8B) must fail-safe away from LDG.128 r8_smemb
            ("rows4_misalign_4B_fallback_128cta", 4, 2048, 2048, 2048, 1, 0, None, True,
             [r"L0:imma_u8_c64_prequant_128cta_rN_kernel<4> grid=128 blk=256 rows=4\b"]),
            ("rows8_misalign_8B_fallback_direct", 8, 256, 512, 512, 2, 0, None, True,
             [r"L0:imma_u8_c64_direct_decode_kernel<1,false,1> grid=32 blk=128 rows=8\b"]),
            # Non-64-multiple n_in falls back cleanly
            ("rows5_k96_fallback_direct", 5, 96, 512, 512, 0, 0, None, True,
             [r"L0:imma_u8_c64_direct_decode_kernel<1,false,1> grid=32 blk=128 rows=5\b"]),
            # ENV=0 fallback to dense_128cta_on and direct_decode
            ("env0_rows4_fallback_128cta", 4, 2048, 2048, 2048, 0, 0, {ENV_R8: "0"}, True,
             [r"L0:imma_u8_c64_prequant_128cta_rN_kernel<4> grid=128 blk=256 rows=4\b"]),
            ("env0_rows8_fallback_128cta", 8, 2048, 2048, 2048, 0, 0, {ENV_R8: "0"}, True,
             [r"L0:imma_u8_c64_prequant_128cta_rN_kernel<8> grid=128 blk=256 rows=8\b"]),
            ("env0_128cta0_rows6_fallback_direct", 6, 2048, 2048, 2048, 0, 0,
             {ENV_R8: "0", ENV_128CTA: "0"}, True,
             [r"L0:imma_u8_c64_direct_decode_kernel<2,false,1> grid=64 blk=128 rows=6\b"]),
            ("env0_small_shape_fallback_direct", 3, 256, 512, 512, 0, 0, {ENV_R8: "0"}, True,
             [r"L0:imma_u8_c64_direct_decode_kernel<1,false,1> grid=32 blk=128 rows=3\b"]),
            # Invalid inputs return false with 0 launches
            ("invalid_rows0", 0, 256, 64, 64, 0, 0, None, False, []),
            ("invalid_rows65", 65, 256, 64, 64, 0, 0, None, False, []),
            ("invalid_null_base", 4, 256, 64, 64, 0, 1, None, False, []),
            ("invalid_n_in_mismatch", 4, 256, 64, 64, 0, 2, None, False, []),
            ("invalid_n_pad_lt_n_out", 4, 256, 128, 64, 0, 0, None, False, []),
        ]

        for desc, rows, n_in, n_out, n_pad, misalign, bad_mode, env_ov, exp_ok, exp_pats in table:
            with self.subTest(case=desc):
                ok, launches = self._run_host(
                    self.host_exe, rows, n_in, n_out, n_pad, misalign, bad_mode, env_ov,
                )
                self.assertEqual(ok, exp_ok, f"{desc}: expected ok={exp_ok}, got {ok}")
                self.assertEqual(len(launches), len(exp_pats),
                                 f"{desc}: expected {len(exp_pats)} launches, got {launches}")
                for got_line, pat in zip(launches, exp_pats):
                    self.assertRegex(got_line, pat, f"{desc}: launch mismatch")

    # ------------------------------------------------------------------------
    # R6: >=19 Single-fault static mutants + 7 live-compiled dynamic mutants
    # ------------------------------------------------------------------------
    def test_r6_static_and_dynamic_single_fault_mutants(self):
        u8 = self.u8_clean

        def mutate_in_fn(src: str, name: str, fn):
            full = extract_fn(src, name)
            mut = fn(full)
            self.assertNotEqual(full, mut, f"no-op mutation in {name}")
            return src.replace(full, mut, 1)

        static_mutants = [
            ("SM01_ENV_ABORT_REMOVED", "R1_R8_ENV",
             mutate_in_fn(u8, "musa_u8_dense_r8_smemb_enabled",
                          lambda f: _sub_first(f, r"\b(?:std::)?abort\s*\(\s*\)\s*;", "(void)0;"))),
            ("SM02_ENV_DEFAULT_OFF", "R1_R8_ENV",
             mutate_in_fn(u8, "musa_u8_dense_r8_smemb_enabled",
                          lambda f: _sub_first(f, r"if\s*\([^)]*!\s*v[^)]*\)\s*return\s+true\s*;",
                                               "if (!v || v[0] == '\\0') return false;"))),
            ("SM03_ENV_WRONG_VAR_NAME", "R1_R8_ENV",
             mutate_in_fn(u8, "musa_u8_dense_r8_smemb_enabled",
                          lambda f: f.replace(ENV_R8, "HERD_WRONG_R8_ENV"))),
            ("SM04_ENV_DROP_EMPTY_STR", "R1_R8_ENV",
             mutate_in_fn(u8, "musa_u8_dense_r8_smemb_enabled",
                          lambda f: _sub_first(f, r"if\s*\([^)]*!\s*v[^)]*\)\s*return\s+true\s*;",
                                               "if (!v) return true;"))),
            ("SM05_KERNEL_LAUNCH_BOUNDS", "R1_R8_KERNEL",
             mutate_in_fn(u8, "imma_u8_c64_souter_smemb_n8_1_kernel",
                          lambda f: f.replace("__launch_bounds__(128, 4)", "__launch_bounds__(128, 2)", 1))),
            ("SM06_KERNEL_SMEM_BLOAT", "R1_R8_KERNEL",
             mutate_in_fn(u8, "imma_u8_c64_souter_smemb_n8_1_kernel",
                          lambda f: _sub_first(f, r"(__shared__\s+uint4\s+\w+\s*\[\s*)128(\s*\])", r"\g<1>256\2"))),
            ("SM07_KERNEL_SHFL_INJECT", "R1_R8_KERNEL",
             mutate_in_fn(u8, "imma_u8_c64_souter_smemb_n8_1_kernel",
                          lambda f: _sub_first(f, r"\{", "{ (void)__shfl_xor_sync(0xffffffffu, 0, 1);"))),
            ("SM08_KERNEL_ATOMIC_INJECT", "R1_R8_KERNEL",
             mutate_in_fn(u8, "imma_u8_c64_souter_smemb_n8_1_kernel",
                          lambda f: _sub_first(f, r"\{", "{ atomicAdd((unsigned int*)0, 1u);"))),
            ("SM09_KERNEL_BAD_SWIZZLE", "R1_R8_KERNEL",
             mutate_in_fn(u8, "imma_u8_c64_souter_smemb_n8_1_kernel",
                          lambda f: _sub_first(f, r"(\^\s*\(\s*bx_r\s*&\s*)7([uU]?\s*\))", r"\g<1>3\2"))),
            ("SM10_KERNEL_DROP_WAR_BARRIER", "R1_R8_KERNEL",
             mutate_in_fn(u8, "imma_u8_c64_souter_smemb_n8_1_kernel",
                          lambda f: _sub_first(f, r"if\s*\(\s*kt0\s*>\s*0\s*\)\s*__syncthreads\s*\(\s*\)\s*;", ""))),
            ("SM11_KERNEL_DROP_Q_ABS_GUARD", "R1_R8_KERNEL",
             mutate_in_fn(u8, "imma_u8_c64_souter_smemb_n8_1_kernel",
                          lambda f: _sub_first(f, r"&&\s*q_abs\s*<\s*k_u4", ""))),
            ("SM12_KERNEL_DROP_NR_SAFE", "R1_R8_KERNEL",
             mutate_in_fn(u8, "imma_u8_c64_souter_smemb_n8_1_kernel",
                          lambda f: f.replace("nr_safe", "nr"))),
            ("SM13_KERNEL_DROP_BIAS_C", "R1_R8_KERNEL",
             mutate_in_fn(u8, "imma_u8_c64_souter_smemb_n8_1_kernel",
                          lambda f: _sub_first(f, r"uint32_t\s*\(\s*k\s*\)\s*\*\s*16384[uU]?", "0u"))),
            ("SM14_KERNEL_WRONG_WSUM_SHIFT", "R1_R8_KERNEL",
             mutate_in_fn(u8, "imma_u8_c64_souter_smemb_n8_1_kernel",
                          lambda f: _sub_first(f, r"\(\s*\(\s*wsu\s*\+\s*x_sums\s*\[\s*nr_safe\s*\]\s*\)\s*<<\s*7\s*\)",
                                               "((wsu + x_sums[nr_safe]) << 6)"))),
            ("SM15_HOST_HIJACK_ROWS_2", "R1_R8_HOST",
             mutate_in_fn(u8, "imma_u8_decode_prequant",
                          lambda f: _sub_first(f, r"cx\.rows\s*>=\s*3\b", "cx.rows >= 2"))),
            ("SM16_HOST_AFTER_128CTA", "R1_R8_HOST",
             mutate_in_fn(u8, "imma_u8_decode_prequant",
                          lambda f: _sub_first(f, r"(if\s*\(\s*cx\.rows\s*>=\s*3[\s\S]*?return\s+true\s*;\s*\}\s*)"
                                                  r"(static\s+const\s+bool\s+dense_128cta_on[\s\S]*?return\s+true\s*;\s*\})",
                                               r"\2\n\1"))),
            ("SM17_HOST_DROP_ALIGN16", "R1_R8_HOST",
             mutate_in_fn(u8, "imma_u8_decode_prequant",
                          lambda f: _sub_first(f, r"&&\s*\(\(\s*reinterpret_cast\s*<\s*uintptr_t\s*>\s*\(\s*cx\.x_u32\s*\)\s*&\s*15u?\s*\)\s*==\s*0u?\s*\)",
                                               ""))),
            ("SM18_HOST_SWAP_FIXED_FULL", "R1_R8_HOST",
             mutate_in_fn(u8, "imma_u8_decode_prequant",
                          lambda f: _sub_first(
                              f,
                              r"(imma_u8_c64_souter_smemb_n8_1_kernel\s*<\s*)true(\s*>[\s\S]*?imma_u8_c64_souter_smemb_n8_1_kernel\s*<\s*)false(\s*>)",
                              r"\1false\2true\3"))),
            ("SM19_PRESERVED_SOUTER_SMEMB_REMOVED", "R1_PRESERVED_KERNELS",
             u8.replace("imma_u8_c64_souter_smemb_decode_n8_kernel", "imma_u8_c64_deleted_smemb")),
        ]

        for mname, exp_code, mut_src in static_mutants:
            with self.subTest(static_mutant=mname):
                errs = audit_source(mut_src)
                codes = {c for c, _ in errs}
                self.assertIn(exp_code, codes, f"{mname} not killed by {exp_code}; got {errs}")

        # 11 live-compiled single-fault dynamic mutants
        self.assertIsNotNone(self.oracle_exe, "oracle binary required for dynamic mutants:\n" + self.oracle_err)
        for mname in ("dm_drop_war", "dm_bad_swizzle", "dm_drop_bias", "dm_wrong_wsum", "dm_drop_neutral_fill"):
            with self.subTest(dynamic_mutant=mname):
                r = subprocess.run([str(self.oracle_exe), "--mutant", mname],
                                   capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, 0,
                                 f"dynamic mutant {mname} survived! rc={r.returncode}\n"
                                 f"OUT:\n{r.stdout}\nERR:\n{r.stderr}")
                self.assertIn(f"KILLED {mname}", r.stdout)

        # Dynamic OOB mutants MUST trap SIGSEGV against mprotect(PROT_NONE) guard pages!
        for mname, args in (
            ("dm_drop_q_abs",     ["8", "64", "64", "64", "dm_drop_q_abs"]),
            ("dm_drop_nr_safe",   ["3", "64", "64", "64", "dm_drop_nr_safe"]),
            ("dm_drop_bx_r_safe", ["3", "64", "64", "64", "dm_drop_bx_r_safe"]),
            ("dm_drop_kt_next",   ["8", "64", "64", "64", "dm_drop_kt_next"]),
            ("dm_drop_mr_guard",  ["8", "64", "64", "50", "dm_drop_mr_guard"]),
        ):
            with self.subTest(dynamic_oob_mutant=mname):
                r = subprocess.run([str(self.oracle_exe), "--oob", *args],
                                   capture_output=True, text=True, timeout=30)
                self.assertEqual(r.returncode, -signal.SIGSEGV,
                                 f"dynamic OOB mutant {mname} failed to trap SIGSEGV! "
                                 f"rc={r.returncode}\nOUT:\n{r.stdout}\nERR:\n{r.stderr}")

        # Dynamic host mutant DM07 (rows>=2 hijack): MUST trigger mismatch on rows=2 test!
        self.assertIsNotNone(self.host_mut_r2_exe, "host mutant binary missing:\n" + self.host_err)
        with self.subTest(dynamic_host_mutant="dm_hijack_rows2"):
            ok, launches = self._run_host(self.host_mut_r2_exe, 2, 2048, 2048, 2048)
            self.assertTrue(ok)
            self.assertTrue(
                any("imma_u8_c64_souter_smemb_n8_1_kernel" in ln for ln in launches),
                f"DM07 hijack mutant did not hijack rows=2 as expected: {launches}",
            )
            self.assertFalse(
                any("imma_u8_c64_prequant_128cta_rN_kernel<2>" in ln for ln in launches),
                f"DM07 hijack mutant unexpectedly kept 128cta<2>: {launches}",
            )


if __name__ == "__main__":
    unittest.main()
