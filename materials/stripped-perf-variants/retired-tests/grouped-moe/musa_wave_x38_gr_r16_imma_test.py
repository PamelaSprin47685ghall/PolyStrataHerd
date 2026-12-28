#!/usr/bin/env python3
"""Wave X38-3 adversarial QA: GR R16 native IMMA down + up_gate_mean.

Tests:
  R1 Static safety/resource/dispatch/fallback audit of imma_repack.hip.
  R2 Fail-closed 10-point env CCT for HERD_MUSA_GR_R16_IMMA_DOWN / _UP.
  R3 C++20 UBSan 128-fiber & 256-fiber ucontext 0-ULP cross-oracle between
     imma_gr_down_imma_r16_kernel / imma_gr_up_gate_mean_imma_r16_kernel and
     the scalar __dp4a 2half_grid reference kernels (with real byte-level IMMA
     m16n8k16 semantics), plus mprotect(PROT_NONE) tail-page OOB guards and
     a dynamic WAR-barrier-removal race witness.
  R4 32 single-fault mutants killed by exact rule IDs.
"""
import os
import pathlib
import re
import signal
import subprocess
import sys
import tempfile
import unittest
from typing import Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
HIP_SRC = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"

ENV_DOWN = "HERD_MUSA_GR_R16_IMMA_DOWN"
ENV_UP = "HERD_MUSA_GR_R16_IMMA_UP"
DOWN_REF = "imma_gr_down_prequant_r8_2half_grid_kernel"
UP_REF = "imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel"
DOWN_NEW = "imma_gr_down_imma_r16_kernel"
UP_NEW = "imma_gr_up_gate_mean_imma_r16_kernel"
HOST_FN = "imma_gr_r16_single_launch_norm_down_and_up_gate_mean"

ORIGINAL_KERNELS = [
    DOWN_REF,
    UP_REF,
    "imma_gr_down_prequant_r8_2half_kernel",
    "imma_gr_up_gate_mean_128cta_r8_2half_kernel",
    "imma_gr_prep_norm_quant_r16_kernel",
    "imma_gr_finish_lo_quant_kernel",
    "imma_gr_down_inj4_r8_2half_kernel",
    "imma_gr_down_prequant_r16_singlepass_kernel",
    "imma_gr_up_gate_mean_128cta_r16_singlepass_kernel",
]


def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n:
                out.append(src[i])
                if src[i] == "\\":
                    if i + 1 < n:
                        out.append(src[i + 1])
                        i += 2
                        continue
                elif src[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _find_matching(src: str, start: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = start
    n = len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == q:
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
    return -1


def _decl_line_start(src: str, pos: int) -> int:
    start = src.rfind("\n", 0, pos)
    return 0 if start == -1 else start + 1


def extract_template_fn(src: str, name: str) -> Optional[str]:
    for m in re.finditer(r"\btemplate\s*<", src):
        lt = src.find("<", m.start())
        gt = _find_matching(src, lt, "<", ">")
        if gt == -1:
            continue
        nm = re.search(r"\b" + re.escape(name) + r"\s*\(", src[gt + 1 :])
        if not nm:
            continue
        name_pos = gt + 1 + nm.start()
        between = src[gt + 1 : name_pos]
        if "{" in between or "}" in between or ";" in between:
            continue
        open_p = gt + 1 + nm.end() - 1
        close_p = _find_matching(src, open_p, "(", ")")
        if close_p == -1:
            continue
        j = close_p + 1
        while j < len(src) and src[j] != "{":
            if src[j] == ";":
                break
            j += 1
        if j >= len(src) or src[j] != "{":
            continue
        end = _find_matching(src, j, "{", "}")
        if end == -1:
            continue
        return src[_decl_line_start(src, m.start()) : end + 1]
    return None


def extract_plain_fn(src: str, name: str) -> Optional[str]:
    for m in re.finditer(r"\b" + re.escape(name) + r"\s*\(", src):
        open_p = m.end() - 1
        close_p = _find_matching(src, open_p, "(", ")")
        if close_p == -1:
            continue
        j = close_p + 1
        while j < len(src):
            ws = re.match(r"\s*", src[j:])
            j += ws.end() if ws else 0
            if src.startswith("const", j) and (j + 5 >= len(src) or not (src[j + 5].isalnum() or src[j + 5] == "_")):
                j += 5
                continue
            if src.startswith("noexcept", j) and (j + 8 >= len(src) or not (src[j + 8].isalnum() or src[j + 8] == "_")):
                j += 8
                continue
            if src.startswith("->", j):
                k = src.find("{", j)
                if k == -1:
                    break
                j = k
                continue
            break
        if j < len(src) and src[j] == "{":
            end = _find_matching(src, j, "{", "}")
            if end == -1:
                continue
            return src[_decl_line_start(src, m.start()) : end + 1]
    return None


def extract_kernel_fn(src: str, name: str) -> Optional[str]:
    t = extract_template_fn(src, name)
    if t is not None:
        return t
    p = extract_plain_fn(src, name)
    if p is None:
        return None
    idx = src.find(p)
    start = _decl_line_start(src, idx)
    while start > 0:
        prev_end = start - 1
        prev_start = src.rfind("\n", 0, prev_end)
        prev_start = 0 if prev_start == -1 else prev_start + 1
        prev_line = src[prev_start:prev_end]
        if "__global__" in prev_line or "__launch_bounds__" in prev_line:
            start = prev_start
        else:
            break
    return src[start : idx + len(p)]


def find_launches(src: str, kernel_name: str) -> List[Dict[str, object]]:
    res: List[Dict[str, object]] = []
    idx = 0
    while True:
        m = re.search(r"\b" + re.escape(kernel_name) + r"\b", src[idx:])
        if not m:
            break
        pos = idx + m.start()
        j = idx + m.end()
        while j < len(src) and src[j].isspace():
            j += 1
        tmpl = ""
        if j < len(src) and src[j] == "<" and src[j : j + 3] != "<<<":
            end = _find_matching(src, j, "<", ">")
            if end == -1:
                break
            tmpl = src[j : end + 1]
            j = end + 1
            while j < len(src) and src[j].isspace():
                j += 1
        if src[j : j + 3] == "<<<":
            k = j + 3
            depth_p = 0
            parts: List[str] = []
            cur = k
            while k < len(src):
                c = src[k]
                if c == "(":
                    depth_p += 1
                elif c == ")":
                    depth_p -= 1
                elif depth_p == 0 and src[k : k + 3] == ">>>":
                    parts.append(src[cur:k])
                    break
                elif depth_p == 0 and c == ",":
                    parts.append(src[cur:k])
                    cur = k + 1
                k += 1
            if k >= len(src):
                break
            dims = parts[0].strip() if len(parts) > 0 else ""
            threads = parts[1].strip() if len(parts) > 1 else ""
            k += 3
            while k < len(src) and src[k].isspace():
                k += 1
            args = ""
            if k < len(src) and src[k] == "(":
                end_args = _find_matching(src, k, "(", ")")
                if end_args != -1:
                    args = src[k + 1 : end_args]
                    idx = end_args + 1
                else:
                    idx = k + 1
            else:
                idx = k
            res.append({"pos": pos, "tmpl": tmpl, "dims": dims, "threads": threads, "args": args})
        else:
            idx = pos + len(kernel_name)
    return res


def audit_static(clean: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []

    def add(rid: str, msg: str) -> None:
        errs.append((rid, msg))

    # ---- 1. Original kernels preserved ----
    for k in ORIGINAL_KERNELS:
        if not re.search(r"\b" + re.escape(k) + r"\s*\(", clean):
            add("R1_REF_MISSING", f"missing fallback kernel {k}")

    # ---- 2. Env switches ----
    # Wave X39-1: HERD_MUSA_GR_R16_IMMA_UP defaulted OFF after X38 isolated S80 A/B (-0.98 tok/s);
    # opt-in via =1 remains fail-closed.
    for fn_name, env_name, default_ret in (("musa_gr_r16_imma_down_enabled", ENV_DOWN, "true"),
                                           ("musa_gr_r16_imma_up_enabled", ENV_UP, "false")):
        txt = extract_plain_fn(clean, fn_name)
        if txt is None:
            add("R1_ENV_MISSING", f"missing env switch {fn_name}")
            continue
        if f'"{env_name}"' not in txt:
            add("R1_ENV_VAR", f"{fn_name} missing getenv({env_name})")
        if not re.search(
            r"if\s*\(\s*!\s*v\s*\|\|\s*v\[0\]\s*==\s*'\\0'\s*\)\s*return\s+" + default_ret + r"\s*;",
            txt,
        ):
            add("R1_ENV_DEFAULT", f"{fn_name} default must be {default_ret} for unset/empty")
        if not re.search(r"if\s*\(\s*v\[0\]\s*==\s*'1'\s*&&\s*v\[1\]\s*==\s*'\\0'\s*\)\s*return\s+true\s*;", txt):
            add("R1_ENV_ONE", f"{fn_name} must accept '1'")
        if not re.search(r"if\s*\(\s*v\[0\]\s*==\s*'0'\s*&&\s*v\[1\]\s*==\s*'\\0'\s*\)\s*return\s+false\s*;", txt):
            add("R1_ENV_ZERO", f"{fn_name} must return false for '0'")
        if "abort" not in txt:
            add("R1_ENV_ABORT", f"{fn_name} must abort on invalid value")
        if "stderr" not in txt or env_name not in txt.split("stderr", 1)[-1]:
            add("R1_ENV_STDERR", f"{fn_name} stderr must name {env_name}")

    # ---- 3. Down IMMA kernel ----
    dk = extract_kernel_fn(clean, DOWN_NEW)
    if dk is None:
        add("R1_DOWN_KERNEL_MISSING", f"missing {DOWN_NEW}")
    else:
        if not re.search(r"__launch_bounds__\s*\(\s*128\s*,\s*4\s*\)", dk):
            add("R1_DOWN_LAUNCH_BOUNDS", "down imma kernel must use __launch_bounds__(128, 4)")
        if not re.search(r"\bunion\b[\s\S]*?\bs_x\s*\[\s*128\s*\][\s\S]*?\bs_w\s*\[\s*64\s*\]", dk):
            add("R1_DOWN_SMEM", "down imma kernel must have union { uint4 s_x[128]; uint32_t s_w[64]; }")
        if not re.search(r"static_assert\s*\([^;]*2048", dk):
            add("R1_DOWN_SMEM", "down imma kernel must static_assert 2048 B SMEM")
        if "__shfl" in dk:
            add("R1_DOWN_SHFL", "down imma kernel must not use __shfl*")
        if re.search(r"\batomic\w*\s*\(", dk):
            add("R1_DOWN_ATOMIC", "down imma kernel must not use atomics")
        if "__musa_imma_m16n8k16_mma" not in dk:
            add("R1_DOWN_IMMA", "down imma kernel must use __musa_imma_m16n8k16_mma")
        if not re.search(r"\bwr_idx\s*=\s*[^;]*\^[^;]*>>\s*1\s*\)\s*&\s*3", dk):
            add("R1_DOWN_SWIZZLE", "down imma kernel missing XOR swizzle (bx_r >> 1) & 3")
        if not re.search(r"_safe\b", dk) or not re.search(r"\?\s*\w+\s*:\s*0\b", dk):
            add("R1_DOWN_SAFE_CLAMP", "down imma kernel missing safe row clamp")
        if not re.search(r"__dp4a\s*\(\s*[\w.]+\s*,\s*0x01010101[uU]?\s*,\s*wsum\s*\)", dk):
            add("R1_DOWN_WSUM_DP4A", "down imma kernel missing __dp4a(..., 0x01010101u, wsum)")
        if dk.count("__syncthreads") < 3:
            add("R1_DOWN_SYNCS", "down imma kernel missing required barriers")
        if "partials[" not in dk.replace(" ", ""):
            add("R1_DOWN_PARTIALS", "down imma kernel missing partials write")
        if not re.search(r"2048[^\n;]*16384|16384[^\n;]*2048|2048u\s*\*\s*16384", dk):
            add("R1_DOWN_BIAS", "down imma kernel missing 2048u * 16384u bias")

    # ---- 4. Up IMMA kernel ----
    uk = extract_kernel_fn(clean, UP_NEW)
    if uk is None:
        add("R1_UP_KERNEL_MISSING", f"missing {UP_NEW}")
    else:
        if not re.search(r"template\s*<\s*bool\s+UPDATE_R\s*>", uk):
            add("R1_UP_TEMPLATE", "up imma kernel must be template <bool UPDATE_R>")
        if not re.search(r"__launch_bounds__\s*\(\s*128\s*,\s*4\s*\)", uk):
            add("R1_UP_LAUNCH_BOUNDS", "up imma kernel must use __launch_bounds__(128, 4)")
        if not (re.search(r"s_lo\s*\[\s*128\s*\]", uk) and
                re.search(r"s_lo_sc\s*\[\s*16\s*\]", uk) and
                re.search(r"s_lo_su\s*\[\s*16\s*\]", uk)):
            add("R1_UP_SMEM", "up imma kernel missing s_lo[128]/s_lo_sc[16]/s_lo_su[16]")
        if not re.search(r"static_assert\s*\([^;]*(?:2240|2560)", uk):
            add("R1_UP_SMEM", "up imma kernel missing static_assert <=2240 B SMEM")
        if "s_mix" in uk:
            add("R1_UP_SMIX", "up imma kernel must not reintroduce s_mix")
        if "__shfl" in uk:
            add("R1_UP_SHFL", "up imma kernel must not use __shfl*")
        if re.search(r"\batomic\w*\s*\(", uk):
            add("R1_UP_ATOMIC", "up imma kernel must not use atomics")
        if "__musa_imma_m16n8k16_mma" not in uk:
            add("R1_UP_IMMA", "up imma kernel must use __musa_imma_m16n8k16_mma")
        if not re.search(r"\bwr_idx\s*=\s*[^;]*\^[^;]*&\s*7", uk):
            add("R1_UP_SWIZZLE", "up imma kernel missing XOR swizzle & 7")
        if not re.search(r"_safe\b", uk) or not re.search(r"\?\s*\w+\s*:\s*0\b", uk):
            add("R1_UP_SAFE_CLAMP", "up imma kernel missing safe row clamp")
        if not (len(re.findall(r"\bfmaf\s*\(", uk)) >= 4 and
                "0.0f" in uk and
                re.search(r"\(\s*mh01\s*\+\s*mh23\s*\)\s*\*\s*0\.25f", uk)):
            add("R1_UP_FMA", "up imma kernel missing exact fmaf epilogue chain")
        if not re.search(r"if\s+constexpr\s*\(\s*UPDATE_R\s*\)", uk):
            add("R1_UP_UPDATE_R", "up imma kernel missing if constexpr (UPDATE_R) gate")

    # ---- 5. Host dispatch ----
    host = extract_plain_fn(clean, HOST_FN)
    if host is None:
        add("R1_HOST_MISSING", f"missing host {HOST_FN}")
        return errs
    required_env_calls = [
        "musa_gr_r16_split_inj4_enabled",
        "musa_gr_r16_piggyback_inj_enabled",
        "musa_gr_r16_down_16row_enabled",
        "musa_gr_r16_up_16row_enabled",
        "musa_gr_r16_imma_down_enabled",
        "musa_gr_r16_imma_up_enabled",
    ]
    for en in required_env_calls:
        if not re.search(r"\b" + en + r"\s*\(\s*\)", host):
            add("R1_HOST_ENV_MISSING", f"host missing call {en}()")

    p_split = host.find("musa_gr_r16_split_inj4_enabled")
    p_piggy = host.find("musa_gr_r16_piggyback_inj_enabled")
    p_d16 = host.find("musa_gr_r16_down_16row_enabled")
    p_id = host.find("musa_gr_r16_imma_down_enabled")
    p_u16 = host.find("musa_gr_r16_up_16row_enabled")
    p_iu = host.find("musa_gr_r16_imma_up_enabled")
    if not (0 <= p_split < p_piggy < p_d16 < p_id):
        add("R1_HOST_DOWN_ORDER", "host down env order must be split_inj4 < piggyback < down16 < imma_down")
    if not (0 <= p_u16 < p_iu):
        add("R1_HOST_UP_ORDER", "host up env order must be up16 < imma_up")

    d_new = find_launches(host, DOWN_NEW)
    u_new = find_launches(host, UP_NEW)
    d_fb = find_launches(host, DOWN_REF)
    u_fb = find_launches(host, UP_REF)
    if not d_new:
        add("R1_HOST_DOWN_LAUNCH", f"host missing {DOWN_NEW} launch")
    if not u_new:
        add("R1_HOST_UP_LAUNCH", f"host missing {UP_NEW} launch")
    if not d_fb:
        add("R1_HOST_FALLBACK", f"host missing fallback {DOWN_REF} launch")
    if not u_fb:
        add("R1_HOST_FALLBACK", f"host missing fallback {UP_REF} launch")
    if d_new and d_fb:
        if not (max(l["pos"] for l in d_new) < max(l["pos"] for l in d_fb)):
            add("R1_HOST_DOWN_ORDER", "imma_down launch must precede default 2half_grid fallback")
    if u_new and u_fb:
        if not (max(l["pos"] for l in u_new) < max(l["pos"] for l in u_fb)):
            add("R1_HOST_UP_ORDER", "imma_up launch must precede 2half_grid fallback")
    if not re.search(r"!\s*w_down\.is_u4", host):
        add("R1_HOST_DOWN_U8", "host imma_down must guard !w_down.is_u4")
    if not re.search(r"!\s*w_up\.is_u4", host):
        add("R1_HOST_UP_U8", "host imma_up must guard !w_up.is_u4")
    if not re.search(r"fast_seg_u32[^;\n]*&\s*15u|&\s*15u[^;\n]*fast_seg_u32", host):
        add("R1_HOST_DOWN_ALIGN", "host imma_down must check 16B alignment of fast_seg_u32")
    if not re.search(r"lo_u32[^;\n]*&\s*15u|&\s*15u[^;\n]*lo_u32", host):
        add("R1_HOST_UP_ALIGN", "host imma_up must check 16B alignment of lo_u32")
    for l in d_new:
        if not re.search(r"128\b", str(l["threads"])):
            add("R1_HOST_CFG", f"down imma launch must use 128 threads, got {l['threads']}")
        if "dgrid" not in str(l["dims"]):
            add("R1_HOST_CFG", f"down imma launch must use dgrid, got {l['dims']}")
    for l in u_new:
        if not re.search(r"128\b", str(l["threads"])):
            add("R1_HOST_CFG", f"up imma launch must use 128 threads, got {l['threads']}")
        if not re.fullmatch(r"\s*128[uU]?\s*", str(l["dims"])):
            add("R1_HOST_CFG", f"up imma launch must use grid 128u, got {l['dims']}")
    return errs


def compile_cpp(source: str, path: pathlib.Path, *flags: str) -> pathlib.Path:
    res = subprocess.run(
        ["c++", "-std=c++20", "-O1", "-fno-fast-math", "-ffp-contract=off",
         "-fsanitize=undefined", "-fno-sanitize-recover=all", *flags,
         "-x", "c++", "-", "-o", str(path)],
        input=source, text=True, capture_output=True, timeout=90,
    )
    if res.returncode != 0:
        raise AssertionError(f"g++ compile failed:\n{res.stderr}")
    return path


ENV_PROBE_TEMPLATE = r'''
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>

@FN_DOWN@

@FN_UP@

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    bool r = false;
    if (std::strcmp(argv[1], "down") == 0) r = musa_gr_r16_imma_down_enabled();
    else if (std::strcmp(argv[1], "up") == 0) r = musa_gr_r16_imma_up_enabled();
    else return 2;
    std::printf("%d\n", r ? 1 : 0);
    return 0;
}
'''


FIBER_PRELUDE = r'''
#include <algorithm>
#include <cmath>
#include <math.h>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <array>
#include <vector>
#include <random>
#include <limits>
#include <stdexcept>
#include <string>
#include <functional>
#include <ucontext.h>
#include <unistd.h>
#include <sys/mman.h>

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__ __restrict
#define __shared__ static
#define __expf(x) ::expf(x)

struct uint4 { uint32_t x, y, z, w; };
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    return uint4{x, y, z, w};
}
static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t acc) {
    uint32_t s = acc;
    for (int i = 0; i < 4; ++i) {
        s += ((a >> (8 * i)) & 0xFFu) * ((b >> (8 * i)) & 0xFFu);
    }
    return s;
}
template <typename T> static inline T min(T a, T b) { return a < b ? a : b; }
template <typename T> static inline T max(T a, T b) { return a > b ? a : b; }
static inline int __float2int_rn(float x) { return int(::nearbyintf(x)); }

namespace herd {
namespace musa_math {
static inline float sigmoidf_fast(float x) { return 1.0f / (1.0f + ::expf(-x)); }
}
}
using herd::musa_math::sigmoidf_fast;

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
static thread_local dim3 gridDim{1, 1, 1};
static thread_local dim3 blockIdx{0, 0, 0};
static thread_local dim3 threadIdx{0, 0, 0};

struct FiberFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct CtaRuntime {
    static constexpr int kMaxThreads = 256;
    static constexpr size_t kStackBytes = 128u * 1024u;
    ucontext_t main_ctx{};
    ucontext_t fib_ctx[kMaxThreads]{};
    std::vector<uint8_t> stacks;
    bool finished[kMaxThreads]{};
    int cur_tid = -1;
    int n_threads = 128;
    int arrived_in_epoch = 0;
    int finished_count = 0;
    int total_barriers = 0;
    int order_mode = 0; // 0 forward, 1 reverse, 2 rotate137, 3 evenodd
    int imma_step[kMaxThreads]{};
    uint32_t imma_a[2][64]{};
    uint32_t imma_b[2][32]{};
    std::function<void()> body;
    std::exception_ptr err;
    static CtaRuntime* g_cta;

    CtaRuntime() : stacks(size_t(kMaxThreads) * kStackBytes) {}

    void barrier() {
        ++arrived_in_epoch;
        if (swapcontext(&fib_ctx[cur_tid], &main_ctx) != 0) {
            throw FiberFailure("swapcontext_failed_at_barrier");
        }
    }
    static void fiber_trampoline() {
        auto* rt = g_cta;
        try {
            rt->body();
        } catch (...) {
            if (!rt->err) rt->err = std::current_exception();
        }
        rt->finished[rt->cur_tid] = true;
        ++rt->finished_count;
        setcontext(&rt->main_ctx);
    }
    int run(dim3 bidx, std::function<void()> fn, int nthr, int mode = 0) {
        blockIdx = bidx;
        n_threads = nthr;
        order_mode = mode;
        body = std::move(fn);
        g_cta = this;
        err = nullptr;
        finished_count = 0;
        arrived_in_epoch = 0;
        total_barriers = 0;
        for (int t = 0; t < kMaxThreads; ++t) { finished[t] = false; imma_step[t] = 0; }
        for (int t = 0; t < n_threads; ++t) {
            if (getcontext(&fib_ctx[t]) != 0) throw FiberFailure("getcontext_failed");
            fib_ctx[t].uc_stack.ss_sp = stacks.data() + size_t(t) * kStackBytes;
            fib_ctx[t].uc_stack.ss_size = kStackBytes;
            fib_ctx[t].uc_link = nullptr;
            makecontext(&fib_ctx[t], fiber_trampoline, 0);
        }
        while (finished_count < n_threads) {
            const int active_start = n_threads - finished_count;
            arrived_in_epoch = 0;
            for (int ii = 0; ii < n_threads; ++ii) {
                int t;
                if (order_mode == 0) t = ii;
                else if (order_mode == 1) t = n_threads - 1 - ii;
                else if (order_mode == 2) t = (ii * 137 + 73) % n_threads;
                else t = (ii & 1) ? (n_threads - 1 - (ii >> 1)) : (ii >> 1);
                if (t < 0 || t >= n_threads || finished[t]) continue;
                cur_tid = t;
                threadIdx = dim3(unsigned(t), 0, 0);
                if (swapcontext(&main_ctx, &fib_ctx[t]) != 0) {
                    throw FiberFailure("swapcontext_failed_to_fiber");
                }
                if (err) {
                    auto e = err;
                    g_cta = nullptr;
                    try { std::rethrow_exception(e); }
                    catch (const std::exception& ex) {
                        throw FiberFailure(std::string("kernel_exception: ") + ex.what());
                    }
                }
            }
            if (finished_count == n_threads) break;
            const int finished_during = active_start - (n_threads - finished_count);
            if (finished_during != 0) {
                g_cta = nullptr;
                throw FiberFailure("DIVERGENT_BARRIER_SOME_EXITED_EARLY");
            }
            if (arrived_in_epoch != active_start) {
                g_cta = nullptr;
                throw FiberFailure("DIVERGENT_BARRIER_INCOMPLETE_ARRIVAL");
            }
            ++total_barriers;
        }
        g_cta = nullptr;
        return total_barriers;
    }
};
CtaRuntime* CtaRuntime::g_cta = nullptr;
static inline void __syncthreads() { CtaRuntime::g_cta->barrier(); }

static inline uint32_t dot4_bytes(uint32_t a, uint32_t b) {
    uint32_t s = 0;
    for (int i = 0; i < 4; ++i) {
        s += ((a >> (8 * i)) & 0xFFu) * ((b >> (8 * i)) & 0xFFu);
    }
    return s;
}

// Real byte-level m16n8k16 unsigned U8 IMMA semantics matching Contig64 layout:
//   a from lanes 0..63 (lane = (m << 2) | k4), b from lanes 0..31 (lane = (n << 2) | k4),
//   output acc on lane (m = lane >> 3, n = lane & 7) += sum_k A[m, k] * B[n, k].
// Uses ping-pong imma_a/imma_b slots + 1 internal barrier per instruction so consecutive IMMAs never race.
static inline void __musa_imma_m16n8k16_mma(int32_t* acc_ptr, const int32_t* a_ptr, const int32_t* b_ptr,
                                            int32_t*, int, int, int, bool, int, int) {
    CtaRuntime* rt = CtaRuntime::g_cta;
    const int lane = int(threadIdx.x);
    const int slot = rt->imma_step[lane] & 1;
    rt->imma_step[lane] = rt->imma_step[lane] + 1;
    if (lane < 64) rt->imma_a[slot][lane] = uint32_t(*a_ptr);
    if (lane < 32) rt->imma_b[slot][lane] = uint32_t(*b_ptr);
    rt->barrier();
    const int m = lane >> 3;
    const int n = lane & 7;
    uint32_t sum = uint32_t(*acc_ptr);
    sum += dot4_bytes(rt->imma_a[slot][(m << 2) | 0], rt->imma_b[slot][(n << 2) | 0]);
    sum += dot4_bytes(rt->imma_a[slot][(m << 2) | 1], rt->imma_b[slot][(n << 2) | 1]);
    sum += dot4_bytes(rt->imma_a[slot][(m << 2) | 2], rt->imma_b[slot][(n << 2) | 2]);
    sum += dot4_bytes(rt->imma_a[slot][(m << 2) | 3], rt->imma_b[slot][(n << 2) | 3]);
    *acc_ptr = int32_t(sum);
}
'''

DOWN_ORACLE_HELPERS = r'''
static std::vector<uint32_t> make_u32(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint32_t> v(n);
    for (auto& x : v) x = rng();
    return v;
}
static std::vector<float> make_f32(size_t n, uint32_t seed, float lo, float hi) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}
static std::vector<uint4> make_u4vec(size_t n, uint32_t seed, bool all_ff = false) {
    std::vector<uint4> v(n);
    if (all_ff) {
        for (auto& x : v) x = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
        return v;
    }
    std::mt19937 rng(seed);
    for (auto& x : v) { x.x = rng(); x.y = rng(); x.z = rng(); x.w = rng(); }
    return v;
}

template <bool FUSED_DUMMY>
static int run_down_case(const char* name, int rows, int hc_lr, bool fused_inj,
                         uint32_t seed, CtaRuntime& rt, int order_mode, bool all_ff = false) {
    (void)FUSED_DUMMY;
    const int n_act = hc_lr + (fused_inj ? 4 : 0);
    const int n_pad = ((n_act + 63) / 64) * 64;
    const int grid_x = (n_act + 15) / 16;
    const size_t partial_words = size_t(rows) * 4u * size_t(n_pad);
    const size_t guard_words = 512u;
    std::vector<uint32_t> ref_buf(partial_words + guard_words, 0xDEADBEEFu);
    std::vector<uint32_t> got_buf(partial_words + guard_words, 0xDEADBEEFu);

    const int max_b64 = (grid_x - 1) >> 2;
    const size_t per_b64 = size_t(8192 >> 6) * 4u * 64u;
    const size_t w_count = size_t(max_b64 + 1) * per_b64 + 8192u;
    auto w = make_u4vec(w_count, seed + 1u, all_ff);
    auto seg_u32 = make_u32(2u * 4u * 8u * 512u, seed + 2u);
    if (all_ff) {
        for (auto& x : seg_u32) x = 0xFFFFFFFFu;
    }
    auto seg_sc = make_f32(2u * 4u * 8u, seed + 3u, -1.5f, 1.5f);
    auto seg_su = make_u32(2u * 4u * 8u, seed + 4u);

    float* ref_p = reinterpret_cast<float*>(ref_buf.data());
    float* got_p = reinterpret_cast<float*>(got_buf.data());

    for (int by = 0; by < 4; ++by) {
        for (int bx = 0; bx < 2 * grid_x; ++bx) {
            rt.run(dim3(unsigned(bx), unsigned(by), 1u), [&]() {
                imma_gr_down_prequant_r8_2half_grid_kernel<false, false>(
                    w.data(), seg_u32.data(), seg_sc.data(), seg_su.data(),
                    ref_p, 8192, n_pad, rows);
            }, 256, order_mode);
        }
    }
    int grid_barriers = 0;
    for (int by = 0; by < 4; ++by) {
        for (int bx = 0; bx < grid_x; ++bx) {
            int b = rt.run(dim3(unsigned(bx), unsigned(by), 1u), [&]() {
                imma_gr_down_imma_r16_kernel(
                    w.data(), seg_u32.data(), seg_sc.data(), seg_su.data(),
                    got_p, 8192, n_pad, rows);
            }, 128, order_mode);
            grid_barriers += b;
        }
    }
    if (memcmp(ref_buf.data(), got_buf.data(), ref_buf.size() * sizeof(uint32_t)) != 0) {
        for (size_t i = 0; i < ref_buf.size(); ++i) {
            if (ref_buf[i] != got_buf[i]) {
                std::printf("FAIL %s (order=%d) down mismatch word %zu/%zu ref=%08x got=%08x\n",
                            name, order_mode, i, ref_buf.size(), ref_buf[i], got_buf[i]);
                break;
            }
        }
        return 1;
    }
    std::printf("DOWN_IMAM_OK %s rows=%d hc_lr=%d fused=%d order=%d barriers=%d\n",
                name, rows, hc_lr, int(fused_inj), order_mode, grid_barriers);
    return 0;
}

template <bool UPDATE_R>
static int run_up_case(const char* name, int rows, int hc_lr, uint32_t seed,
                       CtaRuntime& rt, int order_mode, bool all_ff = false) {
    const size_t lo_words = 16u * 64u;
    const int k_factor = hc_lr >> 6;
    const size_t w_count = size_t(128u) * size_t(k_factor) * 256u;
    const size_t om_words = size_t(rows) * 2048u;
    const size_t om_guard = 2048u;
    const size_t ri_words = size_t(rows) * 4u * 2048u;
    const size_t ri_guard = 4096u;

    auto lo_u32 = make_u32(lo_words, seed + 11u);
    if (all_ff) for (auto& x : lo_u32) x = 0xFFFFFFFFu;
    auto lo_sc = make_f32(16u, seed + 12u, -1.5f, 1.5f);
    auto lo_su = make_u32(16u, seed + 13u);
    auto w_up = make_u4vec(w_count, seed + 14u, all_ff);
    auto wu_scales = make_f32(8192u, seed + 15u, -1.5f, 1.5f);
    auto wu_sums = make_u32(8192u, seed + 16u);
    auto gr_xn = make_f32(16u * 4u * 2048u, seed + 17u, -1.5f, 1.5f);
    auto prev_ao = make_f32(16u * 2048u, seed + 18u, -1.5f, 1.5f);
    auto prev_inj = make_f32(16u * 4u, seed + 19u, -1.5f, 1.5f);
    auto ri_init = make_f32(ri_words, seed + 20u, -1.5f, 1.5f);

    std::vector<uint32_t> ref_om(om_words + om_guard, 0xDEADBEEFu);
    std::vector<uint32_t> got_om(om_words + om_guard, 0xDEADBEEFu);
    std::vector<uint32_t> ref_ri(ri_words + ri_guard, 0xDEADBEEFu);
    std::vector<uint32_t> got_ri(ri_words + ri_guard, 0xDEADBEEFu);
    std::memcpy(ref_ri.data(), ri_init.data(), ri_words * sizeof(float));
    std::memcpy(got_ri.data(), ri_init.data(), ri_words * sizeof(float));

    float* ref_om_p = reinterpret_cast<float*>(ref_om.data());
    float* got_om_p = reinterpret_cast<float*>(got_om.data());
    float* ref_ri_p = reinterpret_cast<float*>(ref_ri.data());
    float* got_ri_p = reinterpret_cast<float*>(got_ri.data());

    for (int bx = 0; bx < 256; ++bx) {
        rt.run(dim3(unsigned(bx), 1u, 1u), [&]() {
            imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel<false, UPDATE_R>(
                lo_u32.data(), lo_sc.data(), lo_su.data(), w_up.data(),
                wu_scales.data(), wu_sums.data(), gr_xn.data(),
                ref_om_p, ref_ri_p, prev_ao.data(), prev_inj.data(), hc_lr, rows);
        }, 256, order_mode);
    }
    int grid_barriers = 0;
    for (int bx = 0; bx < 128; ++bx) {
        int b = rt.run(dim3(unsigned(bx), 1u, 1u), [&]() {
            imma_gr_up_gate_mean_imma_r16_kernel<UPDATE_R>(
                lo_u32.data(), lo_sc.data(), lo_su.data(), w_up.data(),
                wu_scales.data(), wu_sums.data(), gr_xn.data(),
                got_om_p, got_ri_p, prev_ao.data(), prev_inj.data(), hc_lr, rows);
        }, 128, order_mode);
        grid_barriers += b;
    }
    if (memcmp(ref_om.data(), got_om.data(), ref_om.size() * sizeof(uint32_t)) != 0) {
        for (size_t i = 0; i < ref_om.size(); ++i) {
            if (ref_om[i] != got_om[i]) {
                std::printf("FAIL %s (order=%d) up out_mixed mismatch word %zu: ref=%08x got=%08x\n",
                            name, order_mode, i, ref_om[i], got_om[i]);
                break;
            }
        }
        return 1;
    }
    if (memcmp(ref_ri.data(), got_ri.data(), ref_ri.size() * sizeof(uint32_t)) != 0) {
        for (size_t i = 0; i < ref_ri.size(); ++i) {
            if (ref_ri[i] != got_ri[i]) {
                std::printf("FAIL %s (order=%d) up r_io mismatch word %zu: ref=%08x got=%08x\n",
                            name, order_mode, i, ref_ri[i], got_ri[i]);
                break;
            }
        }
        return 1;
    }
    for (size_t i = om_words; i < got_om.size(); ++i) {
        if (got_om[i] != 0xDEADBEEFu) {
            std::printf("FAIL %s out_mixed guard corrupted word %zu\n", name, i);
            return 1;
        }
    }
    for (size_t i = ri_words; i < got_ri.size(); ++i) {
        if (got_ri[i] != 0xDEADBEEFu) {
            std::printf("FAIL %s r_io guard corrupted word %zu\n", name, i);
            return 1;
        }
    }
    std::printf("UP_IMAM_OK %s rows=%d hc_lr=%d upd=%d order=%d barriers=%d\n",
                name, rows, hc_lr, int(UPDATE_R), order_mode, grid_barriers);
    return 0;
}

int main() {
    CtaRuntime rt;
    int fails = 0;
    const int row_vals[4] = {9, 10, 15, 16};
    try {
        int idx = 0;
        for (int ri = 0; ri < 4; ++ri) {
            for (int hi = 0; hi < 2; ++hi) {
                const int hc = hi ? 256 : 128;
                for (int fi = 0; fi < 2; ++fi) {
                    const int rows = row_vals[ri];
                    const int ord = (idx & 1) ? 1 : 0;
                    char nm[96];
                    std::snprintf(nm, sizeof(nm), "d_r%d_h%d_f%d", rows, hc, fi);
                    fails += run_down_case<false>(nm, rows, hc, fi != 0, 0x100u + uint32_t(idx), rt, ord);
                    ++idx;
                }
            }
        }
        // Maximal case in both orders + all-0xFF degenerate stress.
        fails += run_down_case<false>("d_max_fwd", 16, 256, true, 0x1F0u, rt, 0);
        fails += run_down_case<false>("d_max_rev", 16, 256, true, 0x1F1u, rt, 1);
        fails += run_down_case<false>("d_allff_rev", 16, 256, true, 0x1F2u, rt, 1, true);

        idx = 0;
        for (int ri = 0; ri < 4; ++ri) {
            for (int hi = 0; hi < 2; ++hi) {
                const int hc = hi ? 256 : 128;
                for (int ui = 0; ui < 2; ++ui) {
                    const int rows = row_vals[ri];
                    const int ord = (idx & 1) ? 1 : 0;
                    char nm[96];
                    std::snprintf(nm, sizeof(nm), "u_r%d_h%d_p%d", rows, hc, ui);
                    if (ui) fails += run_up_case<true>(nm, rows, hc, 0x200u + uint32_t(idx), rt, ord);
                    else fails += run_up_case<false>(nm, rows, hc, 0x200u + uint32_t(idx), rt, ord);
                    ++idx;
                }
            }
        }
        fails += run_up_case<true>("u_max_fwd", 16, 256, 0x2F0u, rt, 0);
        fails += run_up_case<true>("u_max_rev", 16, 256, 0x2F1u, rt, 1);
        fails += run_up_case<true>("u_allff_rev", 16, 256, 0x2F2u, rt, 1, true);
    } catch (const std::exception& e) {
        std::printf("ORACLE_EXCEPTION: %s\n", e.what());
        return 2;
    }
    if (fails == 0) std::printf("X38_GR_IMMA_ORACLE_OK\n");
    return fails == 0 ? 0 : 1;
}
'''


# Barrier-free IMMA stub used ONLY for the dynamic WAR-race witness: allows us to observe
# whether removing the post-loop WAR __syncthreads() causes s_x corruption under hostile Reverse order.
WAR_STUB_PRELUDE = FIBER_PRELUDE.replace(
    r'''static inline void __musa_imma_m16n8k16_mma(int32_t* acc_ptr, const int32_t* a_ptr, const int32_t* b_ptr,
                                            int32_t*, int, int, int, bool, int, int) {
    CtaRuntime* rt = CtaRuntime::g_cta;
    const int lane = int(threadIdx.x);
    const int slot = rt->imma_step[lane] & 1;
    rt->imma_step[lane] = rt->imma_step[lane] + 1;
    if (lane < 64) rt->imma_a[slot][lane] = uint32_t(*a_ptr);
    if (lane < 32) rt->imma_b[slot][lane] = uint32_t(*b_ptr);
    rt->barrier();
    const int m = lane >> 3;
    const int n = lane & 7;
    uint32_t sum = uint32_t(*acc_ptr);
    sum += dot4_bytes(rt->imma_a[slot][(m << 2) | 0], rt->imma_b[slot][(n << 2) | 0]);
    sum += dot4_bytes(rt->imma_a[slot][(m << 2) | 1], rt->imma_b[slot][(n << 2) | 1]);
    sum += dot4_bytes(rt->imma_a[slot][(m << 2) | 2], rt->imma_b[slot][(n << 2) | 2]);
    sum += dot4_bytes(rt->imma_a[slot][(m << 2) | 3], rt->imma_b[slot][(n << 2) | 3]);
    *acc_ptr = int32_t(sum);
}''',
    r'''static inline void __musa_imma_m16n8k16_mma(int32_t* acc_ptr, const int32_t* a_ptr, const int32_t* b_ptr,
                                            int32_t*, int, int, int, bool, int, int) {
    const uint32_t a = uint32_t(*a_ptr);
    const uint32_t b = uint32_t(*b_ptr);
    *acc_ptr = int32_t(uint32_t(*acc_ptr) ^ (a * 0x9e3779b1u) ^ (b * 0x85ebca6bu) ^ uint32_t(threadIdx.x + 1));
}'''
)

WAR_WITNESS_MAIN = r'''
int main() {
    CtaRuntime rt;
    try {
        const int rows = 16;
        // Use n_in=256 so k64=4, k64_seg=1 (odd last kt reads DBUF buffer 0, which sm.s_w aliases).
        // With the WAR __syncthreads() missing, Reverse schedule lets lanes 32..63 overwrite buffer 0
        // via sm.s_w before lanes 0..31 read s_x for kt=0.
        const int n_in = 256;
        const int hc_lr = 128;
        const int n_act = hc_lr;
        const int n_pad = ((n_act + 63) / 64) * 64;
        const int grid_x = (n_act + 15) / 16;
        const size_t partial_words = size_t(rows) * 4u * size_t(n_pad);
        const size_t guard_words = 256u;
        const int max_b64 = (grid_x - 1) >> 2;
        const size_t per_b64 = size_t(n_in >> 6) * 4u * 64u;
        const size_t w_count = size_t(max_b64 + 1) * per_b64 + 8192u;
        std::mt19937 rng(0x5150u);
        std::vector<uint4> w(w_count);
        for (auto& x : w) { x.x = rng(); x.y = rng(); x.z = rng(); x.w = rng(); }
        std::vector<uint32_t> seg_u32(2u * 4u * 8u * 512u);
        for (auto& x : seg_u32) x = rng();
        std::vector<float> seg_sc(2u * 4u * 8u);
        for (auto& x : seg_sc) x = 0.5f;
        std::vector<uint32_t> seg_su(2u * 4u * 8u);
        for (auto& x : seg_su) x = rng();

        auto run_one = [&](bool mutate, int order_mode, std::vector<uint32_t>& out) {
            out.assign(partial_words + guard_words, 0xDEADBEEFu);
            float* p = reinterpret_cast<float*>(out.data());
            // Run only CTA (bx=0, by=0) for speed; it still exercises the post-loop WAR hazard.
            rt.run(dim3(0u, 0u, 1u), [&]() {
                if (!mutate) {
                    imma_gr_down_imma_r16_kernel(
                        w.data(), seg_u32.data(), seg_sc.data(), seg_su.data(),
                        p, n_in, n_pad, rows);
                } else {
                    imma_gr_down_imma_r16_kernel_WAR_MUT(
                        w.data(), seg_u32.data(), seg_sc.data(), seg_su.data(),
                        p, n_in, n_pad, rows);
                }
            }, 128, order_mode);
        };

        std::vector<uint32_t> base_rev, mut_rev, base_fwd, mut_fwd;
        run_one(false, 1, base_rev);
        run_one(true, 1, mut_rev);
        run_one(false, 0, base_fwd);
        run_one(true, 0, mut_fwd);
        const bool rev_diff = std::memcmp(base_rev.data(), mut_rev.data(), base_rev.size() * sizeof(uint32_t)) != 0;
        const bool fwd_diff = std::memcmp(base_fwd.data(), mut_fwd.data(), base_fwd.size() * sizeof(uint32_t)) != 0;
        std::printf("WAR_WITNESS rev_diff=%d fwd_diff=%d\n", int(rev_diff), int(fwd_diff));
        if (!rev_diff) {
            std::printf("WAR_WITNESS_FAIL: Reverse schedule did not detect missing WAR barrier\n");
            return 1;
        }
        std::printf("WAR_WITNESS_OK\n");
        return 0;
    } catch (const std::exception& e) {
        std::printf("WAR_WITNESS_EXCEPTION: %s\n", e.what());
        return 2;
    }
}
'''


GUARD_MAIN = r'''
int main(int argc, char** argv) {
    if (argc < 3) return 2;
    const bool is_up = (std::strcmp(argv[1], "up") == 0);
    const int rows = std::atoi(argv[2]);
    const int which_ks = (argc >= 4) ? std::atoi(argv[3]) : 0;
    const long pg = ::sysconf(_SC_PAGESIZE);
    auto alloc_guarded = [&](size_t bytes) -> uint8_t* {
        const size_t data_pages = (bytes + size_t(pg) - 1) / size_t(pg);
        const size_t map_bytes = (data_pages + 1) * size_t(pg);
        uint8_t* raw = static_cast<uint8_t*>(::mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (raw == MAP_FAILED) throw std::runtime_error("mmap failed");
        if (::mprotect(raw + data_pages * size_t(pg), size_t(pg), PROT_NONE) != 0)
            throw std::runtime_error("mprotect failed");
        return raw + data_pages * size_t(pg) - bytes; // end flush against PROT_NONE guard page
    };
    try {
        CtaRuntime rt;
        if (!is_up) {
            // Down OOB guard: rows=9 -> by=0 max valid seg is half=1,ks=0,rl=0 -> seg 32 (end 33*512 u32);
            // rows=15 -> by=0 max valid seg is half=1,ks=0,rl=6 -> seg 38 (end 39*512 u32).
            const int hrows = rows - 8;
            const size_t seg_words = is_up ? 0 : size_t(32 + which_ks * 8 + hrows) * 512u;
            uint8_t* seg_raw = alloc_guarded(seg_words * sizeof(uint32_t));
            uint32_t* seg_u32 = reinterpret_cast<uint32_t*>(seg_raw);
            for (size_t i = 0; i < seg_words; ++i) seg_u32[i] = uint32_t(0x10000000u + i);
            const size_t meta_count = size_t(32 + which_ks * 8 + hrows);
            uint8_t* sc_raw = alloc_guarded(meta_count * sizeof(float));
            float* seg_sc = reinterpret_cast<float*>(sc_raw);
            for (size_t i = 0; i < meta_count; ++i) seg_sc[i] = 0.01f;
            uint8_t* su_raw = alloc_guarded(meta_count * sizeof(uint32_t));
            uint32_t* seg_su = reinterpret_cast<uint32_t*>(su_raw);
            for (size_t i = 0; i < meta_count; ++i) seg_su[i] = 1u;

            const int n_act = 256;
            const int n_pad = 320;
            const int grid_x = 17;
            const int max_b64 = (grid_x - 1) >> 2;
            const size_t per_b64 = size_t(8192 >> 6) * 4u * 64u;
            const size_t w_count = size_t(max_b64 + 1) * per_b64 + 8192u;
            std::vector<uint4> w(w_count);
            for (auto& x : w) x = make_uint4(0x01020304u, 0x05060708u, 0x090A0B0Cu, 0x0D0E0F10u);
            std::vector<uint32_t> partials(size_t(rows) * 4u * size_t(n_pad));
            rt.run(dim3(16u, unsigned(which_ks), 1u), [&]() {
                imma_gr_down_imma_r16_kernel(
                    w.data(), seg_u32, seg_sc, seg_su, reinterpret_cast<float*>(partials.data()),
                    8192, n_pad, rows);
            }, 128, 0);
            std::printf("DOWN_GUARD_OK rows=%d ks=%d\n", rows, which_ks);
            return 0;
        } else {
            // Up OOB guard: lo_u32 is rows*64 u32 (16B aligned); lo_sc/lo_su are rows floats/u32.
            const size_t lo_words = size_t(rows) * 64u;
            uint8_t* lo_raw = alloc_guarded(lo_words * sizeof(uint32_t));
            uint32_t* lo_u32 = reinterpret_cast<uint32_t*>(lo_raw);
            for (size_t i = 0; i < lo_words; ++i) lo_u32[i] = uint32_t(0x20000000u + i);
            uint8_t* sc_raw = alloc_guarded(size_t(rows) * sizeof(float));
            float* lo_sc = reinterpret_cast<float*>(sc_raw);
            for (int i = 0; i < rows; ++i) lo_sc[i] = 0.01f;
            uint8_t* su_raw = alloc_guarded(size_t(rows) * sizeof(uint32_t));
            uint32_t* lo_su = reinterpret_cast<uint32_t*>(su_raw);
            for (int i = 0; i < rows; ++i) lo_su[i] = 1u;

            const int hc_lr = 256;
            const size_t w_count = size_t(128u) * size_t(hc_lr >> 6) * 256u;
            std::vector<uint4> w_up(w_count);
            for (auto& x : w_up) x = make_uint4(0x01020304u, 0x05060708u, 0x090A0B0Cu, 0x0D0E0F10u);
            std::vector<float> wu_scales(8192u, 0.01f), gr_xn(16u * 4u * 2048u, 0.1f);
            std::vector<float> prev_ao(16u * 2048u, 0.1f), prev_inj(16u * 4u, 0.1f);
            std::vector<uint32_t> wu_sums(8192u, 1u);
            std::vector<float> out_mixed(size_t(rows) * 2048u);
            std::vector<float> r_io(size_t(rows) * 4u * 2048u, 0.1f);
            for (int bx = 0; bx < 2; ++bx) {
                rt.run(dim3(unsigned(bx), 0u, 1u), [&]() {
                    imma_gr_up_gate_mean_imma_r16_kernel<true>(
                        lo_u32, lo_sc, lo_su, w_up.data(), wu_scales.data(), wu_sums.data(),
                        gr_xn.data(), out_mixed.data(), r_io.data(), prev_ao.data(), prev_inj.data(),
                        hc_lr, rows);
                }, 128, 0);
            }
            std::printf("UP_GUARD_OK rows=%d\n", rows);
            return 0;
        }
    } catch (const std::exception& e) {
        std::printf("GUARD_EXCEPTION: %s\n", e.what());
        return 2;
    }
}
'''


def replace_once(src: str, old: str, new: str) -> str:
    if old not in src:
        raise AssertionError(f"mutation anchor missing: {old!r}")
    return src.replace(old, new, 1)


class TestWaveX38GrR16Imma(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = HIP_SRC.read_text(encoding="utf-8")
        cls.clean = strip_comments(cls.raw)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.td = pathlib.Path(cls.tmp.name)

    # ------------------------------------------------------------------
    # R1 Static contract audit
    # ------------------------------------------------------------------
    def test_r1_static_contract_audit(self) -> None:
        errs = audit_static(self.clean)
        if errs:
            self.fail("R1 static violations:\n" + "\n".join(f"  [{c}] {m}" for c, m in errs))

    # ------------------------------------------------------------------
    # R2 env fail-closed 10-point CCT
    # ------------------------------------------------------------------
    def test_r2_fail_closed_env_cct(self) -> None:
        fn_d = extract_plain_fn(self.clean, "musa_gr_r16_imma_down_enabled")
        fn_u = extract_plain_fn(self.clean, "musa_gr_r16_imma_up_enabled")
        self.assertIsNotNone(fn_d, "musa_gr_r16_imma_down_enabled missing")
        self.assertIsNotNone(fn_u, "musa_gr_r16_imma_up_enabled missing")
        src = ENV_PROBE_TEMPLATE.replace("@FN_DOWN@", fn_d or "").replace("@FN_UP@", fn_u or "")
        exe = compile_cpp(src, self.td / "env_probe")
        for arg, env_name, default_out in (("down", ENV_DOWN, "1"), ("up", ENV_UP, "0")):
            cases = [
                (None, False, default_out),
                ("", False, default_out),
                ("1", False, "1"),
                ("0", False, "0"),
                ("2", True, None),
                ("true", True, None),
                (" 1", True, None),
                ("10", True, None),
                ("-1", True, None),
                ("yes", True, None),
            ]
            other = ENV_UP if arg == "down" else ENV_DOWN
            for val, expect_abort, expect_out in cases:
                with self.subTest(switch=env_name, value=val):
                    env = {k: v for k, v in os.environ.items() if k not in (ENV_DOWN, ENV_UP)}
                    if val is not None:
                        env[env_name] = val
                    r = subprocess.run([str(exe), arg], env=env, text=True,
                                       capture_output=True, timeout=15)
                    if expect_abort:
                        self.assertEqual(r.returncode, -signal.SIGABRT,
                                         f"{env_name}={val!r}: expected SIGABRT, got rc={r.returncode} out={r.stdout!r} err={r.stderr!r}")
                        self.assertIn(env_name, r.stderr,
                                      f"{env_name}={val!r}: stderr must name env var: {r.stderr!r}")
                    else:
                        self.assertEqual(r.returncode, 0, f"{env_name}={val!r}: {r.stderr}")
                        self.assertEqual(r.stdout.strip(), expect_out,
                                         f"{env_name}={val!r}: expected {expect_out}")

    # ------------------------------------------------------------------
    # R3 C++20 UBSan 0-ULP cross-kernel fiber oracle + OOB guards
    # ------------------------------------------------------------------
    def _oracle_source(self, prelude: str = FIBER_PRELUDE, extra_main: str = DOWN_ORACLE_HELPERS,
                       down_fn_name: str = DOWN_NEW) -> str:
        parts = [prelude]
        for helper in ("imma_reduce4_u32_smem", "imma_reduce4_u32_pair_smem"):
            fn = extract_plain_fn(self.clean, helper)
            self.assertIsNotNone(fn, f"missing helper {helper}")
            parts.append(fn or "")
        for kern in (DOWN_REF, UP_REF):
            fn = extract_template_fn(self.clean, kern)
            self.assertIsNotNone(fn, f"missing reference kernel {kern}")
            parts.append(fn or "")
        d_new = extract_kernel_fn(self.clean, DOWN_NEW)
        u_new = extract_kernel_fn(self.clean, UP_NEW)
        self.assertIsNotNone(d_new, f"missing {DOWN_NEW}")
        self.assertIsNotNone(u_new, f"missing {UP_NEW}")
        if down_fn_name != DOWN_NEW:
            d_new = (d_new or "").replace(DOWN_NEW, down_fn_name, 1)
        parts.append(d_new or "")
        parts.append(u_new or "")
        parts.append(extra_main)
        return "\n".join(parts)

    def test_r3_fiber_0ulp_cross_oracle(self) -> None:
        src = self._oracle_source()
        exe = compile_cpp(src, self.td / "oracle")
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=240)
        self.assertEqual(r.returncode, 0,
                         f"0-ULP oracle failed (rc={r.returncode}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
        self.assertIn("X38_GR_IMMA_ORACLE_OK", r.stdout)

    def test_r3b_mprotect_guard_oob(self) -> None:
        parts = [FIBER_PRELUDE]
        for helper in ("imma_reduce4_u32_smem", "imma_reduce4_u32_pair_smem"):
            fn = extract_plain_fn(self.clean, helper)
            parts.append(fn or "")
        for kern in (DOWN_NEW, UP_NEW):
            fn = extract_kernel_fn(self.clean, kern)
            self.assertIsNotNone(fn, f"missing {kern}")
            parts.append(fn or "")
        parts.append(GUARD_MAIN)
        exe = compile_cpp("\n".join(parts), self.td / "guard_oob")
        # Down OOB guard: rows 9,15 with ks=0 and ks=3; Up OOB guard: rows 9,15
        checks = [
            ("down", 9, 0), ("down", 9, 3),
            ("down", 15, 0), ("down", 15, 3),
            ("up", 9, 0), ("up", 15, 0),
        ]
        for mode, rows, ks in checks:
            with self.subTest(mode=mode, rows=rows, ks=ks):
                r = subprocess.run([str(exe), mode, str(rows), str(ks)],
                                   capture_output=True, text=True, timeout=60)
                self.assertEqual(
                    r.returncode, 0,
                    f"mprotect OOB guard failed mode={mode} rows={rows} ks={ks}: "
                    f"rc={r.returncode} stdout={r.stdout!r} stderr={r.stderr!r}",
                )

    def test_r3c_dynamic_war_barrier_removal_witness(self) -> None:
        d_new = extract_kernel_fn(self.clean, DOWN_NEW)
        self.assertIsNotNone(d_new, f"missing {DOWN_NEW}")
        fn = d_new or ""
        # Locate the sm.s_w store and remove the closest preceding __syncthreads(); (the post-loop WAR barrier).
        m_w = re.search(r"sm\.s_w\s*\[", fn)
        self.assertIsNotNone(m_w, "cannot find sm.s_w store in down imma kernel")
        w_pos = m_w.start() if m_w else len(fn)
        sync_matches = list(re.finditer(r"__syncthreads\s*\(\s*\)\s*;", fn[:w_pos]))
        self.assertTrue(sync_matches, "no __syncthreads() before sm.s_w store")
        last_sync = sync_matches[-1]
        mutated_fn = fn[:last_sync.start()] + fn[last_sync.end():]
        # Rename the mutated kernel so both unmutated and mutated can coexist.
        mutated_fn = mutated_fn.replace(DOWN_NEW, DOWN_NEW + "_WAR_MUT", 1)
        parts = [WAR_STUB_PRELUDE]
        for helper in ("imma_reduce4_u32_smem", "imma_reduce4_u32_pair_smem"):
            parts.append(extract_plain_fn(self.clean, helper) or "")
        parts.append(fn)
        parts.append(mutated_fn)
        parts.append(WAR_WITNESS_MAIN)
        exe = compile_cpp("\n".join(parts), self.td / "war_witness")
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=90)
        self.assertEqual(r.returncode, 0,
                         f"WAR witness failed (rc={r.returncode}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
        self.assertIn("WAR_WITNESS_OK", r.stdout)

    # ------------------------------------------------------------------
    # R4 28 single-fault mutants killed by exact rule IDs
    # ------------------------------------------------------------------
    def test_r4_adversarial_single_fault_mutants(self) -> None:
        base = self.clean
        dk = extract_kernel_fn(base, DOWN_NEW) or ""
        uk = extract_kernel_fn(base, UP_NEW) or ""
        host = extract_plain_fn(base, HOST_FN) or ""
        self.assertTrue(dk and uk and host, "missing live anchors")
        mutants: List[Tuple[str, str, str]] = []

        def mut_in_fn(src: str, fn_text: str, old: str, new: str) -> str:
            if old not in fn_text:
                raise AssertionError(f"anchor missing in fn: {old!r}")
            return src.replace(fn_text, fn_text.replace(old, new, 1), 1)

        def mut_in_env(src: str, fn_name: str, old: str, new: str) -> str:
            ft = extract_plain_fn(src, fn_name)
            if ft is None or old not in ft:
                raise AssertionError(f"anchor missing in env {fn_name}: {old!r}")
            return src.replace(ft, ft.replace(old, new, 1), 1)

        # M01 env down default false
        mutants.append(("M01_ENV_DOWN_DEFAULT", mut_in_env(
            base, "musa_gr_r16_imma_down_enabled",
            "if (!v || v[0] == '\\0') return true;", "if (!v || v[0] == '\\0') return false;"),
            "R1_ENV_DEFAULT"))
        # M01b env up default true (Wave X39-1: UP defaulted OFF)
        mutants.append(("M01B_ENV_UP_DEFAULT", mut_in_env(
            base, "musa_gr_r16_imma_up_enabled",
            "if (!v || v[0] == '\\0') return false;", "if (!v || v[0] == '\\0') return true;"),
            "R1_ENV_DEFAULT"))
        # M02 env down no abort
        mutants.append(("M02_ENV_DOWN_NO_ABORT", mut_in_env(
            base, "musa_gr_r16_imma_down_enabled", "std::abort();", "return false;"),
            "R1_ENV_ABORT"))
        # M03 env up wrong stderr name (mutate both getenv and stderr mentions so stderr check fires)
        up_env_fn = extract_plain_fn(base, "musa_gr_r16_imma_up_enabled") or ""
        mutants.append(("M03_ENV_UP_STDERR", base.replace(
            up_env_fn, up_env_fn.replace(ENV_UP, "WRONG_ENV"), 1),
            "R1_ENV_STDERR"))
        # M04 env up zero returns true
        mutants.append(("M04_ENV_UP_ZERO", mut_in_env(
            base, "musa_gr_r16_imma_up_enabled",
            "if (v[0] == '0' && v[1] == '\\0') return false;",
            "if (v[0] == '0' && v[1] == '\\0') return true;"),
            "R1_ENV_ZERO"))
        # M05 down launch bounds
        mutants.append(("M05_DOWN_LAUNCH_BOUNDS", mut_in_fn(
            base, dk, "__launch_bounds__(128, 4)", "__launch_bounds__(128, 2)"),
            "R1_DOWN_LAUNCH_BOUNDS"))
        # M06 down SMEM budget >2048
        mutants.append(("M06_DOWN_SMEM_BUDGET", mut_in_fn(
            base, dk, "static_assert(sizeof(sm) == 2048u", "static_assert(sizeof(sm) == 4096u"),
            "R1_DOWN_SMEM"))
        # M07 down shfl injection
        def inj_after_brace(fn_text: str, code: str) -> str:
            b = fn_text.find("{")
            return fn_text[: b + 1] + "\n" + code + "\n" + fn_text[b + 1 :]
        mutants.append(("M07_DOWN_SHFL", base.replace(dk, inj_after_brace(dk, "(void)__shfl_xor_sync(0xffffffffu, 0u, 1);"), 1),
                        "R1_DOWN_SHFL"))
        # M08 down atomic injection
        mutants.append(("M08_DOWN_ATOMIC", base.replace(dk, inj_after_brace(dk, "atomicAdd((int*)0, 1);"), 1),
                        "R1_DOWN_ATOMIC"))
        # M09 down no IMMA
        mutants.append(("M09_DOWN_NO_IMMA", base.replace(dk, dk.replace("__musa_imma_m16n8k16_mma", "imma_fake"), 1),
                        "R1_DOWN_IMMA"))
        # M10 down swizzle broken
        mutants.append(("M10_DOWN_SWIZZLE", mut_in_fn(
            base, dk, "((bx_r >> 1) & 3)", "((bx_r << 1) & 3)"),
            "R1_DOWN_SWIZZLE"))
        # M11 down safe clamp removed
        mutants.append(("M11_DOWN_SAFE_CLAMP", base.replace(dk, dk.replace("bx_r_safe", "bx_r_unsafe").replace("act_x ? bx_r : 0", "bx_r"), 1),
                        "R1_DOWN_SAFE_CLAMP"))
        # M12 down wsum dp4a constant broken (replace all 4 occurrences)
        mutants.append(("M12_DOWN_WSUM_DP4A", base.replace(
            dk, dk.replace("0x01010101u", "0x01010102u"), 1), "R1_DOWN_WSUM_DP4A"))
        # M13 down partials absent
        mutants.append(("M13_DOWN_PARTIALS", mut_in_fn(base, dk, "partials[", "partials_bad["), "R1_DOWN_PARTIALS"))
        # M14 down bias broken
        mutants.append(("M14_DOWN_BIAS", mut_in_fn(base, dk, "2048u * 16384u", "1024u * 8192u"), "R1_DOWN_BIAS"))
        # M15 up template wrong
        mutants.append(("M15_UP_TEMPLATE", mut_in_fn(
            base, uk, "template <bool UPDATE_R>", "template <bool FLAG_R>"),
            "R1_UP_TEMPLATE"))
        # M16 up launch bounds
        mutants.append(("M16_UP_LAUNCH_BOUNDS", mut_in_fn(
            base, uk, "__launch_bounds__(128, 4)", "__launch_bounds__(128, 2)"),
            "R1_UP_LAUNCH_BOUNDS"))
        # M17 up SMEM bloat
        mutants.append(("M17_UP_SMEM", mut_in_fn(base, uk, "2240u", "4096u"), "R1_UP_SMEM"))
        # M18 up s_mix reintroduced
        mutants.append(("M18_UP_SMIX", base.replace(uk, inj_after_brace(uk, "__shared__ float s_mix[16];"), 1),
                        "R1_UP_SMIX"))
        # M19 up shfl injection
        mutants.append(("M19_UP_SHFL", base.replace(uk, inj_after_brace(uk, "(void)__shfl_xor_sync(0xffffffffu, 0u, 1);"), 1),
                        "R1_UP_SHFL"))
        # M20 up atomic injection
        mutants.append(("M20_UP_ATOMIC", base.replace(uk, inj_after_brace(uk, "atomicAdd((int*)0, 1);"), 1),
                        "R1_UP_ATOMIC"))
        # M21 up no IMMA
        mutants.append(("M21_UP_NO_IMMA", base.replace(uk, uk.replace("__musa_imma_m16n8k16_mma", "imma_fake"), 1),
                        "R1_UP_IMMA"))
        # M22 up swizzle broken
        mutants.append(("M22_UP_SWIZZLE", mut_in_fn(base, uk, "(bx_q ^ (bx_r & 7))", "(bx_q ^ (bx_r & 3))"),
                        "R1_UP_SWIZZLE"))
        # M23 up fmaf epilogue factor broken (specifically the out_mixed * 0.25f term)
        mutants.append(("M23_UP_FMA", mut_in_fn(base, uk, "(mh01 + mh23) * 0.25f", "(mh01 + mh23) * 0.5f"), "R1_UP_FMA"))
        # M24 up UPDATE_R gate removed
        mutants.append(("M24_UP_UPDATE_R", mut_in_fn(base, uk, "if constexpr (UPDATE_R)", "if constexpr (true)"),
                        "R1_UP_UPDATE_R"))
        # M25 host imma_down env call removed
        mutants.append(("M25_HOST_NO_DOWN_ENV", base.replace(
            host, host.replace("musa_gr_r16_imma_down_enabled()", "false"), 1),
            "R1_HOST_ENV_MISSING"))
        # M26 host imma_up env call removed
        mutants.append(("M26_HOST_NO_UP_ENV", base.replace(
            host, host.replace("musa_gr_r16_imma_up_enabled()", "false"), 1),
            "R1_HOST_ENV_MISSING"))
        # M27 host !w_down.is_u4 guard removed
        mutants.append(("M27_HOST_DOWN_U8", mut_in_fn(base, host, "!w_down.is_u4", "true"),
                        "R1_HOST_DOWN_U8"))
        # M28 host !w_up.is_u4 guard removed
        mutants.append(("M28_HOST_UP_U8", mut_in_fn(base, host, "!w_up.is_u4", "true"),
                        "R1_HOST_UP_U8"))
        # M29 host fast_seg_u32 align removed
        mutants.append(("M29_HOST_DOWN_ALIGN", mut_in_fn(
            base, host, "reinterpret_cast<uintptr_t>(fast_seg_u32) & 15u", "0u"),
            "R1_HOST_DOWN_ALIGN"))
        # M30 host lo_u32 align removed
        mutants.append(("M30_HOST_UP_ALIGN", mut_in_fn(
            base, host, "reinterpret_cast<uintptr_t>(lo_u32) & 15u", "0u"),
            "R1_HOST_UP_ALIGN"))
        # M31 host fallback down removed (replace all DOWN_REF launches in host)
        mutants.append(("M31_HOST_FALLBACK", base.replace(
            host, host.replace(DOWN_REF, "imma_down_removed_fb"), 1),
            "R1_HOST_FALLBACK"))
        # M32 original down ref kernel removed from source
        mutants.append(("M32_REF_KERNEL_MISSING", mut_in_fn(
            base, extract_template_fn(base, DOWN_REF) or "", DOWN_REF, "imma_gr_down_ref_removed"),
            "R1_REF_MISSING"))

        for name, mutated, expected in mutants:
            with self.subTest(mutant=name):
                errs = audit_static(strip_comments(mutated))
                codes = {c for c, _ in errs}
                self.assertIn(expected, codes,
                              f"mutant {name} not killed by {expected}; got codes={sorted(codes)}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
