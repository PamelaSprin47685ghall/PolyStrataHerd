#!/usr/bin/env python3
"""Adversarial CCT + 0-ULP Oracle & Static Contract Suite:
Cross-Platform >4K Qwen4 QSA Prefill Tiled Score & Coalesced Wide Radix Top-K.

Ordered Requirements (N = 4):
  R1_TOPK_WIDE_0ULP_CCT_ORACLE :
      C++20 host oracle simulating BOTH:
        (a) MUSA `q4_qsa_topk_wide_musa_kernel` algorithm (speculative 9-bit Pass-0
            [0x178..0x187] + 4-bit fallback + 5-bit register histograms + exact
            `above + hist[d] == top_blocks` early exit + 4096-wide super-tile
            coalesced ascending extraction via `take_off = gt_off + min(eq_off, rem_eq)`),
        (b) ROCm `q4_qsa_topk_wide_rocm` algorithm (3-pass 11-bit coalesced radix
            with 2-way bank-replicated histograms + early exit + 4096-wide super-tile
            coalesced ascending extraction),
      compared bit-for-bit against verbatim upstream `qwen4.cu:600-710` across 24
      adversarial CCT witnesses (nv <= top_blocks, nv=top_blocks+1, 1025, 4096, 16384,
      65536; top_blocks=0; n_tail in {0,1,2,3}; sel_cap truncation + canary; -0.0/+0.0;
      NaN/-INF/+INF/negatives; out-of-window exponents <0x178 & >=0x188; multi-supertile
      tie plateaus; early-exit rem==1 & rem>1; multi-row at!=nullptr).
  R2_SCORE_TILED_CCT_ORACLE :
      C++20 host oracle simulating MUSA (BM_q=16, BN=64, BK=4) and ROCm (BM_q=32, BN=64,
      BK=8) multi-row tiled `q4_qsa_score` against verbatim `qwen4.cu:561-598` across
      rows in {4,15,16,17,32,48,64}, max_blocks in {1,63,64,65,1025}, b>=nv -> -INF,
      ReLU clamp on negative & NaN dots, score_stride padding canary, verifying
      max_abs/rel error <= 2e-5 and top-512 overlap.
  R3_MUSA_WIDE_STATIC_AND_SMEM_CONTRACTS :
      Under `__MUSA_BUILD__=1, __MUSA_ARCH__=210` view:
        - `q4_qsa_prefill_tiled_score_musa_kernel` & `q4_qsa_topk_wide_musa_kernel`
          exist in `saw4.hip`, have 0 `__shfl*`, 0 `__ballot/__all/__any`, 0 `atomic*`,
          0 non-shared local stack arrays (0 B LMEM), and exact `g++ sizeof` static
          SMEM <= 2,500 B.
        - Existing <=4K decode kernels (`q4_qsa_score_r1_musa_kernel`,
          `q4_qsa_score_r2_musa_kernel`, `q4_qsa_score_r2_64t_2bar_musa_kernel`,
          `q4_qsa_topk_musa_kernel`) remain intact.
        - `q4_qsa_score_musa` & `q4_qsa_topk_musa` dispatch wide prefill to the new
          sibling kernels.
  R4_ROCM_WIDE_WIRING_CONTRACTS :
      Under `__HIP_PLATFORM_AMD__=1` view:
        - `saw4_gpu.hpp` declares `q4_qsa_score_prefill_rocm` & `q4_qsa_topk_wide_rocm`.
        - `saw4.hip` defines `q4_qsa_score_prefill_rocm` & `q4_qsa_topk_wide_rocm`.
        - `qwen4_hip.cpp` wires both functions into sparse QSA dispatch.
"""

from __future__ import annotations
import sys as _s; _s.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]/"grouped-moe"/"tests")); from seams_loader import expand_local_includes

import hashlib
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC_SAW4 = REPO_ROOT / "features" / "turboquant-kv" / "src" / "saw4.hip"
HDR_SAW4 = REPO_ROOT / "features" / "turboquant-kv" / "include" / "saw4_gpu.hpp"
SRC_Q4_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "qwen4_hip.cpp"

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_qsa_prefill_wide_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)

MUSA_SMEM_MAX_B = 2500

SHFL_RE = re.compile(r"\b__shfl(?:_sync|_up_sync|_down_sync|_xor_sync|_up|_down|_xor)?\s*\(")
BALLOT_RE = re.compile(r"\b__(?:ballot|all|any)(?:_sync)?\s*\(")
ATOMIC_RE = re.compile(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)(?:_system|_block)?\s*\(")


def strip_cpp_comments(src: str) -> str:
    """Strip // and /* */ comments while preserving string literals and newlines."""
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
                elif ch == q:
                    break
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, defs: Dict[str, int]) -> Optional[int]:
    s = strip_cpp_comments(expr).strip()

    def repl_defined(m: re.Match) -> str:
        sym = m.group(1) or m.group(2)
        return "1" if defs.get(sym, 0) != 0 else "0"

    s = re.sub(r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)", repl_defined, s)
    s = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(defs.get(m.group(1), 0)), s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    if re.search(r"[^0-9A-Za-z_ ()+\-*/%<>=!&|^]", s):
        return None
    try:
        return int(bool(eval(s, {"__builtins__": {}}, {})))
    except Exception:
        return None


def preprocess_view(src: str, defs: Dict[str, int]) -> str:
    """Slice #if/#ifdef/#ifndef/#elif/#else/#endif blocks for the requested macro view."""
    out: List[str] = []
    stack: List[List[bool]] = []
    for line in src.splitlines(keepends=True):
        st = line.lstrip()
        if st.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", st)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent_act = all(f[2] for f in stack) if stack else True
                if kw == "ifdef":
                    sym = rest.split()[0] if rest.split() else ""
                    cond = defs.get(sym, 0) != 0
                    stack.append([parent_act, cond, parent_act and cond, False])
                    out.append("\n")
                    continue
                if kw == "ifndef":
                    sym = rest.split()[0] if rest.split() else ""
                    cond = defs.get(sym, 0) == 0
                    stack.append([parent_act, cond, parent_act and cond, False])
                    out.append("\n")
                    continue
                if kw == "if":
                    val = _eval_pp_expr(rest, defs)
                    if val is None:
                        stack.append([parent_act, True, parent_act, True])
                    else:
                        cond = bool(val)
                        stack.append([parent_act, cond, parent_act and cond, False])
                    out.append("\n")
                    continue
                if kw == "elif" and stack:
                    f = stack[-1]
                    if f[3]:
                        f[2] = f[0]
                    elif f[1]:
                        f[2] = False
                    else:
                        val = _eval_pp_expr(rest, defs)
                        cond = True if val is None else bool(val)
                        f[1] = cond
                        f[2] = f[0] and cond
                    out.append("\n")
                    continue
                if kw == "else" and stack:
                    f = stack[-1]
                    f[2] = f[0] if f[3] else (f[0] and not f[1])
                    f[1] = True
                    out.append("\n")
                    continue
                if kw == "endif" and stack:
                    stack.pop()
                    out.append("\n")
                    continue
        if not stack or all(f[2] for f in stack):
            out.append(line)
        else:
            out.append("\n")
    return "".join(out)


def find_matching_brace(src: str, open_pos: int) -> int:
    depth = 0
    i = open_pos
    n = len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                ch = src[i]
                i += 1
                if ch == "\\" and i < n:
                    i += 1
                elif ch == q:
                    break
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"Unmatched '{{' at offset {open_pos}")


def extract_function_def(src: str, name: str, require_global: bool = False) -> Optional[Tuple[str, str, str]]:
    """Return (header, body_with_braces, full_def) for function `name`, or None."""
    clean = strip_cpp_comments(src)
    pat = re.compile(rf"(?<![\w~:.>])\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean):
        start = max(clean.rfind(";", 0, m.start()), clean.rfind("}", 0, m.start()))
        start = 0 if start < 0 else start + 1
        prefix = clean[start : m.start()]
        if require_global and "__global__" not in prefix:
            continue
        depth = 0
        j = m.end() - 1
        n = len(clean)
        while j < n:
            if clean[j] == "(":
                depth += 1
            elif clean[j] == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if j >= n:
            continue
        k = j + 1
        while k < n and clean[k] in " \t\r\n":
            k += 1
        while True:
            qm = re.match(r"(?:noexcept(?:\([^)]*\))?|const)\b", clean[k:])
            if not qm:
                break
            k += qm.end()
            while k < n and clean[k] in " \t\r\n":
                k += 1
        if k < n and clean[k] == "{":
            end = find_matching_brace(clean, k)
            header = clean[start:k].strip()
            body = clean[k : end + 1]
            return header, body, clean[start : end + 1].strip()
    return None


def extract_shared_decls(body: str) -> List[str]:
    decls: List[str] = []
    i = 0
    n = len(body)
    while i < n:
        m = re.search(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\b", body[i:])
        if not m:
            break
        start = i + m.start()
        j = start
        depth = 0
        while j < n:
            ch = body[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            elif ch == ";" and depth == 0:
                decls.append(body[start : j + 1])
                i = j + 1
                break
            j += 1
        else:
            break
    return decls


def extract_constexpr_decls(body: str) -> List[str]:
    return re.findall(r"(?:static\s+)?constexpr\s+[^;{}]+;", body)


def measure_kernel_smem_bytes_gpp(body: str, tag: str) -> int:
    """Measure exact static SMEM bytes by compiling extracted `__shared__` declarations with g++."""
    decls = extract_shared_decls(body)
    if not decls:
        return 0
    c_decls = extract_constexpr_decls(body)
    lines = [
        "#include <cstdint>",
        "#include <cstdio>",
        "#include <cstddef>",
        "#define __shared__",
        "int main() {",
        "  size_t total = 0;",
    ]
    for cd in c_decls:
        lines.append(f"  {cd}")
    for d in decls:
        d_clean = d.rstrip(";").strip()
        tail_start = d_clean.rfind("}") + 1
        tail = d_clean[tail_start:].strip()
        # Support multi-declarator lines such as `__shared__ uint32_t s_lo[256], s_hi[256];`
        if tail_start > 0:
            # struct/union declarator(s) after closing '}'
            var_specs = [p.strip() for p in tail.split(",") if p.strip()]
        else:
            # Strip leading qualifiers + type
            no_sh = re.sub(r"^(?:alignas\s*\([^)]*\)\s*)?__shared__\s+", "", d_clean).strip()
            # Split comma-separated declarators, ignoring brackets
            parts = [p.strip() for p in no_sh.split(",")]
            var_specs = parts
        vnames: List[str] = []
        for sp in var_specs:
            vm = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\])*\s*$", sp)
            if not vm:
                raise AssertionError(f"Cannot parse __shared__ variable name in: {d!r}")
            vnames.append(vm.group(1))
        sizeof_expr = " + ".join(f"sizeof({v})" for v in vnames)
        lines.append(f"  {{ {d} total += {sizeof_expr}; }}")
    lines.append('  std::printf("%zu\\n", total);')
    lines.append("  return 0;")
    lines.append("}")
    code = "\n".join(lines) + "\n"
    h = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
    src_p = BUILD_CACHE / f"smem_{tag}_{h}.cpp"
    bin_p = BUILD_CACHE / f"smem_{tag}_{h}.bin"
    if not bin_p.exists():
        src_p.write_text(code, encoding="utf-8")
        res = subprocess.run(
            ["g++", "-std=c++20", "-O2", str(src_p), "-o", str(bin_p)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise AssertionError(f"g++ SMEM probe failed for {tag}:\n{res.stderr}\nCode:\n{code}")
    run = subprocess.run([str(bin_p)], capture_output=True, text=True, check=True)
    return int(run.stdout.strip())


def find_local_stack_arrays(body: str) -> List[str]:
    """Find non-__shared__, non-constexpr local stack array declarations (0 B LMEM check)."""
    stripped = body
    for d in extract_shared_decls(body):
        stripped = stripped.replace(d, " ")
    pat = re.compile(
        r"(?:^|[;{}])\s*(?!static\b|constexpr\b)(?:const\s+)?"
        r"(?:float|double|int|int32_t|uint32_t|uint16_t|uint8_t|int8_t|size_t|long\s+long|unsigned(?:\s+int)?)\s+"
        r"([A-Za-z_]\w*)\s*\[[^\]]+\]\s*(?:=|;)"
    )
    return [m.group(1) for m in pat.finditer(stripped)]


# =============================================================================
# C++20 Host Oracle & CCT Harness (R1 Top-K + R2 Tiled Score)
# =============================================================================

ORACLE_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

static inline uint32_t float_to_u32(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

// Verbatim upstream qwen4.cu:600-605
static inline uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = float_to_u32(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

struct TopkOut {
    std::vector<int32_t> sel_ids;
    std::vector<int32_t> sel_count;
};

// Verbatim upstream qwen4.cu:608-710 reference (with safe top_blocks<=0 and sel_cap clamp)
static TopkOut ref_q4_qsa_topk(
    const std::vector<float>& score, int score_stride,
    int sel_cap, int top_blocks, int idx_block,
    int64_t pos, int rows, const std::vector<int64_t>* at) {
    constexpr int32_t kCanary = 0x5A5A5A5A;
    TopkOut res;
    res.sel_ids.assign(size_t(rows) * size_t(sel_cap) + 16, kCanary);
    res.sel_count.assign(size_t(rows), -1);

    for (int qi = 0; qi < rows; ++qi) {
        const int64_t p = (at ? (*at)[0] : pos) + qi;
        const int n_kv = int(p + 1);
        const int nv = n_kv / idx_block;
        const int n_tail = n_kv - nv * idx_block;
        int32_t* out = res.sel_ids.data() + size_t(qi) * size_t(sel_cap);

        if (top_blocks <= 0) {
            const int emit = std::min(n_tail, sel_cap);
            for (int c = 0; c < emit; ++c) out[c] = nv * idx_block + c;
            res.sel_count[qi] = emit;
            continue;
        }
        if (nv <= top_blocks) {
            const int emit = std::min(n_kv, sel_cap);
            for (int j = 0; j < emit; ++j) out[j] = j;
            res.sel_count[qi] = emit;
            continue;
        }

        const float* sc = score.data() + size_t(qi) * size_t(score_stride);
        uint32_t prefix = 0u;
        int above = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            int hist[256] = {};
            const uint32_t hi_mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
            for (int b = 0; b < nv; ++b) {
                const uint32_t k = order_key(sc[b]);
                if ((k & hi_mask) == (prefix & hi_mask)) ++hist[(k >> shift) & 255u];
            }
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= top_blocks) break;
                cum += hist[d];
            }
            prefix |= uint32_t(d) << shift;
            above = cum;
        }
        const uint32_t thr = prefix;
        int eq_budget = top_blocks - above;
        int wpos = 0;
        for (int b = 0; b < nv; ++b) {
            const uint32_t k = order_key(sc[b]);
            bool take = false;
            if (k > thr) {
                take = true;
            } else if (k == thr && eq_budget > 0) {
                --eq_budget;
                take = true;
            }
            if (take) {
                for (int c = 0; c < idx_block; ++c) {
                    if (wpos < sel_cap) out[wpos] = b * idx_block + c;
                    ++wpos;
                }
            }
        }
        for (int c = 0; c < n_tail; ++c) {
            const int idx = top_blocks * idx_block + c;
            if (idx < sel_cap) out[idx] = nv * idx_block + c;
        }
        res.sel_count[qi] = std::min(top_blocks * idx_block + n_tail, sel_cap);
    }
    return res;
}

// Shared 4096-wide super-tile coalesced ascending extractor (256-thread faithful sim)
// Single-scan formula per 256-tile: take_off = gt_off + min(eq_off, rem_eq)
static void extract_supertile_4096_sim(
    const float* sc, int nv, int top_blocks, int idx_block, int n_tail,
    int sel_cap, uint32_t thr, int eq_budget, bool exact_ge_mode,
    int32_t* out, int32_t& out_count) {
    int total_taken = 0;
    int rem_eq = exact_ge_mode ? 0 : eq_budget;

    for (int super_base = 0; super_base < nv && total_taken < top_blocks; super_base += 4096) {
        uint32_t gt_mask[256] = {};
        uint32_t eq_mask[256] = {};
        uint32_t s_ctrl[16] = {};

        // 16 coalesced striped iterations per super-tile
        for (int j = 0; j < 16; ++j) {
            for (int tid = 0; tid < 256; ++tid) {
                const int b = super_base + j * 256 + tid;
                if (b >= nv) continue;
                const uint32_t k = order_key(sc[b]);
                const bool is_gt = exact_ge_mode ? (k >= thr) : (k > thr);
                const bool is_eq = (!exact_ge_mode) && (k == thr);
                if (is_gt) {
                    gt_mask[tid] |= (1u << j);
                    s_ctrl[j] = 1u;
                } else if (is_eq && rem_eq > 0) {
                    eq_mask[tid] |= (1u << j);
                    s_ctrl[j] = 1u;
                }
            }
        }

        for (int j = 0; j < 16 && total_taken < top_blocks; ++j) {
            if (s_ctrl[j] == 0u) continue;
            // Packed single exclusive prefix sum: ((is_gt << 16) | is_eq)
            uint32_t packed[256];
            for (int tid = 0; tid < 256; ++tid) {
                const uint32_t g = (gt_mask[tid] >> j) & 1u;
                const uint32_t e = (eq_mask[tid] >> j) & 1u;
                packed[tid] = (g << 16) | e;
            }
            uint32_t pref[256];
            uint32_t acc = 0u;
            for (int tid = 0; tid < 256; ++tid) {
                pref[tid] = acc;
                acc += packed[tid];
            }
            const int tile_gt = int(acc >> 16);
            const int tile_eq = int(acc & 0xFFFFu);
            const int eq_used = std::min(tile_eq, rem_eq);

            for (int tid = 0; tid < 256; ++tid) {
                const uint32_t g = (gt_mask[tid] >> j) & 1u;
                const uint32_t e = (eq_mask[tid] >> j) & 1u;
                const int gt_off = int(pref[tid] >> 16);
                const int eq_off = int(pref[tid] & 0xFFFFu);
                const bool take = (g != 0u) || (e != 0u && eq_off < rem_eq);
                if (take) {
                    const int take_off = gt_off + std::min(eq_off, rem_eq);
                    const int blk_slot = total_taken + take_off;
                    const int b = super_base + j * 256 + tid;
                    for (int c = 0; c < idx_block; ++c) {
                        const int idx = blk_slot * idx_block + c;
                        if (idx < sel_cap) out[idx] = b * idx_block + c;
                    }
                }
            }
            total_taken += tile_gt + eq_used;
            rem_eq -= eq_used;
        }
    }

    for (int c = 0; c < n_tail; ++c) {
        const int idx = top_blocks * idx_block + c;
        if (idx < sel_cap) out[idx] = nv * idx_block + c;
    }
    out_count = std::min(top_blocks * idx_block + n_tail, sel_cap);
}

// Algorithm A: MUSA wide topk (speculative 9-bit Pass-0 [0x178..0x187] + 5-bit register hist + early exit + 4096 extractor)
static TopkOut musa_wide_topk_sim(
    const std::vector<float>& score, int score_stride,
    int sel_cap, int top_blocks, int idx_block,
    int64_t pos, int rows, const std::vector<int64_t>* at,
    bool* saw_pass0_spec_hit = nullptr,
    bool* saw_pass0_fallback = nullptr,
    bool* saw_early_exit = nullptr) {
    constexpr int32_t kCanary = 0x5A5A5A5A;
    TopkOut res;
    res.sel_ids.assign(size_t(rows) * size_t(sel_cap) + 16, kCanary);
    res.sel_count.assign(size_t(rows), -1);

    for (int qi = 0; qi < rows; ++qi) {
        const int64_t p = (at ? (*at)[0] : pos) + qi;
        const int n_kv = int(p + 1);
        const int nv = n_kv / idx_block;
        const int n_tail = n_kv - nv * idx_block;
        int32_t* out = res.sel_ids.data() + size_t(qi) * size_t(sel_cap);

        if (top_blocks <= 0) {
            const int emit = std::min(n_tail, sel_cap);
            for (int c = 0; c < emit; ++c) out[c] = nv * idx_block + c;
            res.sel_count[qi] = emit;
            continue;
        }
        if (nv <= top_blocks) {
            const int emit = std::min(n_kv, sel_cap);
            for (int j = 0; j < emit; ++j) out[j] = j;
            res.sel_count[qi] = emit;
            continue;
        }

        const float* sc = score.data() + size_t(qi) * size_t(score_stride);

        // Pass 0: coalesced striped scan with 16-bit per-thread counters
        // h_hist[0..15] for bits 31..28, e_hist[0..15] for (key>>23) in [0x178..0x187], hi_cnt for key >= 0xC4000000u
        int h_hist[16] = {};
        int e_hist[16] = {};
        int hi_cnt = 0;
        for (int tid = 0; tid < 256; ++tid) {
            uint16_t th[16] = {};
            uint16_t te[16] = {};
            uint16_t thi = 0;
            for (int b = tid; b < nv; b += 256) {
                const uint32_t k = order_key(sc[b]);
                ++th[(k >> 28) & 15u];
                if (k >= 0xC4000000u) {
                    ++thi;
                } else if (k >= 0xBC000000u) {
                    const uint32_t eb = (k >> 23) - 0x178u;
                    ++te[eb];
                }
            }
            for (int i = 0; i < 16; ++i) {
                h_hist[i] += th[i];
                e_hist[i] += te[i];
            }
            hi_cnt += thi;
        }

        int e_sum = 0;
        for (int i = 0; i < 16; ++i) e_sum += e_hist[i];

        uint32_t prefix = 0u;
        int above = 0;
        int shift = 0;
        bool exact_ge_mode = false;

        if (hi_cnt < top_blocks && hi_cnt + e_sum >= top_blocks) {
            if (saw_pass0_spec_hit) *saw_pass0_spec_hit = true;
            int cum = hi_cnt;
            int d = 15;
            for (; d > 0; --d) {
                if (cum + e_hist[d] >= top_blocks) break;
                cum += e_hist[d];
            }
            prefix = (0x178u + uint32_t(d)) << 23;
            if (cum + e_hist[d] == top_blocks) {
                exact_ge_mode = true;
                above = top_blocks;
                if (saw_early_exit) *saw_early_exit = true;
            } else {
                above = cum;
                shift = 23;
            }
        } else {
            if (saw_pass0_fallback) *saw_pass0_fallback = true;
            int cum = 0;
            int d = 15;
            for (; d > 0; --d) {
                if (cum + h_hist[d] >= top_blocks) break;
                cum += h_hist[d];
            }
            prefix = uint32_t(d) << 28;
            if (cum + h_hist[d] == top_blocks) {
                exact_ge_mode = true;
                above = top_blocks;
                if (saw_early_exit) *saw_early_exit = true;
            } else {
                above = cum;
                shift = 28;
            }
        }

        // Subsequent 5-bit passes (32 bins in 16-bit register counters)
        while (!exact_ge_mode && shift > 0) {
            const int step = std::min(5, shift);
            const int new_shift = shift - step;
            const int n_bins = 1 << step;
            const uint32_t hi_mask = (shift >= 32) ? 0u : (0xFFFFFFFFu << shift);
            const uint32_t pref_hi = prefix & hi_mask;

            int r_hist[32] = {};
            for (int tid = 0; tid < 256; ++tid) {
                uint16_t tr[32] = {};
                for (int b = tid; b < nv; b += 256) {
                    const uint32_t k = order_key(sc[b]);
                    if ((k & hi_mask) == pref_hi) {
                        ++tr[(k >> new_shift) & uint32_t(n_bins - 1)];
                    }
                }
                for (int i = 0; i < n_bins; ++i) r_hist[i] += tr[i];
            }

            int cum = above;
            int d = n_bins - 1;
            for (; d > 0; --d) {
                if (cum + r_hist[d] >= top_blocks) break;
                cum += r_hist[d];
            }
            prefix |= uint32_t(d) << new_shift;
            if (new_shift > 0 && cum + r_hist[d] == top_blocks) {
                exact_ge_mode = true;
                above = top_blocks;
                if (saw_early_exit) *saw_early_exit = true;
                break;
            }
            above = cum;
            shift = new_shift;
        }

        extract_supertile_4096_sim(
            sc, nv, top_blocks, idx_block, n_tail, sel_cap,
            prefix, top_blocks - above, exact_ge_mode,
            out, res.sel_count[qi]);
    }
    return res;
}

// Algorithm B: ROCm 3-pass 11-bit coalesced radix (2-way bank-replicated LDS hist + early exit + 4096 extractor)
static TopkOut rocm_wide_topk_sim(
    const std::vector<float>& score, int score_stride,
    int sel_cap, int top_blocks, int idx_block,
    int64_t pos, int rows, const std::vector<int64_t>* at) {
    constexpr int32_t kCanary = 0x5A5A5A5A;
    TopkOut res;
    res.sel_ids.assign(size_t(rows) * size_t(sel_cap) + 16, kCanary);
    res.sel_count.assign(size_t(rows), -1);

    for (int qi = 0; qi < rows; ++qi) {
        const int64_t p = (at ? (*at)[0] : pos) + qi;
        const int n_kv = int(p + 1);
        const int nv = n_kv / idx_block;
        const int n_tail = n_kv - nv * idx_block;
        int32_t* out = res.sel_ids.data() + size_t(qi) * size_t(sel_cap);

        if (top_blocks <= 0) {
            const int emit = std::min(n_tail, sel_cap);
            for (int c = 0; c < emit; ++c) out[c] = nv * idx_block + c;
            res.sel_count[qi] = emit;
            continue;
        }
        if (nv <= top_blocks) {
            const int emit = std::min(n_kv, sel_cap);
            for (int j = 0; j < emit; ++j) out[j] = j;
            res.sel_count[qi] = emit;
            continue;
        }

        const float* sc = score.data() + size_t(qi) * size_t(score_stride);
        const int shifts[3] = {21, 10, 0};
        const int widths[3] = {11, 11, 10};
        uint32_t prefix = 0u;
        int above = 0;
        bool exact_ge_mode = false;

        for (int pass = 0; pass < 3; ++pass) {
            const int sh = shifts[pass];
            const int w = widths[pass];
            const int n_bins = 1 << w;
            const uint32_t hi_mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (sh + w));
            const uint32_t pref_hi = prefix & hi_mask;

            uint32_t s_hist[2][2048] = {};
            for (int tid = 0; tid < 256; ++tid) {
                const int bank = tid & 1;
                for (int b = tid; b < nv; b += 256) {
                    const uint32_t k = order_key(sc[b]);
                    if ((k & hi_mask) == pref_hi) {
                        ++s_hist[bank][(k >> sh) & uint32_t(n_bins - 1)];
                    }
                }
            }
            int cum = above;
            int d = n_bins - 1;
            int bin_cnt = 0;
            for (; d >= 0; --d) {
                bin_cnt = int(s_hist[0][d] + s_hist[1][d]);
                if (d == 0 || cum + bin_cnt >= top_blocks) break;
                cum += bin_cnt;
            }
            prefix |= uint32_t(d) << sh;
            if (sh > 0 && cum + bin_cnt == top_blocks) {
                exact_ge_mode = true;
                above = top_blocks;
                break;
            }
            above = cum;
        }

        extract_supertile_4096_sim(
            sc, nv, top_blocks, idx_block, n_tail, sel_cap,
            prefix, top_blocks - above, exact_ge_mode,
            out, res.sel_count[qi]);
    }
    return res;
}

static void check_topk_equal(
    const char* name, const TopkOut& ref, const TopkOut& got,
    int rows, int sel_cap) {
    constexpr int32_t kCanary = 0x5A5A5A5A;
    for (int qi = 0; qi < rows; ++qi) {
        if (ref.sel_count[qi] != got.sel_count[qi]) {
            std::fprintf(stderr, "FAIL [%s] qi=%d sel_count ref=%d got=%d\n",
                         name, qi, ref.sel_count[qi], got.sel_count[qi]);
            std::exit(1);
        }
        const int cnt = ref.sel_count[qi];
        for (int j = 0; j < cnt; ++j) {
            const int32_t rv = ref.sel_ids[size_t(qi) * sel_cap + j];
            const int32_t gv = got.sel_ids[size_t(qi) * sel_cap + j];
            if (rv != gv) {
                std::fprintf(stderr, "FAIL [%s] qi=%d idx=%d ref=%d got=%d\n",
                             name, qi, j, rv, gv);
                std::exit(1);
            }
            if (j > 0) {
                const int32_t prev = got.sel_ids[size_t(qi) * sel_cap + (j - 1)];
                if (!(prev < gv)) {
                    std::fprintf(stderr, "FAIL [%s] qi=%d non-ascending at idx=%d: %d >= %d\n",
                                 name, qi, j, prev, gv);
                    std::exit(1);
                }
            }
        }
        // Canary check for unwritten tail inside row if cnt < sel_cap
        for (int j = cnt; j < sel_cap; ++j) {
            if (got.sel_ids[size_t(qi) * sel_cap + j] != kCanary) {
                std::fprintf(stderr, "FAIL [%s] qi=%d wrote past sel_count at j=%d\n", name, qi, j);
                std::exit(1);
            }
        }
    }
    // Trailing buffer canary check (OOB guard for sel_cap < top_blocks*idx_block+n_tail)
    for (size_t k = size_t(rows) * size_t(sel_cap); k < got.sel_ids.size(); ++k) {
        if (got.sel_ids[k] != kCanary) {
            std::fprintf(stderr, "FAIL [%s] OOB write past sel_cap at offset %zu\n", name, k);
            std::exit(1);
        }
    }
}

// Verbatim upstream q4_qsa_score_kernel (qwen4.cu:561-598) tree reduction
static void ref_q4_qsa_score(
    const std::vector<float>& idx_q, const std::vector<float>& idx_pool,
    std::vector<float>& score, int score_stride, int max_blocks,
    int idx_heads, int idx_dim, int idx_block, int64_t pos, int rows) {
    const float inv_sqrt_d = 1.0f / std::sqrt(float(idx_dim));
    for (int t = 0; t < rows; ++t) {
        const int64_t nv = (pos + t + 1) / idx_block;
        for (int b = 0; b < max_blocks; ++b) {
            if (b >= nv) {
                score[size_t(t) * score_stride + b] = -std::numeric_limits<float>::infinity();
                continue;
            }
            const float* kb = idx_pool.data() + size_t(b) * idx_dim;
            const float* qt = idx_q.data() + size_t(t) * idx_heads * idx_dim;
            float total = 0.0f;
            for (int h = 0; h < idx_heads; ++h) {
                const float* qh = qt + size_t(h) * idx_dim;
                float lanes[32];
                for (int lane = 0; lane < 32; ++lane) {
                    const int i = lane * 4;
                    lanes[lane] = kb[i + 0] * qh[i + 0] + kb[i + 1] * qh[i + 1] +
                                  kb[i + 2] * qh[i + 2] + kb[i + 3] * qh[i + 3];
                }
                for (int off = 16; off > 0; off >>= 1) {
                    for (int lane = 0; lane < off; ++lane) lanes[lane] += lanes[lane + off];
                }
                const float d = lanes[0];
                total += (d > 0.0f ? d : 0.0f);
            }
            score[size_t(t) * score_stride + b] = total * inv_sqrt_d;
        }
    }
}

// Tiled prefill score simulation (BM_q, BN=64, BK)
static void tiled_q4_qsa_score(
    const std::vector<float>& idx_q, const std::vector<float>& idx_pool,
    std::vector<float>& score, int score_stride, int max_blocks,
    int idx_heads, int idx_dim, int idx_block, int64_t pos, int rows,
    int BM_q, int BN, int BK) {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    for (int t0 = 0; t0 < rows; t0 += BM_q) {
        for (int b0 = 0; b0 < max_blocks; b0 += BN) {
            const int tm = std::min(BM_q, rows - t0);
            const int bn = std::min(BN, max_blocks - b0);
            std::vector<float> acc(size_t(tm) * size_t(bn) * size_t(idx_heads), 0.0f);
            for (int k0 = 0; k0 < idx_dim; k0 += BK) {
                for (int dt = 0; dt < tm; ++dt) {
                    const float* qt = idx_q.data() + size_t(t0 + dt) * idx_heads * idx_dim;
                    for (int db = 0; db < bn; ++db) {
                        const float* kb = idx_pool.data() + size_t(b0 + db) * idx_dim;
                        for (int h = 0; h < idx_heads; ++h) {
                            float s = acc[(size_t(dt) * bn + db) * idx_heads + h];
                            const float* qh = qt + size_t(h) * idx_dim;
                            for (int kk = 0; kk < BK; ++kk) {
                                s = std::fma(qh[k0 + kk], kb[k0 + kk], s);
                            }
                            acc[(size_t(dt) * bn + db) * idx_heads + h] = s;
                        }
                    }
                }
            }
            for (int dt = 0; dt < tm; ++dt) {
                const int t = t0 + dt;
                const int64_t nv = (pos + t + 1) / idx_block;
                for (int db = 0; db < bn; ++db) {
                    const int b = b0 + db;
                    if (b >= nv) {
                        score[size_t(t) * score_stride + b] = -std::numeric_limits<float>::infinity();
                    } else {
                        float total = 0.0f;
                        for (int h = 0; h < idx_heads; ++h) {
                            const float d = acc[(size_t(dt) * bn + db) * idx_heads + h];
                            total += (d > 0.0f ? d : 0.0f);
                        }
                        score[size_t(t) * score_stride + b] = total * kInvSqrt128;
                    }
                }
            }
        }
    }
}

int main() {
    std::mt19937 rng(20261225u);
    std::uniform_real_distribution<float> u_norm(0.05f, 80.0f);

    bool saw_pass0_spec_hit = false;
    bool saw_pass0_fallback = false;
    bool saw_early_exit = false;

    auto run_case = [&](const char* name, const std::vector<float>& sc, int stride,
                        int sel_cap, int top_blocks, int idx_block,
                        int64_t pos, int rows, const std::vector<int64_t>* at = nullptr) {
        auto r = ref_q4_qsa_topk(sc, stride, sel_cap, top_blocks, idx_block, pos, rows, at);
        auto m = musa_wide_topk_sim(sc, stride, sel_cap, top_blocks, idx_block, pos, rows, at,
                                    &saw_pass0_spec_hit, &saw_pass0_fallback, &saw_early_exit);
        auto a = rocm_wide_topk_sim(sc, stride, sel_cap, top_blocks, idx_block, pos, rows, at);
        check_topk_equal((std::string("MUSA:") + name).c_str(), r, m, rows, sel_cap);
        check_topk_equal((std::string("ROCM:") + name).c_str(), r, a, rows, sel_cap);
    };

    // 1. Dense bypass: nv <= top_blocks (nv=128, nv=512)
    for (int nv : {128, 512}) {
        std::vector<float> sc(nv);
        for (float& x : sc) x = u_norm(rng);
        run_case(nv == 128 ? "dense_128" : "dense_512", sc, nv, 2051, 512, 4, nv * 4 + 2 - 1, 1);
    }

    // 2. Boundary nv = top_blocks + 1 (513), 1025, 4096, 16384, 65536 with varying n_tail
    struct ScaleRow { const char* name; int nv; int n_tail; };
    const ScaleRow scales[] = {
        {"nv_513_t0",   513,   0},
        {"nv_1025_t1",  1025,  1},
        {"nv_4096_t2",  4096,  2},
        {"nv_16384_t3", 16384, 3},
        {"nv_65536_t0", 65536, 0},
    };
    for (const auto& s : scales) {
        std::vector<float> sc(s.nv);
        for (float& x : sc) x = u_norm(rng);
        run_case(s.name, sc, s.nv, 2051, 512, 4, int64_t(s.nv) * 4 + s.n_tail - 1, 1);
    }

    // 3. top_blocks == 0 across n_tail in {0, 1, 2, 3}
    for (int nt = 0; nt < 4; ++nt) {
        std::vector<float> sc(2048, 1.0f);
        std::string nm = "top0_t" + std::to_string(nt);
        run_case(nm.c_str(), sc, 2048, 16, 0, 4, 2048 * 4 + nt - 1, 1);
    }

    // 4. sel_cap truncation (< top_blocks * idx_block + n_tail) + OOB canary
    {
        const int nv = 4096;
        std::vector<float> sc(nv);
        for (float& x : sc) x = u_norm(rng);
        run_case("sel_cap_trunc_100", sc, nv, 100, 512, 4, nv * 4 + 3 - 1, 1);
        run_case("sel_cap_trunc_2049", sc, nv, 2049, 512, 4, nv * 4 + 3 - 1, 1);
    }

    // 5. -0.0f vs +0.0f, NaN, -INF, +INF, negative scores
    {
        const int nv = 4096;
        std::vector<float> sc(nv);
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float ninf = -std::numeric_limits<float>::infinity();
        const float pinf = std::numeric_limits<float>::infinity();
        for (int b = 0; b < nv; ++b) {
            if (b % 37 == 0) sc[b] = pinf;
            else if (b % 11 == 0) sc[b] = -0.0f;
            else if (b % 7 == 0) sc[b] = +0.0f;
            else if (b % 5 == 0) sc[b] = -float(b % 19) - 0.25f;
            else if (b % 3 == 0) sc[b] = ninf;
            else sc[b] = qnan;
        }
        run_case("ieee_specials_zero_nan_inf", sc, nv, 2051, 512, 4, nv * 4 + 2 - 1, 1);
    }

    // 6. All-NaN & All--INF & All--0.0/+0.0 tie break
    {
        const int nv = 2048;
        std::vector<float> sc_nan(nv, std::numeric_limits<float>::quiet_NaN());
        run_case("all_nan", sc_nan, nv, 2051, 512, 4, nv * 4 + 1 - 1, 1);
        std::vector<float> sc_ninf(nv, -std::numeric_limits<float>::infinity());
        run_case("all_ninf", sc_ninf, nv, 2051, 512, 4, nv * 4 + 1 - 1, 1);
        std::vector<float> sc_z(nv);
        for (int b = 0; b < nv; ++b) sc_z[b] = (b & 1) ? -0.0f : +0.0f;
        run_case("all_signed_zeros", sc_z, nv, 2051, 512, 4, nv * 4 + 3 - 1, 1);
    }

    // 7. Out-of-window positive exponents (< 0x178 like 1e-6f, and >= 0x188 like 1000.0f)
    {
        const int nv = 8192;
        std::vector<float> sc_low(nv), sc_high(nv);
        std::uniform_real_distribution<float> u_low(1e-7f, 1e-4f);
        std::uniform_real_distribution<float> u_high(600.0f, 5000.0f);
        for (int b = 0; b < nv; ++b) {
            sc_low[b] = u_low(rng);
            sc_high[b] = u_high(rng);
        }
        run_case("out_of_window_low_1e6", sc_low, nv, 2051, 512, 4, nv * 4 + 1 - 1, 1);
        run_case("out_of_window_high_1000", sc_high, nv, 2051, 512, 4, nv * 4 + 2 - 1, 1);
    }

    // 8. Massive tie plateaus spanning multiple 256-tiles and 4096-super-tiles
    {
        const int nv = 16384;
        std::vector<float> sc(nv, 1.0f);
        // Place 300 strictly > 5.0f scattered across all 4 super-tiles
        for (int i = 0; i < 300; ++i) {
            sc[(i * 53 + 17) % nv] = 10.0f + float(i) * 0.01f;
        }
        // Place 6000 exact ties at 5.0f spanning super-tiles 0..3
        for (int b = 0; b < nv; ++b) {
            if (sc[b] < 5.0f && (b % 2 == 0) && b < 13000) sc[b] = 5.0f;
        }
        run_case("massive_tie_plateau_supertiles", sc, nv, 2051, 512, 4, nv * 4 + 3 - 1, 1);
    }

    // 9. Exact early exit `above + hist[d] == top_blocks` with rem == 1 AND rem > 1
    {
        const int nv = 8192;
        // Pass-0 exact hit: 500 items in [64..128) (bin 0x185) + 12 items in [32..64) (bin 0x184) -> rem=12 > 1
        std::vector<float> sc_rem_gt1(nv, 0.5f);
        for (int i = 0; i < 500; ++i) sc_rem_gt1[i * 15 + 3] = 70.0f + float(i) * 0.05f;
        for (int i = 0; i < 12; ++i) sc_rem_gt1[i * 500 + 7] = 35.0f + float(i) * 0.5f;
        run_case("early_exit_pass0_rem12", sc_rem_gt1, nv, 2051, 512, 4, nv * 4 + 0 - 1, 1);

        // Pass-0 exact hit with rem == 1: 511 items in [64..128) + 1 item in [32..64)
        std::vector<float> sc_rem_1(nv, 0.5f);
        for (int i = 0; i < 511; ++i) sc_rem_1[i * 15 + 5] = 70.0f + float(i) * 0.05f;
        sc_rem_1[7777] = 40.0f;
        run_case("early_exit_pass0_rem1", sc_rem_1, nv, 2051, 512, 4, nv * 4 + 1 - 1, 1);

        // Pass-1+ exact hit: all top-512 in same exponent [16..32), split cleanly on top 5 mantissa bits
        std::vector<float> sc_pass1(nv, 1.0f);
        for (int i = 0; i < 500; ++i) sc_pass1[i * 13 + 2] = 28.0f + float(i % 10) * 0.1f;
        for (int i = 0; i < 12; ++i) sc_pass1[i * 600 + 9] = 20.0f + float(i) * 0.01f;
        run_case("early_exit_pass1_rem12", sc_pass1, nv, 2051, 512, 4, nv * 4 + 2 - 1, 1);
    }

    // 10. Multi-row with at != nullptr crossing idx_block boundary
    {
        const int rows = 4;
        const int stride = 4100;
        std::vector<float> sc(size_t(rows) * stride);
        for (float& x : sc) x = u_norm(rng);
        std::vector<int64_t> at = {4096 * 4 - 2, 0};
        run_case("multirow_at_boundary", sc, stride, 2051, 512, 4, 0, rows, &at);
    }

    if (!saw_pass0_spec_hit || !saw_pass0_fallback || !saw_early_exit) {
        std::fprintf(stderr, "FAIL: missing oracle branch coverage (spec=%d fb=%d ee=%d)\n",
                     int(saw_pass0_spec_hit), int(saw_pass0_fallback), int(saw_early_exit));
        return 2;
    }

    // R2: Tiled q4_qsa_score CCT verification (MUSA BM=16,BN=64,BK=4 & ROCm BM=32,BN=64,BK=8)
    const int score_rows[] = {4, 15, 16, 17, 32, 48, 64};
    const int score_blocks[] = {1, 63, 64, 65, 1025};
    std::normal_distribution<float> nd(0.0f, 0.5f);

    for (int r : score_rows) {
        for (int mb : score_blocks) {
            const int stride = mb + 7; // padding canary
            const int idx_heads = 4, idx_dim = 128, idx_block = 4;
            // Choose pos so t=0 has nv < mb (forces b>=nv -> -INF!) while t=r-1 has nv <= mb (zero OOB!).
            const int64_t pos = std::max<int64_t>(0, int64_t(mb) * idx_block - r - 2);
            std::vector<float> idx_q(size_t(r) * idx_heads * idx_dim);
            std::vector<float> idx_pool(size_t(mb) * idx_dim);
            for (float& x : idx_q) x = nd(rng);
            for (float& x : idx_pool) x = nd(rng);
            // Inject adversarial negative-dot and NaN rows when feasible
            if (r >= 4 && mb >= 1) {
                for (int k = 0; k < idx_dim; ++k) {
                    idx_q[size_t(0) * idx_heads * idx_dim + k] = -1.0f;
                    idx_pool[k] = 1.0f; // dot = -128 -> ReLU 0
                }
                idx_q[size_t(1) * idx_heads * idx_dim + 0] = std::numeric_limits<float>::quiet_NaN();
            }

            const float kPad = -12345.0f;
            std::vector<float> s_ref(size_t(r) * stride, kPad);
            std::vector<float> s_musa(size_t(r) * stride, kPad);
            std::vector<float> s_rocm(size_t(r) * stride, kPad);
            ref_q4_qsa_score(idx_q, idx_pool, s_ref, stride, mb, idx_heads, idx_dim, idx_block, pos, r);
            tiled_q4_qsa_score(idx_q, idx_pool, s_musa, stride, mb, idx_heads, idx_dim, idx_block, pos, r, 16, 64, 4);
            tiled_q4_qsa_score(idx_q, idx_pool, s_rocm, stride, mb, idx_heads, idx_dim, idx_block, pos, r, 32, 64, 8);

            auto verify_score = [&](const char* tag, const std::vector<float>& got) {
                for (int t = 0; t < r; ++t) {
                    const int64_t nv = (pos + t + 1) / idx_block;
                    for (int b = 0; b < stride; ++b) {
                        const float rv = s_ref[size_t(t) * stride + b];
                        const float gv = got[size_t(t) * stride + b];
                        if (b >= mb) {
                            if (gv != kPad) {
                                std::fprintf(stderr, "FAIL [%s] padding overwrite r=%d mb=%d t=%d b=%d\n", tag, r, mb, t, b);
                                std::exit(3);
                            }
                            continue;
                        }
                        if (b >= nv) {
                            if (!(std::isinf(gv) && gv < 0.0f)) {
                                std::fprintf(stderr, "FAIL [%s] expected -INF at b>=nv r=%d mb=%d t=%d b=%d got=%f\n",
                                             tag, r, mb, t, b, gv);
                                std::exit(3);
                            }
                            continue;
                        }
                        if (std::isnan(gv) || std::isinf(gv)) {
                            std::fprintf(stderr, "FAIL [%s] non-finite score r=%d mb=%d t=%d b=%d got=%f\n",
                                         tag, r, mb, t, b, gv);
                            std::exit(3);
                        }
                        const float abs_e = std::fabs(rv - gv);
                        const float rel_e = abs_e / std::max(1.0f, std::fabs(rv));
                        if (abs_e > 2e-5f && rel_e > 2e-5f) {
                            std::fprintf(stderr, "FAIL [%s] err too large r=%d mb=%d t=%d b=%d ref=%.8f got=%.8f abs=%.2e\n",
                                         tag, r, mb, t, b, rv, gv, abs_e);
                            std::exit(3);
                        }
                    }
                    // Top-512 block overlap check on mb=1025
                    if (mb == 1025 && t == r - 1 && nv >= 1000 && nv <= mb) {
                        std::vector<float> row_got(got.begin() + size_t(t) * stride, got.begin() + size_t(t) * stride + stride);
                        std::vector<float> row_ref(s_ref.begin() + size_t(t) * stride, s_ref.begin() + size_t(t) * stride + stride);
                        auto tr = ref_q4_qsa_topk(row_ref, stride, 2051, 512, 4, pos + t, 1, nullptr);
                        auto tg = ref_q4_qsa_topk(row_got, stride, 2051, 512, 4, pos + t, 1, nullptr);
                        int match = 0;
                        for (int i = 0; i < 512; ++i) {
                            int32_t blk = tg.sel_ids[i * 4];
                            if (std::binary_search(tr.sel_ids.begin(), tr.sel_ids.begin() + 512 * 4, blk)) ++match;
                        }
                        if (match < 510) {
                            std::fprintf(stderr, "FAIL [%s] top-512 overlap too low: %d/512\n", tag, match);
                            std::exit(3);
                        }
                    }
                }
            };
            verify_score("MUSA_TILED", s_musa);
            verify_score("ROCM_TILED", s_rocm);
        }
    }

    std::printf("QSA_WIDE_ORACLE_OK\n");
    return 0;
}
"""


class QsaPrefillWide0UlpTest(unittest.TestCase):
    def test_r1_r2_cpp20_topk_and_tiled_score_cct_oracle(self) -> None:
        h = hashlib.sha256(ORACLE_CPP.encode("utf-8")).hexdigest()[:16]
        src_p = BUILD_CACHE / f"qsa_wide_oracle_{h}.cpp"
        bin_p = BUILD_CACHE / f"qsa_wide_oracle_{h}.bin"
        if not bin_p.exists():
            src_p.write_text(ORACLE_CPP, encoding="utf-8")
            comp = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(src_p), "-o", str(bin_p)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(comp.returncode, 0, f"Oracle compile failed:\n{comp.stderr}")
        run = subprocess.run([str(bin_p)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, f"Oracle failed (rc={run.returncode}):\n{run.stderr}\n{run.stdout}")
        self.assertIn("QSA_WIDE_ORACLE_OK", run.stdout)

    def test_r3_musa_wide_kernels_static_and_smem_contracts(self) -> None:
        raw = expand_local_includes(SRC_SAW4)
        musa_view = preprocess_view(
            raw, {"__MUSA_BUILD__": 1, "__MUSA_ARCH__": 210, "__MUSACC__": 1, "__HIP_PLATFORM_AMD__": 0}
        )

        # Existing <=4K MUSA decode kernels must remain intact
        for legacy_k in (
            "q4_qsa_score_r1_musa_kernel",
            "q4_qsa_score_r2_musa_kernel",
            "q4_qsa_score_r2_64t_2bar_musa_kernel",
            "q4_qsa_topk_musa_kernel",
        ):
            self.assertIsNotNone(
                extract_function_def(musa_view, legacy_k, require_global=True),
                f"Legacy MUSA decode kernel `{legacy_k}` must remain intact in saw4.hip",
            )

        # New MUSA wide kernels must satisfy strict mp_21 zero-shfl/ballot/atomic/LMEM & SMEM <= 2500 B
        for wide_k in ("q4_qsa_prefill_tiled_score_musa_kernel", "q4_qsa_topk_wide_musa_kernel"):
            extracted = extract_function_def(musa_view, wide_k, require_global=True)
            self.assertIsNotNone(
                extracted,
                f"Missing required MUSA wide prefill kernel `{wide_k}` in saw4.hip",
            )
            assert extracted is not None
            _, body, _ = extracted
            self.assertEqual(SHFL_RE.findall(body), [], f"`{wide_k}` must have 0 __shfl* calls")
            self.assertEqual(BALLOT_RE.findall(body), [], f"`{wide_k}` must have 0 __ballot/__all/__any calls")
            self.assertEqual(ATOMIC_RE.findall(body), [], f"`{wide_k}` must have 0 atomic* calls")
            self.assertEqual(
                find_local_stack_arrays(body),
                [],
                f"`{wide_k}` must have 0 non-shared local stack arrays (0 B LMEM)",
            )
            smem_b = measure_kernel_smem_bytes_gpp(body, wide_k)
            self.assertLessEqual(
                smem_b,
                MUSA_SMEM_MAX_B,
                f"`{wide_k}` static SMEM {smem_b} B exceeds {MUSA_SMEM_MAX_B} B budget",
            )

        # Verify MUSA dispatchers route to the new wide kernels
        sc_disp = extract_function_def(musa_view, "q4_qsa_score_musa")
        self.assertIsNotNone(sc_disp)
        assert sc_disp is not None
        self.assertIn(
            "q4_qsa_prefill_tiled_score_musa_kernel",
            sc_disp[1],
            "q4_qsa_score_musa must dispatch prefill rows to q4_qsa_prefill_tiled_score_musa_kernel",
        )

        tk_disp = extract_function_def(musa_view, "q4_qsa_topk_musa")
        self.assertIsNotNone(tk_disp)
        assert tk_disp is not None
        self.assertIn(
            "q4_qsa_topk_wide_musa_kernel",
            tk_disp[1],
            "q4_qsa_topk_musa must dispatch wide (>1024) blocks to q4_qsa_topk_wide_musa_kernel",
        )

    def test_r4_rocm_wide_declarations_definitions_and_wiring(self) -> None:
        hdr_rocm = strip_cpp_comments(
            preprocess_view(
                HDR_SAW4.read_text(encoding="utf-8"),
                {"__HIP_PLATFORM_AMD__": 1, "__MUSA_BUILD__": 0},
            )
        )
        src_rocm = preprocess_view(
            expand_local_includes(SRC_SAW4),
            {"__HIP_PLATFORM_AMD__": 1, "__MUSA_BUILD__": 0},
        )
        q4_hip = strip_cpp_comments(SRC_Q4_HIP.read_text(encoding="utf-8"))

        for fn in ("q4_qsa_score_prefill_rocm", "q4_qsa_topk_wide_rocm"):
            self.assertRegex(
                hdr_rocm,
                rf"\bbool\s+{re.escape(fn)}\s*\(",
                f"saw4_gpu.hpp (__HIP_PLATFORM_AMD__) missing declaration `bool {fn}(...)`",
            )
            self.assertIsNotNone(
                extract_function_def(src_rocm, fn),
                f"saw4.hip (__HIP_PLATFORM_AMD__) missing definition `{fn}`",
            )
            self.assertIn(
                fn,
                q4_hip,
                f"qwen4_hip.cpp must wire `{fn}` into sparse QSA prefill dispatch",
            )


if __name__ == "__main__":
    unittest.main()
