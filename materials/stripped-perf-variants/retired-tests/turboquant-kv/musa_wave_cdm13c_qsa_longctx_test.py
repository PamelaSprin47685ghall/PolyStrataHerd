"""Wave CDM-13C Adversarial TDD Suite: QSA Long-Context Split Liberation & Sparse Fused Prep.

Verifies the contracts of Wave CDM-13C via real host `g++ -O2 -std=c++17` extraction & execution
(zero brittle regexes on local variable naming) plus 16 adversarial single-fault mutants:

  R1 — `features/turboquant-kv/src/attention_overhaul.hip`:
       1. `ov_musa_qsa_calc_splits(bound, tokens, kv_heads, env_step, max_splits)`:
          - `max_splits <= 1` -> 1; `env_step == 0 && bound <= 64` -> 1 (0-merge direct).
          - `env_step == 0 && bound in [65, 2048]` -> `min(max_splits, (bound - 1) / 64 + 1)`
            (liberates `(1024, 2048]` from the old `kMusaQsaFuseMaxSplits=16` cap:
             e.g. 1025->17, 1280->20, 1408->22, 1536->24, 1984->31, 2048->32).
          - `env_step == 0 && bound > 2048`: monotone non-decreasing, never drops below
            `min(max_splits, 32)` (no 2048->2049 cliff drop to 17!), clamped to `max_splits`,
            and keeps scaling for very long contexts (`bound=8192 -> >= min(max_splits, 64)`).
          - Explicit `env_step > 0` (`HERD_MUSA_QSA_SPLIT_STEP`): strictly overrides with
            `max(1, min(max_splits, (bound - 1) / env_step + 1))`.
          - Strictly invariant to `tokens` and `kv_heads` (MTP == NoDraft 0-ULP merge parity).
       2. `ov_musa_qsa_split_step()`: unset/empty/invalid/<=0 -> 0 sentinel; positive clamped `[64, 4096]`.
       3. `ov_launch_saw4_selected_hot_tail_musa`: null hot-tail fallback, shape/scratch guards,
          `kSkinnySplits` & scratch-bounded splits, chunked full-token coverage, `splits >= 32` merge<4> vs <1>.

  R2 — `features/turboquant-kv/src/seams_cuda.cpp::q4attn`:
       - `HERD_MUSA_QSA_SPARSE_FUSED_PREP` env toggle: default ON (unset / "" / "1"), explicit "0" disables
         sparse fused prep without disabling dense fused prep.
       - Both `herd_imma_qsa_mixed_prep_rN` (`n in {1,2}`) and `q4_prep_5in1_*_musa` (`n in 1..8`) allow
         `sparse == true` when `sparse_fused_prep_on && b.idx_block > 0 && b.idx_q_proj.p`.
       - Anti-cheat dataflow & argument invariants when `sparse == true` takes a fused path:
         * `mixed_prep`: computes `e->lin(b.idx_q_proj, e->xn_, e->idx_qraw_, n, e->xq_)` BEFORE
           `head_norm_rope(e->idx_qraw_, ...)`, and both run BEFORE `q4apply(...)`.
         * `5in1`: `e->idx_qraw_` comes from `lin_mixed(5)`/`lin_pair`, then `head_norm_rope(e->idx_qraw_, ...)`
           runs BEFORE `q4apply(...)`.
         * `head_norm_rope(e->idx_qraw_, ...)` forwards `at ? at + 1 : nullptr` under graph capture.
         * `q4apply(...)` receives real `sparse=true` (never hardcoded `false`!) and `q_rotated=true`
           (prevents H128^2 = I double-rotation corruption!).
         * Safe fallback to the original path when `HERD_MUSA_QSA_SPARSE_FUSED_PREP=0`, `!b.idx_q_proj.p`,
           `hachi_may_run`, `axes != nullptr`, or `n > 8`; no duplicate hot-tail prepare / idx_q_norm
           when `mixed_prep` returns false and falls through to `5in1`.
         * Dense (`sparse == false`) fused paths do NOT waste `idx_q_proj` or `head_norm_rope(idx_qraw_)`.

  R3 — 16 adversarial single-fault mutants (6 R1 + 10 R2) + pre-CDM-13C baseline RED witness compiled & executed against the exact same
       verifiers to prove zero blind spots and zero false positives on the golden contract implementation.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC_ATTN_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "attention_overhaul.hip"
SRC_SEAMS_CUDA = REPO_ROOT / "features" / "turboquant-kv" / "src" / "seams_cuda.cpp"

K_RECORD = 258
K_SKINNY_SPLITS = 256


# =============================================================================
# 1. Comment-safe C++ Source Extractors & Kernel-Launch Rewriter
# =============================================================================


def strip_cpp_comments_preserve_strings(src: str) -> str:
    """Strip // and /* */ comments while preserving string/char literals and newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if c == quote:
                    break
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


def find_matching(text: str, start: int, open_ch: str, close_ch: str) -> int:
    """Find index of matching delimiter starting at `text[start] == open_ch`, skipping strings."""
    depth = 0
    i = start
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"Unmatched {open_ch} at offset {start}")


def extract_function_text(clean_src: str, func_name: str) -> str:
    """Extract a complete C++ function definition (signature + brace body) by name."""
    pat = re.compile(
        rf"(?m)^[ \t]*(?:(?:static|inline|__host__|__device__|constexpr|extern\s+\"C\")\s+)*"
        rf"[A-Za-z_][\w:<>\s\*&]*?\b{re.escape(func_name)}\s*\("
    )
    for m in pat.finditer(clean_src):
        p_open = clean_src.find("(", m.start())
        p_close = find_matching(clean_src, p_open, "(", ")")
        # Skip forward declarations ending in ';' before '{'
        pos = p_close + 1
        while pos < len(clean_src):
            while pos < len(clean_src) and clean_src[pos] in " \t\r\n":
                pos += 1
            if clean_src.startswith("noexcept", pos):
                pos += len("noexcept")
                continue
            if clean_src.startswith("const", pos):
                pos += len("const")
                continue
            break
        if pos < len(clean_src) and clean_src[pos] == "{":
            b_close = find_matching(clean_src, pos, "{", "}")
            return clean_src[m.start() : b_close + 1]
    raise ValueError(f"Function definition `{func_name}` not found")


def extract_env_helper_functions_before(clean_src: str, anchor_func: str, env_token: str) -> List[str]:
    """Extract any standalone helper function defined before `anchor_func` that references `env_token`."""
    q4_text = extract_function_text(clean_src, anchor_func)
    q4_pos = clean_src.find(q4_text)
    prefix = clean_src[:q4_pos]
    helpers: List[str] = []
    if env_token not in prefix:
        return helpers
    pat = re.compile(
        r"(?m)^[ \t]*(?:static\s+|inline\s+)+(?:bool|int)\s+([A-Za-z_]\w*)\s*\([^)]*\)\s*(?:noexcept\s*)?\{"
    )
    for m in pat.finditer(prefix):
        b_open = prefix.find("{", m.start())
        try:
            b_close = find_matching(prefix, b_open, "{", "}")
        except ValueError:
            continue
        fn_src = prefix[m.start() : b_close + 1]
        if env_token in fn_src:
            helpers.append(fn_src)
    return helpers


def rewrite_hip_launches(fn_src: str) -> str:
    """Rewrite `kernel<T><<<grid, block, smem, st>>>(args)` to `kernel_launch<T>(grid, block, smem, st, args)`."""
    pat = re.compile(r"\b([A-Za-z_]\w*)(?:<([^<>]+)>)?\s*<<<")
    out: List[str] = []
    i = 0
    n = len(fn_src)
    while i < n:
        m = pat.search(fn_src, i)
        if not m:
            out.append(fn_src[i:])
            break
        out.append(fn_src[i : m.start()])
        name = m.group(1)
        targ = m.group(2)
        cfg_start = m.end()
        cfg_end = fn_src.find(">>>", cfg_start)
        if cfg_end == -1:
            raise ValueError(f"Unclosed <<< launch for `{name}`")
        cfg = fn_src[cfg_start:cfg_end].strip()
        p_open = fn_src.find("(", cfg_end + 3)
        if p_open == -1:
            raise ValueError(f"Missing '(' after >>> for `{name}`")
        p_close = find_matching(fn_src, p_open, "(", ")")
        args = fn_src[p_open + 1 : p_close].strip()
        tmpl = f"<{targ}>" if targ else ""
        joined = f"{cfg}, {args}" if args else cfg
        out.append(f"{name}_launch{tmpl}({joined})")
        i = p_close + 1
    return "".join(out)


def extract_hip_constants(clean_src: str) -> str:
    """Extract relevant constexpr integer constants from attention_overhaul.hip."""
    lines = re.findall(
        r"(?m)^[ \t]*(?:static\s+)?constexpr\s+int\s+"
        r"(?:kRecord|kMaxSplits|kSkinnySplits|kMusaQsa\w*)\s*=[^;\n]+;",
        clean_src,
    )
    seen = set()
    uniq: List[str] = []
    for ln in lines:
        s = ln.strip()
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return "\n".join(uniq)


# =============================================================================
# 2. C++ Harness Templates for R1 (attention_overhaul.hip) & R2 (seams_cuda.cpp)
# =============================================================================


R1_HARNESS_PRELUDE = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#define __host__
#define __device__
#define __MUSA_BUILD__ 1

using hipStream_t = void*;
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
enum class KvCodec { kSaw4K4V };

struct SelLaunchEvent {
    std::string kind;
    int parts;
    unsigned gx, gy, gz;
    int block;
    int first, splits, stride, capacity, heads, kv_heads;
};

struct SelTrace {
    int fallback_calls = 0;
    int ov_check_calls = 0;
    std::string ov_check_tag;
    std::vector<SelLaunchEvent> launches;
    void reset() {
        fallback_calls = 0;
        ov_check_calls = 0;
        ov_check_tag.clear();
        launches.clear();
    }
};

static SelTrace g_sel_trace;

static void attend_selected_turbo3(
    const float*, const int8_t*, const uint16_t*, const uint8_t*, const uint16_t*,
    KvCodec, const int32_t*, const int32_t*, int, float*, int, int, int, float,
    float*, size_t, void*) {
    g_sel_trace.fallback_calls += 1;
}

static void ov_check(const char* tag) {
    g_sel_trace.ov_check_calls += 1;
    g_sel_trace.ov_check_tag = tag ? tag : "";
}

// Wave CDM-13D: fail-closed env stubs mirroring the live helpers in attention_overhaul.hip.
static inline bool ov_musa_qsa_cold_dp4a_enabled() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_COLD_DP4A");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

static inline bool ov_musa_qsa_selected_cold16_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_SELECTED_COLD16");
        if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::abort();
    }();
    return enabled;
}

template <bool ColdDp4a = false, bool Cold16Fast = false>
static void ov_saw_selected_hot_launch(
    dim3 g, int block, int /*smem*/, hipStream_t /*st*/,
    const float*, const uint8_t*, const uint16_t*, const uint8_t*, const uint16_t*,
    const uint16_t*, const uint16_t*, const int32_t*, const int32_t*, int capacity,
    int64_t /*total_pos*/, int /*total_rows*/, const long long* /*at*/,
    float* /*score*/, int heads, int kv_heads, int first, int splits, int stride, float /*scale*/) {
    g_sel_trace.launches.push_back(
        {"selected_hot", int(ColdDp4a) * 2 + int(Cold16Fast), g.x, g.y, g.z, block, first, splits,
         stride, capacity, heads, kv_heads});
}

template <int Parts, int Workers = Parts>
static void ov_saw_selected_merge_launch(
    dim3 g, int block, int /*smem*/, hipStream_t /*st*/,
    const float* /*score*/, float* /*output*/, int heads, int stride, int first, int splits) {
    g_sel_trace.launches.push_back(
        {"selected_merge", Parts, g.x, g.y, g.z, block, first, splits, stride,
         Workers, heads, 0});
}
"""


R1_HARNESS_RUNNER = r"""
template <typename CalcFn, typename StepFn, typename SelFn, typename SawSplitsFn>
static int run_r1_suite(const char* mode, CalcFn calc_fn, StepFn step_fn, SelFn sel_fn, SawSplitsFn saw_fn) {
    if (std::strcmp(mode, "split_step") == 0) {
        std::printf("%d\n", step_fn());
        return 0;
    }

    std::vector<std::string> errs;
    auto add_err = [&](const std::string& tag, const std::string& msg) {
        errs.push_back(tag + ": " + msg);
    };

    if (std::strcmp(mode, "calc_splits") == 0) {
        // Q1: max_splits <= 1 and short bound <= 64
        const int short_bounds[] = {-64, 0, 1, 32, 63, 64};
        for (int b : short_bounds) {
            for (int ms : {0, 1, 8, 32, 256}) {
                int got = calc_fn(b, 1, 2, 0, ms);
                if (got != 1) {
                    add_err("R1_SHORT_OR_MAX1_FAIL",
                            "bound=" + std::to_string(b) + " env=0 max=" + std::to_string(ms) +
                                " expected=1 got=" + std::to_string(got));
                }
            }
        }
        for (int b : {65, 1024, 1280, 2048, 4096}) {
            for (int ms : {-4, 0, 1}) {
                int got = calc_fn(b, 2, 2, 0, ms);
                if (got != 1) {
                    add_err("R1_SHORT_OR_MAX1_FAIL",
                            "bound=" + std::to_string(b) + " max=" + std::to_string(ms) +
                                " expected=1 got=" + std::to_string(got));
                }
            }
        }

        // Q2: bound in [65, 2048], env_step == 0 -> exact step=64, NO 16-split cap!
        const int mid_bounds[] = {65, 128, 288, 512, 1024, 1025, 1280, 1408, 1536, 1984, 2048};
        const int mid_caps[] = {1, 8, 16, 20, 32, 64, 256};
        for (int b : mid_bounds) {
            const int raw64 = (b - 1) / 64 + 1;
            for (int ms : mid_caps) {
                const int exp = std::max(1, std::min(ms, raw64));
                const int got = calc_fn(b, 1, 2, 0, ms);
                if (got > std::max(1, ms)) {
                    add_err("R1_MAX_SPLITS_OVERFLOW",
                            "bound=" + std::to_string(b) + " max=" + std::to_string(ms) +
                                " got=" + std::to_string(got));
                } else if (got != exp) {
                    add_err("R1_STEP64_2048_FAIL",
                            "bound=" + std::to_string(b) + " max=" + std::to_string(ms) +
                                " expected=" + std::to_string(exp) + " got=" + std::to_string(got));
                }
            }
        }

        // Q3: bound > 2048 -> monotone non-decreasing, >= min(max_splits, 32), <= max_splits, scales at 8192
        const int long_bounds[] = {2048, 2049, 2112, 2200, 2560, 3072, 4096, 4097, 8192, 16384, 32768};
        for (int ms : {1, 16, 24, 32, 64, 256}) {
            int prev = calc_fn(2048, 1, 2, 0, ms);
            for (int b : long_bounds) {
                const int got = calc_fn(b, 1, 2, 0, ms);
                if (got < 1 || got > std::max(1, ms)) {
                    add_err("R1_MAX_SPLITS_OVERFLOW",
                            "long bound=" + std::to_string(b) + " max=" + std::to_string(ms) +
                                " got=" + std::to_string(got));
                }
                if (b > 2048 && got < std::min(ms, 32)) {
                    add_err("R1_LONG_UNDER_32",
                            "bound=" + std::to_string(b) + " max=" + std::to_string(ms) +
                                " got=" + std::to_string(got) +
                                " < min(max,32)=" + std::to_string(std::min(ms, 32)));
                }
                if (got < prev) {
                    add_err("R1_LONG_NON_MONOTONE",
                            "bound=" + std::to_string(b) + " max=" + std::to_string(ms) +
                                " dropped from " + std::to_string(prev) + " to " + std::to_string(got));
                }
                prev = got;
            }
            const int g8192 = calc_fn(8192, 1, 2, 0, ms);
            if (g8192 < std::min(ms, 64)) {
                add_err("R1_LONG_STALLED_AT_32",
                        "bound=8192 max=" + std::to_string(ms) + " got=" + std::to_string(g8192) +
                            " < min(max,64)=" + std::to_string(std::min(ms, 64)));
            }
        }

        // Q4: explicit env_step > 0 strictly overrides adaptive schedule
        const int env_steps[] = {64, 128, 256, 512, 4096};
        for (int es : env_steps) {
            for (int b : {-64, 0, 1, 64, 65, 288, 1024, 1280, 2048, 2200, 4096}) {
                for (int ms : {1, 8, 16, 64, 256}) {
                    const int exp = (ms <= 1) ? 1 : std::max(1, std::min(ms, (b - 1) / es + 1));
                    const int got = calc_fn(b, 2, 2, es, ms);
                    if (got != exp) {
                        add_err("R1_ENV_OVERRIDE_FAIL",
                                "bound=" + std::to_string(b) + " env_step=" + std::to_string(es) +
                                    " max=" + std::to_string(ms) + " expected=" + std::to_string(exp) +
                                    " got=" + std::to_string(got));
                    }
                }
            }
        }

        // Q5: strict invariance to tokens & kv_heads (MTP == NoDraft 0-ULP split parity)
        for (int b : {64, 288, 1024, 1280, 1408, 2048, 2200, 4096}) {
            for (int es : {0, 64, 128}) {
                for (int ms : {16, 32, 256}) {
                    const int base = calc_fn(b, 1, 2, es, ms);
                    for (int tok : {1, 2, 3, 4, 8}) {
                        for (int kvh : {1, 2, 4}) {
                            const int got = calc_fn(b, tok, kvh, es, ms);
                            if (got != base) {
                                add_err("R1_MTP_PARITY_BROKEN",
                                        "bound=" + std::to_string(b) + " tok=" + std::to_string(tok) +
                                            " kv=" + std::to_string(kvh) + " env=" + std::to_string(es) +
                                            " max=" + std::to_string(ms) + " got=" + std::to_string(got) +
                                            " != base=" + std::to_string(base));
                            }
                        }
                    }
                }
            }
        }
    } else if (std::strcmp(mode, "selected_hot_tail") == 0) {
        float q = 0.f, out = 0.f, sc = 0.f;
        int8_t kc = 0;
        uint8_t vb = 0;
        uint16_t ks = 0, vs = 0, hk = 0, hv = 0;
        int32_t ids = 0, cnt = 0;

        // 1. Null hot_k or hot_v -> safe fallback to attend_selected_turbo3
        for (int mask = 0; mask < 3; ++mask) {
            g_sel_trace.reset();
            sel_fn(&q, &kc, &ks, &vb, &vs, (mask & 1) ? &hk : nullptr, (mask & 2) ? &hv : nullptr,
                   &ids, &cnt, 2048, 2200, 2, nullptr, &out, 16, 2, 2, 1.0f, &sc, 16 * 258 * 64, nullptr);
            if (g_sel_trace.fallback_calls != 1 || !g_sel_trace.launches.empty()) {
                add_err("R1_SEL_NULL_HOT_FALLBACK_FAIL", "mask=" + std::to_string(mask));
            }
        }

        // 2. Invalid shapes / undersized scratch -> std::invalid_argument
        struct BadShape { const char* name; int h, kv, cap, tok; size_t sf; };
        const BadShape bads[] = {
            {"heads_zero", 0, 2, 2048, 1, 16 * 258 * 8},
            {"kv_zero", 16, 0, 2048, 1, 16 * 258 * 8},
            {"ratio_not_8", 16, 4, 2048, 1, 16 * 258 * 8},
            {"cap_zero", 16, 2, 0, 1, 16 * 258 * 8},
            {"tok_zero", 16, 2, 2048, 0, 16 * 258 * 8},
            {"scratch_too_small", 16, 2, 2048, 1, 16 * 258 - 1},
        };
        for (const auto& bs : bads) {
            bool threw = false;
            try {
                g_sel_trace.reset();
                sel_fn(&q, &kc, &ks, &vb, &vs, &hk, &hv, &ids, &cnt,
                       bs.cap, 2200, bs.tok, nullptr, &out, bs.h, bs.kv, bs.tok, 1.0f, &sc, bs.sf, nullptr);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            if (!threw) {
                add_err("R1_SEL_INVALID_SHAPE_NO_THROW", bs.name);
            }
        }

        // 3. Valid CCT table: capacity x scratch_splits x tokens x kv_heads
        struct SelCase { const char* name; int kv, cap, tok; size_t scratch_splits; };
        const SelCase cases[] = {
            {"tiny_exact_1rec",   2,    64, 1,   1},
            {"cap512_tight_4",    2,   512, 4,   4},
            {"cap1984_31_merge1", 2,  1984, 2, 128},
            {"cap2048_32_merge4", 2,  2048, 2, 128},
            {"cap2048_kv1_tp2",   1,  2048, 2,  64},
            {"cap2048_chunked",   2,  2048, 8,  32},
            {"cap4096_64_splits", 2,  4096, 2, 256},
            {"cap32768_skinny_cap", 2, 32768, 2, 1024},
        };
        for (const auto& c : cases) {
            const int heads = c.kv * 8;
            const size_t sf = size_t(heads) * 258u * c.scratch_splits;
            g_sel_trace.reset();
            sel_fn(&q, &kc, &ks, &vb, &vs, &hk, &hv, &ids, &cnt,
                   c.cap, 2200, c.tok, nullptr, &out, heads, c.kv, c.tok, 1.0f, &sc, sf, nullptr);
            const int exp_splits = std::max(1, int(std::min<size_t>(size_t(saw_fn(c.cap, 256)), c.scratch_splits)));
            const int exp_stride = exp_splits * 258;
            const int exp_chunk = std::max(1, int(std::min<size_t>(size_t(c.tok), sf / size_t(heads) / size_t(exp_stride))));
            const int exp_parts = (exp_splits >= 32) ? 4 : 1;
            // Wave CDM-13D: merge<4, 2> keeps SMEM <= 3072 B, so the 32+ split path is 128T.
            const int exp_merge_blk = 128;

            if (g_sel_trace.ov_check_calls != 1 || g_sel_trace.ov_check_tag != "attend_saw4_selected_hot_tail_musa") {
                add_err("R1_SEL_MISSING_OV_CHECK", c.name);
            }
            if (g_sel_trace.launches.size() % 2 != 0 || g_sel_trace.launches.empty()) {
                add_err("R1_SEL_LAUNCH_PAIR_MISMATCH", c.name);
                continue;
            }
            int covered = 0;
            for (size_t idx = 0; idx < g_sel_trace.launches.size(); idx += 2) {
                const auto& h_ev = g_sel_trace.launches[idx];
                const auto& m_ev = g_sel_trace.launches[idx + 1];
                if (h_ev.kind != "selected_hot" || m_ev.kind != "selected_merge") {
                    add_err("R1_SEL_LAUNCH_ORDER_FAIL", c.name);
                    break;
                }
                if (h_ev.splits != exp_splits || h_ev.splits > 256 || h_ev.stride != exp_stride ||
                    h_ev.gx != unsigned(c.kv) || h_ev.gy != unsigned(exp_splits) || h_ev.first != covered) {
                    add_err("R1_SEL_HOT_GRID_OR_SPLITS_FAIL", c.name);
                    break;
                }
                const int chunk_n = int(h_ev.gz);
                if (chunk_n <= 0 || chunk_n > exp_chunk ||
                    size_t(heads) * size_t(chunk_n) * size_t(h_ev.stride) > sf) {
                    add_err("R1_SEL_SCRATCH_OVERFLOW", c.name);
                    break;
                }
                if (m_ev.parts != exp_parts || m_ev.block != exp_merge_blk ||
                    m_ev.gx != unsigned(heads) || m_ev.gy != unsigned(chunk_n) ||
                    m_ev.splits != exp_splits || m_ev.first != covered) {
                    add_err("R1_SEL_MERGE_DISPATCH_FAIL", c.name);
                    break;
                }
                covered += chunk_n;
            }
            if (covered != c.tok) {
                add_err("R1_SEL_TOKEN_COVERAGE_FAIL", c.name);
            }
        }
    } else {
        add_err("R1_UNKNOWN_MODE", mode);
    }

    if (errs.empty()) {
        std::printf("OK\n");
        return 0;
    }
    for (size_t i = 0; i < errs.size() && i < 16; ++i) {
        std::printf("ERR %s\n", errs[i].c_str());
    }
    return 1;
}
"""


R2_HARNESS_PRELUDE = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#define __MUSA_BUILD__ 1

struct Dev {
    void* p = nullptr;
    float scale = 1.0f;
    int n_in = 0;
    int n_out = 0;
    const char* tag = "";
};

struct Cache {
    void* k = nullptr;
    uint16_t* ks = nullptr;
    void* v = nullptr;
    uint16_t* vs = nullptr;
};

enum class Model { qwen4 };
enum HotTailState { kHotTailCold = 0, kHotTailHotAhead = 1 };

struct Q4Trace {
    bool mixed_prep_ret = true;
    bool lin_mixed_ret = true;
    int mixed_prep_calls = 0;
    int prep_5in1_single_calls = 0;
    int prep_5in1_window_calls = 0;
    int fallback_store_calls = 0;
    int fallback_idx_pool_calls = 0;
    int lin_mixed_5_calls = 0;
    int lin_mixed_4_calls = 0;
    int idx_q_proj_calls = 0;
    bool idx_qraw_written = false;
    bool null_idx_q_proj_deref = false;
    int idx_q_norm_calls = 0;
    bool idx_qraw_uninitialized_at_norm = false;
    bool idx_q_rope_wrong_at = false;
    bool idx_q_ready = false;
    int q_norm_calls = 0;
    int hot_tail_prepare_calls = 0;
    int hot_tail_set_state_calls = 0;
    int q4apply_calls = 0;
    bool q4apply_sparse_arg = false;
    bool q4apply_batch_arg = false;
    bool q4apply_q_rotated_arg = false;
    bool q4apply_saw_idx_q_ready = false;
    bool q4apply_saw_hot_k = false;
    int q4project_out_calls = 0;
    bool hot_tail_set_before_mixed_success = false;
    void* expected_idx_qraw = nullptr;
    void* expected_idx_q = nullptr;
    void* expected_idx_q_norm = nullptr;
    const long long* active_at = nullptr;
    bool active_recording = false;

    void reset() {
        mixed_prep_calls = 0;
        prep_5in1_single_calls = 0;
        prep_5in1_window_calls = 0;
        fallback_store_calls = 0;
        fallback_idx_pool_calls = 0;
        lin_mixed_5_calls = 0;
        lin_mixed_4_calls = 0;
        idx_q_proj_calls = 0;
        idx_qraw_written = false;
        null_idx_q_proj_deref = false;
        idx_q_norm_calls = 0;
        idx_qraw_uninitialized_at_norm = false;
        idx_q_rope_wrong_at = false;
        idx_q_ready = false;
        q_norm_calls = 0;
        hot_tail_prepare_calls = 0;
        hot_tail_set_state_calls = 0;
        q4apply_calls = 0;
        q4apply_sparse_arg = false;
        q4apply_batch_arg = false;
        q4apply_q_rotated_arg = false;
        q4apply_saw_idx_q_ready = false;
        q4apply_saw_hot_k = false;
        q4project_out_calls = 0;
        hot_tail_set_before_mixed_success = false;
    }
};

static Q4Trace g_q4;

struct Qwen4 {
    struct Block {
        int idx_block = 4;
        Dev wq, wk, wv, idx_q_proj, idx_k_proj;
        Dev q_norm, k_norm, idx_k_norm, idx_q_norm;
        float* idx_raw_ring = nullptr;
        float* idx_pool = nullptr;
    };

    void* rows_of_ = nullptr;
    bool recording_ = false;
    bool direct_ = false;
    const long long* at_ = nullptr;
    const int* mock_axes_ = nullptr;
    int mock_room_ = 0;
    int mock_dense_limit_ = 2051;
    int head_dim_ = 256;
    int n_head_ = 16;
    int n_kv_ = 2;
    int idx_dim_ = 128;
    int idx_heads_ = 4;
    int n_rot_ = 64;
    float theta_scale_ = 1.0f;
    float rms_eps_ = 1e-6f;
    const int* sections_ = nullptr;
    void* st_ = nullptr;
    float *xn_ = nullptr, *qg_ = nullptr, *q_ = nullptr, *kraw_ = nullptr, *v_ = nullptr;
    float *idx_qraw_ = nullptr, *idx_kraw_ = nullptr, *idx_q_ = nullptr, *xq_ = nullptr;

    const int* turns(int64_t pos, int /*n*/, int64_t* first) {
        if (first) *first = pos;
        return mock_axes_;
    }
    int room(int /*n*/) const { return mock_room_; }
    int64_t qsa_dense_limit(int /*idx_block*/) const { return mock_dense_limit_; }
    int bound() const { return 0; }

    bool lin_mixed(const Dev* const* w, float* const* y, int k, int /*n*/) {
        if (k == 5) g_q4.lin_mixed_5_calls += 1;
        if (k == 4) g_q4.lin_mixed_4_calls += 1;
        if (!g_q4.lin_mixed_ret) return false;
        for (int i = 0; i < k; ++i) {
            if (y[i] == g_q4.expected_idx_qraw) {
                g_q4.idx_q_proj_calls += 1;
                if (w[i]->p == nullptr) g_q4.null_idx_q_proj_deref = true;
                g_q4.idx_qraw_written = true;
            }
        }
        return true;
    }
    void lin_pair(const Dev& a, const Dev& b, const float*, float* ya, float* yb, int, float*) {
        if (ya == g_q4.expected_idx_qraw) {
            g_q4.idx_q_proj_calls += 1;
            if (a.p == nullptr) g_q4.null_idx_q_proj_deref = true;
            g_q4.idx_qraw_written = true;
        }
        if (yb == g_q4.expected_idx_qraw) {
            g_q4.idx_q_proj_calls += 1;
            if (b.p == nullptr) g_q4.null_idx_q_proj_deref = true;
            g_q4.idx_qraw_written = true;
        }
    }
    void lin(const Dev& w, const float*, float* y, int, float*) {
        if (y == g_q4.expected_idx_qraw) {
            g_q4.idx_q_proj_calls += 1;
            if (w.p == nullptr) g_q4.null_idx_q_proj_deref = true;
            g_q4.idx_qraw_written = true;
        }
    }
    void idx_store_pool(const Block&, int64_t, int) {
        g_q4.fallback_idx_pool_calls += 1;
    }
};

static bool providers[2] = {false, false};

namespace bh {
struct HachiCfg { bool enabled = false; int64_t min_seal_keys = 0; };
struct QwenBank { bool sealed = false; };
struct SlotState { QwenBank qwen_bank; };
struct EngineState { std::unordered_map<int, SlotState> slots; };

static HachiCfg g_hachi_cfg;
static std::unordered_map<const Qwen4*, EngineState> g_states;
static std::vector<int> g_empty_images;

static const std::vector<int>& images(const Qwen4&, int) { return g_empty_images; }
static const HachiCfg& q4_hachi_cfg() { return g_hachi_cfg; }
static std::unordered_map<const Qwen4*, EngineState>& states() { return g_states; }
static int slot_key(int info) { return info; }
}  // namespace bh

static int visit(Qwen4*, Model, int, int il, int, int) { return il; }
static bool q4compressed(Qwen4*) { return true; }
static void q4rows(Qwen4*, Qwen4::Block&, int, int) {}
static bool saw() { return true; }
static bool q4_prep5in1_heads_ok(int nh, int nkv) {
    return (nh == 16 && nkv == 2) || (nh == 8 && nkv == 1);
}
static const float* fp(const Dev& d) { return reinterpret_cast<const float*>(d.p); }
static const float* fp(const void* p) { return reinterpret_cast<const float*>(p); }

extern "C" bool herd_imma_qsa_mixed_prep_rN(
    const void*, float, int, int,
    const void*, float, int, int,
    const void*, float, int, int,
    const void*, float, int, int,
    const float*, float*, float*,
    const float*, const float*,
    void*, uint16_t*, void*, uint16_t*,
    const float*, float*, float*,
    int, int, float,
    long long, long long, int, float,
    const long long*, uint16_t*, uint16_t*,
    void*) noexcept {
    g_q4.mixed_prep_calls += 1;
    if (g_q4.hot_tail_set_state_calls > 0) {
        g_q4.hot_tail_set_before_mixed_success = true;
    }
    return g_q4.mixed_prep_ret;
}

static constexpr void* RTLD_DEFAULT = nullptr;
static inline void* dlsym(void*, const char* sym) {
    if (sym && std::strcmp(sym, "herd_imma_qsa_mixed_prep_rN") == 0) {
        return reinterpret_cast<void*>(&herd_imma_qsa_mixed_prep_rN);
    }
    return nullptr;
}

static uint16_t g_dummy_hk = 1, g_dummy_hv = 2;
static float g_dummy_buf[64];

static Cache q4cache(Qwen4*, const Qwen4::Block&, int) {
    return Cache{g_dummy_buf, &g_dummy_hk, g_dummy_buf + 8, &g_dummy_hv};
}
static bool q4_hot_tail_ptrs(Qwen4*, int, int, uint16_t*& hk, uint16_t*& hv) {
    hk = &g_dummy_hk;
    hv = &g_dummy_hv;
    return true;
}
static void q4_hot_tail_prepare_single_seq(Qwen4*, int, int64_t) {
    g_q4.hot_tail_prepare_calls += 1;
}
static void q4_hot_tail_set_state(Qwen4*, int, int) {
    g_q4.hot_tail_set_state_calls += 1;
}

namespace herd::saw4 {
static void q4_prep_5in1_musa(
    const float*, const float*, const float*, const float*, const float*, float*,
    void*, uint16_t*, void*, uint16_t*,
    const float*, const float*, float*, float*,
    int, int, float, int64_t, int64_t, float, const long long*, void*,
    uint16_t*, uint16_t*, int = 16, int = 2) {
    g_q4.prep_5in1_single_calls += 1;
}
static void q4_prep_5in1_window_musa(
    const float*, const float*, const float*, const float*, const float*, float*,
    void*, uint16_t*, void*, uint16_t*,
    const float*, const float*, float*, float*,
    int, int, float, int64_t, int64_t, int, float, const long long*, void*,
    uint16_t*, uint16_t*, int = 16, int = 2) {
    g_q4.prep_5in1_window_calls += 1;
}
}  // namespace herd::saw4

static void head_norm_rope(
    const float* in, int /*in_stride*/, const float* norm_w, float* out,
    int /*out_stride*/, int /*n_heads*/, int /*n_rot*/, float /*theta*/,
    int64_t /*first*/, int /*n*/, float /*eps*/, void* /*st*/,
    const float* = nullptr, const int* = nullptr, const int* = nullptr,
    const long long* at_ptr = nullptr) {
    if (out == g_q4.expected_idx_q || in == g_q4.expected_idx_qraw) {
        g_q4.idx_q_norm_calls += 1;
        if (!g_q4.idx_qraw_written) {
            g_q4.idx_qraw_uninitialized_at_norm = true;
        }
        if (norm_w != g_q4.expected_idx_q_norm || out != g_q4.expected_idx_q || in != g_q4.expected_idx_qraw) {
            g_q4.idx_qraw_uninitialized_at_norm = true;
        }
        if (g_q4.active_recording && g_q4.active_at != nullptr && at_ptr != g_q4.active_at + 1) {
            g_q4.idx_q_rope_wrong_at = true;
        }
        g_q4.idx_q_ready = true;
    } else {
        g_q4.q_norm_calls += 1;
    }
}

static void q4store(Qwen4*, const Qwen4::Block&, int64_t, int, bool) {
    g_q4.fallback_store_calls += 1;
}

static void q4apply(
    Qwen4*, const Qwen4::Block&, Cache, int, int, int, int64_t, int,
    const long long*, int, const float*, bool sparse, bool batch, bool q_rotated = false,
    const uint16_t* hot_k = nullptr, const uint16_t* hot_v = nullptr) {
    g_q4.q4apply_calls += 1;
    g_q4.q4apply_sparse_arg = sparse;
    g_q4.q4apply_batch_arg = batch;
    g_q4.q4apply_q_rotated_arg = q_rotated;
    g_q4.q4apply_saw_idx_q_ready = g_q4.idx_q_ready;
    g_q4.q4apply_saw_hot_k = (hot_k != nullptr && hot_v != nullptr);
}

static void q4project_out(Qwen4*, const Qwen4::Block&, int) {
    g_q4.q4project_out_calls += 1;
}
"""


R2_HARNESS_RUNNER = r"""
struct Q4Scenario {
    const char* name;
    int sparse;
    int n;
    int mixed_ret;
    int idx_block;
    int has_idx_q_proj;
    int recording;
    int hachi_may_run;
    int has_axes;
    int lin_mixed_ret;
};

template <typename Q4AttnFn>
static int run_r2_scenario(const Q4Scenario& sc, Q4AttnFn fn) {
    static int dummy_w = 1;
    static int dummy_axes[4] = {1, 2, 3, 4};
    static long long dummy_at[16] = {0};
    static float xn[4], qg[4], q[4], kraw[4], v[4], idx_qraw[4], idx_kraw[4], idx_q[4], xq[4], ring[4], pool[4];
    static float qn[4], kn[4], ikn[4], iqn[4];

    Qwen4 e;
    e.recording_ = sc.recording != 0;
    e.at_ = sc.recording ? dummy_at : nullptr;
    e.mock_axes_ = sc.has_axes ? dummy_axes : nullptr;
    e.mock_dense_limit_ = 2051;
    e.mock_room_ = sc.sparse ? 2200 : 1024;
    e.xn_ = xn;
    e.qg_ = qg;
    e.q_ = q;
    e.kraw_ = kraw;
    e.v_ = v;
    e.idx_qraw_ = idx_qraw;
    e.idx_kraw_ = idx_kraw;
    e.idx_q_ = idx_q;
    e.xq_ = xq;

    Qwen4::Block b;
    b.idx_block = sc.idx_block;
    b.wq = Dev{&dummy_w, 1.f, 256, 256, "wq"};
    b.wk = Dev{&dummy_w, 1.f, 256, 256, "wk"};
    b.wv = Dev{&dummy_w, 1.f, 256, 256, "wv"};
    b.idx_k_proj = Dev{&dummy_w, 1.f, 256, 128, "idx_k_proj"};
    b.idx_q_proj = Dev{sc.has_idx_q_proj ? &dummy_w : nullptr, 1.f, 256, 128, "idx_q_proj"};
    b.q_norm = Dev{qn, 1.f, 0, 256, "q_norm"};
    b.k_norm = Dev{kn, 1.f, 0, 256, "k_norm"};
    b.idx_k_norm = Dev{ikn, 1.f, 0, 128, "idx_k_norm"};
    b.idx_q_norm = Dev{iqn, 1.f, 0, 128, "idx_q_norm"};
    b.idx_raw_ring = ring;
    b.idx_pool = pool;

    providers[1] = sc.hachi_may_run != 0;
    bh::g_hachi_cfg.enabled = sc.hachi_may_run != 0;
    bh::g_hachi_cfg.min_seal_keys = 0;
    bh::g_states.clear();
    if (sc.hachi_may_run && sc.recording) {
        bh::g_states[&e].slots[3].qwen_bank.sealed = true;
    }

    g_q4.reset();
    g_q4.mixed_prep_ret = sc.mixed_ret != 0;
    g_q4.lin_mixed_ret = sc.lin_mixed_ret != 0;
    g_q4.expected_idx_qraw = idx_qraw;
    g_q4.expected_idx_q = idx_q;
    g_q4.expected_idx_q_norm = iqn;
    g_q4.active_at = e.at_;
    g_q4.active_recording = e.recording_;

    const int64_t pos = sc.sparse ? 2200 : 1024;
    fn(&e, b, 3, pos, sc.n);

    const char* path = "unknown";
    if (g_q4.prep_5in1_single_calls > 0) {
        path = "5in1_single";
    } else if (g_q4.prep_5in1_window_calls > 0) {
        path = "5in1_window";
    } else if (g_q4.fallback_store_calls > 0) {
        path = "fallback";
    } else if (g_q4.mixed_prep_calls > 0 && sc.mixed_ret) {
        path = "mixed_prep";
    }

    std::printf(
        "{\"name\":\"%s\",\"path\":\"%s\",\"mixed_calls\":%d,\"p5_single\":%d,\"p5_win\":%d,"
        "\"fb_store\":%d,\"idx_q_proj\":%d,\"null_deref\":%d,\"idx_q_norm\":%d,"
        "\"idx_qraw_uninit\":%d,\"wrong_at\":%d,\"hot_prep\":%d,\"hot_state\":%d,"
        "\"hot_before_mixed\":%d,\"apply_calls\":%d,\"apply_sparse\":%d,\"apply_qrot\":%d,"
        "\"apply_saw_idx_q\":%d,\"apply_hot_k\":%d,\"proj_out\":%d}\n",
        sc.name, path, g_q4.mixed_prep_calls, g_q4.prep_5in1_single_calls, g_q4.prep_5in1_window_calls,
        g_q4.fallback_store_calls, g_q4.idx_q_proj_calls, int(g_q4.null_idx_q_proj_deref),
        g_q4.idx_q_norm_calls, int(g_q4.idx_qraw_uninitialized_at_norm), int(g_q4.idx_q_rope_wrong_at),
        g_q4.hot_tail_prepare_calls, g_q4.hot_tail_set_state_calls,
        int(g_q4.hot_tail_set_before_mixed_success), g_q4.q4apply_calls, int(g_q4.q4apply_sparse_arg),
        int(g_q4.q4apply_q_rotated_arg), int(g_q4.q4apply_saw_idx_q_ready), int(g_q4.q4apply_saw_hot_k),
        g_q4.q4project_out_calls);
    return 0;
}
"""


# =============================================================================
# 3. CCT Outcome Signature Table for R2 (`q4attn`)
# =============================================================================

# Columns:
#   (name, env_val, env_5in1, sparse, n, mixed_ret, idx_block, has_idx_q_proj, recording, hachi_may_run, has_axes,
#    lin_mixed_ret, exp_path, exp_apply_sparse, exp_apply_qrot, exp_idx_q_proj, exp_idx_q_norm, exp_hot_prep, exp_hot_state)
R2_CCT_CASES: Tuple[Tuple, ...] = (
    # --- Core sparse fused prep: mixed_prep (n in {1,2}) ---
    ("sparse_mixed_r1_env_unset",       None, None, 1, 1, 1, 4, 1, 0, 0, 0, 1, "mixed_prep",  1, 1, 1, 1, 1, 0),
    ("sparse_mixed_r2_env_1",           "1",  None, 1, 2, 1, 4, 1, 0, 0, 0, 1, "mixed_prep",  1, 1, 1, 1, 1, 0),
    ("sparse_mixed_r2_env_empty",       "",   None, 1, 2, 1, 4, 1, 0, 0, 0, 1, "mixed_prep",  1, 1, 1, 1, 1, 0),
    ("sparse_mixed_r2_graph_capture",   None, None, 1, 2, 1, 4, 1, 1, 0, 0, 1, "mixed_prep",  1, 1, 1, 1, 0, 1),
    # --- Core sparse fused prep: 5in1 (mixed_prep returns false, lin_pair fallback, or n in 3..8) ---
    ("sparse_5in1_r1_mixed_false",      None, None, 1, 1, 0, 4, 1, 0, 0, 0, 1, "5in1_single", 1, 1, 1, 1, 1, 0),
    ("sparse_5in1_r2_mixed_false",      None, None, 1, 2, 0, 4, 1, 0, 0, 0, 1, "5in1_window", 1, 1, 1, 1, 1, 0),
    ("sparse_5in1_r2_capture_mfalse",   None, None, 1, 2, 0, 4, 1, 1, 0, 0, 1, "5in1_window", 1, 1, 1, 1, 0, 1),
    ("sparse_5in1_r2_linpair_fallback", None, None, 1, 2, 0, 4, 1, 0, 0, 0, 0, "5in1_window", 1, 1, 1, 1, 1, 0),
    ("sparse_5in1_r3_window",           None, None, 1, 3, 1, 4, 1, 0, 0, 0, 1, "5in1_window", 1, 1, 1, 1, 1, 0),
    ("sparse_5in1_r8_capture",          "1",  None, 1, 8, 0, 4, 1, 1, 0, 0, 1, "5in1_window", 1, 1, 1, 1, 0, 1),
    # --- Env toggle disable ("0") & competing HERD_MUSA_QSA_5IN1=0 ---
    ("sparse_env0_fallback_r1",         "0",  None, 1, 1, 1, 4, 1, 0, 0, 0, 1, "fallback",    1, 0, 1, 1, 0, 0),
    ("sparse_env0_fallback_r4",         "0",  None, 1, 4, 0, 4, 1, 0, 0, 0, 1, "fallback",    1, 0, 1, 1, 0, 0),
    ("sparse_5in1_env0_disables_all",   "1",  "0",  1, 2, 1, 4, 1, 0, 0, 0, 1, "fallback",    1, 0, 1, 1, 0, 0),
    ("dense_env0_keeps_5in1_r2",        "0",  None, 0, 2, 0, 4, 1, 0, 0, 0, 1, "5in1_window", 0, 1, 0, 0, 1, 0),
    # --- Null idx_q_proj.p guard: must safely fall back, never enter fused sparse ---
    ("sparse_null_idxq_fallback_r1",    None, None, 1, 1, 1, 4, 0, 0, 0, 0, 1, "fallback",    1, 0, 1, 1, 0, 0),
    ("sparse_null_idxq_fallback_r3",    None, None, 1, 3, 0, 4, 0, 0, 0, 0, 1, "fallback",    1, 0, 1, 1, 0, 0),
    # --- Boundary / competing-feature fallbacks (n>8, hachi, M-RoPE axes) ---
    ("sparse_n9_fallback",              None, None, 1, 9, 1, 4, 1, 0, 0, 0, 1, "fallback",    1, 0, 1, 1, 0, 0),
    ("sparse_hachi_fallback",           None, None, 1, 2, 1, 4, 1, 0, 1, 0, 1, "fallback",    1, 0, 1, 1, 0, 0),
    ("sparse_axes_fallback",            None, None, 1, 2, 1, 4, 1, 0, 0, 1, 1, "fallback",    1, 0, 1, 1, 0, 0),
    # --- Dense fused paths must NOT waste idx_q_proj / head_norm_rope(idx_qraw_) ---
    ("dense_mixed_r2_no_waste",         None, None, 0, 2, 1, 4, 1, 0, 0, 0, 1, "mixed_prep",  0, 1, 0, 0, 1, 0),
    ("dense_5in1_r2_no_waste",          None, None, 0, 2, 0, 4, 1, 0, 0, 0, 1, "5in1_window", 0, 1, 0, 0, 1, 0),
)


def evaluate_r2_binary(exe_path: pathlib.Path, variant: str) -> List[str]:
    """Execute the compiled R2 C++ harness across every env value and verify all 18 CCT rows."""
    errs: List[str] = []
    # Group cases by (env_val, env_5in1) to spawn minimal processes
    by_env: Dict[Tuple[Optional[str], Optional[str]], List[Tuple]] = {}
    for row in R2_CCT_CASES:
        by_env.setdefault((row[1], row[2]), []).append(row)

    for (env_val, env_5in1), rows in by_env.items():
        env = dict(os.environ)
        if env_5in1 is None:
            env.pop("HERD_MUSA_QSA_5IN1", None)
        else:
            env["HERD_MUSA_QSA_5IN1"] = env_5in1
        if env_val is None:
            env.pop("HERD_MUSA_QSA_SPARSE_FUSED_PREP", None)
        else:
            env["HERD_MUSA_QSA_SPARSE_FUSED_PREP"] = env_val

        cmd = [str(exe_path), variant] + [r[0] for r in rows]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=15)
        if proc.returncode != 0:
            errs.append(f"R2_EXEC_CRASH({variant}, env={env_val!r}): rc={proc.returncode} stderr={proc.stderr.strip()}")
            continue

        by_name: Dict[str, Dict] = {}
        for ln in proc.stdout.splitlines():
            ln = ln.strip()
            if ln.startswith("{"):
                rec = json.loads(ln)
                by_name[rec["name"]] = rec

        for row in rows:
            (
                name, _, _e5, sparse, _n, _mret, _ib, has_iqp, _rec, _hachi, _axes, _lmr,
                exp_path, exp_sp, exp_qrot, exp_iqp, exp_iqn, exp_hp, exp_hs,
            ) = row
            got = by_name.get(name)
            if got is None:
                errs.append(f"R2_MISSING_TRACE({name}): no JSON record emitted")
                continue

            # Specific diagnostic tags (prioritized so mutants hit exact failure classes)
            if has_iqp == 0 and got["path"] != "fallback":
                errs.append(
                    f"R2_NULL_IDX_Q_PROJ_UNSAFE({name}): sparse with null idx_q_proj.p entered path={got['path']}"
                )
                continue
            if env_val == "0" and sparse == 1 and got["path"] != "fallback":
                errs.append(
                    f"R2_ENV_DISABLE_IGNORED({name}): HERD_MUSA_QSA_SPARSE_FUSED_PREP=0 still entered path={got['path']}"
                )
                continue
            if got["idx_qraw_uninit"]:
                errs.append(
                    f"R2_IDX_QRAW_UNINITIALIZED({name}): head_norm_rope(idx_qraw_) called before idx_q_proj wrote idx_qraw_"
                )
            if got["wrong_at"]:
                errs.append(
                    f"R2_IDX_Q_ROPE_WRONG_AT({name}): graph capture head_norm_rope(idx_qraw_) did not receive at + 1"
                )
            if got["hot_before_mixed"]:
                errs.append(
                    f"R2_HOT_TAIL_POLLUTED_BEFORE_MIXED({name}): hot_tail_set_state called before mixed_prep succeeded"
                )
            if sparse == 1 and got["apply_sparse"] != exp_sp:
                errs.append(
                    f"R2_Q4APPLY_SPARSE_FALSE({name}): q4apply received sparse={got['apply_sparse']} on sparse path={got['path']}"
                )
            if exp_qrot == 1 and got["path"] == exp_path and got["apply_qrot"] != 1:
                errs.append(
                    f"R2_Q4APPLY_DOUBLE_ROTATE({name}): fused path={got['path']} passed q_rotated={got['apply_qrot']} (must be 1!)"
                )
            if sparse == 1 and not got["apply_saw_idx_q"]:
                errs.append(
                    f"R2_IDX_Q_NOT_READY({name}): q4apply invoked on sparse path={got['path']} before head_norm_rope(idx_qraw_) completed"
                )
            if sparse == 0 and (got["idx_q_proj"] > 0 or got["idx_q_norm"] > 0):
                errs.append(
                    f"R2_DENSE_WASTED_IDX_Q({name}): dense path={got['path']} wasted idx_q_proj={got['idx_q_proj']} idx_q_norm={got['idx_q_norm']}"
                )
            if got["path"] != exp_path:
                tag = "R2_SPARSE_FUSED_NOT_ENABLED" if (sparse == 1 and exp_path != "fallback") else "R2_PATH_MISMATCH"
                errs.append(f"{tag}({name}): expected path={exp_path}, got path={got['path']}")
            if got["apply_calls"] != 1 or got["proj_out"] != 1:
                errs.append(
                    f"R2_CONTRACT_CALL_COUNT({name}): q4apply={got['apply_calls']} proj_out={got['proj_out']} (expected 1,1)"
                )
            if got["idx_q_norm"] != exp_iqn:
                errs.append(f"R2_IDX_Q_NORM_COUNT({name}): expected {exp_iqn}, got {got['idx_q_norm']}")
            if got["hot_prep"] != exp_hp or got["hot_state"] != exp_hs:
                errs.append(
                    f"R2_HOT_TAIL_COHERENCE({name}): expected (prep={exp_hp},state={exp_hs}), "
                    f"got (prep={got['hot_prep']},state={got['hot_state']})"
                )
            if has_iqp == 1 and got["idx_q_proj"] != exp_iqp:
                errs.append(f"R2_IDX_Q_PROJ_COUNT({name}): expected {exp_iqp}, got {got['idx_q_proj']}")
    return errs


# =============================================================================
# 4. Golden Reference Green Fixtures & 14 Adversarial Single-Fault Mutants (R3)
# =============================================================================


GOLDEN_R1_CPP = r"""
static constexpr int kRecord = 258;
static constexpr int kSkinnySplits = 256;
static constexpr int kMusaQsaFuseMaxSplits = 16;

static inline int ov_musa_qsa_split_step() {
    static const int step = []() -> int {
        const char* v = std::getenv("HERD_MUSA_QSA_SPLIT_STEP");
        if (!v || !*v) return 0;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || parsed <= 0) return 0;
        if (parsed < 64) return 64;
        if (parsed > 4096) return 4096;
        return int(parsed);
    }();
    return step;
}

static inline int ov_musa_qsa_calc_splits(int bound, int tokens, int kv_heads,
                                          int env_step, int max_splits) {
    (void)tokens;
    (void)kv_heads;
    if (max_splits <= 1) return 1;
    if (env_step > 0) {
        return std::max(1, std::min(max_splits, (bound - 1) / env_step + 1));
    }
    if (bound <= 64) return 1;
    if (bound <= 2048) {
        return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));
    }
    return std::max(std::min(max_splits, 32), std::min(max_splits, (bound - 1) / 128 + 1));
}

static inline int saw_splits(int room, int capacity) {
    const int requested = (room - 1) / 64 + 1;
    const int capped = requested < kSkinnySplits ? requested : kSkinnySplits;
    return capped < capacity ? capped : capacity;
}

static void ov_launch_saw4_selected_hot_tail_musa(
    const float* query, const int8_t* k_codes, const uint16_t* k_scales,
    const uint8_t* v_blocks, const uint16_t* v_scales,
    const uint16_t* hot_k, const uint16_t* hot_v,
    const int32_t* ids, const int32_t* counts, int capacity,
    int64_t total_pos, int total_rows, const long long* at,
    float* output, int heads, int kv_heads, int tokens, float scale,
    float* score, size_t score_floats, void* stream) {
    if (!hot_k || !hot_v) {
        attend_selected_turbo3(query, k_codes, k_scales, v_blocks, v_scales, KvCodec::kSaw4K4V,
                               ids, counts, capacity, output, heads, kv_heads, tokens, scale,
                               score, score_floats, stream);
        return;
    }
    if (heads <= 0 || kv_heads <= 0 || heads != kv_heads * 8 ||
        capacity <= 0 || tokens <= 0 || score_floats < size_t(heads) * kRecord)
        throw std::invalid_argument("SAW4 hot-tail selected attention: invalid shape or insufficient scratch");
    const auto st = reinterpret_cast<hipStream_t>(stream);
    const int splits = std::max(1, int(std::min<size_t>(saw_splits(capacity, kSkinnySplits),
                                                        score_floats / heads / kRecord)));
    const int stride = splits * kRecord;
    const int chunk = std::max(1, int(std::min<size_t>(tokens, score_floats / heads / stride)));
    const bool use_cold16 = ov_musa_qsa_selected_cold16_enabled();
    const bool use_dp4a = ov_musa_qsa_cold_dp4a_enabled();
    for (int first = 0; first < tokens; first += chunk) {
        const int n = std::min(chunk, tokens - first);
        if (use_cold16) {
            if (use_dp4a) {
                ov_saw_selected_hot_launch<true, true>(dim3(kv_heads, splits, n), 128, 0, st,
                    query, reinterpret_cast<const uint8_t*>(k_codes), k_scales, v_blocks, v_scales,
                    hot_k, hot_v, ids, counts, capacity, total_pos, total_rows, at,
                    score, heads, kv_heads, first, splits, stride, scale);
            } else {
                ov_saw_selected_hot_launch<false, true>(dim3(kv_heads, splits, n), 128, 0, st,
                    query, reinterpret_cast<const uint8_t*>(k_codes), k_scales, v_blocks, v_scales,
                    hot_k, hot_v, ids, counts, capacity, total_pos, total_rows, at,
                    score, heads, kv_heads, first, splits, stride, scale);
            }
        } else {
            ov_saw_selected_hot_launch<false, false>(dim3(kv_heads, splits, n), 128, 0, st,
                query, reinterpret_cast<const uint8_t*>(k_codes), k_scales, v_blocks, v_scales,
                hot_k, hot_v, ids, counts, capacity, total_pos, total_rows, at,
                score, heads, kv_heads, first, splits, stride, scale);
        }
        if (splits >= 32)
            ov_saw_selected_merge_launch<4, 2>(dim3(heads, n), 128, 0, st, score, output, heads, stride, first, splits);
        else
            ov_saw_selected_merge_launch<1>(dim3(heads, n), 128, 0, st, score, output, heads, stride, first, splits);
    }
    ov_check("attend_saw4_selected_hot_tail_musa");
}
"""


GOLDEN_R2_CPP = r"""
void (*original_q4attn)(Qwen4*, Qwen4::Block&, int, int64_t, int) = nullptr;
void q4attn(Qwen4* e, Qwen4::Block& b, int il, int64_t pos, int n) {
    if (!q4compressed(e)) return original_q4attn(e, b, il, pos, n);
    if (e->rows_of_) return q4rows(e, b, il, n);
    int64_t first;
    const auto* axes = e->turns(pos, n, &first);
    const auto* at = e->recording_ ? e->at_ : nullptr;
    const int room = at ? e->room(n) : 0;
    const bool sparse = b.idx_block > 0 && (at ? room : pos + n) > e->qsa_dense_limit(b.idx_block);
#if defined(__MUSA_BUILD__)
    static const bool qsa_5in1_single_on = [] {
        const char* v = std::getenv("HERD_MUSA_QSA_5IN1");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    static const bool sparse_fused_prep_on = [] {
        const char* v = std::getenv("HERD_MUSA_QSA_SPARSE_FUSED_PREP");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    const bool allow_sparse_fused = sparse_fused_prep_on && b.idx_block > 0 && b.idx_q_proj.p != nullptr;
    bool hot_tail_prepared = false;
    if (qsa_5in1_single_on && saw() && !axes && (!sparse || allow_sparse_fused) && (n == 1 || n == 2) &&
        e->head_dim_ == 256 && q4_prep5in1_heads_ok(e->n_head_, e->n_kv_) && e->xn_ &&
        (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31))) {
        bool hachi_may_run = false;
        if (providers[1] && bh::images(*e, e->bound()).empty()) {
            const auto& hcfg = bh::q4_hachi_cfg();
            if (hcfg.enabled && pos + n - 1 >= hcfg.min_seal_keys) {
                if (!e->recording_ || e->direct_) {
                    hachi_may_run = true;
                } else if (auto it = bh::states().find(e); it != bh::states().end()) {
                    const auto info = visit(e, Model::qwen4, e->bound(), il, 0, il);
                    if (auto sit = it->second.slots.find(bh::slot_key(info));
                        sit != it->second.slots.end() && sit->second.qwen_bank.sealed) {
                        hachi_may_run = true;
                    }
                }
            }
        }
        using QsaFusedPrepFn = bool (*)(
            const void*, float, int, int,
            const void*, float, int, int,
            const void*, float, int, int,
            const void*, float, int, int,
            const float*, float*, float*,
            const float*, const float*,
            void*, uint16_t*, void*, uint16_t*,
            const float*, float*, float*,
            int, int, float,
            long long, long long, int, float,
            const long long*, uint16_t*, uint16_t*,
            void*) noexcept;
        static const QsaFusedPrepFn fused_qsa_prep_fn = []() noexcept -> QsaFusedPrepFn {
            const QsaFusedPrepFn weak_fn = &herd_imma_qsa_mixed_prep_rN;
            if (weak_fn) return weak_fn;
            return reinterpret_cast<QsaFusedPrepFn>(dlsym(RTLD_DEFAULT, "herd_imma_qsa_mixed_prep_rN"));
        }();
        if (!hachi_may_run && fused_qsa_prep_fn && b.wq.p && b.wk.p && b.wv.p &&
            (b.idx_block <= 0 || b.idx_k_proj.p)) {
            const Cache c = q4cache(e, b, e->bound());
            uint16_t *hot_k = nullptr, *hot_v = nullptr;
            q4_hot_tail_ptrs(e, il, e->bound(), hot_k, hot_v);
            if (hot_k && hot_v && !e->recording_) {
                q4_hot_tail_prepare_single_seq(e, e->bound(), pos);
                hot_tail_prepared = true;
            }
            if (fused_qsa_prep_fn(
                    b.wq.p, b.wq.scale, b.wq.n_in, b.wq.n_out,
                    b.wk.p, b.wk.scale, b.wk.n_in, b.wk.n_out,
                    b.wv.p, b.wv.scale, b.wv.n_in, b.wv.n_out,
                    b.idx_block > 0 ? b.idx_k_proj.p : nullptr,
                    b.idx_block > 0 ? b.idx_k_proj.scale : 1.0f,
                    b.idx_block > 0 ? b.idx_k_proj.n_in : 0,
                    b.idx_block > 0 ? b.idx_k_proj.n_out : 0,
                    e->xn_, e->qg_, e->q_,
                    fp(b.q_norm), fp(b.k_norm),
                    c.k, c.ks, c.v, c.vs,
                    b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
                    b.idx_block > 0 ? b.idx_raw_ring : nullptr,
                    b.idx_block > 0 ? b.idx_pool : nullptr,
                    b.idx_block, e->n_rot_, e->theta_scale_,
                    pos, first, n, e->rms_eps_, at, hot_k, hot_v, e->st_)) {
                if (hot_k && hot_v && e->recording_) {
                    q4_hot_tail_set_state(e, e->bound(), kHotTailHotAhead);
                }
                if (sparse) {
                    e->lin(b.idx_q_proj, e->xn_, e->idx_qraw_, n, e->xq_);
                    head_norm_rope(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,
                                   e->idx_heads_, e->n_rot_, e->theta_scale_, first, n, e->rms_eps_, e->st_,
                                   nullptr, axes, e->sections_, at ? at + 1 : nullptr);
                }
                q4apply(e, b, c, e->bound(), il, 0, pos, n, at, room, b.idx_pool, sparse, false, true,
                        hot_k, hot_v);
                q4project_out(e, b, n);
                return;
            }
        }
    }
#endif
    bool projected = false;
    if (b.idx_block > 0) {
        if (sparse) {
            const Dev* w[]{&b.wq, &b.wk, &b.wv, &b.idx_q_proj, &b.idx_k_proj};
            float* y[]{e->qg_, e->kraw_, e->v_, e->idx_qraw_, e->idx_kraw_};
            projected = e->lin_mixed(w, y, 5, n);
        } else {
            const Dev* w4[]{&b.wq, &b.wk, &b.wv, &b.idx_k_proj};
            float* y4[]{e->qg_, e->kraw_, e->v_, e->idx_kraw_};
            projected = e->lin_mixed(w4, y4, 4, n);
        }
        if (!projected) {
            if (sparse) e->lin_pair(b.idx_q_proj, b.idx_k_proj, e->xn_, e->idx_qraw_, e->idx_kraw_, n, e->xq_);
            else e->lin(b.idx_k_proj, e->xn_, e->idx_kraw_, n, e->xq_);
        }
    }
    if (!projected) {
        const Dev* w[]{&b.wq, &b.wk, &b.wv};
        float* y[]{e->qg_, e->kraw_, e->v_};
        projected = e->lin_mixed(w, y, 3, n);
        if (!projected) {
            e->lin(b.wq, e->xn_, e->qg_, n, e->xq_);
            const Dev* wkv[]{&b.wk, &b.wv};
            float* ykv[]{e->kraw_, e->v_};
            if (!e->lin_mixed(wkv, ykv, 2, n)) e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
            projected = true;
        }
    }
#if defined(__MUSA_BUILD__)
    if (qsa_5in1_single_on && saw() && !axes && (!sparse || allow_sparse_fused) && n >= 1 && n <= 8 &&
        e->head_dim_ == 256 && q4_prep5in1_heads_ok(e->n_head_, e->n_kv_) &&
        (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31))) {
        bool hachi_may_run = false;
        if (providers[1] && bh::images(*e, e->bound()).empty()) {
            const auto& hcfg = bh::q4_hachi_cfg();
            if (hcfg.enabled && pos + n - 1 >= hcfg.min_seal_keys) {
                if (!e->recording_ || e->direct_) {
                    hachi_may_run = true;
                } else if (auto it = bh::states().find(e); it != bh::states().end()) {
                    const auto info = visit(e, Model::qwen4, e->bound(), il, 0, il);
                    if (auto sit = it->second.slots.find(bh::slot_key(info));
                        sit != it->second.slots.end() && sit->second.qwen_bank.sealed) {
                        hachi_may_run = true;
                    }
                }
            }
        }
        if (!hachi_may_run) {
            const Cache c = q4cache(e, b, e->bound());
            uint16_t *hot_k = nullptr, *hot_v = nullptr;
            q4_hot_tail_ptrs(e, il, e->bound(), hot_k, hot_v);
            if (hot_k && hot_v && !hot_tail_prepared) {
                if (!e->recording_) {
                    q4_hot_tail_prepare_single_seq(e, e->bound(), pos);
                } else {
                    q4_hot_tail_set_state(e, e->bound(), kHotTailHotAhead);
                }
            }
            if (n == 1) {
                herd::saw4::q4_prep_5in1_musa(
                    e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                    c.k, c.ks, c.v, c.vs,
                    b.idx_block > 0 ? e->idx_kraw_ : nullptr,
                    b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
                    b.idx_block > 0 ? b.idx_raw_ring : nullptr,
                    b.idx_block > 0 ? b.idx_pool : nullptr,
                    b.idx_block, e->n_rot_, e->theta_scale_, pos, first, e->rms_eps_, at, e->st_,
                    hot_k, hot_v, e->n_head_, e->n_kv_);
            } else {
                herd::saw4::q4_prep_5in1_window_musa(
                    e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                    c.k, c.ks, c.v, c.vs,
                    b.idx_block > 0 ? e->idx_kraw_ : nullptr,
                    b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
                    b.idx_block > 0 ? b.idx_raw_ring : nullptr,
                    b.idx_block > 0 ? b.idx_pool : nullptr,
                    b.idx_block, e->n_rot_, e->theta_scale_, pos, first, n, e->rms_eps_, at, e->st_,
                    hot_k, hot_v, e->n_head_, e->n_kv_);
            }
            if (sparse) {
                head_norm_rope(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,
                               e->idx_heads_, e->n_rot_, e->theta_scale_, first, n, e->rms_eps_, e->st_,
                               nullptr, axes, e->sections_, at ? at + 1 : nullptr);
            }
            q4apply(e, b, c, e->bound(), il, 0, pos, n, at, room, b.idx_pool, sparse, false, true,
                    hot_k, hot_v);
            q4project_out(e, b, n);
            return;
        }
    }
#endif
    if (b.idx_block > 0) {
        e->idx_store_pool(b, pos, n);
        if (sparse)
            head_norm_rope(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_, e->idx_heads_,
                           e->n_rot_, e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes,
                           e->sections_, at ? at + 1 : nullptr);
    }
    head_norm_rope(e->qg_, 2 * e->head_dim_, fp(b.q_norm), e->q_, e->head_dim_, e->n_head_, e->n_rot_,
                   e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
    q4store(e, b, pos, n, projected);
    q4apply(e, b, q4cache(e, b, e->bound()), e->bound(), il, 0, pos, n, at, room, b.idx_pool, sparse, false);
    q4project_out(e, b, n);
}
"""


def _replace_once(src: str, old: str, new: str) -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise AssertionError(f"Expected 1 occurrence of snippet, found {cnt}: {old[:80]!r}")
    return src.replace(old, new, 1)


def build_r1_mutants() -> List[Tuple[str, str, str]]:
    """Return [(mutant_id, expected_err_tag, cpp_body)] for R1."""
    return [
        (
            "M01_R1_CAP16_PLATEAU",
            "R1_STEP64_2048_FAIL",
            _replace_once(
                GOLDEN_R1_CPP,
                "    if (bound <= 2048) {\n        return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));\n    }",
                "    if (bound <= 1024) {\n        return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));\n    }\n"
                "    if (bound <= 2048) {\n        return std::min(max_splits, kMusaQsaFuseMaxSplits);\n    }",
            ),
        ),
        (
            "M02_R1_CLIFF_DROP_AT_2049",
            "R1_LONG_NON_MONOTONE",
            _replace_once(
                GOLDEN_R1_CPP,
                "return std::max(std::min(max_splits, 32), std::min(max_splits, (bound - 1) / 128 + 1));",
                "return std::max(1, std::min(max_splits, (bound - 1) / 128 + 1));",
            ),
        ),
        (
            "M03_R1_TOKENS_BREAKS_PARITY",
            "R1_MTP_PARITY_BROKEN",
            _replace_once(
                GOLDEN_R1_CPP,
                "    if (bound <= 2048) {\n        return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));\n    }",
                "    if (bound <= 2048) {\n"
                "        const int step = (tokens >= 2) ? 128 : 64;\n"
                "        return std::max(1, std::min(max_splits, (bound - 1) / step + 1));\n    }",
            ),
        ),
        (
            "M04_R1_NO_MAX_SPLITS_CLAMP",
            "R1_MAX_SPLITS_OVERFLOW",
            _replace_once(
                GOLDEN_R1_CPP,
                "return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));",
                "return std::max(1, (bound - 1) / 64 + 1);",
            ),
        ),
        (
            "M05_R1_ENV_STEP_IGNORED",
            "R1_ENV_OVERRIDE_FAIL",
            _replace_once(
                GOLDEN_R1_CPP,
                "    if (env_step > 0) {\n        return std::max(1, std::min(max_splits, (bound - 1) / env_step + 1));\n    }",
                "    (void)env_step;",
            ),
        ),
        (
            "M06_R1_SHORT_OR_MAX1_BROKEN",
            "R1_SHORT_OR_MAX1_FAIL",
            _replace_once(
                GOLDEN_R1_CPP,
                "    if (max_splits <= 1) return 1;",
                "    if (max_splits < 0) return 1;",
            ),
        ),
    ]


def build_r2_mutants() -> List[Tuple[str, str, str]]:
    """Return [(mutant_id, expected_err_tag, cpp_body)] for R2."""
    return [
        (
            "M07_R2_HARDCODE_SPARSE_FALSE_MIXED",
            "R2_Q4APPLY_SPARSE_FALSE",
            _replace_once(
                GOLDEN_R2_CPP,
                "                q4apply(e, b, c, e->bound(), il, 0, pos, n, at, room, b.idx_pool, sparse, false, true,\n"
                "                        hot_k, hot_v);",
                "                q4apply(e, b, c, e->bound(), il, 0, pos, n, at, room, b.idx_pool, false, false, true,\n"
                "                        hot_k, hot_v);",
            ),
        ),
        (
            "M08_R2_HARDCODE_SPARSE_FALSE_5IN1",
            "R2_Q4APPLY_SPARSE_FALSE",
            _replace_once(
                GOLDEN_R2_CPP,
                "            q4apply(e, b, c, e->bound(), il, 0, pos, n, at, room, b.idx_pool, sparse, false, true,\n"
                "                    hot_k, hot_v);",
                "            q4apply(e, b, c, e->bound(), il, 0, pos, n, at, room, b.idx_pool, false, false, true,\n"
                "                    hot_k, hot_v);",
            ),
        ),
        (
            "M09_R2_Q_ROTATED_FALSE_DOUBLE_ROT",
            "R2_Q4APPLY_DOUBLE_ROTATE",
            _replace_once(
                GOLDEN_R2_CPP,
                "            q4apply(e, b, c, e->bound(), il, 0, pos, n, at, room, b.idx_pool, sparse, false, true,\n"
                "                    hot_k, hot_v);",
                "            q4apply(e, b, c, e->bound(), il, 0, pos, n, at, room, b.idx_pool, sparse, false, false,\n"
                "                    hot_k, hot_v);",
            ),
        ),
        (
            "M10_R2_MIXED_MISSING_IDX_Q_PROJ",
            "R2_IDX_QRAW_UNINITIALIZED",
            _replace_once(
                GOLDEN_R2_CPP,
                "                    e->lin(b.idx_q_proj, e->xn_, e->idx_qraw_, n, e->xq_);\n",
                "",
            ),
        ),
        (
            "M11_R2_MISSING_HEAD_NORM_ROPE_IDXQ",
            "R2_IDX_Q_NOT_READY",
            _replace_once(
                GOLDEN_R2_CPP,
                "            if (sparse) {\n"
                "                head_norm_rope(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,\n"
                "                               e->idx_heads_, e->n_rot_, e->theta_scale_, first, n, e->rms_eps_, e->st_,\n"
                "                               nullptr, axes, e->sections_, at ? at + 1 : nullptr);\n"
                "            }",
                "",
            ),
        ),
        (
            "M12_R2_ENV_TOGGLE_IGNORED",
            "R2_ENV_DISABLE_IGNORED",
            _replace_once(
                GOLDEN_R2_CPP,
                "    static const bool sparse_fused_prep_on = [] {\n"
                "        const char* v = std::getenv(\"HERD_MUSA_QSA_SPARSE_FUSED_PREP\");\n"
                "        return !(v && v[0] == '0' && v[1] == '\\0');\n"
                "    }();",
                "    static const bool sparse_fused_prep_on = true;",
            ),
        ),
        (
            "M13_R2_MISSING_IDX_Q_PROJ_NULL_GUARD",
            "R2_NULL_IDX_Q_PROJ_UNSAFE",
            _replace_once(
                GOLDEN_R2_CPP,
                "const bool allow_sparse_fused = sparse_fused_prep_on && b.idx_block > 0 && b.idx_q_proj.p != nullptr;",
                "const bool allow_sparse_fused = sparse_fused_prep_on && b.idx_block > 0;",
            ),
        ),
        (
            "M14_R2_DENSE_WASTES_IDX_Q_PROJ",
            "R2_DENSE_WASTED_IDX_Q",
            _replace_once(
                GOLDEN_R2_CPP,
                "                if (sparse) {\n"
                "                    e->lin(b.idx_q_proj, e->xn_, e->idx_qraw_, n, e->xq_);\n"
                "                    head_norm_rope(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,\n"
                "                                   e->idx_heads_, e->n_rot_, e->theta_scale_, first, n, e->rms_eps_, e->st_,\n"
                "                                   nullptr, axes, e->sections_, at ? at + 1 : nullptr);\n"
                "                }",
                "                e->lin(b.idx_q_proj, e->xn_, e->idx_qraw_, n, e->xq_);\n"
                "                if (sparse) {\n"
                "                    head_norm_rope(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,\n"
                "                                   e->idx_heads_, e->n_rot_, e->theta_scale_, first, n, e->rms_eps_, e->st_,\n"
                "                                   nullptr, axes, e->sections_, at ? at + 1 : nullptr);\n"
                "                }",
            ),
        ),
        (
            "M15_R2_WRONG_AT_IN_GRAPH_CAPTURE",
            "R2_IDX_Q_ROPE_WRONG_AT",
            _replace_once(
                GOLDEN_R2_CPP,
                "                if (sparse) {\n"
                "                    e->lin(b.idx_q_proj, e->xn_, e->idx_qraw_, n, e->xq_);\n"
                "                    head_norm_rope(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,\n"
                "                                   e->idx_heads_, e->n_rot_, e->theta_scale_, first, n, e->rms_eps_, e->st_,\n"
                "                                   nullptr, axes, e->sections_, at ? at + 1 : nullptr);\n"
                "                }",
                "                if (sparse) {\n"
                "                    e->lin(b.idx_q_proj, e->xn_, e->idx_qraw_, n, e->xq_);\n"
                "                    head_norm_rope(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,\n"
                "                                   e->idx_heads_, e->n_rot_, e->theta_scale_, first, n, e->rms_eps_, e->st_,\n"
                "                                   nullptr, axes, e->sections_, nullptr);\n"
                "                }",
            ),
        ),
        (
            "M16_R2_HEAD_NORM_AFTER_Q4APPLY",
            "R2_IDX_Q_NOT_READY",
            _replace_once(
                GOLDEN_R2_CPP,
                "            if (sparse) {\n"
                "                head_norm_rope(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,\n"
                "                               e->idx_heads_, e->n_rot_, e->theta_scale_, first, n, e->rms_eps_, e->st_,\n"
                "                               nullptr, axes, e->sections_, at ? at + 1 : nullptr);\n"
                "            }\n"
                "            q4apply(e, b, c, e->bound(), il, 0, pos, n, at, room, b.idx_pool, sparse, false, true,\n"
                "                    hot_k, hot_v);",
                "            q4apply(e, b, c, e->bound(), il, 0, pos, n, at, room, b.idx_pool, sparse, false, true,\n"
                "                    hot_k, hot_v);\n"
                "            if (sparse) {\n"
                "                head_norm_rope(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,\n"
                "                               e->idx_heads_, e->n_rot_, e->theta_scale_, first, n, e->rms_eps_, e->st_,\n"
                "                               nullptr, axes, e->sections_, at ? at + 1 : nullptr);\n"
                "            }",
            ),
        ),
    ]


def build_pre_cdm13c_baselines() -> Tuple[str, str]:
    """Exact pre-CDM-13C baseline snippets to prove the suite is strictly RED before Wave CDM-13C."""
    pre_r1 = _replace_once(
        GOLDEN_R1_CPP,
        "    if (bound <= 2048) {\n"
        "        return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));\n"
        "    }\n"
        "    return std::max(std::min(max_splits, 32), std::min(max_splits, (bound - 1) / 128 + 1));",
        "    if (bound <= 1024) {\n"
        "        return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));\n"
        "    }\n"
        "    if (bound <= 2048) {\n"
        "        return std::min(max_splits, kMusaQsaFuseMaxSplits);\n"
        "    }\n"
        "    return std::max(1, std::min(max_splits, (bound - 1) / 128 + 1));",
    )
    pre_r2 = GOLDEN_R2_CPP.replace("(!sparse || allow_sparse_fused)", "!sparse")
    return pre_r1, pre_r2


# =============================================================================
# 5. Binary Builders (Compile Once per Class via g++ -O2 -std=c++17)
# =============================================================================


def compile_cpp(work: pathlib.Path, stem: str, source: str) -> pathlib.Path:
    cpp_path = work / f"{stem}.cpp"
    exe_path = work / stem
    cpp_path.write_text(source, encoding="utf-8")
    res = subprocess.run(
        ["g++", "-std=c++17", "-O2", "-Wall", "-Wno-unused-function", "-Wno-unused-variable", "-Wno-address",
         str(cpp_path), "-o", str(exe_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if res.returncode != 0:
        raise AssertionError(f"g++ compilation failed for {stem}:\n{res.stderr}\n--- source head ---\n{source[:1200]}")
    return exe_path


def build_r1_live_cpp(hip_src: str) -> str:
    clean = strip_cpp_comments_preserve_strings(hip_src)
    consts = extract_hip_constants(clean)
    fn_step = extract_function_text(clean, "ov_musa_qsa_split_step")
    fn_calc = extract_function_text(clean, "ov_musa_qsa_calc_splits")
    fn_saw = extract_function_text(clean, "saw_splits")
    fn_sel = rewrite_hip_launches(extract_function_text(clean, "ov_launch_saw4_selected_hot_tail_musa"))
    return "\n".join([
        R1_HARNESS_PRELUDE,
        "namespace live {",
        consts,
        fn_step,
        fn_calc,
        fn_saw,
        fn_sel,
        "}  // namespace live",
        R1_HARNESS_RUNNER,
        r"""
int main(int argc, char** argv) {
    if (argc < 2) return 2;
    return run_r1_suite(argv[1], live::ov_musa_qsa_calc_splits, live::ov_musa_qsa_split_step,
                        live::ov_launch_saw4_selected_hot_tail_musa, live::saw_splits);
}
""",
    ])


def build_r2_cpp_multi(variants: Sequence[Tuple[str, str]]) -> str:
    """Build a single C++ binary hosting multiple `q4attn` variants in isolated namespaces."""
    parts = [R2_HARNESS_PRELUDE]
    for ns, body in variants:
        parts.append(f"namespace v_{ns} {{\n{body}\n}}  // namespace v_{ns}\n")
    parts.append(R2_HARNESS_RUNNER)

    # Emit scenario table
    sc_lines = ["static const Q4Scenario kScenarios[] = {"]
    for row in R2_CCT_CASES:
        name, _, _e5, sp, n, mret, ib, hiqp, rec, hachi, axes, lmr = row[:12]
        sc_lines.append(f'    {{"{name}", {sp}, {n}, {mret}, {ib}, {hiqp}, {rec}, {hachi}, {axes}, {lmr}}},')
    sc_lines.append("};")
    parts.append("\n".join(sc_lines))

    # Emit main dispatcher
    dispatch = [
        "int main(int argc, char** argv) {",
        "    if (argc < 3) return 2;",
        "    const std::string variant = argv[1];",
        "    for (int i = 2; i < argc; ++i) {",
        "        const Q4Scenario* found = nullptr;",
        "        for (const auto& s : kScenarios) {",
        "            if (std::strcmp(s.name, argv[i]) == 0) { found = &s; break; }",
        "        }",
        "        if (!found) return 3;",
    ]
    for idx, (ns, _) in enumerate(variants):
        kw = "if" if idx == 0 else "else if"
        dispatch.append(f'        {kw} (variant == "{ns}") run_r2_scenario(*found, v_{ns}::q4attn);')
    dispatch.extend([
        "        else return 4;",
        "    }",
        "    return 0;",
        "}",
    ])
    parts.append("\n".join(dispatch))
    return "\n".join(parts)


def build_r1_mutants_cpp() -> Tuple[str, List[Tuple[str, str]]]:
    mutants = build_r1_mutants()
    pre_r1, _ = build_pre_cdm13c_baselines()
    parts = [R1_HARNESS_PRELUDE]
    parts.append(f"namespace v_golden {{\n{GOLDEN_R1_CPP}\n}}")
    parts.append(f"namespace v_pre_baseline {{\n{pre_r1}\n}}")
    for mid, _, body in mutants:
        parts.append(f"namespace v_{mid} {{\n{body}\n}}")
    parts.append(R1_HARNESS_RUNNER)
    dispatch = [
        "int main(int argc, char** argv) {",
        "    if (argc < 3) return 2;",
        "    const std::string variant = argv[1];",
        "    const char* mode = argv[2];",
        '    if (variant == "golden") return run_r1_suite(mode, v_golden::ov_musa_qsa_calc_splits, v_golden::ov_musa_qsa_split_step, v_golden::ov_launch_saw4_selected_hot_tail_musa, v_golden::saw_splits);',
        '    if (variant == "pre_baseline") return run_r1_suite(mode, v_pre_baseline::ov_musa_qsa_calc_splits, v_pre_baseline::ov_musa_qsa_split_step, v_pre_baseline::ov_launch_saw4_selected_hot_tail_musa, v_pre_baseline::saw_splits);',
    ]
    for mid, _, _ in mutants:
        dispatch.append(
            f'    if (variant == "{mid}") return run_r1_suite(mode, v_{mid}::ov_musa_qsa_calc_splits, v_{mid}::ov_musa_qsa_split_step, v_{mid}::ov_launch_saw4_selected_hot_tail_musa, v_{mid}::saw_splits);'
        )
    dispatch.append("    return 4;\n}")
    parts.append("\n".join(dispatch))
    return "\n".join(parts), [(mid, tag) for mid, tag, _ in mutants]


# =============================================================================
# 6. Unit Test Suite
# =============================================================================


class WaveCdm13cQsaLongctxTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="cdm13c_qsa_")
        cls.addClassCleanup(cls._tmp.cleanup)
        work = pathlib.Path(cls._tmp.name)

        hip_src = SRC_ATTN_HIP.read_text(encoding="utf-8")
        seams_src = SRC_SEAMS_CUDA.read_text(encoding="utf-8")
        clean_seams = strip_cpp_comments_preserve_strings(seams_src)

        # Build live R1 binary
        cls.r1_live_exe = compile_cpp(work, "r1_live", build_r1_live_cpp(hip_src))

        # Build live R2 binary (extracting q4attn + any HERD_MUSA_QSA_SPARSE_FUSED_PREP helper before it)
        r2_helpers = extract_env_helper_functions_before(clean_seams, "q4attn", "HERD_MUSA_QSA_SPARSE_FUSED_PREP")
        r2_q4attn = extract_function_text(clean_seams, "q4attn")
        r2_live_body = (
            "void (*original_q4attn)(Qwen4*, Qwen4::Block&, int, int64_t, int) = nullptr;\n"
            + "\n".join(r2_helpers)
            + "\n"
            + r2_q4attn
        )
        cls.r2_live_exe = compile_cpp(work, "r2_live", build_r2_cpp_multi([("live", r2_live_body)]))

        # Build mutant binaries (golden + 6 R1 mutants, golden + 8 R2 mutants)
        r1_mut_cpp, cls.r1_mutants = build_r1_mutants_cpp()
        cls.r1_mut_exe = compile_cpp(work, "r1_mutants", r1_mut_cpp)

        _, pre_r2 = build_pre_cdm13c_baselines()
        r2_muts = build_r2_mutants()
        cls.r2_mutants = [(mid, tag) for mid, tag, _ in r2_muts]
        cls.r2_mut_exe = compile_cpp(
            work,
            "r2_mutants",
            build_r2_cpp_multi(
                [("golden", GOLDEN_R2_CPP), ("pre_baseline", pre_r2)] + [(mid, body) for mid, _, body in r2_muts]
            ),
        )

    # ------------------------------------------------------------------
    # R1: attention_overhaul.hip live contract tests
    # ------------------------------------------------------------------
    def test_r1_live_calc_splits_longctx_and_mtp_parity(self) -> None:
        proc = subprocess.run([str(self.r1_live_exe), "calc_splits"], capture_output=True, text=True, timeout=15)
        self.assertEqual(
            proc.returncode,
            0,
            f"Live attention_overhaul.hip::ov_musa_qsa_calc_splits violates Wave CDM-13C R1:\n{proc.stdout}{proc.stderr}",
        )

    def test_r1_live_split_step_env_parsing(self) -> None:
        table = [
            (None, 0),
            ("", 0),
            ("0", 0),
            ("-64", 0),
            ("bad", 0),
            ("32", 64),
            ("64", 64),
            ("128", 128),
            ("2048", 2048),
            ("9999", 4096),
        ]
        for raw, expected in table:
            with self.subTest(env=raw):
                env = dict(os.environ)
                if raw is None:
                    env.pop("HERD_MUSA_QSA_SPLIT_STEP", None)
                else:
                    env["HERD_MUSA_QSA_SPLIT_STEP"] = raw
                proc = subprocess.run(
                    [str(self.r1_live_exe), "split_step"], env=env, capture_output=True, text=True, timeout=10
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(int(proc.stdout.strip()), expected)

    def test_r1_live_selected_hot_tail_bounds_and_merge_dispatch(self) -> None:
        proc = subprocess.run(
            [str(self.r1_live_exe), "selected_hot_tail"], capture_output=True, text=True, timeout=15
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Live ov_launch_saw4_selected_hot_tail_musa bounds/dispatch failed:\n{proc.stdout}{proc.stderr}",
        )

    # ------------------------------------------------------------------
    # R2: seams_cuda.cpp::q4attn sparse fused prep live contract test
    # ------------------------------------------------------------------
    def test_r2_live_q4attn_sparse_fused_prep_cct(self) -> None:
        seams_src = SRC_SEAMS_CUDA.read_text(encoding="utf-8")
        errs = evaluate_r2_binary(self.r2_live_exe, "live")
        if "HERD_MUSA_QSA_SPARSE_FUSED_PREP" not in strip_cpp_comments_preserve_strings(seams_src):
            errs.insert(0, "R2_ENV_SYMBOL_MISSING: seams_cuda.cpp missing HERD_MUSA_QSA_SPARSE_FUSED_PREP toggle")
        self.assertEqual(
            errs,
            [],
            "Live seams_cuda.cpp::q4attn violates Wave CDM-13C R2:\n  " + "\n  ".join(errs),
        )

    # ------------------------------------------------------------------
    # R3: Golden Reference PASS + 14 Adversarial Single-Fault Mutants
    # ------------------------------------------------------------------
    def test_r3_golden_reference_passes_zero_false_positives(self) -> None:
        for mode in ("calc_splits", "selected_hot_tail"):
            with self.subTest(r1_mode=mode):
                proc = subprocess.run(
                    [str(self.r1_mut_exe), "golden", mode], capture_output=True, text=True, timeout=15
                )
                self.assertEqual(proc.returncode, 0, f"Golden R1 {mode} failed:\n{proc.stdout}{proc.stderr}")

        r2_errs = evaluate_r2_binary(self.r2_mut_exe, "golden")
        self.assertEqual(r2_errs, [], "Golden R2 failed:\n  " + "\n  ".join(r2_errs))

    def test_r3_pre_cdm13c_baseline_is_strictly_red(self) -> None:
        proc = subprocess.run(
            [str(self.r1_mut_exe), "pre_baseline", "calc_splits"], capture_output=True, text=True, timeout=15
        )
        self.assertNotEqual(proc.returncode, 0, "Pre-CDM-13C R1 baseline must be RED!")
        self.assertIn("R1_STEP64_2048_FAIL", proc.stdout)

        r2_errs = evaluate_r2_binary(self.r2_mut_exe, "pre_baseline")
        self.assertTrue(r2_errs, "Pre-CDM-13C R2 baseline must be RED!")
        self.assertTrue(
            any("R2_SPARSE_FUSED_NOT_ENABLED" in e for e in r2_errs),
            "Pre-CDM-13C R2 baseline failed with unexpected errors:\n" + "\n".join(r2_errs),
        )

    def test_r3_all_16_adversarial_mutants_killed(self) -> None:
        # 6 R1 mutants
        for mid, expected_tag in self.r1_mutants:
            with self.subTest(mutant=mid):
                proc = subprocess.run(
                    [str(self.r1_mut_exe), mid, "calc_splits"], capture_output=True, text=True, timeout=15
                )
                self.assertNotEqual(proc.returncode, 0, f"R1 mutant {mid} escaped undetected!")
                self.assertIn(
                    expected_tag,
                    proc.stdout,
                    f"R1 mutant {mid} failed with wrong diagnostic (wanted {expected_tag}):\n{proc.stdout}",
                )

        # 10 R2 mutants
        for mid, expected_tag in self.r2_mutants:
            with self.subTest(mutant=mid):
                errs = evaluate_r2_binary(self.r2_mut_exe, mid)
                self.assertTrue(errs, f"R2 mutant {mid} escaped undetected!")
                self.assertTrue(
                    any(expected_tag in e for e in errs),
                    f"R2 mutant {mid} failed with wrong diagnostic (wanted {expected_tag}):\n" + "\n".join(errs),
                )


if __name__ == "__main__":
    unittest.main()
