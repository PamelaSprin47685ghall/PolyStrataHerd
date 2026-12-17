#!/usr/bin/env python3
"""
Wave R21-C Independent Adversarial QA Suite (Constrained Combinatorial Testing +
Algorithm G Coordinates + Live C++20 Env/Geometry/Vocab-Bijection CCT +
4-Mode MUSA Zero-Leak & Coherent-Host Contract + Live 3-Rank x 256T ASan+UBSan
Non-Associativity 0-ULP & 2-Bank Split-Phase Ping-Pong Oracle +
Live hipcc gfx1030 ISA Hard Gates + 0-FP Golden & 14-Mutant Kill Matrix).

Target: 3x RX 6800 Coherent-Host Direct All-to-All Sym-TP3 + 2-Bank Split-Phase Ping-Pong
in `features/grouped-moe/src/musa_sym_tp3.{hpp,hip}`.

Ordered Requirements (N = 5):
  1. R1_ENV_GEOM_VOCAB_LIVE_CCT
  2. R2_COHERENT_HOST_AND_MUSA_ZERO_LEAK
  3. R3_LIVE_3RANK_256T_ASSOC_AND_2BANK_PINGPONG
  4. R4_LIVE_GFX1030_ISA_HARD_GATES
  5. R5_GOLDEN_ZERO_FP_AND_14_MUTANT_KILL_MATRIX

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r21c_sym_tp3_runtime_test.py -v
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
UPSTREAM_INC = REPO_ROOT / "third_party" / "upstream" / "engine" / "include"
HIP_COMPAT_INC = UPSTREAM_INC / "strata" / "hip_compat"

SRC_TP3_HPP = GM_SRC / "musa_sym_tp3.hpp"
SRC_TP3_HIP = GM_SRC / "musa_sym_tp3.hip"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_ENV_GEOM_VOCAB_LIVE_CCT",
    "R2_COHERENT_HOST_AND_MUSA_ZERO_LEAK",
    "R3_LIVE_3RANK_256T_ASSOC_AND_2BANK_PINGPONG",
    "R4_LIVE_GFX1030_ISA_HARD_GATES",
    "R5_GOLDEN_ZERO_FP_AND_14_MUTANT_KILL_MATRIX",
)

CCT_SPEC_TABLE: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("CCT_01_R1", ("R1_ENV_GEOM_VOCAB_LIVE_CCT",),
     "Live C++20 23-coord fail-closed env parsers + Qwen4 TP3 geometry theorem + 4x 248320 vocab bijections"),
    ("CCT_02_R1R2", ("R1_ENV_GEOM_VOCAB_LIVE_CCT", "R2_COHERENT_HOST_AND_MUSA_ZERO_LEAK"),
     "4-mode preprocess + MUSA 0-leak + Coherent-Host 0-P2P/0-D2D/0-clock64/s_sleep/64B-stride contract"),
    ("CCT_03_R1R2R3", ("R1_ENV_GEOM_VOCAB_LIVE_CCT", "R2_COHERENT_HOST_AND_MUSA_ZERO_LEAK",
                       "R3_LIVE_3RANK_256T_ASSOC_AND_2BANK_PINGPONG"),
     "Live 3-Rank x 256T ASan+UBSan: non-assoc 0-ULP, Rank2 NaN/null shared skip, 2-Bank 4-round Ping-Pong, LM-Head cross-zone tie-break, mod-3 filter"),
    ("CCT_04_R1R2R4", ("R1_ENV_GEOM_VOCAB_LIVE_CCT", "R2_COHERENT_HOST_AND_MUSA_ZERO_LEAK",
                       "R4_LIVE_GFX1030_ISA_HARD_GATES"),
     "Live hipcc gfx1030 ISA gates across all 21 TP3 kernels: VGPR<=64, 0 spill/priv/flat/trap/clock64, s_sleep, s_memrealtime, glc loads"),
    ("CCT_05_ALL_R5", ORDERED_REQS,
     "Canonical golden fixture 0-FP + 14/14 single-fault adversarial mutant kill matrix"),
)


@dataclass(frozen=True)
class Finding:
    rule_id: str
    detail: str


MODES: Dict[str, Dict[str, int]] = {
    "HIP_DEVICE": {"STRATA_USE_HIP": 1, "__HIP_PLATFORM_AMD__": 1, "__HIP_DEVICE_COMPILE__": 1},
    "HIP_CXX_HOST": {"STRATA_USE_HIP": 1, "__HIP_PLATFORM_AMD__": 1},
    "MUSA_DEVICE": {"__MUSA_BUILD__": 1, "__MUSA_ARCH__": 210},
    "MUSA_CXX_HOST": {"__MUSA_BUILD__": 1},
}


# ============================================================================
# Balanced Comment Stripper & 4-Mode Preprocessor
# ============================================================================
def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    in_str = False
    in_chr = False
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
            continue
        if in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
            continue
        if c == '"':
            in_str = True
            out.append(c)
            i += 1
            continue
        if c == "'":
            in_chr = True
            out.append(c)
            i += 1
            continue
        if c == "/" and nxt == "/":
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
        out.append(c)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, defs: Dict[str, int]) -> bool:
    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)", lambda m: "1" if m.group(1) in defs else "0", expr)
    s = re.sub(r"\bdefined\s+([A-Za-z_]\w*)", lambda m: "1" if m.group(1) in defs else "0", s)
    s = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(defs.get(m.group(1), 0)), s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_mode(raw_src: str, defs: Dict[str, int]) -> Tuple[str, List[str]]:
    clean = strip_comments(raw_src)
    stack: List[Tuple[bool, bool, bool]] = []  # (parent_active, cur_active, any_taken)
    active_defs = dict(defs)
    out: List[str] = []
    errs: List[str] = []

    for lineno, line in enumerate(clean.splitlines(), 1):
        m = re.match(r"^\s*#\s*(ifdef|ifndef|if|elif|else|endif|define|undef)\b(.*)$", line)
        if not m:
            if not stack or stack[-1][1]:
                out.append(line)
            continue
        kw, rest = m.group(1), m.group(2).strip()
        parent_on = True if not stack else stack[-1][1]
        if kw == "ifdef":
            tok = rest.split()[0] if rest.split() else ""
            cond = parent_on and (tok in active_defs)
            stack.append((parent_on, cond, cond))
        elif kw == "ifndef":
            tok = rest.split()[0] if rest.split() else ""
            cond = parent_on and (tok not in active_defs)
            stack.append((parent_on, cond, cond))
        elif kw == "if":
            cond = parent_on and _eval_pp_expr(rest, active_defs)
            stack.append((parent_on, cond, cond))
        elif kw == "elif":
            if not stack:
                errs.append(f"unmatched #elif at line {lineno}")
                continue
            p_on, _, taken = stack.pop()
            cond = p_on and (not taken) and _eval_pp_expr(rest, active_defs)
            stack.append((p_on, cond, taken or cond))
        elif kw == "else":
            if not stack:
                errs.append(f"unmatched #else at line {lineno}")
                continue
            p_on, _, taken = stack.pop()
            cond = p_on and (not taken)
            stack.append((p_on, cond, True))
        elif kw == "endif":
            if not stack:
                errs.append(f"unmatched #endif at line {lineno}")
                continue
            stack.pop()
        elif kw in ("define", "undef"):
            if parent_on:
                toks = rest.split()
                if toks:
                    name = toks[0].split("(")[0]
                    if kw == "define":
                        active_defs[name] = 1
                    else:
                        active_defs.pop(name, None)
                out.append(line)
    if stack:
        errs.append(f"unclosed #if block(s): depth={len(stack)}")
    return "\n".join(out), errs


# ============================================================================
# R1: Live C++20 Subprocess CCT for Env Parsers, Geometry & Vocab Layout
# ============================================================================
R1_CPP_TEMPLATE = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define STRATA_USE_HIP 1
#define __HIP_PLATFORM_AMD__ 1
#include "musa_sym_tp3.hpp"

using namespace herd::grouped_moe;

static int test_env(const char* which, const char* val_or_null) {
    const char* v = (std::strcmp(val_or_null, "__UNSET__") == 0) ? nullptr : val_or_null;
    if (std::strcmp(which, "tp3") == 0) {
        const bool r = sym_tp3_parse_rocm_env_value(v);
        std::printf("OK:%d\n", r ? 1 : 0);
        return 0;
    }
    if (std::strcmp(which, "fmt") == 0) {
        const int r = sym_tp3_parse_rocm_ar_fmt_env_value(v);
        std::printf("OK:%d\n", r);
        return 0;
    }
    if (std::strcmp(which, "pp") == 0) {
        const bool r = sym_tp3_parse_rocm_pingpong_env_value(v);
        std::printf("OK:%d\n", r ? 1 : 0);
        return 0;
    }
    return 99;
}

static int test_geometry() {
    // Out-of-range ranks must be invalid
    for (int bad : {-2, -1, 3, 4, 99}) {
        const auto gb = sym_tp3_geometry_for_rank(bad);
        if (gb.valid) { std::printf("FAIL:GEOM_BAD_RANK_%d\n", bad); return 1; }
    }
    SymTp3Geometry g[3];
    for (int r = 0; r < 3; ++r) {
        g[r] = sym_tp3_geometry_for_rank(r);
        if (!g[r].valid || g[r].rank != r) { std::printf("FAIL:GEOM_INVALID_RANK_%d\n", r); return 2; }
    }
    // 1. GDN completeness: k=16 (5+5+6), v=32 (10+10+12), v%k==0, d_inner%256==0, map_gdn_v_head bijection
    int sum_k = 0, sum_v = 0, sum_d = 0, sum_conv = 0;
    std::vector<int> k_cov(16, 0), v_cov(32, 0);
    for (int r = 0; r < 3; ++r) {
        if (g[r].gdn_k_heads <= 0 || g[r].gdn_v_heads <= 0 || (g[r].gdn_v_heads % g[r].gdn_k_heads) != 0) {
            std::printf("FAIL:GEOM_GDN_RATIO_R%d\n", r); return 3;
        }
        if ((g[r].gdn_d_inner % 256) != 0 || g[r].gdn_d_inner != g[r].gdn_v_heads * 128) {
            std::printf("FAIL:GEOM_GDN_DINNER_R%d\n", r); return 4;
        }
        if (g[r].gdn_conv_dim != g[r].gdn_k_heads * 256 + g[r].gdn_d_inner) {
            std::printf("FAIL:GEOM_GDN_CONV_R%d\n", r); return 5;
        }
        for (int kh = 0; kh < g[r].gdn_k_heads; ++kh) {
            const int gk = g[r].gdn_k_head_off + kh;
            if (gk < 0 || gk >= 16) { std::printf("FAIL:GEOM_GDN_K_OOB\n"); return 6; }
            k_cov[size_t(gk)]++;
        }
        for (int lh = 0; lh < g[r].gdn_v_heads; ++lh) {
            const int gv = g[r].map_gdn_v_head(lh, 16);
            if (gv < 0 || gv >= 32) { std::printf("FAIL:GEOM_GDN_V_OOB\n"); return 7; }
            if ((gv % 16) != (g[r].gdn_k_head_off + (lh % g[r].gdn_k_heads))) {
                std::printf("FAIL:GEOM_GDN_V_MOD_K\n"); return 8;
            }
            v_cov[size_t(gv)]++;
        }
        if (g[r].map_gdn_v_head(-1, 16) != -1 || g[r].map_gdn_v_head(g[r].gdn_v_heads, 16) != -1) {
            std::printf("FAIL:GEOM_GDN_V_BOUNDS\n"); return 9;
        }
        sum_k += g[r].gdn_k_heads; sum_v += g[r].gdn_v_heads;
        sum_d += g[r].gdn_d_inner; sum_conv += g[r].gdn_conv_dim;
    }
    if (sum_k != 16 || sum_v != 32 || sum_d != 4096 || sum_conv != 8192) {
        std::printf("FAIL:GEOM_GDN_SUM_%d_%d_%d_%d\n", sum_k, sum_v, sum_d, sum_conv); return 10;
    }
    if (g[0].gdn_k_heads != 5 || g[1].gdn_k_heads != 5 || g[2].gdn_k_heads != 6) {
        std::printf("FAIL:GEOM_GDN_SPLIT\n"); return 11;
    }
    for (int i = 0; i < 16; ++i) if (k_cov[size_t(i)] != 1) { std::printf("FAIL:GEOM_GDN_K_COV\n"); return 12; }
    for (int i = 0; i < 32; ++i) if (v_cov[size_t(i)] != 1) { std::printf("FAIL:GEOM_GDN_V_COV\n"); return 13; }

    // 2. QSA completeness: (6,1)+(4,2)+(6,1) == 16 heads covering [0..15] exactly once, wo_n_in%256==0
    int sum_q = 0;
    std::vector<int> q_cov(16, 0);
    for (int r = 0; r < 3; ++r) {
        if (g[r].qsa_n_head <= 0 || g[r].qsa_n_kv <= 0 || (g[r].qsa_n_head % g[r].qsa_n_kv) != 0) {
            std::printf("FAIL:GEOM_QSA_RATIO_R%d\n", r); return 14;
        }
        const int gqa = g[r].qsa_n_head / g[r].qsa_n_kv;
        if (gqa < 1 || gqa > 8) { std::printf("FAIL:GEOM_QSA_GQA_R%d\n", r); return 15; }
        if (g[r].qsa_wo_n_in != g[r].qsa_n_head * 256 || (g[r].qsa_wo_n_in % 256) != 0) {
            std::printf("FAIL:GEOM_QSA_WO_R%d\n", r); return 16;
        }
        for (int q = 0; q < g[r].qsa_n_head; ++q) {
            const int gq = g[r].qsa_q_head_off + q;
            if (gq < 0 || gq >= 16) { std::printf("FAIL:GEOM_QSA_Q_OOB\n"); return 17; }
            q_cov[size_t(gq)]++;
            // Verify KV head consistency: global Q[0..7] -> KV0, Q[8..15] -> KV1
            const int local_kv = q / gqa;
            const int global_kv = g[r].qsa_kv_head_off + local_kv;
            if (global_kv != (gq / 8)) {
                std::printf("FAIL:GEOM_QSA_KV_MAP_R%d_Q%d\n", r, q); return 18;
            }
        }
        sum_q += g[r].qsa_n_head;
    }
    if (sum_q != 16 || g[0].qsa_n_head != 6 || g[0].qsa_n_kv != 1 ||
        g[1].qsa_n_head != 4 || g[1].qsa_n_kv != 2 ||
        g[2].qsa_n_head != 6 || g[2].qsa_n_kv != 1) {
        std::printf("FAIL:GEOM_QSA_SPLIT\n"); return 19;
    }
    for (int i = 0; i < 16; ++i) if (q_cov[size_t(i)] != 1) { std::printf("FAIL:GEOM_QSA_Q_COV\n"); return 20; }

    // 3. Shared Expert: Rank 0 [0..256), Rank 1 [256..512), Rank 2 skipped (run_shared=false)
    if (!g[0].run_shared || g[0].sh_ff != 256 || g[0].sh_off != 0 ||
        !g[1].run_shared || g[1].sh_ff != 256 || g[1].sh_off != 256 ||
        g[2].run_shared || g[2].sh_ff != 256) {
        std::printf("FAIL:GEOM_SHARED\n"); return 21;
    }

    // 4. Routed MoE complete residue system mod 3: {1, 2, 0} -> parity codes {49, 50, 48}
    if (g[0].expert_rem != 1 || g[1].expert_rem != 2 || g[2].expert_rem != 0 ||
        g[0].router_parity_code != 49 || g[1].router_parity_code != 50 || g[2].router_parity_code != 48) {
        std::printf("FAIL:GEOM_ROUTED_REM\n"); return 22;
    }
    int exp_cnt[3] = {0, 0, 0};
    for (int eid = 0; eid < 256; ++eid) {
        int owners = 0;
        for (int r = 0; r < 3; ++r) {
            if ((eid % 3) == g[r].expert_rem) { ++owners; ++exp_cnt[r]; }
        }
        if (owners != 1) { std::printf("FAIL:GEOM_EXP_OWNER\n"); return 23; }
    }
    if (exp_cnt[0] != 85 || exp_cnt[1] != 85 || exp_cnt[2] != 86) {
        std::printf("FAIL:GEOM_EXP_COUNTS\n"); return 24;
    }
    std::printf("GEOM_OK\n");
    return 0;
}

static int test_vocab() {
    // Reject invalid total_vocab (non-multiple-of-64 or <= 0)
    if (sym_tp3_make_vocab_layout(0, 0).valid() || sym_tp3_make_vocab_layout(248321, 131072).valid()) {
        std::printf("FAIL:VOCAB_BAD_ACCEPTED\n"); return 30;
    }
    const int cases[4][2] = {
        {248320, 131072},
        {248320, 49152},
        {248320, 32768},
        {248320, 248320},
    };
    for (int ci = 0; ci < 4; ++ci) {
        const int tot = cases[ci][0];
        const int dv = cases[ci][1];
        const SymTp3VocabLayout L = sym_tp3_make_vocab_layout(tot, dv);
        if (!L.valid() || L.total_vocab != tot || L.draft_vocab != dv) {
            std::printf("FAIL:VOCAB_INVALID_%d\n", ci); return 31;
        }
        int sum_r = 0, sum_d = 0, sum_t = 0;
        for (int r = 0; r < 3; ++r) {
            if ((L.local_rows[r] & 63) != 0 || (L.local_draft[r] & 63) != 0 || (L.local_tail[r] & 63) != 0) {
                std::printf("FAIL:VOCAB_ALIGN64_%d_R%d\n", ci, r); return 32;
            }
            sum_r += L.local_rows[r]; sum_d += L.local_draft[r]; sum_t += L.local_tail[r];
        }
        if (sum_r != tot || sum_d != dv || sum_t != (tot - dv)) {
            std::printf("FAIL:VOCAB_SUM_%d\n", ci); return 33;
        }
        if (ci == 0) {
            if (L.local_rows[0] != 82816 || L.local_rows[1] != 82816 || L.local_rows[2] != 82688) {
                std::printf("FAIL:VOCAB_QWEN4_EXACT\n"); return 34;
            }
        }
        // Full 248,320 bijection check: local_to_global <-> rank_of_global / global_to_local
        std::vector<uint8_t> seen(size_t(tot), 0u);
        for (int r = 0; r < 3; ++r) {
            for (int lr = 0; lr < L.local_rows[r]; ++lr) {
                const int gr = L.local_to_global(r, lr);
                if (gr < 0 || gr >= tot) { std::printf("FAIL:VOCAB_OOB_%d\n", ci); return 35; }
                if (seen[size_t(gr)]) { std::printf("FAIL:VOCAB_DUP_%d_%d\n", ci, gr); return 36; }
                seen[size_t(gr)] = 1u;
                if (L.rank_of_global(gr) != r || L.global_to_local(gr) != lr) {
                    std::printf("FAIL:VOCAB_INV_%d_%d\n", ci, gr); return 37;
                }
                // Draft prefix invariant: lr < local_draft[r] iff gr < draft_vocab
                if ((lr < L.local_draft[r]) != (gr < L.draft_vocab)) {
                    std::printf("FAIL:VOCAB_DRAFT_PREFIX_%d_%d\n", ci, gr); return 38;
                }
            }
            if (L.local_to_global(r, -1) != -1 || L.local_to_global(r, L.local_rows[r]) != -1) {
                std::printf("FAIL:VOCAB_LOCAL_BOUNDS_%d\n", ci); return 39;
            }
        }
        for (int gr = 0; gr < tot; ++gr) {
            if (!seen[size_t(gr)]) { std::printf("FAIL:VOCAB_HOLE_%d_%d\n", ci, gr); return 40; }
        }
        if (L.rank_of_global(-1) != -1 || L.rank_of_global(tot) != -1) {
            std::printf("FAIL:VOCAB_GLOBAL_BOUNDS_%d\n", ci); return 41;
        }
    }
    std::printf("VOCAB_OK\n");
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 4 && std::strcmp(argv[1], "env") == 0) return test_env(argv[2], argv[3]);
    if (argc == 2 && std::strcmp(argv[1], "geom") == 0) return test_geometry();
    if (argc == 2 && std::strcmp(argv[1], "vocab") == 0) return test_vocab();
    return 98;
}
"""

# 23 Algorithm G fail-closed env coordinates: (parser_key, raw_arg, expected_outcome, env_name_in_stderr)
ENV_CCT_ROWS: Tuple[Tuple[str, str, Optional[int], str], ...] = (
    ("tp3", "__UNSET__", 0, "HERD_ROCM_SYM_TP3"),
    ("tp3", "", 0, "HERD_ROCM_SYM_TP3"),
    ("tp3", "0", 0, "HERD_ROCM_SYM_TP3"),
    ("tp3", "1", 1, "HERD_ROCM_SYM_TP3"),
    ("tp3", "2", None, "HERD_ROCM_SYM_TP3"),
    ("tp3", "true", None, "HERD_ROCM_SYM_TP3"),
    ("tp3", " 1", None, "HERD_ROCM_SYM_TP3"),
    ("tp3", "yes", None, "HERD_ROCM_SYM_TP3"),
    ("tp3", "-1", None, "HERD_ROCM_SYM_TP3"),
    ("fmt", "__UNSET__", 0, "HERD_ROCM_SYM_TP3_AR_FMT"),
    ("fmt", "", 0, "HERD_ROCM_SYM_TP3_AR_FMT"),
    ("fmt", "fp16", 0, "HERD_ROCM_SYM_TP3_AR_FMT"),
    ("fmt", "i8g256", 1, "HERD_ROCM_SYM_TP3_AR_FMT"),
    ("fmt", "i8g64", None, "HERD_ROCM_SYM_TP3_AR_FMT"),
    ("fmt", "bf16", None, "HERD_ROCM_SYM_TP3_AR_FMT"),
    ("fmt", "0", None, "HERD_ROCM_SYM_TP3_AR_FMT"),
    ("fmt", "FP16", None, "HERD_ROCM_SYM_TP3_AR_FMT"),
    ("fmt", "i8g256 ", None, "HERD_ROCM_SYM_TP3_AR_FMT"),
    ("pp", "__UNSET__", 1, "HERD_ROCM_SYM_TP3_PINGPONG"),
    ("pp", "", 1, "HERD_ROCM_SYM_TP3_PINGPONG"),
    ("pp", "1", 1, "HERD_ROCM_SYM_TP3_PINGPONG"),
    ("pp", "0", 0, "HERD_ROCM_SYM_TP3_PINGPONG"),
    ("pp", "2", None, "HERD_ROCM_SYM_TP3_PINGPONG"),
)


def run_r1_live_cct(hpp_src: str) -> List[Finding]:
    findings: List[Finding] = []
    with tempfile.TemporaryDirectory(prefix="r21c_r1_") as td:
        td_p = Path(td)
        (td_p / "musa_sym_tp3.hpp").write_text(hpp_src)
        cpp_p = td_p / "r1_cct.cpp"
        bin_p = td_p / "r1_cct"
        cpp_p.write_text(R1_CPP_TEMPLATE)
        cp = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-fsanitize=address,undefined", f"-I{td_p}", str(cpp_p), "-o", str(bin_p)],
            capture_output=True, text=True, timeout=45,
        )
        if cp.returncode != 0:
            return [Finding("R1_COMPILE_FAIL", cp.stderr[:1800])]

        for key, val, exp, env_name in ENV_CCT_ROWS:
            rp = subprocess.run([str(bin_p), "env", key, val], capture_output=True, text=True, timeout=15)
            if exp is None:
                aborted = (rp.returncode == -signal.SIGABRT) or (rp.returncode == 128 + signal.SIGABRT) or (rp.returncode != 0)
                if not aborted or (rp.returncode == 0):
                    findings.append(Finding("R1_ENV_INVALID_NO_ABORT", f"{key}({val!r}) returned rc={rp.returncode} out={rp.stdout!r}"))
                elif env_name not in rp.stderr:
                    findings.append(Finding("R1_ENV_STDERR_MISSING_NAME", f"{key}({val!r}) stderr missing {env_name}: {rp.stderr!r}"))
            else:
                if rp.returncode != 0 or rp.stdout.strip() != f"OK:{exp}":
                    findings.append(Finding("R1_ENV_VALUE_MISMATCH", f"{key}({val!r}) rc={rp.returncode} out={rp.stdout!r} exp=OK:{exp}"))

        for mode_arg, ok_tok, rule_tag in (("geom", "GEOM_OK", "R1_GEOM_FAIL"), ("vocab", "VOCAB_OK", "R1_VOCAB_FAIL")):
            rp = subprocess.run([str(bin_p), mode_arg], capture_output=True, text=True, timeout=20)
            if rp.returncode != 0 or ok_tok not in rp.stdout:
                findings.append(Finding(rule_tag, f"rc={rp.returncode} out={rp.stdout.strip()} err={rp.stderr[:400]}"))
    return findings


# ============================================================================
# R2: 4-Mode Isolation, MUSA Zero-Leak & Coherent-Host Memory/Sync Contract
# ============================================================================
REQUIRED_HIP_SYMBOLS: Tuple[str, ...] = (
    "kSymTp3World",
    "kSymTp3Banks",
    "kSymTp3Slots",
    "kSymTp3FlagStride",
    "sym_tp3_parse_rocm_env_value",
    "sym_tp3_parse_rocm_ar_fmt_env_value",
    "sym_tp3_parse_rocm_pingpong_env_value",
    "sym_tp3_geometry_for_rank",
    "sym_tp3_make_vocab_layout",
    "sym_tp3_init_runtime",
    "sym_tp3_cleanup_all",
    "sym_tp3_run_parallel_3",
    "sym_tp3_allreduce_inplace",
    "sym_tp3_allreduce_gr_prep",
    "sym_tp3_moe_combine_allreduce_gr_write",
    "sym_tp3_moe_combine_allreduce_gr_prep",
    "sym_tp3_push_attn_ar",
    "sym_tp3_wait_reduce_attn_inplace",
    "sym_tp3_wait_reduce_attn_gr_prep",
    "sym_tp3_push_moe_combine_ar",
    "sym_tp3_wait_reduce_moe_gr_write",
    "sym_tp3_wait_reduce_moe_gr_prep",
    "sym_tp3_lmhead_reduce_merge",
    "sym_tp3_filter_experts_mod3",
)

FORBIDDEN_COHERENT_TOKENS: Tuple[Tuple[str, str], ...] = (
    (r"\bhipDeviceEnablePeerAccess\b|\bcudaDeviceEnablePeerAccess\b", "R2_FORBIDDEN_PEER_ACCESS"),
    (r"\bhipMemcpyPeer\w*\b|\bcudaMemcpyPeer\w*\b", "R2_FORBIDDEN_PEER_MEMCPY"),
    (r"\bcudaMemcpyDeviceToDevice\b|\bhipMemcpyDeviceToDevice\b", "R2_FORBIDDEN_D2D_COPY"),
    (r"\bclock64\s*\(", "R2_FORBIDDEN_CLOCK64"),
)


def audit_r2_contract(hpp_src: str, hip_src: str) -> List[Finding]:
    findings: List[Finding] = []
    views_hpp: Dict[str, str] = {}
    views_hip: Dict[str, str] = {}
    for mname, mdefs in MODES.items():
        vh, eh = preprocess_mode(hpp_src, mdefs)
        vc, ec = preprocess_mode(hip_src, mdefs)
        for e in eh:
            findings.append(Finding("R2_PP_UNBALANCED_HPP", f"{mname}: {e}"))
        for e in ec:
            findings.append(Finding("R2_PP_UNBALANCED_HIP", f"{mname}: {e}"))
        views_hpp[mname] = vh
        views_hip[mname] = vc
    if findings:
        return findings

    # 1. Strict MUSA zero-pollution: only #pragma / #include lines may remain under MUSA modes
    for mname in ("MUSA_DEVICE", "MUSA_CXX_HOST"):
        for fname, txt in (("musa_sym_tp3.hpp", views_hpp[mname]), ("musa_sym_tp3.hip", views_hip[mname])):
            non_pp = [
                ln.strip() for ln in txt.splitlines()
                if ln.strip() and not ln.strip().startswith("#")
            ]
            if non_pp:
                findings.append(Finding("R2_MUSA_POLLUTION", f"{fname} [{mname}] leaks code: {non_pp[0][:100]}"))

    # 2. Required public symbols in HIP_CXX_HOST header
    h_hip = views_hpp["HIP_CXX_HOST"]
    for sym in REQUIRED_HIP_SYMBOLS:
        if not re.search(rf"\b{re.escape(sym)}\b", h_hip):
            findings.append(Finding("R2_MISSING_HIP_SYMBOL", f"musa_sym_tp3.hpp missing `{sym}`"))

    # 3. 64B cacheline flag stride == 16 uint32
    m_stride = re.search(r"\bkSymTp3FlagStride\s*=\s*(\d+)\s*;", h_hip)
    if not m_stride or int(m_stride.group(1)) != 16:
        findings.append(Finding("R2_FLAG_STRIDE_NOT_64B", f"kSymTp3FlagStride must be 16 (64B cacheline), got {m_stride.group(1) if m_stride else 'missing'}"))

    # 4. Coherent-Host host contract (HIP_CXX_HOST)
    c_host = views_hip["HIP_CXX_HOST"]
    c_dev = views_hip["HIP_DEVICE"]
    for req_pat, rid in (
        (r"hipHostMallocPortable", "R2_MISSING_COHERENT_PORTABLE"),
        (r"hipHostMallocMapped", "R2_MISSING_COHERENT_MAPPED"),
        (r"hipHostMallocCoherent", "R2_MISSING_COHERENT_FLAG"),
        (r"\bhipHostMalloc\s*\(", "R2_MISSING_HIP_HOST_MALLOC"),
        (r"\bhipHostGetDevicePointer\s*\(", "R2_MISSING_HOST_GET_DEV_PTR"),
        (r"\bhipHostFree\s*\(", "R2_MISSING_HIP_HOST_FREE"),
    ):
        if not re.search(req_pat, c_host):
            findings.append(Finding(rid, f"musa_sym_tp3.hip [HIP_CXX_HOST] missing `{req_pat}`"))

    # 5. Device atomic/backoff/timer contract (HIP_DEVICE)
    for req_pat, rid in (
        (r"\bwall_clock64\s*\(", "R2_MISSING_WALL_CLOCK64"),
        (r"__builtin_amdgcn_s_sleep\s*\(\s*1\s*\)", "R2_MISSING_S_SLEEP_1"),
        (r"__hip_atomic_load\s*\([^;]*__HIP_MEMORY_SCOPE_SYSTEM", "R2_MISSING_HIP_ATOMIC_LOAD_SYS"),
        (r"__hip_atomic_store\s*\([^;]*__HIP_MEMORY_SCOPE_SYSTEM", "R2_MISSING_HIP_ATOMIC_STORE_SYS"),
        (r"address_space\s*\(\s*1\s*\)", "R2_MISSING_ADDRSPACE_1_LOAD"),
    ):
        if not re.search(req_pat, c_dev):
            findings.append(Finding(rid, f"musa_sym_tp3.hip [HIP_DEVICE] missing `{req_pat}`"))

    # 6. Forbidden P2P / D2D / clock64 in both HIP_CXX_HOST and HIP_DEVICE
    for pat, rid in FORBIDDEN_COHERENT_TOKENS:
        if re.search(pat, c_host) or re.search(pat, c_dev):
            findings.append(Finding(rid, f"forbidden token matching `{pat}` found in HIP views"))

    return findings


# ============================================================================
# R3: Live 3-Rank x 256T C++20 ASan+UBSan Simulation of Real Extracted Kernels
# ============================================================================
def _extract_device_section_for_host_sim(hip_src: str) -> Tuple[str, Optional[str]]:
    """
    Extract the device helpers and all __global__ kernels from HIP_CXX_HOST preprocessed view
    (so __HIP_DEVICE_COMPILE__ is 0, using pure C++ portable bodies while testing the exact
    live kernel arithmetic, ordering, NaN-gating, 2-bank slot/seq indexing, and tie-breaking).
    """
    # Preprocess with HIP host macros (no __HIP_DEVICE_COMPILE__ so hostify gets clean portable paths)
    pre, errs = preprocess_mode(hip_src, {"STRATA_USE_HIP": 1, "__HIP_PLATFORM_AMD__": 1})
    if errs:
        return "", f"preprocess errors: {errs}"

    # Start from SymTp3LmPartial / device helpers up to right before `// 7. Public Host API` or `bool sym_tp3_enabled_by_env`
    m_start = re.search(r"struct\s+SymTp3LmPartial\s*\{", pre)
    m_dev_start = re.search(r"__device__\s+__forceinline__\s+void\s+sym_tp3_store_flag_rel\b", pre)
    m_end = re.search(r"^\s*bool\s+sym_tp3_enabled_by_env\s*\(", pre, re.M)
    if not m_start or not m_dev_start or not m_end:
        return "", "could not locate SymTp3LmPartial / device helpers / host API boundary"

    # Pull SymTp3LmPartial definition cleanly
    s_ob = pre.find("{", m_start.start())
    depth = 0
    s_cb = s_ob
    for idx in range(s_ob, len(pre)):
        if pre[idx] == "{":
            depth += 1
        elif pre[idx] == "}":
            depth -= 1
            if depth == 0:
                s_cb = idx
                break
    semi = pre.find(";", s_cb)
    lm_struct = pre[m_start.start() : semi + 1]

    # Pull kSymTp3HipSpinLimitTicks constant if present
    dev_block = pre[m_dev_start.start() : m_end.start()]
    # Strip trailing anonymous namespace closing brace before host API if present
    dev_block = re.sub(r"\n\}\s*//[^\n]*\s*$", "\n", dev_block)
    dev_block = re.sub(r"\n\}\s*$", "\n", dev_block)

    # Hostify CUDA/HIP attributes & launch_bounds
    combined = lm_struct + "\n" + dev_block
    combined = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", combined)
    combined = re.sub(r"\b__global__\b", "", combined)
    combined = re.sub(r"\b__device__\b", "", combined)
    combined = re.sub(r"\b__host__\b", "", combined)
    combined = re.sub(r"\b__forceinline__\b", "inline", combined)
    combined = re.sub(r"\b__restrict__\b", "", combined)
    combined = re.sub(r"\b__shared__\s+", "static thread_local ", combined)  # replaced per-CTA below
    return combined, None


def _rewrite_shared_to_cta_ctx(code: str) -> str:
    """
    Replace per-kernel `__shared__` declarations with thread-safe CtaSmem slots accessed via g_cta,
    so 3 ranks x multiple concurrent CTAs x 256 threads run without static races under ASan/TSan!
    """
    # Handle the exact known shared declarations in GR-prep and LM-head kernels cleanly:
    replacements = [
        ("static thread_local float s_red_f[512];", "float* s_red_f = g_cta->s_red_f;"),
        ("static thread_local float s_wrms[16];", "float* s_wrms = g_cta->s_wrms;"),
        ("static thread_local float s_wmax[8];", "float* s_wmax = g_cta->s_wmax;"),
        ("static thread_local int s_wsum[8];", "int* s_wsum = g_cta->s_wsum;"),
        ("static thread_local float s_gw[4];", "float* s_gw = g_cta->s_gw;"),
        ("static thread_local float s_m[8];", "float* s_m = g_cta->s_m;"),
        ("static thread_local int32_t s_i[8];", "int32_t* s_i = g_cta->s_i;"),
        ("static thread_local float s_s[8];", "float* s_s = g_cta->s_s;"),
    ]
    out = code
    for old, new in replacements:
        out = out.replace(old, new)
    return out


R3_CPP_HARNESS = r"""
#include <algorithm>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#define STRATA_USE_HIP 1
#define __HIP_PLATFORM_AMD__ 1
#include "musa_sym_tp3.hpp"

using namespace herd::grouped_moe;

struct dim3_sim { unsigned x, y, z; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct __half2 { uint16_t lo, hi; };
struct U3LikeliestOut { int32_t token; float prob; };

static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline uint2 make_uint2(uint32_t x, uint32_t y) { return {x, y}; }
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }

static inline uint16_t f32_to_f16_rn(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if ((x & 0x7FFFFFFFu) == 0u) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x00800000u;
        uint32_t shift = uint32_t(14 - exp);
        uint32_t round_bit = 1u << (shift - 1u);
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t half_m = mant >> shift;
        if (rem > round_bit || (rem == round_bit && (half_m & 1u))) half_m++;
        return uint16_t(sign | half_m);
    }
    uint32_t rem = mant & 0x1FFFu;
    uint32_t half_m = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        half_m++;
        if (half_m == 0x400u) { half_m = 0; exp++; if (exp >= 31) return uint16_t(sign | 0x7C00u); }
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | half_m);
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) out = sign;
        else {
            int e = -14;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; --e; }
            mant &= 0x03FFu;
            out = sign | (uint32_t(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline __half2 __floats2half2_rn(float a, float b) { return {f32_to_f16_rn(a), f32_to_f16_rn(b)}; }
static inline float2 __half22float2(__half2 h) { return {f16_to_f32(h.lo), f16_to_f32(h.hi)}; }
static inline int __float2int_rn(float x) { return int(std::nearbyint(x)); }
static inline int max(int a, int b) { return a > b ? a : b; }
static inline int min(int a, int b) { return a < b ? a : b; }

static std::atomic<uint64_t> g_virt_ticks{0};
static std::atomic<uint64_t> g_sleep_cnt{0};

static inline unsigned long long wall_clock64() {
    return static_cast<unsigned long long>(g_virt_ticks.fetch_add(1, std::memory_order_relaxed));
}
static inline void __builtin_amdgcn_s_sleep(int) {
    const uint64_t n = g_sleep_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n > 2000000ULL) g_virt_ticks.fetch_add(50000000ULL, std::memory_order_relaxed);
    std::this_thread::yield();
}
static inline void __threadfence_system() { std::atomic_thread_fence(std::memory_order_seq_cst); }
static inline uint32_t atomicAdd(uint32_t* p, uint32_t v) {
    return std::atomic_ref<uint32_t>(*p).fetch_add(v, std::memory_order_acq_rel);
}

constexpr unsigned long long kSymTp3HipSpinLimitTicks = 500000000ULL;

struct CtaCtx {
    std::barrier<> bar{256};
    std::barrier<> wbar[8]{std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32),
                           std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32)};
    uint32_t shfl_buf[256]{};
    float s_red_f[512]{};
    float s_wrms[16]{};
    float s_wmax[8]{};
    int s_wsum[8]{};
    float s_gw[4]{};
    float s_m[8]{};
    int32_t s_i[8]{};
    float s_s[8]{};
};

static thread_local CtaCtx* g_cta = nullptr;
static thread_local dim3_sim blockIdx{0, 0, 0};
static thread_local dim3_sim threadIdx{0, 0, 0};
static thread_local dim3_sim gridDim{1, 1, 1};

static inline void __syncthreads() { g_cta->bar.arrive_and_wait(); }

template <typename T>
static inline T __shfl_xor(T val, int lane_mask, int width = 32) {
    (void)width;
    const int tid = int(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    uint32_t bits = 0u;
    std::memcpy(&bits, &val, sizeof(bits));
    g_cta->shfl_buf[tid] = bits;
    g_cta->wbar[wid].arrive_and_wait();
    uint32_t peer_bits = g_cta->shfl_buf[(wid << 5) | (lane ^ lane_mask)];
    g_cta->wbar[wid].arrive_and_wait();
    T out{};
    std::memcpy(&out, &peer_bits, sizeof(out));
    return out;
}

template <typename T>
static inline T __shfl(T val, int src_lane, int width = 32) {
    (void)width;
    const int tid = int(threadIdx.x);
    const int wid = tid >> 5;
    uint32_t bits = 0u;
    std::memcpy(&bits, &val, sizeof(bits));
    g_cta->shfl_buf[tid] = bits;
    g_cta->wbar[wid].arrive_and_wait();
    uint32_t peer_bits = g_cta->shfl_buf[(wid << 5) | (src_lane & 31)];
    g_cta->wbar[wid].arrive_and_wait();
    T out{};
    std::memcpy(&out, &peer_bits, sizeof(out));
    return out;
}

// Hostify atomic semantics on volatile uint32_t* flags inside extracted device code:
static inline uint32_t sim_flag_load_acq(volatile uint32_t* p) {
    return std::atomic_ref<uint32_t>(*const_cast<uint32_t*>(p)).load(std::memory_order_acquire);
}
static inline void sim_flag_store_rel(volatile uint32_t* p, uint32_t v) {
    std::atomic_ref<uint32_t>(*const_cast<uint32_t*>(p)).store(v, std::memory_order_release);
}

namespace tp3_sim {
static inline float __expf(float x) { return std::exp(x); }
static inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
__EXTRACTED_DEVICE_CODE__
} // namespace tp3_sim

// Deterministic PRNG
static inline float rand_sym(uint32_t& s, float amp) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    const float u = float(s & 0xFFFFFFu) / 16777216.0f;
    return (2.0f * u - 1.0f) * amp;
}

static inline float exact_sum3_ref(float v0, float v1, float v2) {
    const volatile float s01 = v0 + v1;
    return float(s01) + v2;
}

template <typename Fn>
static void launch_cta_256(unsigned bx, unsigned gx, Fn&& fn) {
    CtaCtx ctx;
    std::vector<std::thread> ths;
    ths.reserve(256);
    for (int t = 0; t < 256; ++t) {
        ths.emplace_back([&, t]() {
            g_cta = &ctx;
            blockIdx = {bx, 0u, 0u};
            threadIdx = {unsigned(t), 0u, 0u};
            gridDim = {gx, 1u, 1u};
            fn();
        });
    }
    for (auto& th : ths) th.join();
}

static bool bit_eq_vec_f32(const char* tag, const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
        for (size_t i = 0; i < a.size(); ++i) {
            uint32_t ua = 0, ub = 0;
            std::memcpy(&ua, &a[i], 4); std::memcpy(&ub, &b[i], 4);
            if (ua != ub) {
                std::printf("FAIL[%s] 0-ULP mismatch at idx=%zu: a=%g(0x%08x) b=%g(0x%08x)\n",
                            tag, i, a[i], ua, b[i], ub);
                return false;
            }
        }
    }
    return true;
}

template <typename T>
static bool bit_eq_vec_pod(const char* tag, const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return false;
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) != 0) {
        std::printf("FAIL[%s] POD 0-ULP mismatch\n", tag);
        return false;
    }
    return true;
}

// ============================================================================
// T1: Synchronous 3-Rank AllReduce (FP16 & i8g256) with Pathological Non-Associativity
// ============================================================================
template <bool USE_I8>
static bool test_t1_sync_ar(const char* tag, int rows) {
    std::vector<uint32_t> tx[3][2];
    std::vector<uint32_t> flg[3][2];
    for (int r = 0; r < 3; ++r) {
        for (int s = 0; s < 2; ++s) {
            tx[r][s].assign(size_t(rows) * 1024u, 0u);
            flg[r][s].assign(size_t(rows) * size_t(kSymTp3FlagStride), 0u);
        }
    }
    uint32_t seq[3] = {0, 0, 0}, done[3] = {0, 0, 0};

    // 2 rounds to test 2-slot ping-pong wrap & seq advance
    for (int round = 0; round < 2; ++round) {
        uint32_t seed = 1001u + uint32_t(round) * 77u + (USE_I8 ? 500u : 0u);
        std::vector<float> buf[3];
        std::vector<float> orig[3];
        for (int rk = 0; rk < 3; ++rk) {
            buf[rk].assign(size_t(rows) * 2048u, 0.0f);
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < 2048; ++c) {
                    if (r == 1 && rows >= 4) {
                        buf[rk][size_t(r) * 2048u + size_t(c)] = 0.0f; // exact zero row
                    } else {
                        buf[rk][size_t(r) * 2048u + size_t(c)] = rand_sym(seed, rk == 0 ? 1.5f : (rk == 1 ? 0.9f : 0.4f));
                    }
                }
            }
        }
        // Inject exact FP16-representable non-associativity killers in row 0:
        //   Group 0 [0..255]:  v0=+32768, v1=-32768, v2=+2^-10  => ((v0+v1)+v2) = +2^-10, ((v1+v2)+v0) = 0!
        //   Group 1 [256..511]: v0=+2^-10, v1=+32768, v2=-32768 => ((v0+v1)+v2) = 0,     ((v1+v2)+v0) = +2^-10!
        // Make entire group 0 on rank 2 uniform +2^-10 so i8g256 quantizes it EXACTLY to +2^-10!
        const float kBig = 32768.0f;
        const float kTiny = 0.0009765625f; // 2^-10 (exact FP16 normal!)
        for (int c = 0; c < 256; ++c) {
            buf[0][size_t(c)] = (c == 0) ? kBig : 0.0f;
            buf[1][size_t(c)] = (c == 0) ? -kBig : 0.0f;
            buf[2][size_t(c)] = kTiny;
        }
        for (int c = 256; c < 512; ++c) {
            buf[0][size_t(c)] = kTiny;
            buf[1][size_t(c)] = (c == 256) ? kBig : 0.0f;
            buf[2][size_t(c)] = (c == 256) ? -kBig : 0.0f;
        }
        for (int rk = 0; rk < 3; ++rk) orig[rk] = buf[rk];

        // Execute all rows with 3 ranks concurrent per row (reverse row order on round 1 to test out-of-order CTA completion)
        for (int ri = 0; ri < rows; ++ri) {
            const int row = (round == 0) ? ri : (rows - 1 - ri);
            auto run_rk = [&](int rk) {
                const int pa = (rk + 1) % 3;
                const int pb = (rk + 2) % 3;
                launch_cta_256(unsigned(row), unsigned(rows), [&]() {
                    if constexpr (USE_I8) {
                        tp3_sim::sym_tp3_allreduce_perrow_i8g256_kernel(
                            rk, buf[rk].data(),
                            tx[rk][0].data(), tx[rk][1].data(),
                            tx[pa][0].data(), tx[pa][1].data(),
                            tx[pb][0].data(), tx[pb][1].data(),
                            flg[rk][0].data(), flg[rk][1].data(),
                            flg[pa][0].data(), flg[pa][1].data(),
                            flg[pb][0].data(), flg[pb][1].data(),
                            &seq[rk], &done[rk], rows);
                    } else {
                        tp3_sim::sym_tp3_allreduce_perrow_fp16_kernel(
                            rk, buf[rk].data(),
                            tx[rk][0].data(), tx[rk][1].data(),
                            tx[pa][0].data(), tx[pa][1].data(),
                            tx[pb][0].data(), tx[pb][1].data(),
                            flg[rk][0].data(), flg[rk][1].data(),
                            flg[pa][0].data(), flg[pa][1].data(),
                            flg[pb][0].data(), flg[pb][1].data(),
                            &seq[rk], &done[rk], rows);
                    }
                });
            };
            std::thread t0(run_rk, 0), t1(run_rk, 1), t2(run_rk, 2);
            t0.join(); t1.join(); t2.join();
            // Intermediate CTAs must NEVER prematurely advance seq!
            if (ri + 1 < rows) {
                for (int rk = 0; rk < 3; ++rk) {
                    if (seq[rk] != uint32_t(round)) {
                        std::printf("FAIL[%s] premature seq advance at ri=%d rk=%d\n", tag, ri, rk);
                        return false;
                    }
                }
            }
        }
        for (int rk = 0; rk < 3; ++rk) {
            if (seq[rk] != uint32_t(round + 1) || done[rk] != 0u) {
                std::printf("FAIL[%s] seq/done bad rk=%d seq=%u done=%u\n", tag, rk, seq[rk], done[rk]);
                return false;
            }
        }
        // Strict 0-ULP bit equality across ALL 3 RANKS!
        if (!bit_eq_vec_f32(tag, buf[0], buf[1]) || !bit_eq_vec_f32(tag, buf[0], buf[2])) return false;

        // Verify exact ((v0+v1)+v2) on both pathological non-associativity coordinates!
        const float exp_c0 = exact_sum3_ref(kBig, -kBig, kTiny);   // +2^-10
        const float exp_c256 = exact_sum3_ref(kTiny, kBig, -kBig); // 0.0f
        if (buf[0][0] != exp_c0 || buf[0][256] != exp_c256) {
            std::printf("FAIL[%s] non-assoc order wrong: c0=%g(exp=%g) c256=%g(exp=%g)\n",
                        tag, buf[0][0], exp_c0, buf[0][256], exp_c256);
            return false;
        }
        // Verify exact zero row & overall RMSE on normal rows
        if (rows >= 4) {
            for (int c = 0; c < 2048; ++c) {
                if (buf[0][2048u + size_t(c)] != 0.0f) {
                    std::printf("FAIL[%s] zero row corrupted c=%d val=%g\n", tag, c, buf[0][2048u + size_t(c)]);
                    return false;
                }
            }
            double se = 0.0, sref = 0.0;
            for (int c = 0; c < 2048; ++c) {
                const double ref = double(orig[0][2 * 2048u + size_t(c)]) +
                                   double(orig[1][2 * 2048u + size_t(c)]) +
                                   double(orig[2][2 * 2048u + size_t(c)]);
                const double d = double(buf[0][2 * 2048u + size_t(c)]) - ref;
                se += d * d; sref += ref * ref;
            }
            const double rmse = std::sqrt(se / std::max(sref, 1e-12));
            const double lim = USE_I8 ? 0.008 : 0.001;
            if (!(rmse <= lim)) {
                std::printf("FAIL[%s] RMSE=%g > %g\n", tag, rmse, lim);
                return false;
            }
        }
    }
    return true;
}

// ============================================================================
// T2: MoE Combine Sync Kernel: Rank 2 run_shared=0 (NaN AND nullptr!), ids<0 NaN, tap_out guard
// ============================================================================
template <bool USE_I8>
static bool test_t2_moe_combine_poison(const char* tag, int rows, bool rank2_null_fo) {
    constexpr int n_used = 6;
    constexpr int hc = 4;
    constexpr int64_t kTapStride = 2052;
    const float qnan = std::nanf("");
    const float infv = INFINITY;

    std::vector<uint32_t> tx[3][2], flg[3][2];
    for (int rk = 0; rk < 3; ++rk)
        for (int s = 0; s < 2; ++s) {
            tx[rk][s].assign(size_t(rows) * 1024u, 0u);
            flg[rk][s].assign(size_t(rows) * size_t(kSymTp3FlagStride), 0u);
        }
    uint32_t seq[3] = {0, 0, 0}, done[3] = {0, 0, 0};

    uint32_t seed = 2026u + (USE_I8 ? 99u : 0u);
    std::vector<float> fo[3], sg[3], d_buf[3], wts[3];
    std::vector<int32_t> ids[3];
    std::vector<float> exact_sum(size_t(rows) * 2048u, 0.0f);

    for (int rk = 0; rk < 3; ++rk) {
        const bool run_sh = (rk != 2);
        fo[rk].assign(size_t(rows) * 2048u, run_sh ? 0.0f : qnan);
        sg[rk].assign(size_t(rows), run_sh ? 0.0f : qnan);
        d_buf[rk].assign(size_t(rows * n_used) * 2048u, 0.0f);
        wts[rk].assign(size_t(rows * n_used), 0.0f);
        ids[rk].assign(size_t(rows * n_used), -1);
        for (int r = 0; r < rows; ++r) {
            if (run_sh) {
                sg[rk][size_t(r)] = rand_sym(seed, 1.5f);
                const float gate = 1.0f / (1.0f + std::exp(-sg[rk][size_t(r)]));
                for (int c = 0; c < 2048; ++c) {
                    const float v = rand_sym(seed, 0.7f);
                    fo[rk][size_t(r) * 2048u + size_t(c)] = v;
                    exact_sum[size_t(r) * 2048u + size_t(c)] += v * gate;
                }
            } else {
                // Poison Rank 2 fo with NaN and Inf!
                for (int c = 0; c < 2048; ++c) fo[rk][size_t(r) * 2048u + size_t(c)] = (c & 1) ? qnan : infv;
                sg[rk][size_t(r)] = qnan;
            }
            const int target_rem = (rk == 0) ? 1 : (rk == 1 ? 2 : 0);
            for (int k = 0; k < n_used; ++k) {
                const int eid = k;
                const bool owned = ((eid % 3) == target_rem);
                ids[rk][size_t(r * n_used + k)] = owned ? eid : -1;
                wts[rk][size_t(r * n_used + k)] = owned ? (0.2f + 0.05f * k) : 0.0f;
                for (int c = 0; c < 2048; ++c) {
                    const float dv = owned ? rand_sym(seed, 0.6f) : qnan; // poison ids<0 with NaN!
                    d_buf[rk][size_t(r * n_used + k) * 2048u + size_t(c)] = dv;
                    if (owned) exact_sum[size_t(r) * 2048u + size_t(c)] += wts[rk][size_t(r * n_used + k)] * dv;
                }
            }
        }
    }

    std::vector<float> r_init(size_t(rows) * hc * 2048u, 0.0f);
    std::vector<float> inject(size_t(rows) * hc, 0.0f);
    for (auto& v : r_init) v = rand_sym(seed, 0.4f);
    for (auto& v : inject) v = rand_sym(seed, 1.0f);

    std::vector<float> r_io[3] = {r_init, r_init, r_init};
    std::vector<float> tap[3] = {
        std::vector<float>(size_t(rows) * size_t(kTapStride), -777.0f),
        std::vector<float>(size_t(rows) * size_t(kTapStride), -777.0f),
        std::vector<float>(size_t(rows) * size_t(kTapStride), -777.0f),
    };

    for (int row = 0; row < rows; ++row) {
        auto run_rk = [&](int rk) {
            const int pa = (rk + 1) % 3;
            const int pb = (rk + 2) % 3;
            const int run_sh = (rk != 2) ? 1 : 0;
            const float* fo_p = (rk == 2 && rank2_null_fo) ? nullptr : fo[rk].data();
            const float* sg_p = (rk == 2 && rank2_null_fo) ? nullptr : sg[rk].data();
            launch_cta_256(unsigned(row), unsigned(rows), [&]() {
                if constexpr (USE_I8) {
                    tp3_sim::sym_tp3_moe_combine_ar_gr_write_perrow_i8g256_kernel(
                        rk, run_sh, r_io[rk].data(), fo_p, sg_p, d_buf[rk].data(),
                        wts[rk].data(), ids[rk].data(), inject.data(), tap[rk].data(), kTapStride,
                        tx[rk][0].data(), tx[rk][1].data(),
                        tx[pa][0].data(), tx[pa][1].data(),
                        tx[pb][0].data(), tx[pb][1].data(),
                        flg[rk][0].data(), flg[rk][1].data(),
                        flg[pa][0].data(), flg[pa][1].data(),
                        flg[pb][0].data(), flg[pb][1].data(),
                        &seq[rk], &done[rk], n_used, hc, rows);
                } else {
                    tp3_sim::sym_tp3_moe_combine_ar_gr_write_perrow_fp16_kernel(
                        rk, run_sh, r_io[rk].data(), fo_p, sg_p, d_buf[rk].data(),
                        wts[rk].data(), ids[rk].data(), inject.data(), tap[rk].data(), kTapStride,
                        tx[rk][0].data(), tx[rk][1].data(),
                        tx[pa][0].data(), tx[pa][1].data(),
                        tx[pb][0].data(), tx[pb][1].data(),
                        flg[rk][0].data(), flg[rk][1].data(),
                        flg[pa][0].data(), flg[pa][1].data(),
                        flg[pb][0].data(), flg[pb][1].data(),
                        &seq[rk], &done[rk], n_used, hc, rows);
                }
            });
        };
        std::thread t0(run_rk, 0), t1(run_rk, 1), t2(run_rk, 2);
        t0.join(); t1.join(); t2.join();
    }

    for (float v : r_io[0]) {
        if (!std::isfinite(v)) { std::printf("FAIL[%s] NaN/Inf leaked into r_io!\n", tag); return false; }
    }
    if (!bit_eq_vec_f32(tag, r_io[0], r_io[1]) || !bit_eq_vec_f32(tag, r_io[0], r_io[2])) return false;
    if (!bit_eq_vec_f32(tag, tap[0], tap[1]) || !bit_eq_vec_f32(tag, tap[0], tap[2])) return false;
    for (int r = 0; r < rows; ++r) {
        for (int c = 2048; c < int(kTapStride); ++c) {
            if (tap[0][size_t(r) * size_t(kTapStride) + size_t(c)] != -777.0f) {
                std::printf("FAIL[%s] tap_out guard sentinel stomped\n", tag);
                return false;
            }
        }
    }
    double se = 0.0, sref = 0.0;
    for (int r = 0; r < rows; ++r) {
        const float gw = 2.0f / (1.0f + std::exp(-inject[size_t(r) * 4u] * 0.25f));
        for (int c = 0; c < 2048; ++c) {
            const size_t ro = size_t(r) * 4u * 2048u + size_t(c);
            const double got = double(r_io[0][ro] - r_init[ro]) / double(gw);
            const double ref = double(exact_sum[size_t(r) * 2048u + size_t(c)]);
            se += (got - ref) * (got - ref);
            sref += ref * ref;
        }
    }
    const double rmse = std::sqrt(se / std::max(sref, 1e-12));
    if (!(rmse <= (USE_I8 ? 0.008 : 0.0015))) {
        std::printf("FAIL[%s] MoE RMSE=%g\n", tag, rmse);
        return false;
    }
    return true;
}

// ============================================================================
// T3: 2-Bank Split-Phase Ping-Pong (4 Rounds, Interleaved Bank A rows=8 & Bank B rows=4)
//     Push(A) -> Push(B) -> WaitReduce(A) -> WaitReduce(B)
//     Verifies 0 deadlock, 0 cross-bank clobber, exact seq/done, and 0-ULP 3-rank GR-Prep!
// ============================================================================
template <bool USE_I8>
static bool test_t3_2bank_pingpong(const char* tag) {
    constexpr int rows_b[2] = {8, 4};
    constexpr int kSegG = 16; // G=128
    constexpr float eps = 1e-6f;

    std::vector<uint32_t> tx[3][2][2], loc[3][2][2], flg[3][2][2];
    for (int rk = 0; rk < 3; ++rk)
        for (int b = 0; b < 2; ++b)
            for (int s = 0; s < 2; ++s) {
                tx[rk][b][s].assign(size_t(kSymTp3MaxRows) * 1024u, 0u);
                loc[rk][b][s].assign(size_t(kSymTp3MaxRows) * 1024u, 0u);
                flg[rk][b][s].assign(size_t(kSymTp3MaxRows) * size_t(kSymTp3FlagStride), 0u);
            }
    uint32_t pseq[3][2]{}, pdone[3][2]{}, wseq[3][2]{}, wdone[3][2]{};

    std::vector<float> w_norm(4u * 2048u, 1.0f);
    uint32_t seed = 4040u + (USE_I8 ? 313u : 0u);
    for (auto& v : w_norm) v = 0.8f + 0.4f * std::fabs(rand_sym(seed, 1.0f));

    for (int round = 0; round < 4; ++round) {
        // Distinct payloads for Bank A (rows=8) and Bank B (rows=4), with non-assoc traps in BOTH banks!
        std::vector<float> bo[2][3];
        std::vector<float> r_init[2], inj[2];
        std::vector<float> r_io[2][3], gr_xn[2][3], seg_sc[2][3], seg_gsum[2][3];
        std::vector<uint32_t> seg_u32[2][3];
        std::vector<int32_t> seg_xsum[2][3];

        for (int b = 0; b < 2; ++b) {
            const int rows = rows_b[b];
            r_init[b].assign(size_t(rows) * 4u * 2048u, 0.0f);
            inj[b].assign(size_t(rows) * 4u, 0.0f);
            for (auto& v : r_init[b]) v = rand_sym(seed, 0.5f);
            for (auto& v : inj[b]) v = rand_sym(seed, 1.0f);
            for (int rk = 0; rk < 3; ++rk) {
                bo[b][rk].assign(size_t(rows) * 2048u, 0.0f);
                for (int r = 0; r < rows; ++r)
                    for (int c = 0; c < 2048; ++c)
                        bo[b][rk][size_t(r) * 2048u + size_t(c)] =
                            (b == 0 ? 1.0f : -1.0f) * (0.5f + 0.1f * round) * rand_sym(seed, 1.0f);
                // Non-assoc trap in row 0 of BOTH banks
                if (rk == 0) bo[b][rk][0] = 32768.0f;
                if (rk == 1) bo[b][rk][0] = -32768.0f;
                if (rk == 2) {
                    for (int c = 0; c < 256; ++c) bo[b][rk][size_t(c)] = 0.0009765625f;
                }
                if (rk == 0 || rk == 1) {
                    for (int c = 1; c < 256; ++c) bo[b][rk][size_t(c)] = 0.0f;
                }
                r_io[b][rk] = r_init[b];
                gr_xn[b][rk].assign(size_t(rows) * 4u * 2048u, 0.0f);
                seg_u32[b][rk].assign(4u * size_t(rows) * 512u, 0u);
                seg_sc[b][rk].assign(4u * size_t(rows), 0.0f);
                seg_gsum[b][rk].assign(4u * size_t(rows) * kSegG, 0.0f);
                seg_xsum[b][rk].assign(4u * size_t(rows), 0);
            }
        }

        // Phase 1: Interleaved Push(A) then Push(B) on all 3 ranks (non-blocking, 0 spin!)
        auto do_push = [&](int b) {
            const int rows = rows_b[b];
            auto run_rk = [&](int rk) {
                for (int row = 0; row < rows; ++row) {
                    launch_cta_256(unsigned(row), unsigned(rows), [&]() {
                        if constexpr (USE_I8) {
                            tp3_sim::sym_tp3_push_attn_ar_i8g256_kernel(
                                bo[b][rk].data(),
                                tx[rk][b][0].data(), tx[rk][b][1].data(),
                                loc[rk][b][0].data(), loc[rk][b][1].data(),
                                flg[rk][b][0].data(), flg[rk][b][1].data(),
                                &pseq[rk][b], &pdone[rk][b], rows);
                        } else {
                            tp3_sim::sym_tp3_push_attn_ar_fp16_kernel(
                                bo[b][rk].data(),
                                tx[rk][b][0].data(), tx[rk][b][1].data(),
                                loc[rk][b][0].data(), loc[rk][b][1].data(),
                                flg[rk][b][0].data(), flg[rk][b][1].data(),
                                &pseq[rk][b], &pdone[rk][b], rows);
                        }
                    });
                }
            };
            std::thread t0(run_rk, 0), t1(run_rk, 1), t2(run_rk, 2);
            t0.join(); t1.join(); t2.join();
        };

        // Phase 2: Interleaved WaitReduce(A) then WaitReduce(B) on all 3 ranks!
        auto do_wait = [&](int b) {
            const int rows = rows_b[b];
            auto run_rk = [&](int rk) {
                const int pa = (rk + 1) % 3;
                const int pb = (rk + 2) % 3;
                const uint32_t* s0_0 = (rk == 0) ? loc[0][b][0].data() : tx[0][b][0].data();
                const uint32_t* s0_1 = (rk == 0) ? loc[0][b][1].data() : tx[0][b][1].data();
                const uint32_t* s1_0 = (rk == 1) ? loc[1][b][0].data() : tx[1][b][0].data();
                const uint32_t* s1_1 = (rk == 1) ? loc[1][b][1].data() : tx[1][b][1].data();
                const uint32_t* s2_0 = (rk == 2) ? loc[2][b][0].data() : tx[2][b][0].data();
                const uint32_t* s2_1 = (rk == 2) ? loc[2][b][1].data() : tx[2][b][1].data();
                for (int row = 0; row < rows; ++row) {
                    launch_cta_256(unsigned(row), unsigned(rows), [&]() {
                        if constexpr (USE_I8) {
                            tp3_sim::sym_tp3_wait_reduce_gr_prep_i8g256_kernel<128>(
                                r_io[b][rk].data(), inj[b].data(), w_norm.data(),
                                gr_xn[b][rk].data(), seg_u32[b][rk].data(), seg_sc[b][rk].data(),
                                seg_gsum[b][rk].data(), seg_xsum[b][rk].data(),
                                s0_0, s0_1, s1_0, s1_1, s2_0, s2_1,
                                flg[pa][b][0].data(), flg[pa][b][1].data(),
                                flg[pb][b][0].data(), flg[pb][b][1].data(),
                                &wseq[rk][b], &wdone[rk][b], rows, eps);
                        } else {
                            tp3_sim::sym_tp3_wait_reduce_gr_prep_fp16_kernel<128>(
                                r_io[b][rk].data(), inj[b].data(), w_norm.data(),
                                gr_xn[b][rk].data(), seg_u32[b][rk].data(), seg_sc[b][rk].data(),
                                seg_gsum[b][rk].data(), seg_xsum[b][rk].data(),
                                s0_0, s0_1, s1_0, s1_1, s2_0, s2_1,
                                flg[pa][b][0].data(), flg[pa][b][1].data(),
                                flg[pb][b][0].data(), flg[pb][b][1].data(),
                                &wseq[rk][b], &wdone[rk][b], rows, eps);
                        }
                    });
                }
            };
            std::thread t0(run_rk, 0), t1(run_rk, 1), t2(run_rk, 2);
            t0.join(); t1.join(); t2.join();
        };

        // True split-phase interleaved sequence: Push(A) -> Push(B) -> Wait(A) -> Wait(B)
        do_push(0);
        do_push(1);
        do_wait(0);
        do_wait(1);

        // Verify independent seq counters & 0-ULP 3-rank equality on BOTH banks
        for (int b = 0; b < 2; ++b) {
            for (int rk = 0; rk < 3; ++rk) {
                if (pseq[rk][b] != uint32_t(round + 1) || wseq[rk][b] != uint32_t(round + 1) ||
                    pdone[rk][b] != 0u || wdone[rk][b] != 0u) {
                    std::printf("FAIL[%s] bank=%d rk=%d seq mismatch\n", tag, b, rk);
                    return false;
                }
            }
            if (!bit_eq_vec_f32(tag, r_io[b][0], r_io[b][1]) || !bit_eq_vec_f32(tag, r_io[b][0], r_io[b][2])) return false;
            if (!bit_eq_vec_f32(tag, gr_xn[b][0], gr_xn[b][1]) || !bit_eq_vec_f32(tag, gr_xn[b][0], gr_xn[b][2])) return false;
            if (!bit_eq_vec_pod(tag, seg_u32[b][0], seg_u32[b][1]) || !bit_eq_vec_pod(tag, seg_u32[b][0], seg_u32[b][2])) return false;
            if (!bit_eq_vec_f32(tag, seg_sc[b][0], seg_sc[b][1]) || !bit_eq_vec_f32(tag, seg_sc[b][0], seg_sc[b][2])) return false;
            if (!bit_eq_vec_f32(tag, seg_gsum[b][0], seg_gsum[b][1]) || !bit_eq_vec_f32(tag, seg_gsum[b][0], seg_gsum[b][2])) return false;
            if (!bit_eq_vec_pod(tag, seg_xsum[b][0], seg_xsum[b][1]) || !bit_eq_vec_pod(tag, seg_xsum[b][0], seg_xsum[b][2])) return false;

            // Verify no cross-bank corruption on row 0 col 0 (must equal r_init + gw * 2^-10)
            const float gw0 = 2.0f / (1.0f + std::exp(-inj[b][0] * 0.25f));
            const float exp0 = std::fma(0.0009765625f, gw0, r_init[b][0]);
            if (std::fabs(r_io[b][0][0] - exp0) > 1e-6f) {
                std::printf("FAIL[%s] bank=%d round=%d non-assoc/clobber got=%g exp=%g\n",
                            tag, b, round, r_io[b][0][0], exp0);
                return false;
            }
        }
    }
    return true;
}

// ============================================================================
// T4: 3-Way LM-Head Argmax Tie-Break (Cross-Zone Draft vs Tail + Equal 3-Way Tie)
// ============================================================================
static bool test_t4_lmhead_tie_break() {
    const SymTp3VocabLayout V = sym_tp3_make_vocab_layout(248320, 131072);
    constexpr int rows = 3;
    constexpr int num_blocks = 8;

    std::vector<float> bmax[3], bsum[3];
    std::vector<int32_t> bidx[3];
    for (int rk = 0; rk < 3; ++rk) {
        bmax[rk].assign(size_t(rows * num_blocks), -10.0f);
        bsum[rk].assign(size_t(rows * num_blocks), 1.0f);
        bidx[rk].assign(size_t(rows * num_blocks), 0);
    }

    // Row 0: Cross-zone exact tie!
    //   Rank 0 puts max=9.5f at local_row = local_draft[0] + 100 -> global = tail_start[0] + 100 = 131172
    //   Rank 1 puts max=9.5f at local_row = local_draft[1] + 50  -> global = tail_start[1] + 50  = 170226
    //   Rank 2 puts max=9.5f at local_row = 7                    -> global = draft_start[2] + 7  = 87431 (SMALLEST!)
    //   A broken rank-order tie-breaker picks Rank 0 (131172) instead of Rank 2 (87431)!
    bmax[0][0 * num_blocks + 3] = 9.5f; bidx[0][0 * num_blocks + 3] = V.local_draft[0] + 100; bsum[0][0 * num_blocks + 3] = 2.0f;
    bmax[1][0 * num_blocks + 2] = 9.5f; bidx[1][0 * num_blocks + 2] = V.local_draft[1] + 50;  bsum[1][0 * num_blocks + 2] = 3.0f;
    bmax[2][0 * num_blocks + 5] = 9.5f; bidx[2][0 * num_blocks + 5] = 7;                      bsum[2][0 * num_blocks + 5] = 5.0f;

    // Row 1: All-3 exact tie in draft zone -> Rank 0 global_tok = 42 wins
    bmax[0][1 * num_blocks + 1] = 7.25f; bidx[0][1 * num_blocks + 1] = 42;
    bmax[1][1 * num_blocks + 1] = 7.25f; bidx[1][1 * num_blocks + 1] = 10; // global 43722
    bmax[2][1 * num_blocks + 1] = 7.25f; bidx[2][1 * num_blocks + 1] = 0;  // global 87424

    // Row 2: Rank 1 strictly wins at exact draft/tail boundary local_row = local_draft[1] - 1
    bmax[0][2 * num_blocks + 0] = 4.0f;  bidx[0][2 * num_blocks + 0] = 0;
    bmax[1][2 * num_blocks + 4] = 12.5f; bidx[1][2 * num_blocks + 4] = V.local_draft[1] - 1;
    bmax[2][2 * num_blocks + 7] = 11.0f; bidx[2][2 * num_blocks + 7] = 0;

    std::vector<tp3_sim::SymTp3LmPartial> lm_buf[3][2];
    std::vector<uint32_t> lm_flg[3][2];
    for (int rk = 0; rk < 3; ++rk)
        for (int s = 0; s < 2; ++s) {
            lm_buf[rk][s].assign(size_t(rows), {});
            lm_flg[rk][s].assign(size_t(rows) * size_t(kSymTp3FlagStride), 0u);
        }
    uint32_t seq[3] = {0, 0, 0}, done[3] = {0, 0, 0};
    U3LikeliestOut out[3][rows]{};

    for (int row = 0; row < rows; ++row) {
        auto run_rk = [&](int rk) {
            const int pa = (rk + 1) % 3;
            const int pb = (rk + 2) % 3;
            launch_cta_256(unsigned(row), unsigned(rows), [&]() {
                tp3_sim::sym_tp3_lmhead_reduce_merge_perrow_kernel(
                    bmax[rk].data(), bidx[rk].data(), bsum[rk].data(),
                    num_blocks, rows, rk,
                    V.local_draft[rk], V.draft_start[rk], V.tail_start[rk],
                    lm_buf[rk][0].data(), lm_buf[rk][1].data(),
                    lm_buf[0][0].data(), lm_buf[0][1].data(),
                    lm_buf[1][0].data(), lm_buf[1][1].data(),
                    lm_buf[2][0].data(), lm_buf[2][1].data(),
                    lm_flg[rk][0].data(), lm_flg[rk][1].data(),
                    lm_flg[pa][0].data(), lm_flg[pa][1].data(),
                    lm_flg[pb][0].data(), lm_flg[pb][1].data(),
                    &seq[rk], &done[rk], out[rk]);
            });
        };
        std::thread t0(run_rk, 0), t1(run_rk, 1), t2(run_rk, 2);
        t0.join(); t1.join(); t2.join();
    }

    const int32_t exp_tok[rows] = {
        V.draft_start[2] + 7,
        V.draft_start[0] + 42,
        V.draft_start[1] + V.local_draft[1] - 1,
    };
    for (int r = 0; r < rows; ++r) {
        for (int rk = 0; rk < 3; ++rk) {
            if (out[rk][r].token != exp_tok[r]) {
                std::printf("FAIL[LMHEAD] row=%d rk=%d got=%d exp=%d\n", r, rk, out[rk][r].token, exp_tok[r]);
                return false;
            }
            if (rk > 0 && std::memcmp(&out[0][r], &out[rk][r], sizeof(U3LikeliestOut)) != 0) {
                std::printf("FAIL[LMHEAD] row=%d 0-ULP prob/tok mismatch rk=%d\n", r, rk);
                return false;
            }
        }
    }
    return true;
}

// ============================================================================
// T5: Mod-3 Expert Filter Kernel Completeness (256 experts + negative sentinels)
// ============================================================================
static bool test_t5_filter_mod3() {
    constexpr int N = 260;
    std::vector<int32_t> base_ids(N);
    std::vector<float> base_wts(N, 0.5f);
    for (int i = 0; i < 256; ++i) base_ids[size_t(i)] = i;
    base_ids[256] = -1; base_ids[257] = -3; base_ids[258] = -2; base_ids[259] = 0;

    int owned_cnt[3] = {0, 0, 0};
    for (int rem = 0; rem < 3; ++rem) {
        auto ids = base_ids;
        auto wts = base_wts;
        for (unsigned bx = 0; bx < 2u; ++bx) {
            launch_cta_256(bx, 2u, [&]() {
                tp3_sim::sym_tp3_filter_experts_mod3_kernel(ids.data(), wts.data(), N, rem);
            });
        }
        for (int i = 0; i < 256; ++i) {
            const bool keep = ((i % 3) == rem);
            if (keep && (ids[size_t(i)] != i || wts[size_t(i)] != 0.5f)) {
                std::printf("FAIL[MOD3] rem=%d dropped owned eid=%d\n", rem, i);
                return false;
            }
            if (!keep && (ids[size_t(i)] != -1 || wts[size_t(i)] != 0.0f)) {
                std::printf("FAIL[MOD3] rem=%d kept foreign eid=%d\n", rem, i);
                return false;
            }
            if (keep) owned_cnt[rem]++;
        }
        for (int i = 256; i < 259; ++i) {
            if (ids[size_t(i)] != -1 || wts[size_t(i)] != 0.0f) {
                std::printf("FAIL[MOD3] rem=%d kept negative sentinel\n", rem);
                return false;
            }
        }
    }
    if (owned_cnt[0] != 86 || owned_cnt[1] != 85 || owned_cnt[2] != 85) {
        std::printf("FAIL[MOD3] counts=%d,%d,%d\n", owned_cnt[0], owned_cnt[1], owned_cnt[2]);
        return false;
    }
    return true;
}

int main() {
    if (!test_t1_sync_ar<false>("T1_FP16_R4", 4)) return 1;
    if (!test_t1_sync_ar<true> ("T1_I8G256_R4", 4)) return 2;
    if (!test_t2_moe_combine_poison<false>("T2_MOE_FP16_NAN", 3, false)) return 3;
    if (!test_t2_moe_combine_poison<false>("T2_MOE_FP16_NULL", 2, true)) return 4;
    if (!test_t2_moe_combine_poison<true> ("T2_MOE_I8_NAN", 3, false)) return 5;
    if (!test_t3_2bank_pingpong<false>("T3_PP_FP16")) return 6;
    if (!test_t3_2bank_pingpong<true> ("T3_PP_I8G256")) return 7;
    if (!test_t4_lmhead_tie_break()) return 8;
    if (!test_t5_filter_mod3()) return 9;
    std::printf("LIVE_R21C_TP3_256T_ALL_OK\n");
    return 0;
}
"""


def run_r3_live_3rank_256t_sim(hpp_src: str, hip_src: str, sanitize: bool = True) -> List[Finding]:
    dev_code, derr = _extract_device_section_for_host_sim(hip_src)
    if derr:
        return [Finding("R3_EXTRACT_FAIL", derr)]
    dev_code = _rewrite_shared_to_cta_ctx(dev_code)
    # Upgrade flag load/store in hostified simulation to C++20 std::atomic_ref acquire/release
    dev_code = re.sub(
        r"inline\s+void\s+sym_tp3_store_flag_rel\s*\([^)]*\)\s*\{[^}]*\}",
        "inline void sym_tp3_store_flag_rel(volatile uint32_t* flag_ptr, uint32_t val) { sim_flag_store_rel(flag_ptr, val); }",
        dev_code,
    )
    dev_code = re.sub(
        r"inline\s+uint32_t\s+sym_tp3_load_flag_acq\s*\([^)]*\)\s*\{[^}]*\}",
        "inline uint32_t sym_tp3_load_flag_acq(volatile uint32_t* flag_ptr) { return sim_flag_load_acq(flag_ptr); }",
        dev_code,
    )
    cpp = R3_CPP_HARNESS.replace("__EXTRACTED_DEVICE_CODE__", dev_code)

    with tempfile.TemporaryDirectory(prefix="r21c_r3_") as td:
        td_p = Path(td)
        (td_p / "musa_sym_tp3.hpp").write_text(hpp_src)
        src_p = td_p / "sim_tp3.cpp"
        bin_p = td_p / "sim_tp3"
        src_p.write_text(cpp)
        cmd = ["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", f"-I{td_p}", str(src_p), "-o", str(bin_p)]
        if sanitize:
            cmd.insert(5, "-fsanitize=address,undefined")
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if cp.returncode != 0:
            return [Finding("R3_COMPILE_FAIL", cp.stderr[:2200])]
        rp = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=120)
        if rp.returncode != 0 or "LIVE_R21C_TP3_256T_ALL_OK" not in rp.stdout:
            return [Finding("R3_SIM_FAIL", f"rc={rp.returncode}\nout={rp.stdout[:1200]}\nerr={rp.stderr[:1200]}")]
    return []


# ============================================================================
# R4: Live hipcc --offload-arch=gfx1030 ISA Hard Gates
# ============================================================================
@dataclass(frozen=True)
class IsaStats:
    vgpr: int
    sgpr: int
    vgpr_spill: int
    sgpr_spill: int
    lds: int
    priv: int
    flat: int
    s_trap: int
    s_sleep: int
    s_memrealtime: int
    glc_x4: int
    glc_x2: int
    glc_x1: int
    clock64: int


def parse_gfx1030_isa(asm_text: str) -> Dict[str, IsaStats]:
    out: Dict[str, IsaStats] = {}
    blocks = re.findall(
        r"-\s+\.(?:agpr_count|args):.*?(?=\n\s*-\s+\.(?:agpr_count|args):|\namdhsa\.target:|\namdhsa\.version:|\Z)",
        asm_text, re.S,
    )
    for blk in blocks:
        m_nm = re.search(r"\.name:\s+([^\s]+)", blk)
        if not m_nm:
            continue
        kname = m_nm.group(1).strip()

        def gi(key: str) -> int:
            m = re.search(rf"\.{key}:\s+(\d+)", blk)
            return int(m.group(1)) if m else 0

        m_body = re.search(rf"^{re.escape(kname)}:[ \t]*(?:;[^\n]*)?\n(.*?)(?:^\.Lfunc_end|\Z)", asm_text, re.M | re.S)
        body = m_body.group(1) if m_body else ""
        out[kname] = IsaStats(
            vgpr=gi("vgpr_count"),
            sgpr=gi("sgpr_count"),
            vgpr_spill=gi("vgpr_spill_count"),
            sgpr_spill=gi("sgpr_spill_count"),
            lds=gi("group_segment_fixed_size"),
            priv=gi("private_segment_fixed_size"),
            flat=len(re.findall(r"\bflat_(?:load|store|atomic)\w*", body)),
            s_trap=len(re.findall(r"\bs_trap\b", body)),
            s_sleep=len(re.findall(r"\bs_sleep\b", body)),
            s_memrealtime=len(re.findall(r"\bs_memrealtime\b", body)),
            glc_x4=len(re.findall(r"\bglobal_load_dwordx4\b[^\n]*\bglc\b", body)),
            glc_x2=len(re.findall(r"\bglobal_load_dwordx2\b[^\n]*\bglc\b", body)),
            glc_x1=len(re.findall(r"\bglobal_load_dword\b[^\n]*\bglc\b", body)),
            clock64=len(re.findall(r"\bs_memtime\b", body)),
        )
    return out


# (kernel_substring, needs_wait, need_glc_kind: ""|"x4"|"x2"|"x1")
EXPECTED_ISA_KERNELS: Tuple[Tuple[str, bool, str], ...] = (
    ("sym_tp3_allreduce_perrow_fp16_kernel", True, "x4"),
    ("sym_tp3_allreduce_perrow_i8g256_kernel", True, "x2"),
    ("sym_tp3_allreduce_bulk_fp16_kernel", True, "x4"),
    ("sym_tp3_allreduce_perrow_fp16_gr_prep_kernelILi64", True, "x4"),
    ("sym_tp3_allreduce_perrow_fp16_gr_prep_kernelILi128", True, "x4"),
    ("sym_tp3_allreduce_perrow_i8g256_gr_prep_kernelILi64", True, "x2"),
    ("sym_tp3_allreduce_perrow_i8g256_gr_prep_kernelILi128", True, "x2"),
    ("sym_tp3_moe_combine_ar_gr_write_perrow_fp16_kernel", True, "x4"),
    ("sym_tp3_moe_combine_ar_gr_write_perrow_i8g256_kernel", True, "x2"),
    ("sym_tp3_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernelILi64", True, "x4"),
    ("sym_tp3_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernelILi128", True, "x4"),
    ("sym_tp3_moe_combine_ar_gr_write_perrow_i8g256_gr_prep_kernelILi64", True, "x2"),
    ("sym_tp3_moe_combine_ar_gr_write_perrow_i8g256_gr_prep_kernelILi128", True, "x2"),
    ("sym_tp3_push_attn_ar_fp16_kernel", False, ""),
    ("sym_tp3_push_attn_ar_i8g256_kernel", False, ""),
    ("sym_tp3_push_moe_combine_ar_fp16_kernel", False, ""),
    ("sym_tp3_push_moe_combine_ar_i8g256_kernel", False, ""),
    ("sym_tp3_wait_reduce_inplace_fp16_kernel", True, "x4"),
    ("sym_tp3_wait_reduce_inplace_i8g256_kernel", True, "x2"),
    ("sym_tp3_wait_reduce_gr_write_fp16_kernel", True, "x4"),
    ("sym_tp3_wait_reduce_gr_write_i8g256_kernel", True, "x2"),
    ("sym_tp3_wait_reduce_gr_prep_fp16_kernelILi64", True, "x4"),
    ("sym_tp3_wait_reduce_gr_prep_fp16_kernelILi128", True, "x4"),
    ("sym_tp3_wait_reduce_gr_prep_i8g256_kernelILi64", True, "x2"),
    ("sym_tp3_wait_reduce_gr_prep_i8g256_kernelILi128", True, "x2"),
    ("sym_tp3_lmhead_reduce_merge_perrow_kernel", True, "x1"),
    ("sym_tp3_filter_experts_mod3_kernel", False, ""),
)


def run_r4_live_gfx1030_isa(hip_path: Path) -> Tuple[List[Finding], Dict[str, IsaStats]]:
    hipcc = Path("/opt/rocm/bin/hipcc")
    if not hipcc.exists():
        return [Finding("R4_HIPCC_MISSING", str(hipcc))], {}
    with tempfile.TemporaryDirectory(prefix="r21c_isa_") as td:
        out_s = Path(td) / "tp3.s"
        cmd = [
            str(hipcc), "-O3", "-std=c++20", "--offload-arch=gfx1030", "-S", "--cuda-device-only",
            "-DSTRATA_USE_HIP", "-D__HIP_PLATFORM_AMD__",
            f"-I{HIP_COMPAT_INC}", f"-I{UPSTREAM_INC}", f"-I{GM_SRC}",
            str(hip_path), "-o", str(out_s),
        ]
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if cp.returncode != 0:
            return [Finding("R4_HIPCC_FAIL", cp.stderr[:2200])], {}
        stats = parse_gfx1030_isa(out_s.read_text())

    findings: List[Finding] = []
    for ksub, needs_wait, glc_kind in EXPECTED_ISA_KERNELS:
        matches = [(nm, st) for nm, st in stats.items() if ksub in nm]
        if not matches:
            findings.append(Finding("R4_KERNEL_MISSING", f"missing kernel `{ksub}` in gfx1030 asm"))
            continue
        nm, st = matches[0]
        if st.vgpr <= 0 or st.vgpr > 64:
            findings.append(Finding("R4_VGPR_OVER_64", f"{ksub}: vgpr={st.vgpr} > 64"))
        if st.vgpr_spill != 0 or st.sgpr_spill != 0:
            findings.append(Finding("R4_SPILL_NONZERO", f"{ksub}: vgpr_spill={st.vgpr_spill} sgpr_spill={st.sgpr_spill}"))
        if st.priv != 0:
            findings.append(Finding("R4_PRIV_NONZERO", f"{ksub}: priv={st.priv}"))
        if st.flat != 0:
            findings.append(Finding("R4_FLAT_NONZERO", f"{ksub}: flat={st.flat}"))
        if st.s_trap != 0:
            findings.append(Finding("R4_TRAP_NONZERO", f"{ksub}: s_trap={st.s_trap}"))
        if st.clock64 != 0:
            findings.append(Finding("R4_CLOCK64_USED", f"{ksub}: s_memtime(clock64)={st.clock64}"))
        if needs_wait:
            if st.s_sleep < 1:
                findings.append(Finding("R4_MISSING_S_SLEEP", f"{ksub}: s_sleep={st.s_sleep} < 1"))
            if st.s_memrealtime < 1:
                findings.append(Finding("R4_MISSING_MEMREALTIME", f"{ksub}: s_memrealtime={st.s_memrealtime} < 1"))
        if glc_kind == "x4" and st.glc_x4 < 1:
            findings.append(Finding("R4_MISSING_GLC_X4", f"{ksub}: glc_x4={st.glc_x4} < 1"))
        elif glc_kind == "x2" and st.glc_x2 < 1:
            findings.append(Finding("R4_MISSING_GLC_X2", f"{ksub}: glc_x2={st.glc_x2} < 1"))
        elif glc_kind == "x1" and st.glc_x1 < 1:
            findings.append(Finding("R4_MISSING_GLC_X1", f"{ksub}: glc_x1={st.glc_x1} < 1"))
    return findings, stats


# ============================================================================
# R5: Self-Contained 14-Mutant Kill Matrix (Static + Live Env/Geom/Vocab + Live 3-Rank 256T)
# ============================================================================
def _sub_once(src: str, old: str, new: str) -> str:
    idx = src.find(old)
    if idx < 0:
        raise AssertionError(f"mutant anchor not found: {old!r}")
    return src[:idx] + new + src[idx + len(old):]


def _sub_regex_once(src: str, pat: str, repl: str) -> str:
    out, n = re.subn(pat, repl, src, count=1, flags=re.S)
    if n != 1:
        raise AssertionError(f"mutant regex anchor matched {n} times: {pat!r}")
    return out


class TestWaveR21cSymTp3Runtime(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp_exists = SRC_TP3_HPP.exists()
        cls.hip_exists = SRC_TP3_HIP.exists()
        cls.hpp_src = SRC_TP3_HPP.read_text() if cls.hpp_exists else ""
        cls.hip_src = SRC_TP3_HIP.read_text() if cls.hip_exists else ""

    def _require_sources(self) -> None:
        self.assertTrue(self.hpp_exists, f"RED: {SRC_TP3_HPP} does not exist yet")
        self.assertTrue(self.hip_exists, f"RED: {SRC_TP3_HIP} does not exist yet")

    def test_01_r1_env_geometry_vocab_live_cct(self) -> None:
        """{R1}: Live C++20 23-coord fail-closed env + Qwen4 TP3 geometry theorem + 4x 248320 vocab bijection."""
        self._require_sources()
        findings = run_r1_live_cct(self.hpp_src)
        self.assertEqual(findings, [], f"R1 live CCT failed: {findings}")

    def test_02_r2_coherent_host_and_musa_zero_leak(self) -> None:
        """{R1, R2}: 4-mode preprocessing, MUSA 0-pollution, Coherent-Host 0-P2P/0-D2D/0-clock64/64B stride."""
        self._require_sources()
        findings = audit_r2_contract(self.hpp_src, self.hip_src)
        self.assertEqual(findings, [], f"R2 contract audit failed: {findings}")

    def test_03_r3_live_3rank_256t_assoc_and_2bank_pingpong(self) -> None:
        """{R1, R2, R3}: Live 3-Rank x 256T ASan+UBSan non-assoc 0-ULP, Rank2 NaN/null skip, 2-Bank 4-round Ping-Pong, LM-Head tie-break, mod-3."""
        self._require_sources()
        findings = run_r3_live_3rank_256t_sim(self.hpp_src, self.hip_src, sanitize=True)
        self.assertEqual(findings, [], f"R3 live 3-Rank 256T simulation failed: {findings}")

    def test_04_r4_live_gfx1030_isa_hard_gates(self) -> None:
        """{R1, R2, R4}: Live hipcc gfx1030 ISA hard gates across all 27 TP3 kernel instantiations."""
        self._require_sources()
        findings, stats = run_r4_live_gfx1030_isa(SRC_TP3_HIP)
        self.assertEqual(findings, [], f"R4 live gfx1030 ISA gates failed: {findings}")
        self.assertGreaterEqual(len(stats), len(EXPECTED_ISA_KERNELS))

    def test_05_r5_golden_zero_fp_and_14_mutant_kill_matrix(self) -> None:
        """{R1..R5}: 0-FP baseline verification + 14/14 single-fault adversarial mutant kill matrix."""
        self._require_sources()
        # 1. Verify 0-FP on clean baseline
        self.assertEqual(run_r1_live_cct(self.hpp_src), [], "Golden R1 false positive")
        self.assertEqual(audit_r2_contract(self.hpp_src, self.hip_src), [], "Golden R2 false positive")
        self.assertEqual(run_r3_live_3rank_256t_sim(self.hpp_src, self.hip_src, sanitize=False), [], "Golden R3 false positive")

        # 2. 14 single-fault adversarial mutants covering every critical contract boundary
        # Each tuple: (name, target_stage: "R1"|"R2"|"R3", mutator(hpp, hip) -> (hpp', hip'), expected_rule_substr)
        mutants: List[Tuple[str, str, Callable[[str, str], Tuple[str, str]], str]] = [
            (
                "M01_ENV_INVALID_NO_ABORT",
                "R1",
                lambda h, c: (_sub_once(h, 'if (v[0] == \'1\' && v[1] == \'\\0\') return true;\n    std::fprintf',
                                        'if (v[0] == \'1\' && v[1] == \'\\0\') return true;\n    return false;\n    std::fprintf'), c),
                "R1_ENV_INVALID_NO_ABORT",
            ),
            (
                "M02_AR_FMT_ALLOW_I8G64",
                "R1",
                lambda h, c: (_sub_once(h, 'if (v[0] == \'i\' && v[1] == \'8\' && v[2] == \'g\' && v[3] == \'2\' && v[4] == \'5\' && v[5] == \'6\' && v[6] == \'\\0\') {',
                                        'if (v[0] == \'i\' && v[1] == \'8\') {'), c),
                "R1_ENV_INVALID_NO_ABORT",
            ),
            (
                "M03_GEOM_QSA_DROP_HEAD",
                "R1",
                lambda h, c: (_sub_once(h, "g.qsa_n_head = 4;", "g.qsa_n_head = 3;"), c),
                "R1_GEOM_FAIL",
            ),
            (
                "M04_VOCAB_DROP_64_ALIGN",
                "R1",
                lambda h, c: (_sub_once(h, "L.local_rows[r] = L.local_draft[r] + L.local_tail[r];",
                                        "L.local_rows[r] = L.local_draft[r] + L.local_tail[r] + (r == 0 ? 1 : (r == 2 ? -1 : 0));"), c),
                "R1_VOCAB_FAIL",
            ),
            (
                "M05_MUSA_LEAK_HEADER",
                "R2",
                lambda h, c: (_sub_once(h, "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)", "#if 1"), c),
                "R2_MUSA_POLLUTION",
            ),
            (
                "M06_USE_PEER_P2P_ACCESS",
                "R2",
                lambda h, c: (h, _sub_once(c, "hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent",
                                           "hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent; (void)hipDeviceEnablePeerAccess(1, 0)")),
                "R2_FORBIDDEN_PEER_ACCESS",
            ),
            (
                "M07_USE_CLOCK64_TIMEOUT",
                "R2",
                lambda h, c: (h, _sub_once(c, "const unsigned long long t0 = wall_clock64();",
                                           "const unsigned long long t0 = clock64();")),
                "R2_FORBIDDEN_CLOCK64",
            ),
            (
                "M08_DROP_S_SLEEP_BACKOFF",
                "R2",
                lambda h, c: (h, c.replace("__builtin_amdgcn_s_sleep(1);", "// removed sleep")),
                "R2_MISSING_S_SLEEP_1",
            ),
            (
                "M09_FLAG_STRIDE_4B",
                "R2",
                lambda h, c: (_sub_once(h, "constexpr int kSymTp3FlagStride = 16;", "constexpr int kSymTp3FlagStride = 1;"), c),
                "R2_FLAG_STRIDE_NOT_64B",
            ),
            (
                "M10_LIVE_SUM_ORDER_NON_ASSOC",
                "R3",
                lambda h, c: (h, _sub_regex_once(
                    c,
                    r"void\s+sym_tp3_order3_f4\s*\([^)]*\)\s*\{.*?\n\}",
                    "void sym_tp3_order3_f4(int rank, float4 my, float4 pa, float4 pb, float4& r0, float4& r1, float4& r2) { (void)rank; r0 = my; r1 = pa; r2 = pb; }",
                )),
                "R3_SIM_FAIL",
            ),
            (
                "M11_LIVE_RANK2_READS_SHARED_NAN",
                "R3",
                lambda h, c: (h, _sub_once(c, "if (run_shared && fo_partial && sg)", "if (fo_partial && sg)")),
                "R3_SIM_FAIL",
            ),
            (
                "M12_LIVE_IDS_NEG_ZERO_TIMES_NAN",
                "R3",
                lambda h, c: (h, _sub_once(c, "if (eid >= 0) {", "if (true) { (void)eid;")),
                "R3_SIM_FAIL",
            ),
            (
                "M13_LIVE_PREMATURE_SEQ_ADVANCE",
                "R3",
                lambda h, c: (h, _sub_regex_once(
                    c,
                    r"void\s+sym_tp3_advance_seq_last_cta\s*\([^)]*\)\s*\{.*?\n\}",
                    "void sym_tp3_advance_seq_last_cta(uint32_t* seq_ptr, uint32_t* done_cnt, uint32_t new_seq, uint32_t n_ctas) { (void)done_cnt; (void)n_ctas; *seq_ptr = new_seq; }",
                )),
                "R3_SIM_FAIL",
            ),
            (
                "M14_LIVE_LMHEAD_TIE_BREAK_LARGER_ID",
                "R3",
                lambda h, c: (h, _sub_once(
                    c,
                    "if (m1 > bm_f || (m1 == bm_f && i1 < bi_f)) { bm_f = m1; bi_f = i1; }\n            if (m2 > bm_f || (m2 == bm_f && i2 < bi_f)) { bm_f = m2; bi_f = i2; }",
                    "if (m1 > bm_f || (m1 == bm_f && i1 > bi_f)) { bm_f = m1; bi_f = i1; }\n            if (m2 > bm_f || (m2 == bm_f && i2 > bi_f)) { bm_f = m2; bi_f = i2; }",
                )),
                "R3_SIM_FAIL",
            ),
        ]

        escaped: List[str] = []
        for mname, stage, mut_fn, exp_rule in mutants:
            mh, mc = mut_fn(self.hpp_src, self.hip_src)
            if stage == "R1":
                res = run_r1_live_cct(mh)
            elif stage == "R2":
                res = audit_r2_contract(mh, mc)
            else:
                res = run_r3_live_3rank_256t_sim(mh, mc, sanitize=False)
            if not res or not any(exp_rule in f.rule_id for f in res):
                escaped.append(f"{mname}: wanted {exp_rule}, got {res}")
        self.assertEqual(escaped, [], "Mutants ESCAPED kill matrix:\n" + "\n".join(escaped))


if __name__ == "__main__":
    unittest.main()
