#!/usr/bin/env python3
"""Wave X38-1 Independent Adversarial TDD Verification Suite.

Target: `features/grouped-moe/src/imma_u4_experts.hip`
  `imma_u4_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel<HAS_SHARED, PREFETCH_W>`

Wave X38-1 splits the GU R16 SubR4 kernel's M-sub chunks into a branch-local
`if (m_sub <= 2)` fast path and `else` slow path so that `ag2`/`ag3` (and
`wg_it`) are never live across the fast path; this removes the V=50 -> <=48
4-Cluster occupancy cliff while preserving strict 0-ULP parity.

Ordered requirements (N = 3; full product with Algorithm G axes):
  R1_STATIC_BRANCH_SCOPE_GUARD_SYNC_AND_RESOURCE_AUDIT
  R2_POISONED_SM_256FIBER_FWD_REV_0ULP_ORACLE_WITH_MSUB_COVERAGE
  R3_SINGLE_FAULT_MUTANT_HUNT_EXACT_RULE_IDS

Algorithm G axes (crossed in R2):
  - m_sub chunk size in {1, 2} (fast branch) x {3, 4} (slow branch), plus
    multi-chunk experts (cnt 5,6,7,9,13,14,15,16) that exercise the inter-chunk
    convergent WAR barrier in the same CTA.
  - HAS_SHARED in {false, true}: shared slot chunking differs between legacy
    subr2 (2 rows/CTA) and new subr4 (4 rows/CTA); `m_sub` tails appear at
    n in {9, 10, 16} boundaries.
  - PREFETCH_W in {false, true}.
  - Scheduler direction in {Forward 0..255, Reverse 255..0}.
  - SMEM poison mode in {strict uninit detection (init=0, data=0xDEADBEEF),
    pre-poisoned init=1 (any read of unwritten sm.sp/sm.sx returns 0xDEADBEEF)}.

Pure local CPU (g++ -std=c++20 UBSan 256-fiber ucontext + ByteArena race/OOB
tracking). Never modifies source files; never touches remote GPU.
"""
from __future__ import annotations

import importlib.util
import pathlib
import re
import sys
import unittest
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
U4_SRC_PATH = HERE.parent / "src" / "imma_u4_experts.hip"

# Reuse proven 256-fiber C++20 UBSan prelude and source-slicing helpers from
# Wave X37-B (which reuses Wave X36-B / X12-B2 helpers; DRY).
_SPEC = importlib.util.spec_from_file_location(
    "x37b_helper_mod", HERE / "musa_wave_x37b_moe_r16_subr4_test.py"
)
assert _SPEC is not None
X37B = importlib.util.module_from_spec(_SPEC)
sys.modules["x37b_helper_mod"] = X37B
_SPEC.loader.exec_module(X37B)

strip_comments = X37B.strip_comments
preprocess_view = X37B.preprocess_view
MUSA_DEV_MACROS = X37B.MUSA_DEV_MACROS
extract_function_def = X37B.extract_function_def
find_local_stack_arrays = X37B.find_local_stack_arrays
measure_kernel_smem_gpp = X37B.measure_kernel_smem_gpp
find_matching_delim = X37B.find_matching_delim
SHFL_RE = X37B.SHFL_RE
BALLOT_RE = X37B.BALLOT_RE
ATOMIC_RE = X37B.ATOMIC_RE
FIBER_PRELUDE = X37B.FIBER_PRELUDE
compile_ubsan = X37B.compile_ubsan
rewrite_for_oracle = X37B.rewrite_for_oracle
parse_template_params = X37B.parse_template_params
parse_kernel_params = X37B.parse_kernel_params
build_kernel_call = X37B.build_kernel_call

# ---------------------------------------------------------------------------
# Contract-pinned symbol names
# ---------------------------------------------------------------------------
K_GU_SUBR4 = "imma_u4_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel"
K_GU_SUBR2 = "imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel"
K_PACK_PUT = "u4_r16_pack_put"
K_PACK_GET16 = "u4_r16_pack_get16"
K_PACK_GET32 = "u4_r16_pack_get32"
K_REDUCE4 = "u4_reduce4_u32_pair_smem"
K_TRY_SUBR4 = "imma_try_launch_moe_dedup_subr4_r16"

SMEM_CAP_BYTES = 2240


# ============================================================================
# R1 Static Audit
# ============================================================================
def _sp_slot_from_expr(expr: str) -> Optional[int]:
    """Map a canonical `sp_[gu][...]` index expression to its slot index 0..3."""
    e = re.sub(r"\s+", "", expr)
    m = re.fullmatch(r"(?:([0-9]+)\*32\+)?col(?:\+([0-9]+)\*32)?", e)
    if m:
        a = int(m.group(1)) if m.group(1) else 0
        b = int(m.group(2)) if m.group(2) else 0
        if a and b:
            return None
        return a + b
    if re.fullmatch(r"[0-9]+", e):
        v = int(e)
        return (v // 32) if (v % 32) == 0 else None
    m2 = re.fullmatch(r"([0-9]+)\*32", e)
    if m2:
        return int(m2.group(1))
    return None


def _guarded_by_m_sub(text: str, pos: int, cond_re: str) -> bool:
    """Return True if the write at `pos` is guarded by an `if (m_sub <cond>)`."""
    d = max(text.rfind(ch, 0, pos) for ch in ";{}")
    segment = text[d + 1 : pos]
    if re.search(r"if\s*\(\s*m_sub\s*" + cond_re + r"\s*\)", segment):
        return True
    # Block form: `if (m_sub ...) { ... write ... }`
    open_b = text.rfind("{", 0, pos)
    if open_b >= 0:
        prefix = text[max(0, open_b - 200) : open_b].rstrip()
        if re.search(r"if\s*\(\s*m_sub\s*" + cond_re + r"\s*\)\s*$", prefix):
            try:
                close_b = find_matching_delim(text, open_b, "{", "}")
                if pos < close_b:
                    return True
            except Exception:
                pass
    return False


def audit_r1_static(u4_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    gu = extract_function_def(dev, K_GU_SUBR4, required=False)
    if gu is None:
        return [("R1_GU_MISSING", f"{K_GU_SUBR4} missing")]

    # ---- Template/resource/API contract ----
    tps = [nm for nm, _ in parse_template_params(gu)]
    if "HAS_SHARED" not in tps or "PREFETCH_W" not in tps:
        errs.append(("R1_GU_TEMPLATE", f"{K_GU_SUBR4} must keep HAS_SHARED and PREFETCH_W template params (got {tps})"))
    header = gu[: gu.find("{")]
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", header):
        errs.append(("R1_GU_LAUNCH_BOUNDS", f"{K_GU_SUBR4} must declare __launch_bounds__(256, 4)"))
    if SHFL_RE.search(gu):
        errs.append(("R1_GU_SHFL_FORBIDDEN", f"{K_GU_SUBR4} uses forbidden __shfl*"))
    if BALLOT_RE.search(gu):
        errs.append(("R1_GU_BALLOT_FORBIDDEN", f"{K_GU_SUBR4} uses forbidden __ballot/__all/__any"))
    if ATOMIC_RE.search(gu):
        errs.append(("R1_GU_ATOMIC_FORBIDDEN", f"{K_GU_SUBR4} uses forbidden atomic*"))
    if find_local_stack_arrays(gu):
        errs.append(("R1_GU_LOCAL_ARRAY_FORBIDDEN", f"{K_GU_SUBR4} declares local stack array(s)"))
    try:
        sm = measure_kernel_smem_gpp(gu, "x38_1_gu_subr4")
        if sm.get(0, 999999) > SMEM_CAP_BYTES:
            errs.append(("R1_GU_SMEM_EXCEEDED", f"{K_GU_SUBR4} raw SMEM={sm.get(0)} B > {SMEM_CAP_BYTES} B"))
    except Exception as exc:
        errs.append(("R1_GU_SMEM_PROBE_FAIL", str(exc)))

    # Host wiring sanity (do not disconnect the kernel).
    if f"{K_GU_SUBR4}<" not in dev and f"{K_GU_SUBR4}<" not in u4_src:
        errs.append(("R1_GU_NOT_DISPATCHED", f"{K_GU_SUBR4} is not launched by host dispatcher"))
    else:
        host = extract_function_def(dev, K_TRY_SUBR4, required=False)
        if host is None or K_GU_SUBR4 not in host:
            errs.append(("R1_GU_NOT_DISPATCHED", f"{K_TRY_SUBR4} must still launch {K_GU_SUBR4}"))

    # ---- Locate `if (m_sub <= 2) { ... } else { ... }` ----
    m_br = re.search(r"\bif\s*\(\s*m_sub\s*<=\s*2\s*\)\s*\{", gu)
    if not m_br:
        errs.append(("R1_FAST_BRANCH_MISSING", "missing `if (m_sub <= 2) {` branch"))
        return errs
    fast_open = m_br.end() - 1
    try:
        fast_close = find_matching_delim(gu, fast_open, "{", "}")
    except Exception as exc:
        errs.append(("R1_FAST_BRANCH_UNTERMINATED", str(exc)))
        return errs

    # ---- No ag0..ag3 / wg_it live before the branch ----
    pre = gu[: m_br.start()]
    if re.search(r"\bag[0-3]\b", pre):
        errs.append(("R1_PREBRANCH_AG_LIVE", "ag0..ag3 declared/used before `if (m_sub <= 2)` branch"))
    if re.search(r"\bwg_it\b", pre):
        errs.append(("R1_PREBRANCH_WG_IT_LIVE", "wg_it declared/used before `if (m_sub <= 2)` branch"))

    # ---- Locate else branch ----
    m_else = re.match(r"\s*else\s*\{", gu[fast_close + 1 :])
    if not m_else:
        errs.append(("R1_SLOW_BRANCH_MISSING", "missing `else {` after fast branch"))
        return errs
    slow_open = fast_close + 1 + m_else.end() - 1
    try:
        slow_close = find_matching_delim(gu, slow_open, "{", "}")
    except Exception as exc:
        errs.append(("R1_SLOW_BRANCH_UNTERMINATED", str(exc)))
        return errs

    fast_body = gu[fast_open + 1 : fast_close]
    slow_body = gu[slow_open + 1 : slow_close]

    # ---- Fast branch contract ----
    if re.search(r"\bag2\b|\bag3\b", fast_body):
        errs.append(("R1_FAST_AG2_AG3_LEAK", "fast branch references ag2/ag3"))
    if not re.search(r"\bunsigned\s+int\b[^;]*\bag0\b[^;]*\bag1\b", fast_body):
        errs.append(("R1_FAST_DECLS_MISSING", "fast branch must declare branch-local ag0/ag1"))
    if not re.search(r"\bconst\s+uint4\s*\*\s*wg_it\b", fast_body):
        errs.append(("R1_FAST_DECLS_MISSING", "fast branch must declare branch-local wg_it"))

    fast_sp_matches = list(re.finditer(r"\bsp_(g|u)\s*\[\s*([^\]]+?)\s*\]", fast_body))
    # Residual alias guard: any sp_g/sp_u token not part of a parsed bracket write is suspicious.
    if len(re.findall(r"\bsp_[gu]\b", fast_body)) != len(fast_sp_matches):
        errs.append(("R1_FAST_SP_SLOT_FORBIDDEN", "fast branch aliases/references sp_g/sp_u outside allowed slot writes"))
    fast_seen: Dict[str, set] = {"g": set(), "u": set()}
    for m in fast_sp_matches:
        kind, expr = m.group(1), m.group(2)
        slot = _sp_slot_from_expr(expr)
        if slot is None or slot not in (0, 1):
            errs.append(("R1_FAST_SP_SLOT_FORBIDDEN", f"fast branch writes forbidden slot sp_{kind}[{expr}]"))
            continue
        fast_seen[kind].add(slot)
        if slot == 1 and not _guarded_by_m_sub(fast_body, m.start(), r"(?:==\s*2|>\s*1|>=\s*2)"):
            errs.append(("R1_FAST_SLOT1_UNGUARDED", f"fast branch sp_{kind}[{expr}] not guarded by m_sub==2/>1"))
    for k in ("g", "u"):
        if 0 not in fast_seen[k]:
            errs.append(("R1_FAST_SLOT0_MISSING", f"fast branch missing sp_{k} slot 0 write"))
        if 1 not in fast_seen[k]:
            errs.append(("R1_FAST_SLOT1_MISSING", f"fast branch missing sp_{k} slot 1 write"))

    # ---- Slow branch contract ----
    if not re.search(r"\bunsigned\s+int\b[^;]*\bag0\b[^;]*\bag1\b[^;]*\bag2\b[^;]*\bag3\b", slow_body):
        errs.append(("R1_SLOW_DECLS_MISSING", "slow branch must declare branch-local ag0..ag3"))
    if not re.search(r"\bconst\s+uint4\s*\*\s*wg_it\b", slow_body):
        errs.append(("R1_SLOW_DECLS_MISSING", "slow branch must declare branch-local wg_it"))
    slow_sp_matches = list(re.finditer(r"\bsp_(g|u)\s*\[\s*([^\]]+?)\s*\]", slow_body))
    slow_seen: Dict[str, set] = {"g": set(), "u": set()}
    for m in slow_sp_matches:
        kind, expr = m.group(1), m.group(2)
        slot = _sp_slot_from_expr(expr)
        if slot is None:
            continue
        slow_seen[kind].add(slot)
        if slot == 3 and not _guarded_by_m_sub(slow_body, m.start(), r"(?:>\s*3|>=\s*4|==\s*4)"):
            errs.append(("R1_SLOW_SLOT3_UNGUARDED", f"slow branch sp_{kind}[{expr}] not guarded by m_sub>3"))
    for k in ("g", "u"):
        for s_idx in (0, 1, 2, 3):
            if s_idx not in slow_seen[k]:
                errs.append(("R1_SLOW_SLOTS_MISSING", f"slow branch missing sp_{k} slot {s_idx} write"))

    # ---- Convergent post-branch __syncthreads() before epilogue ----
    after = gu[slow_close + 1 :]
    m_sync = re.match(r"\s*__syncthreads\s*\(\s*\)\s*;", after)
    if not m_sync:
        errs.append(("R1_POST_BRANCH_SYNC_MISSING", "missing convergent __syncthreads() after m_sub branch convergence"))
    else:
        tail = after[m_sync.end() :]
        if "for (int j = 0; j < m_sub; ++j)" not in tail:
            errs.append(("R1_POST_BRANCH_EPILOGUE_MISSING", "epilogue loop over m_sub not found after convergent sync"))

    return errs


# ============================================================================
# R2 Poisoned SMEM 256-fiber Forward/Reverse 0-ULP Oracle
# ============================================================================
def build_poisoned_prelude() -> str:
    p = FIBER_PRELUDE
    old_alloc = "data.assign(static_cast<size_t>(nbytes), 0xCDu);"
    new_alloc = (
        "data.assign(static_cast<size_t>(nbytes), 0xCDu);\n"
        "        for (size_t pi = 0; pi + 4 <= data.size(); pi += 4) {\n"
        "            const uint32_t pv = 0xDEADBEEFu;\n"
        "            std::memcpy(data.data() + pi, &pv, 4);\n"
        "        }"
    )
    assert old_alloc in p, "ByteArena::reset allocation anchor missing"
    p = p.replace(old_alloc, new_alloc, 1)

    old_slot = "            arenas[id].reset(lbl, nbytes, &smem_writes);"
    new_slot = (
        "            arenas[id].reset(lbl, nbytes, &smem_writes);\n"
        "            if (g_prepoison_smem_init && std::strcmp(lbl, \"sm\") == 0) {\n"
        "                for (size_t bi = 0; bi < arenas[id].init.size(); ++bi) arenas[id].init[bi] = 1u;\n"
        "            }"
    )
    assert old_slot in p, "CtaRuntime::slot reset anchor missing"
    p = p.replace(old_slot, new_slot, 1)
    assert "struct CtaRuntime {" in p
    p = p.replace("struct CtaRuntime {", "static bool g_prepoison_smem_init = false;\nstruct CtaRuntime {", 1)
    return p


EXEC_FWDREV_SRC = r'''
static CtaStats execute_cta_fwdrev(int n_threads, dim3 bx, dim3 gd,
                                   std::function<void()> fn, bool reverse) {
    require(n_threads == 128 || n_threads == 256, "n_threads must be 128 or 256");
    blockDim = dim3{unsigned(n_threads), 1, 1};
    blockIdx = bx;
    gridDim = gd;
    cta->reset_all();
    cta->error = {};
    cta->step = std::move(fn);
    for (int i = 0; i < n_threads; ++i) {
        auto& l = cta->lanes[i];
        require(getcontext(&l.ctx) == 0, "getcontext failed");
        l.phase = Phase::ready;
        l.ctx.uc_stack.ss_sp = l.stack;
        l.ctx.uc_stack.ss_size = sizeof(l.stack);
        l.ctx.uc_link = &cta->host;
        makecontext(&l.ctx, lane_entry, 0);
    }
    for (;;) {
        if (!reverse) {
            for (int t = 0; t < n_threads; ++t) {
                if (cta->lanes[t].phase != Phase::ready) continue;
                threadIdx = {unsigned(t), 0, 0};
                require(swapcontext(&cta->host, &cta->lanes[t].ctx) == 0, "swapcontext host->lane failed");
                if (cta->error) std::rethrow_exception(cta->error);
            }
        } else {
            for (int t = n_threads - 1; t >= 0; --t) {
                if (cta->lanes[t].phase != Phase::ready) continue;
                threadIdx = {unsigned(t), 0, 0};
                require(swapcontext(&cta->host, &cta->lanes[t].ctx) == 0, "swapcontext host->lane failed");
                if (cta->error) std::rethrow_exception(cta->error);
            }
        }
        int n_done = 0, n_bar = 0, bkey = -1;
        for (int t = 0; t < n_threads; ++t) {
            if (cta->lanes[t].phase == Phase::done) ++n_done;
            else if (cta->lanes[t].phase == Phase::barrier) {
                if (bkey < 0) bkey = cta->lanes[t].key;
                else if (cta->lanes[t].key != bkey) throw std::runtime_error("DIVERGENT_BARRIER_SITE");
                ++n_bar;
            }
        }
        if (n_done == n_threads) return {cta->barrier_count, cta->smem_writes, cta->sel_raw_untouched()};
        if (n_bar == n_threads) {
            ++cta->barrier_count;
            ++cta->epoch;
            for (int t = 0; t < n_threads; ++t) cta->lanes[t].phase = Phase::ready;
            continue;
        }
        if (n_bar > 0 && n_done > 0) throw std::runtime_error("DIVERGENT_PARTIAL_BARRIER");
        throw std::runtime_error("DEADLOCK_IN_CTA");
    }
}
'''

DRIVER_TEMPLATE = r'''
struct WeightBank {
    static constexpr int kNumSlabs = 16;
    static constexpr int kNFF = 512;
    static constexpr int kGuIn = 2048;
    std::vector<std::vector<uint8_t>> slabs;
    size_t gate_off = 0, up_off = 0, gu_sc_off = 0, gu_su_off = 0;
};
static WeightBank g_wb;

static uint32_t rng32(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
static float rng_f(uint32_t& s) { return (float(rng32(s) & 0xFFFFu) / 32768.0f - 1.0f) * 1.5f; }

static void pack_contig64_u4_16(const std::vector<uint8_t>& q4, int n_out, int n_in,
                                std::vector<uint8_t>& w_out, std::vector<uint32_t>& wsums) {
    require((n_out % 64) == 0 && (n_in % 128) == 0, "pack_contig64_u4_16 alignment");
    const int nb64 = n_out / 64;
    const int k128 = n_in / 128;
    w_out.assign(size_t(nb64) * size_t(k128) * 256u * 16u, 0u);
    wsums.assign(size_t(n_out), 0u);
    uint4* dst4 = reinterpret_cast<uint4*>(w_out.data());
    for (int b64 = 0; b64 < nb64; ++b64) {
        for (int r = 0; r < 64; ++r) {
            uint32_t s = 0u;
            for (int c = 0; c < n_in; ++c) s += q4[size_t(b64 * 64 + r) * size_t(n_in) + size_t(c)];
            wsums[size_t(b64 * 64 + r)] = s;
        }
        for (int kt = 0; kt < k128; ++kt) {
            for (int tid = 0; tid < 256; ++tid) {
                const int r = tid >> 2;
                const int k4 = tid & 3;
                const int row = b64 * 64 + r;
                uint32_t words[4] = {0, 0, 0, 0};
                for (int wi = 0; wi < 4; ++wi) {
                    const int col_lo = kt * 128 + wi * 32 + k4 * 4;
                    const int col_hi = col_lo + 16;
                    uint32_t wv = 0u;
                    for (int b = 0; b < 4; ++b) {
                        uint32_t lo = q4[size_t(row) * size_t(n_in) + size_t(col_lo + b)] & 15u;
                        uint32_t hi = q4[size_t(row) * size_t(n_in) + size_t(col_hi + b)] & 15u;
                        wv |= (lo | (hi << 4)) << (b * 8);
                    }
                    words[wi] = wv;
                }
                dst4[(size_t(b64) * size_t(k128) + size_t(kt)) * 256u + size_t(tid)] =
                    make_uint4(words[0], words[1], words[2], words[3]);
            }
        }
    }
}

static void init_weight_bank() {
    const int kNFF = WeightBank::kNFF;
    const int kGuIn = WeightBank::kGuIn;
    g_wb.slabs.resize(WeightBank::kNumSlabs);
    const size_t mat_bytes = size_t(kNFF) * size_t(kGuIn) / 2u;
    const size_t sc_bytes = size_t(kNFF) * sizeof(float);
    const size_t su_bytes = size_t(kNFF) * sizeof(uint32_t);
    g_wb.gate_off = 0;
    g_wb.gu_sc_off = mat_bytes;
    g_wb.gu_su_off = mat_bytes + sc_bytes;
    g_wb.up_off = mat_bytes + sc_bytes + su_bytes;
    const size_t block_bytes = mat_bytes + sc_bytes + su_bytes;
    const size_t slab_bytes = 2u * block_bytes;
    uint32_t rng = 0xC0FFEE01u;
    for (int s = 0; s < WeightBank::kNumSlabs; ++s) {
        std::vector<uint8_t> gq(size_t(kNFF) * kGuIn), uq(size_t(kNFF) * kGuIn);
        for (auto& v : gq) v = uint8_t(rng32(rng) & 15u);
        for (auto& v : uq) v = uint8_t(rng32(rng) & 15u);
        std::vector<uint8_t> gw, uw;
        std::vector<uint32_t> gsu, usu;
        pack_contig64_u4_16(gq, kNFF, kGuIn, gw, gsu);
        pack_contig64_u4_16(uq, kNFF, kGuIn, uw, usu);
        std::vector<float> gsc(kNFF), usc(kNFF);
        for (int i = 0; i < kNFF; ++i) {
            gsc[size_t(i)] = 0.01f + 0.02f * std::fabs(rng_f(rng));
            usc[size_t(i)] = 0.01f + 0.02f * std::fabs(rng_f(rng));
        }
        auto& slab = g_wb.slabs[size_t(s)];
        slab.assign(slab_bytes, 0u);
        std::memcpy(slab.data() + g_wb.gate_off, gw.data(), gw.size());
        std::memcpy(slab.data() + g_wb.gate_off + g_wb.gu_sc_off, gsc.data(), gsc.size() * sizeof(float));
        std::memcpy(slab.data() + g_wb.gate_off + g_wb.gu_su_off, gsu.data(), gsu.size() * sizeof(uint32_t));
        std::memcpy(slab.data() + g_wb.up_off, uw.data(), uw.size());
        std::memcpy(slab.data() + g_wb.up_off + g_wb.gu_sc_off, usc.data(), usc.size() * sizeof(float));
        std::memcpy(slab.data() + g_wb.up_off + g_wb.gu_su_off, usu.data(), usu.size() * sizeof(uint32_t));
    }
}

struct GuCase {
    const char* name;
    int n;
    std::vector<int> counts;
    int null_eid;
    float clamp_lim;
    float sh_clamp;
    float sh_gs;
    float sh_us;
    uint32_t seed;
};

static void build_dids(const GuCase& tc, std::vector<int32_t>& d_ids) {
    const int n = tc.n;
    const int rr = n * 8;
    d_ids.assign(size_t(rr), -1);
    int base = 0;
    for (size_t e = 0; e < tc.counts.size(); ++e) {
        const int eid = int(e) + 1;
        const int cnt = tc.counts[e];
        for (int k = 0; k < cnt; ++k) {
            int tok = -1;
            for (int off = 0; off < n; ++off) {
                const int cand = (base + k + off) % n;
                bool has_free = false, has_same = false;
                for (int s = 0; s < 8; ++s) {
                    const int32_t v = d_ids[size_t(cand * 8 + s)];
                    if (v == -1) has_free = true;
                    if (v == eid) has_same = true;
                }
                if (has_free && !has_same) { tok = cand; break; }
            }
            require(tok >= 0, "build_dids: no free token slot");
            for (int s = 0; s < 8; ++s) {
                if (d_ids[size_t(tok * 8 + s)] == -1) { d_ids[size_t(tok * 8 + s)] = eid; break; }
            }
        }
        base = (base + 1) % n;
    }
}

static std::vector<int> select_routed_a(const std::vector<int32_t>& d_ids, int rr, int null_eid,
                                        uint32_t& mask4) {
    std::vector<int> out;
    std::vector<int> cnt(256, 0);
    for (int a = 0; a < rr; ++a) {
        const int eid = d_ids[size_t(a)];
        if (eid >= 0 && eid < 256) ++cnt[size_t(eid)];
    }
    std::vector<bool> seen(256, false);
    int dup_added = 0, neg_added = 0;
    for (int a = 0; a < rr; ++a) {
        const int eid = d_ids[size_t(a)];
        if (eid < 0) {
            if (neg_added < 2) { out.push_back(a); ++neg_added; }
            continue;
        }
        if (!seen[size_t(eid)]) {
            seen[size_t(eid)] = true;
            out.push_back(a);
            if (eid != null_eid) {
                for (int off = 0; off < cnt[size_t(eid)]; off += 4) {
                    const int m = std::min(4, cnt[size_t(eid)] - off);
                    mask4 |= (1u << (m - 1));
                }
            }
        } else if (dup_added < 4) {
            out.push_back(a);
            ++dup_added;
        }
    }
    if (out.empty()) out.push_back(0);
    return out;
}

static void compare_f32_bits(const char* tag, const float* ref, const float* got, size_t cnt) {
    for (size_t i = 0; i < cnt; ++i) {
        if (!eq_f32_bits(got[i], ref[i])) {
            std::ostringstream os;
            os << tag << " idx=" << i << " got=" << got[i] << " ref=" << ref[i];
            throw std::runtime_error(os.str());
        }
    }
}

template <bool HAS_SHARED, bool PREFETCH_W>
static void run_case(const GuCase& tc, uint32_t& mask4_acc) {
    const int n = tc.n;
    const int rr = n * 8;
    std::vector<int32_t> d_ids;
    build_dids(tc, d_ids);
    const int sh_slots_ref = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const int sh_slots_new = HAS_SHARED ? ((n + 3) >> 2) : 0;
    const int y_ref = rr + sh_slots_ref;
    const int y_new = rr + sh_slots_new;

    std::vector<const void*> slots_layer(64, nullptr);
    for (int e = 1; e < 64; ++e)
        slots_layer[size_t(e)] = g_wb.slabs[size_t((e - 1) % WeightBank::kNumSlabs)].data();
    if (tc.null_eid > 0 && tc.null_eid < 64) slots_layer[size_t(tc.null_eid)] = nullptr;
    const uint8_t* sh_g = g_wb.slabs[0].data() + g_wb.gate_off;
    const uint8_t* sh_u = g_wb.slabs[0].data() + g_wb.up_off;
    const size_t gu_sc_off = g_wb.gu_sc_off;
    const size_t gu_su_off = g_wb.gu_su_off;
    const size_t gate_off = g_wb.gate_off;
    const size_t up_off = g_wb.up_off;

    GuardedBuf x_u32_g, x_sc_g, x_su_g;
    x_u32_g.alloc(size_t(n) * 512u * sizeof(uint32_t));
    x_sc_g.alloc(size_t(n) * sizeof(float));
    x_su_g.alloc(size_t(n) * sizeof(uint32_t));
    uint32_t rng = tc.seed;
    for (int t = 0; t < n; ++t) {
        x_sc_g.as<float>()[t] = 0.02f + 0.02f * std::fabs(rng_f(rng));
        uint32_t s = 0u;
        for (int w = 0; w < 512; ++w) {
            uint32_t b0 = 1u + (rng32(rng) % 254u);
            uint32_t b1 = 1u + (rng32(rng) % 254u);
            uint32_t b2 = 1u + (rng32(rng) % 254u);
            uint32_t b3 = 1u + (rng32(rng) % 254u);
            x_u32_g.as<uint32_t>()[size_t(t) * 512u + size_t(w)] =
                b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            s += b0 + b1 + b2 + b3;
        }
        x_su_g.as<uint32_t>()[t] = s;
    }

    const size_t h_cnt = size_t(rr) * 512u;
    const size_t sh_cnt = size_t(n) * 512u;
    GuardedBuf h_ref_g, h_got_g, sh_h_ref_g, sh_h_got_g;
    h_ref_g.alloc(h_cnt * sizeof(float));
    h_got_g.alloc(h_cnt * sizeof(float));
    sh_h_ref_g.alloc(sh_cnt * sizeof(float));
    sh_h_got_g.alloc(sh_cnt * sizeof(float));

    std::vector<int> routed_a = select_routed_a(d_ids, rr, tc.null_eid, mask4_acc);
    const int bx_list[] = {0, 1, 6, 7, 14, 15};

    // Legacy subr2 reference (Forward, strict init=0)
    g_prepoison_smem_init = false;
    std::fill_n(h_ref_g.as<float>(), h_cnt, -77.0f);
    std::fill_n(sh_h_ref_g.as<float>(), sh_cnt, -88.0f);
    for (int bx : bx_list) {
        for (int by = 0; by < sh_slots_ref; ++by) {
            execute_cta_fwdrev(256, {unsigned(bx), unsigned(by), 0}, {16u, unsigned(y_ref), 1u}, [&]() {
                @@LEGACY_GU_CALL@@;
            }, false);
        }
        for (int a : routed_a) {
            const int by = sh_slots_ref + a;
            execute_cta_fwdrev(256, {unsigned(bx), unsigned(by), 0}, {16u, unsigned(y_ref), 1u}, [&]() {
                @@LEGACY_GU_CALL@@;
            }, false);
        }
    }

    // New subr4 across (Forward, Reverse) x (strict init=0, pre-poisoned init=1)
    for (int mode = 0; mode < 4; ++mode) {
        const bool reverse = (mode & 1) != 0;
        const bool prepoison = (mode & 2) != 0;
        g_prepoison_smem_init = prepoison;
        std::fill_n(h_got_g.as<float>(), h_cnt, -77.0f);
        std::fill_n(sh_h_got_g.as<float>(), sh_cnt, -88.0f);
        for (int bx : bx_list) {
            for (int by = 0; by < sh_slots_new; ++by) {
                execute_cta_fwdrev(256, {unsigned(bx), unsigned(by), 0}, {16u, unsigned(y_new), 1u}, [&]() {
                    @@NEW_GU_CALL@@;
                }, reverse);
            }
            for (int a : routed_a) {
                const int by = sh_slots_new + a;
                execute_cta_fwdrev(256, {unsigned(bx), unsigned(by), 0}, {16u, unsigned(y_new), 1u}, [&]() {
                    @@NEW_GU_CALL@@;
                }, reverse);
            }
        }
        std::ostringstream tag;
        tag << "R2_X38_1_GU_0ULP_MISMATCH[" << tc.name << ",sh=" << HAS_SHARED
            << ",pf=" << PREFETCH_W << ",rev=" << reverse << ",poison=" << prepoison << "]";
        compare_f32_bits((tag.str() + "_h").c_str(), h_ref_g.as<float>(), h_got_g.as<float>(), h_cnt);
        if (HAS_SHARED) {
            compare_f32_bits((tag.str() + "_sh").c_str(), sh_h_ref_g.as<float>(), sh_h_got_g.as<float>(), sh_cnt);
        }
    }
    g_prepoison_smem_init = false;
}

int main() {
    static CtaRuntime rt;
    cta = &rt;
    init_weight_bank();
    {
        float a = 1.0f, b = 2.0f;
        bool threw = false;
        try { compare_f32_bits("NEG_WITNESS", &a, &b, 1); } catch (...) { threw = true; }
        if (!threw) throw std::runtime_error("NEG_WITNESS_COMPARATOR_MISSED");
    }
    uint32_t mask4[2][2] = {{0u, 0u}, {0u, 0u}};
    std::vector<GuCase> cases = {
        {"c1_n9",  9,  {1, 2, 3, 4, 5, 9},          2, 3.0f,  2.5f, 0.9f,  1.1f,  101u},
        {"c2_n10", 10, {1, 2, 3, 4, 6, 7, 10},      3, 2.75f, 2.0f, 0.85f, 1.05f, 202u},
        {"c3_n16", 16, {1, 2, 3, 4, 13, 14, 15, 16}, 4, 3.25f, 3.0f, 1.0f,  1.0f,  303u},
    };
    for (const auto& tc : cases) {
        run_case<false, false>(tc, mask4[0][0]);
        run_case<false, true >(tc, mask4[0][1]);
        run_case<true,  false>(tc, mask4[1][0]);
        run_case<true,  true >(tc, mask4[1][1]);
    }
    for (int sh = 0; sh < 2; ++sh) {
        for (int pf = 0; pf < 2; ++pf) {
            if (mask4[sh][pf] != 0xFu) {
                std::ostringstream os;
                os << "R2_X38_1_MSUB_COVERAGE_MISSING sh=" << sh << " pf=" << pf
                   << " mask4=" << mask4[sh][pf];
                throw std::runtime_error(os.str());
            }
        }
    }
    std::printf("R2_X38_1_ORACLE_ALL_OK\n");
    return 0;
}
'''


def _strip_helper_kw(fn_src: str) -> str:
    return re.sub(r"\b(?:__device__|__forceinline__|__restrict__)\b", "", fn_src)


def build_oracle_cpp(u4_src: str) -> Tuple[Optional[str], str]:
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    helpers_raw = {
        "put": extract_function_def(dev, K_PACK_PUT, required=False),
        "get16": extract_function_def(dev, K_PACK_GET16, required=False),
        "get32": extract_function_def(dev, K_PACK_GET32, required=False),
        "reduce4": extract_function_def(dev, K_REDUCE4, required=False),
    }
    missing_h = [k for k, v in helpers_raw.items() if v is None]
    if missing_h:
        return None, f"ORACLE_MISSING_HELPERS:{missing_h}"
    kernels_raw = {
        "leg_gu": extract_function_def(dev, K_GU_SUBR2, required=False),
        "new_gu": extract_function_def(dev, K_GU_SUBR4, required=False),
    }
    missing_k = [k for k, v in kernels_raw.items() if v is None]
    if missing_k:
        return None, f"ORACLE_MISSING_KERNELS:{missing_k}"

    helpers = "\n".join(_strip_helper_kw(helpers_raw[k]) for k in ("put", "get16", "get32", "reduce4"))

    gu_arg_map = {
        "d_slots_layer": "slots_layer.data()",
        "d_ids": "d_ids.data()",
        "x_u32": "x_u32_g.as<uint32_t>()",
        "x_scales": "x_sc_g.as<float>()",
        "x_sums": "x_su_g.as<uint32_t>()",
        "h_buf": "h_got_g.as<float>()",
        "gate_off": "gate_off",
        "up_off": "up_off",
        "gu_scales_off": "gu_sc_off",
        "gu_wsums_off": "gu_su_off",
        "gu_sc_off": "gu_sc_off",
        "gu_su_off": "gu_su_off",
        "n": "n",
        "rr": "rr",
        "clamp_limit": "tc.clamp_lim",
        "sh_gate_base": "sh_g",
        "sh_g_sc_off": "gu_sc_off",
        "sh_g_su_off": "gu_su_off",
        "sh_up_base": "sh_u",
        "sh_u_sc_off": "gu_sc_off",
        "sh_u_su_off": "gu_su_off",
        "sh_g_scales_off": "gu_sc_off",
        "sh_g_wsums_off": "gu_su_off",
        "sh_u_scales_off": "gu_sc_off",
        "sh_u_wsums_off": "gu_su_off",
        "sh_h_buf": "sh_h_got_g.as<float>()",
        "sh_clamp": "tc.sh_clamp",
        "sh_g_scale": "tc.sh_gs",
        "sh_u_scale": "tc.sh_us",
    }
    gu_arg_map_ref = dict(gu_arg_map)
    gu_arg_map_ref["h_buf"] = "h_ref_g.as<float>()"
    gu_arg_map_ref["sh_h_buf"] = "sh_h_ref_g.as<float>()"

    try:
        leg_call = build_kernel_call(
            kernels_raw["leg_gu"], K_GU_SUBR2,
            {"HAS_SHARED": "HAS_SHARED", "SPLIT_PROJ": "true", "PREFETCH_W": "PREFETCH_W"},
            gu_arg_map_ref, "leg_gu_ref")
        new_call = build_kernel_call(
            kernels_raw["new_gu"], K_GU_SUBR4,
            {"HAS_SHARED": "HAS_SHARED", "PREFETCH_W": "PREFETCH_W", "SPLIT_PROJ": "true"},
            gu_arg_map, "subr4_gu_new")
    except KeyError as exc:
        return None, f"ORACLE_SIGNATURE_MISMATCH:{exc}"

    parts: List[str] = [build_poisoned_prelude(), EXEC_FWDREV_SRC, helpers]
    aid = 0
    for key in ("leg_gu", "new_gu"):
        rw, aid = rewrite_for_oracle(kernels_raw[key], aid)
        parts.append(rw)
    drv = (DRIVER_TEMPLATE
           .replace("@@LEGACY_GU_CALL@@", leg_call)
           .replace("@@NEW_GU_CALL@@", new_call))
    parts.append(drv)
    return "\n".join(parts), "OK"


def run_oracle(u4_src: str) -> Tuple[bool, str]:
    try:
        cpp, msg = build_oracle_cpp(u4_src)
    except Exception as exc:
        return False, f"ORACLE_BUILD_EXC:{exc}"
    if cpp is None:
        return False, msg
    try:
        res = compile_ubsan(cpp, "x38_1_gu_poison_0ulp")
    except Exception as exc:
        return False, f"ORACLE_COMPILE_EXC:{exc}"
    if res.returncode != 0:
        return False, f"ORACLE_RUN_FAIL rc={res.returncode} out={res.stdout[-400:]} err={res.stderr[-2000:]}"
    ok = "R2_X38_1_ORACLE_ALL_OK" in res.stdout
    return ok, f"rc={res.returncode} out={res.stdout.strip()!r}"


# ============================================================================
# R3 Single-Fault Mutants (exact rule ID kill)
# ============================================================================
def _mut_insert_before_branch(decl: str) -> Callable[[str], str]:
    def tr(fn: str) -> str:
        anchor = "        if (m_sub <= 2) {"
        if anchor not in fn:
            raise AssertionError("anchor `if (m_sub <= 2) {` missing")
        return fn.replace(anchor, f"        {decl}\n{anchor}", 1)
    return tr


def _mut_replace_first(old: str, new: str) -> Callable[[str], str]:
    def tr(fn: str) -> str:
        if old not in fn:
            raise AssertionError(f"anchor missing: {old!r}")
        return fn.replace(old, new, 1)
    return tr


def _slow_branch_span(fn: str) -> Tuple[int, int]:
    """Return [start, end) of the `else { ... }` body for `if (m_sub <= 2)`."""
    m_br = re.search(r"\bif\s*\(\s*m_sub\s*<=\s*2\s*\)\s*\{", fn)
    if not m_br:
        raise AssertionError("if (m_sub <= 2) branch missing")
    fast_open = m_br.end() - 1
    fast_close = find_matching_delim(fn, fast_open, "{", "}")
    m_else = re.match(r"\s*else\s*\{", fn[fast_close + 1 :])
    if not m_else:
        raise AssertionError("slow else branch missing")
    slow_open = fast_close + 1 + m_else.end() - 1
    slow_close = find_matching_delim(fn, slow_open, "{", "}")
    return slow_open, slow_close


def _mut_replace_in_slow(old: str, new: str) -> Callable[[str], str]:
    def tr(fn: str) -> str:
        s0, s1 = _slow_branch_span(fn)
        body = fn[s0:s1]
        if old not in body:
            raise AssertionError(f"slow anchor missing: {old!r}")
        return fn[:s0] + body.replace(old, new, 1) + fn[s1:]
    return tr


def _mut_drop_converge_sync(fn: str) -> str:
    old = "        }\n\n        __syncthreads();\n\n        {\n            const int half = tid >> 7;"
    new = "        }\n\n        (void)0;\n\n        {\n            const int half = tid >> 7;"
    if old not in fn:
        raise AssertionError("post-branch convergent sync anchor missing")
    return fn.replace(old, new, 1)


def _mut_inject_after_body_open(code: str) -> Callable[[str], str]:
    def tr(fn: str) -> str:
        pos = fn.find("{")
        if pos < 0:
            raise AssertionError("function body open brace missing")
        return fn[: pos + 1] + "\n    " + code + "\n" + fn[pos + 1 :]
    return tr


@dataclass(frozen=True)
class MutantSpec:
    name: str
    desc: str
    mutate: Callable[[str], str]
    expected_rule: str


MUTANTS: List[MutantSpec] = [
    MutantSpec("M01_HOIST_AG2_PREBRANCH", "declare ag2 before if (m_sub <= 2)",
               _mut_insert_before_branch("unsigned int ag2 = 0u;"), "R1_PREBRANCH_AG_LIVE"),
    MutantSpec("M02_HOIST_AG3_PREBRANCH", "declare ag3 before if (m_sub <= 2)",
               _mut_insert_before_branch("unsigned int ag3 = 0u;"), "R1_PREBRANCH_AG_LIVE"),
    MutantSpec("M03_HOIST_WG_IT_PREBRANCH", "declare wg_it before if (m_sub <= 2)",
               _mut_insert_before_branch("const uint4* wg_it = nullptr;"), "R1_PREBRANCH_WG_IT_LIVE"),
    MutantSpec("M04_FAST_USES_AG2", "add ag2 to fast-branch local declaration",
               _mut_replace_first("unsigned int ag0 = 0u, ag1 = 0u;",
                                  "unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u;"), "R1_FAST_AG2_AG3_LEAK"),
    MutantSpec("M05_FAST_WRITE_SPG2", "fast branch writes sp_g[2*32+col]",
               _mut_replace_first("sm.sp.sp_g[0 * 32 + col] = ag0;",
                                  "sm.sp.sp_g[0 * 32 + col] = ag0;\n                        sm.sp.sp_g[2 * 32 + col] = ag0;"),
               "R1_FAST_SP_SLOT_FORBIDDEN"),
    MutantSpec("M06_FAST_UNGUARDED_SLOT1", "drop m_sub==2 guard on fast sp_g[1]",
               _mut_replace_first("if (m_sub == 2) sm.sp.sp_g[1 * 32 + col] = ag1;",
                                  "sm.sp.sp_g[1 * 32 + col] = ag1;"), "R1_FAST_SLOT1_UNGUARDED"),
    MutantSpec("M07_FAST_MISSING_SLOT0", "drop fast sp_u[0] write",
               _mut_replace_first("sm.sp.sp_u[0 * 32 + col] = ag0;", "(void)0;"), "R1_FAST_SLOT0_MISSING"),
    MutantSpec("M08_SLOW_UNGUARDED_SLOT3", "drop m_sub>3 guard on slow sp_g[3]",
               _mut_replace_in_slow("if (m_sub > 3) sm.sp.sp_g[3 * 32 + col] = ag3;",
                                    "sm.sp.sp_g[3 * 32 + col] = ag3;"), "R1_SLOW_SLOT3_UNGUARDED"),
    MutantSpec("M09_SLOW_DROP_SLOT2", "drop slow sp_g[2] write",
               _mut_replace_in_slow("sm.sp.sp_g[2 * 32 + col] = ag2;", "(void)0;"), "R1_SLOW_SLOTS_MISSING"),
    MutantSpec("M10_DROP_CONVERGE_SYNC", "remove convergent __syncthreads() after m_sub branch",
               _mut_drop_converge_sync, "R1_POST_BRANCH_SYNC_MISSING"),
    MutantSpec("M11_BREAK_LAUNCH_BOUNDS", "change __launch_bounds__(256, 4) -> (256, 2)",
               _mut_replace_first("__launch_bounds__(256, 4)", "__launch_bounds__(256, 2)"),
               "R1_GU_LAUNCH_BOUNDS"),
    MutantSpec("M12_INJECT_SHFL", "inject __shfl_xor_sync into GU SubR4",
               _mut_inject_after_body_open("(void)__shfl_xor_sync(0xffffffffu, 0u, 1);"),
               "R1_GU_SHFL_FORBIDDEN"),
    MutantSpec("M13_SMEM_BLOAT", "inject extra __shared__ float s_bloat[64]",
               _mut_inject_after_body_open("__shared__ float s_bloat[64];"), "R1_GU_SMEM_EXCEEDED"),
    MutantSpec("M14_SLOW_DROP_AG3_DECL", "drop ag3 from slow-branch local declaration",
               _mut_replace_first("unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;",
                                  "unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u;"), "R1_SLOW_DECLS_MISSING"),
    MutantSpec("M15_FAST_DROP_AG1_DECL", "drop ag1 from fast-branch local declaration",
               _mut_replace_first("unsigned int ag0 = 0u, ag1 = 0u;", "unsigned int ag0 = 0u;"),
               "R1_FAST_DECLS_MISSING"),
    MutantSpec("M16_SLOW_DROP_WG_IT_DECL", "drop wg_it declaration in slow branch",
               _mut_replace_in_slow("const uint4* wg_it;", "(void)0;"), "R1_SLOW_DECLS_MISSING"),
    MutantSpec("M17_SLOW_DROP_SLOT0", "drop slow sp_g[0] write",
               _mut_replace_in_slow("sm.sp.sp_g[0 * 32 + col] = ag0;", "(void)0;"), "R1_SLOW_SLOTS_MISSING"),
    MutantSpec("M18_FAST_WRITE_SPU3", "fast branch writes sp_u[3*32+col]",
               _mut_replace_first("sm.sp.sp_u[0 * 32 + col] = ag0;",
                                  "sm.sp.sp_u[0 * 32 + col] = ag0;\n                        sm.sp.sp_u[3 * 32 + col] = ag0;"),
               "R1_FAST_SP_SLOT_FORBIDDEN"),
    MutantSpec("M19_FAST_ALIAS_SPG", "fast branch writes via sp_g pointer alias",
               _mut_replace_first("sm.sp.sp_g[0 * 32 + col] = ag0;",
                                  "auto* spg_alias = sm.sp.sp_g;\n                        spg_alias[0 * 32 + col] = ag0;"),
               "R1_FAST_SP_SLOT_FORBIDDEN"),
]


class TestWaveX381Subr4GuV48(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = U4_SRC_PATH.read_text(encoding="utf-8")

    def test_r1_static_branch_scope_guard_sync_and_resource(self) -> None:
        errs = audit_r1_static(self.raw_src)
        if errs:
            self.fail("Wave X38-1 R1 static audit failed:\n" +
                      "\n".join(f"  [{rid}] {msg}" for rid, msg in errs))

    def test_r2_poisoned_sm_256fiber_fwd_rev_0ulp_oracle(self) -> None:
        ok, msg = run_oracle(self.raw_src)
        self.assertTrue(ok, f"R2 poisoned sp 256-fiber Forward/Reverse 0-ULP oracle failed: {msg}")

    def test_r3_single_fault_mutants_exact_rule_ids(self) -> None:
        base_errs = audit_r1_static(self.raw_src)
        if base_errs:
            self.fail("Baseline R1 must be GREEN before mutant hunt:\n" +
                      "\n".join(f"  [{rid}] {msg}" for rid, msg in base_errs))
        survivors: List[str] = []
        for m in MUTANTS:
            try:
                mut_src = X37B._replace_in_fn(self.raw_src, K_GU_SUBR4, m.mutate, m.name)
            except AssertionError as exc:
                survivors.append(f"{m.name}: mutate failed: {exc}")
                continue
            if mut_src == self.raw_src:
                survivors.append(f"{m.name}: no-op mutation")
                continue
            codes = {rid for rid, _ in audit_r1_static(mut_src)}
            if m.expected_rule not in codes:
                survivors.append(f"{m.name}: expected {m.expected_rule}, got {sorted(codes)}")
        self.assertGreaterEqual(len(MUTANTS), 8)
        if survivors:
            self.fail("Wave X38-1 R3 mutants not killed:\n" + "\n".join(f"  - {s}" for s in survivors))


if __name__ == "__main__":
    unittest.main(verbosity=2)
