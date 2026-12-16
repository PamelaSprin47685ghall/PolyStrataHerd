#!/usr/bin/env python3
"""Wave X36-B + Wave X36-C Independent Adversarial TDD Verification Suite.

Targets `features/grouped-moe/src/imma_u4_experts.hip`:
  Wave X36-B: U4 MoE R16 Compact Dedup Plan (128 slots, 5,120 B at 125,952 B in 128 KiB scratch)
    - `struct alignas(16) ImmaCompactDedupPlan128` + `kImmaCompactDedupPlan128Offset` (125,952 B)
    - `imma_u4_route_top8_and_compact_dedup_r16_kernel` (single-CTA 256T, 0 shfl, SMEM <= 2,560 B)
    - `imma_u4_moe_decode_gu_sk2_plan_subr2_r16_256_kernel<HAS_SHARED, SPLIT_PROJ, PREFETCH_W>`
    - `imma_u4_moe_decode_down_fw256_plan_subr2_r16_inline_q512_kernel<HAS_SHARED, SERIAL_TILE, PREQUANT_H>`
      (0-SMEM / 0-barrier early exit `cnt <= 0` / `eid < 0`; GU <= 2,240 B, DOWN <= 1,800 B)
    - fail-closed toggle `imma_musa_moe_r16_compact_plan_enabled()` (`HERD_MUSA_MOE_R16_COMPACT_PLAN`, default ON)
    - `imma_try_launch_moe_dedup_plan_r16` intercepted at `imma_launch_moe_dedup_r16` entry (legacy path intact)
  Wave X36-C: `u3_dp12_u4_r2` accumulator-pin removal (keep w0/w1/w2 `+R` pins + memory fence; 0 a0/a1 pins)

Ordered requirements (N = 4):
  R1_ENV_FAILCLOSED_PLAN128_LAYOUT_DISPATCH_STATIC_AND_X36C_PINS
  R2_ENV_FAILCLOSED_CCT
  R3_ROUTE128_AND_R16_PLAN_CONSUMERS_0ULP_ORACLE
  R4_ADVERSARIAL_SINGLE_FAULT_MUTANTS

Pure local CPU (g++ -std=c++20 UBSan 256-fiber ucontext + ByteArena guarded SMEM).
Does not modify any source file and does not touch remote GPU.
"""
from __future__ import annotations

import importlib.util
import os
import pathlib
import re
import subprocess
import sys
import unittest
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
U4_SRC_PATH = HERE.parent / "src" / "imma_u4_experts.hip"

# Reuse proven 256-fiber C++20 runtime prelude & source slicing helpers from Wave X12-B2 suite (DRY).
_SPEC = importlib.util.spec_from_file_location(
    "x12b2_helper_mod", HERE / "musa_wave_x12b2_moe_compact_dedup_test.py"
)
assert _SPEC is not None
X12 = importlib.util.module_from_spec(_SPEC)
sys.modules["x12b2_helper_mod"] = X12
_SPEC.loader.exec_module(X12)

strip_comments = X12.strip_comments
preprocess_view = X12.preprocess_view
MUSA_DEV_MACROS = X12.MUSA_DEV_MACROS
MUSA_HOST_MACROS = X12.MUSA_HOST_MACROS
extract_function_def = X12.extract_function_def
extract_struct_def = X12.extract_struct_def
find_matching_delim = X12.find_matching_delim
find_local_stack_arrays = X12.find_local_stack_arrays
measure_kernel_smem_gpp = X12.measure_kernel_smem_gpp
BUILD_CACHE = X12.BUILD_CACHE
SHFL_RE = X12.SHFL_RE
BALLOT_RE = X12.BALLOT_RE
ATOMIC_RE = X12.ATOMIC_RE

# ---------------------------------------------------------------------------
# Symbol names
# ---------------------------------------------------------------------------
K_ENV_FN = "imma_musa_moe_r16_compact_plan_enabled"
ENV_VAR = "HERD_MUSA_MOE_R16_COMPACT_PLAN"
K_PLAN128 = "ImmaCompactDedupPlan128"
K_PLAN128_OFF = "kImmaCompactDedupPlan128Offset"
K_ROUTE128 = "imma_u4_route_top8_and_compact_dedup_r16_kernel"
K_PLAN_GU16 = "imma_u4_moe_decode_gu_sk2_plan_subr2_r16_256_kernel"
K_PLAN_DN16 = "imma_u4_moe_decode_down_fw256_plan_subr2_r16_inline_q512_kernel"
K_TRY16 = "imma_try_launch_moe_dedup_plan_r16"

LEGACY_PLAN = "ImmaCompactDedupPlan"
LEGACY_PLAN_OFF = "kImmaCompactDedupPlanOffset"
LEGACY_ROUTE_BATCH = "imma_u4_route_top8_batch_kernel"
LEGACY_GU16 = "imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel"
LEGACY_DN16 = "imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel"
LEGACY_LAUNCH16 = "imma_launch_moe_dedup_r16"
LEGACY_QUANT_H512 = "imma_u4_quant_h512_batch_kernel"
K_SORTABLE = "u4_route_float_to_sortable_u32"
K_DP12 = "u3_dp12_u4_r2"
K_PACK_PUT = "u4_r16_pack_put"
K_PACK_GET = "u4_r16_pack_get16"
K_SCRATCH = "imma_moe_h_preq_scratch"

MUSA_INTRINSIC_RE = re.compile(r"\b__musa_[A-Za-z0-9_]+\b")

# X12's CtaRuntime.sel_raw is only 512 B; route128's __shared__ struct sm is 1,120 B. Enlarge the
# raw struct arena to 16 KiB (sel_raw_untouched() already scans the whole array).
FIBER_PRELUDE = X12.FIBER_PRELUDE.replace(
    "std::array<uint8_t, 512> sel_raw{}", "std::array<uint8_t, 16384> sel_raw{}"
)


# ============================================================================
# C++ compile helper (UBSan)
# ============================================================================
def compile_ubsan(cpp_code: str, tag: str) -> subprocess.CompletedProcess:
    import hashlib
    digest = hashlib.sha256(cpp_code.encode("utf-8")).hexdigest()[:16]
    src = BUILD_CACHE / f"{tag}_{digest}.cpp"
    exe = BUILD_CACHE / f"{tag}_{digest}.ubsan.exe"
    if not exe.exists():
        src.write_text(cpp_code, encoding="utf-8")
        cmd = [
            "g++", "-std=c++20", "-O1",
            "-fsanitize=undefined", "-fno-sanitize-recover=all",
            "-Wno-unknown-pragmas", "-Wno-unused-function",
            "-Wno-unused-variable", "-Wno-unused-parameter",
            "-Wno-volatile", "-Wno-deprecated-volatile",
            str(src), "-o", str(exe), "-lm",
        ]
        c = subprocess.run(cmd, text=True, capture_output=True)
        if c.returncode != 0:
            return subprocess.CompletedProcess(cmd, c.returncode, stdout=c.stdout, stderr=f"COMPILE_FAIL({tag}):\n{c.stderr}")
    return subprocess.run([str(exe)], text=True, capture_output=True)


def _rewrite_for_oracle(fn_src: str, aid: int) -> Tuple[str, int]:
    pre = re.sub(r"static_assert\s*\([^;]*\bsizeof\b[^;]*\)\s*;", "", fn_src)
    pre = re.sub(r"static_assert\s*\([^;]*\bs_ti_u\b[^;]*\)\s*;", "", pre)
    return X12._rewrite_shared_block_generic(pre, aid)


# ============================================================================
# R1 Static Audit
# ============================================================================
def audit_r1_static(u4_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    host = strip_comments(preprocess_view(u4_src, MUSA_HOST_MACROS))

    # --- 1. Env toggle fail-closed ---
    env_fn = extract_function_def(host, K_ENV_FN, required=False) or extract_function_def(dev, K_ENV_FN, required=False)
    if env_fn is None:
        errs.append(("R1_ENV_FN_MISSING", f"{K_ENV_FN}() missing"))
    else:
        ws = re.sub(r"\s+", " ", env_fn)
        if not re.search(rf'\bgetenv\s*\(\s*"{re.escape(ENV_VAR)}"\s*\)', env_fn):
            errs.append(("R1_ENV_VAR_MISSING", f"{K_ENV_FN} missing getenv(\"{ENV_VAR}\")"))
        if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", env_fn):
            errs.append(("R1_ENV_ABORT_MISSING", f"{K_ENV_FN} missing fail-closed abort()"))
        has_stderr = (
            re.search(rf"(?:std::)?fprintf\s*\(\s*stderr[^;]*{re.escape(ENV_VAR)}", env_fn, re.S) is not None
            or re.search(rf"(?:std::)?fputs\s*\([^;]*{re.escape(ENV_VAR)}[^;]*stderr", env_fn, re.S) is not None
        )
        if not has_stderr:
            errs.append(("R1_ENV_STDERR_MISSING", f"{K_ENV_FN} missing stderr diagnostic with {ENV_VAR}"))
        if not re.search(r"if\s*\(\s*!\s*v\b[^;{]*?\)\s*(?:\{\s*)?return\s+false\s*;", ws):
            errs.append(("R1_ENV_DEFAULT_FALSE_MISSING", f"{K_ENV_FN} must default false (opt-in) for unset/empty {ENV_VAR}"))
        if not re.search(r"==\s*'1'[^;]*return\s+true\s*;", ws):
            errs.append(("R1_ENV_ONE_TRUE_MISSING", f"{K_ENV_FN} must return true for '1'"))
        if not re.search(r"==\s*'0'[^;]*return\s+false\s*;", ws):
            errs.append(("R1_ENV_ZERO_FALSE_MISSING", f"{K_ENV_FN} must return false for '0'"))

    # --- 2. Plan128 struct layout + offset probe (also legacy plan untouched) ---
    plan128_def = extract_struct_def(dev, K_PLAN128, required=False)
    off128_m = re.search(rf"static\s+constexpr\s+size_t\s+{K_PLAN128_OFF}\s*=\s*[^;]+;", dev)
    leg_def = extract_struct_def(dev, LEGACY_PLAN, required=False)
    leg_off_m = re.search(rf"static\s+constexpr\s+size_t\s+{LEGACY_PLAN_OFF}\s*=\s*[^;]+;", dev)
    if plan128_def is None:
        errs.append(("R1_PLAN128_STRUCT_MISSING", f"struct {K_PLAN128} missing"))
    elif "alignas(16)" not in plan128_def and "alignas(16)" not in dev[: dev.find(K_PLAN128) + 40][-80:]:
        errs.append(("R1_PLAN128_ALIGN", f"{K_PLAN128} missing alignas(16)"))
    if off128_m is None:
        errs.append(("R1_PLAN128_OFFSET_MISSING", f"{K_PLAN128_OFF} missing"))
    if leg_def is None:
        errs.append(("R1_LEGACY_PLAN_MISSING", f"legacy struct {LEGACY_PLAN} modified/removed"))
    if leg_off_m is None:
        errs.append(("R1_LEGACY_PLAN_OFF_MISSING", f"legacy {LEGACY_PLAN_OFF} modified/removed"))
    if plan128_def is not None and off128_m is not None:
        for field, ft, cnt in (
            ("eid", "int32_t", 128), ("cnt", "int32_t", 128),
            ("dst_lo", "uint64_t", 128), ("dst_hi", "uint64_t", 128),
            ("tok_lo", "uint64_t", 128), ("tok_hi", "uint64_t", 128),
        ):
            if not re.search(rf"\b{ft}\s+{field}\s*\[\s*{cnt}\s*\]\s*;", plan128_def):
                errs.append(("R1_PLAN128_FIELD", f"{K_PLAN128} missing `{ft} {field}[{cnt}]`"))
        cpp = (
            "#include <cstdint>\n#include <cstddef>\n#include <cstdio>\n"
            + plan128_def + "\n" + off128_m.group(0) + "\n"
            + (leg_def + "\n" + leg_off_m.group(0) + "\n" if leg_def and leg_off_m else "")
            + f'static_assert(sizeof({K_PLAN128}) == 5120u, "plan128 size");\n'
            f'static_assert(alignof({K_PLAN128}) >= 16u, "plan128 align");\n'
            f'static_assert(sizeof({K_PLAN128}::eid) == 512u);\n'
            f'static_assert(sizeof({K_PLAN128}::cnt) == 512u);\n'
            f'static_assert(sizeof({K_PLAN128}::dst_lo) == 1024u);\n'
            f'static_assert(sizeof({K_PLAN128}::dst_hi) == 1024u);\n'
            f'static_assert(sizeof({K_PLAN128}::tok_lo) == 1024u);\n'
            f'static_assert(sizeof({K_PLAN128}::tok_hi) == 1024u);\n'
            + (f'static_assert(sizeof({LEGACY_PLAN}) == 1536u, "legacy plan size");\n' if leg_def else "")
            + f'int main() {{ std::printf("SZ=%zu AL=%zu OFF=%zu LEG=%zu LOOFF=%zu\\n", sizeof({K_PLAN128}), alignof({K_PLAN128}), {K_PLAN128_OFF}, '
            + (f"sizeof({LEGACY_PLAN}), {LEGACY_PLAN_OFF}" if leg_def and leg_off_m else "size_t(0), size_t(0)")
            + "); return 0; }\n"
        )
        try:
            exe = X12.compile_cached_cpp(cpp, "x36b_plan128_layout")
            res = subprocess.run([str(exe)], text=True, capture_output=True, check=True)
            kv = dict(tok.split("=") for tok in res.stdout.strip().split())
            off128 = int(kv["OFF"])
            if int(kv["SZ"]) != 5120 or int(kv["AL"]) < 16:
                errs.append(("R1_PLAN128_SIZE_ALIGN", f"got SZ={kv['SZ']} AL={kv['AL']}"))
            if off128 != 125952 or off128 + 5120 != 131072:
                errs.append(("R1_PLAN128_OFFSET_BAD", f"OFF={off128}, expected 125952 (128KiB-5120)"))
            if off128 < 74880:
                errs.append(("R1_PLAN128_SCRATCH_OVERLAP", f"OFF={off128} < R16 preq peak 74880"))
            if leg_def and int(kv["LEG"]) != 1536:
                errs.append(("R1_LEGACY_PLAN_SIZE", f"legacy plan size={kv['LEG']} != 1536"))
            if leg_off_m and int(kv["LOOFF"]) != 64000:
                errs.append(("R1_LEGACY_PLAN_OFFSET", f"legacy plan offset={kv['LOOFF']} != 64000"))
        except Exception as exc:
            errs.append(("R1_PLAN128_LAYOUT_PROBE_FAIL", str(exc)))

    # --- 3. Route128 + plan consumers static/resource checks ---
    route_fn = extract_function_def(dev, K_ROUTE128, required=False)
    if route_fn is None:
        errs.append(("R1_ROUTE128_MISSING", f"{K_ROUTE128} missing"))
    else:
        if "__launch_bounds__(256, 4)" not in route_fn:
            errs.append(("R1_ROUTE128_LAUNCH_BOUNDS", "route128 must declare __launch_bounds__(256, 4)"))
        if SHFL_RE.search(route_fn):
            errs.append(("R1_ROUTE128_SHFL", "route128 uses forbidden __shfl*"))
        if BALLOT_RE.search(route_fn):
            errs.append(("R1_ROUTE128_BALLOT", "route128 uses forbidden __ballot/__all/__any"))
        if ATOMIC_RE.search(route_fn):
            errs.append(("R1_ROUTE128_ATOMIC", "route128 uses forbidden atomic*"))
        if find_local_stack_arrays(route_fn):
            errs.append(("R1_ROUTE128_LOCAL_ARRAY", f"route128 declares local array(s): {find_local_stack_arrays(route_fn)}"))
        if "expf_fast" not in route_fn:
            errs.append(("R1_ROUTE128_NO_EXPF_FAST", "route128 must use herd::musa_math::expf_fast"))
        if "6.103515625e-5f" not in route_fn:
            errs.append(("R1_ROUTE128_NO_FLOOR", "route128 missing exact 6.103515625e-5f softmax floor"))
        if "u4_r16_pack_put" not in route_fn:
            errs.append(("R1_ROUTE128_NO_PACK_PUT", "route128 must pack via u4_r16_pack_put"))
        try:
            sm = measure_kernel_smem_gpp(route_fn, "x36b_route128")
            if sm[0] > 2560:
                errs.append(("R1_ROUTE128_SMEM_CAP", f"route128 SMEM={sm[0]} B > 2560 B"))
        except Exception as exc:
            errs.append(("R1_ROUTE128_SMEM_PROBE_FAIL", str(exc)))

    for kname, cap, is_gu in (
        (K_PLAN_GU16, 2240, True),
        (K_PLAN_DN16, 1800, False),
    ):
        kfn = extract_function_def(dev, kname, required=False)
        if kfn is None:
            errs.append((f"R1_MISSING_{kname}", f"{kname} missing"))
            continue
        if "__launch_bounds__(256, 4)" not in kfn:
            errs.append((f"R1_{kname}_LB", f"{kname} must declare __launch_bounds__(256, 4)"))
        if SHFL_RE.search(kfn):
            errs.append((f"R1_{kname}_SHFL", f"{kname} uses forbidden __shfl*"))
        if ATOMIC_RE.search(kfn):
            errs.append((f"R1_{kname}_ATOMIC", f"{kname} uses forbidden atomic*"))
        if find_local_stack_arrays(kfn):
            errs.append((f"R1_{kname}_LOCAL_ARRAY", f"{kname} declares local array(s)"))
        if f"{K_PLAN128}* __restrict__ plan" not in kfn and f"{K_PLAN128} * __restrict__ plan" not in kfn:
            errs.append((f"R1_{kname}_SIG", f"{kname} missing `{K_PLAN128}* __restrict__ plan` parameter"))
        if "d_ids" in kfn:
            errs.append((f"R1_{kname}_D_IDS", f"{kname} must not reference d_ids"))
        # early exit strictly before first __syncthreads and before any shared write
        body_start = kfn.find("{") + 1
        body = kfn[body_start:]
        m_cnt = re.search(r"plan\s*->\s*cnt\s*\[\s*a\s*\]", body)
        m_exit0 = re.search(r"if\s*\(\s*cnt\s*<=\s*0\s*\)\s*return\s*;", body)
        m_exit_eid = re.search(r"if\s*\(\s*eid\s*<\s*0\s*\)\s*return\s*;", body)
        if m_cnt is None:
            errs.append((f"R1_{kname}_NO_PLAN_CNT", f"{kname} missing plan->cnt[a] read"))
        if m_exit0 is None:
            errs.append((f"R1_{kname}_NO_CNT_RETURN", f"{kname} missing `if (cnt <= 0) return;`"))
        if m_exit_eid is None:
            errs.append((f"R1_{kname}_NO_EID_RETURN", f"{kname} missing `if (eid < 0) return;`"))
        first_sync = body.find("__syncthreads()")
        check_pos = m_cnt.start() if m_cnt else (m_exit0.start() if m_exit0 else -1)
        if check_pos >= 0 and first_sync >= 0 and check_pos > first_sync:
            errs.append((f"R1_{kname}_EXIT_AFTER_SYNC", f"{kname} checks plan->cnt AFTER first __syncthreads()"))
        # shared writes before early exit?
        if check_pos > 0:
            pre = body[:check_pos]
            if re.search(r"\b(?:sm|sh_u)\s*\.\s*(?:ids|sh|sx)\s*\[", pre):
                errs.append((f"R1_{kname}_SMEM_BEFORE_EXIT", f"{kname} touches shared sm/sh_u before cnt/eid early exit"))
        if is_gu:
            if "PREFETCH_W" not in kfn:
                errs.append(("R1_GU16_NO_PREFETCH_W", "plan GU R16 must keep PREFETCH_W template/branch"))
            if 'asm volatile("" ::: "memory")' not in kfn:
                errs.append(("R1_GU16_NO_FENCE", "plan GU R16 dp_u4_r2 missing memory fence"))
        else:
            if "PREQUANT_H" not in kfn:
                errs.append(("R1_DN16_NO_PREQUANT_H", "plan DOWN R16 must keep PREQUANT_H"))
            if "SERIAL_TILE" not in kfn:
                errs.append(("R1_DN16_NO_SERIAL_TILE", "plan DOWN R16 must keep SERIAL_TILE"))
        try:
            sm = measure_kernel_smem_gpp(kfn, f"x36b_{kname}")
            if sm[0] > cap:
                errs.append((f"R1_{kname}_SMEM_CAP", f"{kname} SMEM={sm[0]} B > {cap} B"))
        except Exception as exc:
            errs.append((f"R1_{kname}_SMEM_PROBE_FAIL", str(exc)))

    # --- 4. Host dispatcher + legacy integrity ---
    try_fn = extract_function_def(host, K_TRY16, required=False) or extract_function_def(dev, K_TRY16, required=False)
    if try_fn is None:
        errs.append(("R1_TRY16_MISSING", f"{K_TRY16} missing"))
    else:
        for tok, rid in (
            (K_SCRATCH, "R1_TRY16_NO_SCRATCH"),
            (K_PLAN128_OFF, "R1_TRY16_NO_PLAN_OFF"),
            (K_ROUTE128, "R1_TRY16_NO_ROUTE128"),
            (K_PLAN_GU16, "R1_TRY16_NO_GU16"),
            (LEGACY_QUANT_H512, "R1_TRY16_NO_H512"),
            (K_PLAN_DN16, "R1_TRY16_NO_DN16"),
        ):
            if tok not in try_fn:
                errs.append((rid, f"{K_TRY16} missing `{tok}`"))
        if "cudaMalloc" in try_fn:
            errs.append(("R1_TRY16_CUDAMALLOC", f"{K_TRY16} must not call cudaMalloc"))
        if not re.search(r"\bn\s*(?:>=|<)\s*9\b", try_fn):
            errs.append(("R1_TRY16_N_MIN", f"{K_TRY16} missing n >= 9 / n < 9 guard"))
        if not re.search(r"\bn\s*(?:<=|>)\s*16\b", try_fn):
            errs.append(("R1_TRY16_N_MAX", f"{K_TRY16} missing n <= 16 / n > 16 guard"))
        if "do_inline_route" not in try_fn:
            errs.append(("R1_TRY16_NO_INLINE_ROUTE", f"{K_TRY16} missing do_inline_route guard"))
        if not re.search(r"\brr\s*(?:==|!=)\s*n\s*\*\s*8\b", try_fn):
            errs.append(("R1_TRY16_RR_GUARD", f"{K_TRY16} missing rr == n * 8 / rr != n * 8 guard"))

    launch16 = extract_function_def(host, LEGACY_LAUNCH16, required=False) or extract_function_def(dev, LEGACY_LAUNCH16, required=False)
    if launch16 is None:
        errs.append(("R1_LAUNCH16_MISSING", f"{LEGACY_LAUNCH16} missing"))
    else:
        if not re.search(rf"\b{re.escape(K_TRY16)}\s*\(", launch16):
            errs.append(("R1_LAUNCH16_NO_TRY16", f"{LEGACY_LAUNCH16} must intercept via {K_TRY16}"))
        for tok, rid in (
            (LEGACY_ROUTE_BATCH, "R1_LAUNCH16_DROP_ROUTE_BATCH"),
            (LEGACY_GU16, "R1_LAUNCH16_DROP_LEGACY_GU"),
            (LEGACY_DN16, "R1_LAUNCH16_DROP_LEGACY_DN"),
            (LEGACY_QUANT_H512, "R1_LAUNCH16_DROP_H512"),
        ):
            if tok not in launch16:
                errs.append((rid, f"{LEGACY_LAUNCH16} fallback missing `{tok}`"))

    # --- 5. Wave X36-C u3_dp12_u4_r2 noApin ---
    dp12 = extract_function_def(dev, K_DP12, required=False)
    if dp12 is None:
        errs.append(("R1_DP12_MISSING", f"{K_DP12} missing"))
    else:
        pins = re.findall(r'"\+R"\s*\(\s*([A-Za-z_]\w*)\s*\)', dp12)
        if pins != ["w0", "w1", "w2"]:
            errs.append(("R1_DP12_W_PINS_BAD", f"{K_DP12} +R pins={pins}, expected ['w0','w1','w2'] (no a0/a1 pins)"))
        for bad in ("a0", "a1"):
            if re.search(rf'"\+R"\s*\(\s*{bad}\s*\)', dp12):
                errs.append(("R1_DP12_ACC_PIN_FORBIDDEN", f"{K_DP12} still pins accumulator `{bad}`"))
        # multi-operand +R forbidden
        for am in re.finditer(r"asm\s+volatile\s*\(([^;]*?)\)\s*;", dp12, re.S):
            inner = am.group(1)
            if "+R" in inner:
                if not re.fullmatch(r'\s*""\s*:\s*"\+R"\s*\(\s*[A-Za-z_]\w*\s*\)\s*', inner):
                    errs.append(("R1_DP12_MULTI_OPERAND_PIN", f"{K_DP12} multi-operand/irregular +R asm: {inner.strip()[:80]}"))
        if 'asm volatile("" ::: "memory")' not in dp12:
            errs.append(("R1_DP12_NO_FENCE", f"{K_DP12} missing intermediate memory fence"))
        if dp12.count("dp2(") < 4:
            errs.append(("R1_DP12_DP2_COUNT", f"{K_DP12} must keep 4 dp2 calls"))
    return errs


# ============================================================================
# R2 Fail-Closed Env CCT
# ============================================================================
ENV_CCT_CASES: Tuple[Tuple[str, Optional[str], Optional[int]], ...] = (
    ("unset", None, 0),
    ("empty", "", 0),
    ("one", "1", 1),
    ("zero", "0", 0),
    ("bad_2", "2", None),
    ("bad_true", "true", None),
    ("bad_space", " 1", None),
    ("bad_10", "10", None),
    ("bad_neg1", "-1", None),
    ("bad_yes", "yes", None),
)


def run_env_cct(u4_src: str) -> List[Tuple[str, str]]:
    host = strip_comments(preprocess_view(u4_src, MUSA_HOST_MACROS))
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    env_fn = extract_function_def(host, K_ENV_FN, required=False) or extract_function_def(dev, K_ENV_FN, required=False)
    if env_fn is None:
        return [("R2_ENV_FN_MISSING", f"{K_ENV_FN}() missing")]
    cpp = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <string>\n"
        + env_fn
        + f'\nint main() {{ std::printf("%d\\n", {K_ENV_FN}() ? 1 : 0); return 0; }}\n'
    )
    exe = X12.compile_cached_cpp(cpp, "x36b_env_cct")
    errs: List[Tuple[str, str]] = []
    for label, val, exp in ENV_CCT_CASES:
        env = dict(os.environ)
        env.pop(ENV_VAR, None)
        if val is not None:
            env[ENV_VAR] = val
        res = subprocess.run([str(exe)], env=env, text=True, capture_output=True)
        if exp is None:
            if res.returncode == 0:
                errs.append(("R2_ENV_DID_NOT_ABORT", f"[{label}] val={val!r} returned 0"))
            elif ENV_VAR not in res.stderr:
                errs.append(("R2_ENV_STDERR_MISSING", f"[{label}] stderr={res.stderr!r} missing {ENV_VAR}"))
        else:
            if res.returncode != 0 or res.stdout.strip() != str(exp):
                errs.append(("R2_ENV_WRONG_VALUE", f"[{label}] val={val!r} exp={exp} rc={res.returncode} out={res.stdout!r}"))
    return errs


# ============================================================================
# R3A: Route128 + Plan128 256-Fiber 0-ULP Oracle
# ============================================================================
R3_ROUTE_DRIVER = r'''
struct Route128Case {
    const char* name;
    int n;
    int n_expert;
    int pattern;
    uint32_t seed;
};

static uint32_t xs32(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

static void fill_logits128(const Route128Case& rc, std::vector<float>& rl) {
    const int n = rc.n, E = rc.n_expert, rr = n * 8;
    rl.assign(size_t(n) * size_t(E), -25.0f);
    uint32_t rng = rc.seed;
    auto rnd = [&]() -> float { return (float(xs32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 2.5f; };
    if (rc.pattern == 0) {
        // b16_288-like repeated p4 x 4: 4 distinct prompt rows repeated 4 times each.
        // All 16 tokens pick experts {200,201,202,203, 204,205,206,207} -> expert 200 appears in 16 tokens (cnt=16!).
        for (int t = 0; t < n; ++t) {
            for (int e = 0; e < E; ++e) rl[size_t(t) * E + e] = rnd();
            for (int k = 0; k < 8; ++k) rl[size_t(t) * E + (200 + k) % E] = 14.0f - 0.3f * float(k);
        }
    } else if (rc.pattern == 1) {
        // All disjoint U == 128: token t picks experts t*8 + k (requires E >= 128).
        for (int t = 0; t < n; ++t) {
            for (int e = 0; e < E; ++e) rl[size_t(t) * E + e] = -10.0f - 0.001f * float(e);
            for (int k = 0; k < 8; ++k) rl[size_t(t) * E + ((t * 8 + k) % E)] = 20.0f - 0.2f * float(k);
        }
    } else if (rc.pattern == 2) {
        // Overlap boundary: n=9. Tokens 0..7 choose SAME 8 experts {0..7} (only tok 0 creates active slots at tid 0..7).
        // Token 8 chooses {0..6, 100}: expert 100 first appears at tid = 8*8 + 7 = 71 >= n_u=9 -> active tid >= n_u!
        for (int t = 0; t < n; ++t) {
            for (int e = 0; e < E; ++e) rl[size_t(t) * E + e] = -15.0f - 0.001f * float(e);
            if (t < 8) {
                for (int k = 0; k < 8; ++k) rl[size_t(t) * E + k] = 12.0f - 0.4f * float(k);
            } else {
                for (int k = 0; k < 7; ++k) rl[size_t(t) * E + k] = 12.0f - 0.4f * float(k);
                rl[size_t(t) * E + 100] = 14.0f;
            }
        }
    } else if (rc.pattern == 3) {
        // Exact ties: all logits equal -> legacy route picks smallest expert ids 0..7 per token.
        for (int t = 0; t < n; ++t)
            for (int e = 0; e < E; ++e) rl[size_t(t) * E + e] = 3.5f;
    } else if (rc.pattern == 4) {
        // Mixed n=16 with E=256 -> random top-8 (various U in [8..128]).
        for (int t = 0; t < n; ++t) {
            for (int e = 0; e < E; ++e) rl[size_t(t) * E + e] = rnd();
            for (int k = 0; k < 8; ++k) {
                int hot = ((t / 4) * 6 + k * 2) % E;
                rl[size_t(t) * E + hot] = 9.0f + 0.1f * float(k);
            }
        }
    } else {
        // n=9 all disjoint U=72: tail slots [72..127] must clear.
        for (int t = 0; t < n; ++t) {
            for (int e = 0; e < E; ++e) rl[size_t(t) * E + e] = -12.0f - 0.001f * float(e);
            for (int k = 0; k < 8; ++k) rl[size_t(t) * E + (t * 8 + k) % E] = 13.0f - 0.3f * float(k);
        }
    }
}

static void pack128_put(uint64_t& lo, uint64_t& hi, int pos, uint32_t val) {
    if (pos < 8) lo |= uint64_t(val & 0xFFu) << (pos * 8);
    else hi |= uint64_t(val & 0xFFu) << ((pos - 8) * 8);
}
static uint32_t pack128_get(uint64_t lo, uint64_t hi, int pos) {
    if (pos < 8) return uint32_t((lo >> (pos * 8)) & 0xFFu);
    return uint32_t((hi >> ((pos - 8) * 8)) & 0xFFu);
}

static void check_plan128(const char* name, int n,
                          const int32_t* ids_ref, const float* wts_ref,
                          const int32_t* ids_got, const float* wts_got,
                          const ImmaCompactDedupPlan128& pl) {
    const int rr = n * 8;
    for (int i = 0; i < rr; ++i) {
        if (ids_got[i] != ids_ref[i]) {
            std::ostringstream os;
            os << "R3_IDS128_MISMATCH[" << name << "] i=" << i << " got=" << ids_got[i] << " ref=" << ids_ref[i];
            throw std::runtime_error(os.str());
        }
        if (!eq_f32_bits(wts_got[i], wts_ref[i]) || !std::isfinite(wts_got[i])) {
            std::ostringstream os;
            os << "R3_WTS128_0ULP_MISMATCH[" << name << "] i=" << i;
            throw std::runtime_error(os.str());
        }
    }

    struct Entry { int orig_a; int32_t eid; int32_t cnt; uint64_t dlo, dhi, tlo, thi; };
    std::vector<Entry> gold;
    for (int a = 0; a < rr; ++a) {
        const int tok = a >> 3;
        const int slot = a & 7;
        const int32_t eid = ids_ref[a];
        if (eid < 0) continue;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s)
            if (ids_ref[tok * 8 + s] == eid) first_in_tok = false;
        if (first_in_tok) {
            bool seen_prev = false;
            for (int idx = 0; idx < tok * 8; ++idx)
                if (ids_ref[idx] == eid) { seen_prev = true; break; }
            if (seen_prev) continue;
            int cnt = 1;
            uint64_t dlo = 0, dhi = 0, tlo = 0, thi = 0;
            pack128_put(dlo, dhi, 0, uint32_t(a));
            pack128_put(tlo, thi, 0, uint32_t(tok));
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (ids_ref[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        pack128_put(dlo, dhi, cnt, uint32_t(da));
                        pack128_put(tlo, thi, cnt, uint32_t(tn));
                        ++cnt;
                        break;
                    }
                }
            }
            gold.push_back({a, eid, cnt, dlo, dhi, tlo, thi});
        } else {
            uint64_t dlo = 0, dhi = 0, tlo = 0, thi = 0;
            pack128_put(dlo, dhi, 0, uint32_t(a));
            pack128_put(tlo, thi, 0, uint32_t(tok));
            gold.push_back({a, eid, 1, dlo, dhi, tlo, thi});
        }
    }
    std::stable_sort(gold.begin(), gold.end(), [](const Entry& x, const Entry& y) {
        if (x.cnt != y.cnt) return x.cnt > y.cnt;
        return x.orig_a < y.orig_a;
    });

    const int U = int(gold.size());
    if (U > 128 || U > rr) throw std::runtime_error("R3_BAD_UNIQUE_COUNT");
    std::vector<int> dst_seen(size_t(rr), 0);

    for (int i = 0; i < 128; ++i) {
        if (i < U) {
            const auto& g = gold[size_t(i)];
            if (pl.eid[i] != g.eid || pl.cnt[i] != g.cnt ||
                pl.dst_lo[i] != g.dlo || pl.dst_hi[i] != g.dhi ||
                pl.tok_lo[i] != g.tlo || pl.tok_hi[i] != g.thi) {
                std::ostringstream os;
                os << "R3_PLAN128_LPT_MISMATCH[" << name << "] slot=" << i
                   << " got(eid=" << pl.eid[i] << ",cnt=" << pl.cnt[i]
                   << ",dl=0x" << std::hex << pl.dst_lo[i] << ",dh=0x" << pl.dst_hi[i]
                   << ",tl=0x" << pl.tok_lo[i] << ",th=0x" << pl.tok_hi[i] << std::dec
                   << ") exp(eid=" << g.eid << ",cnt=" << g.cnt << ")";
                throw std::runtime_error(os.str());
            }
            if (i > 0 && pl.cnt[i - 1] < pl.cnt[i])
                throw std::runtime_error(std::string("R3_PLAN128_NOT_DESC:") + name);
            for (int c = 0; c < pl.cnt[i]; ++c) {
                const int d = int(pack128_get(pl.dst_lo[i], pl.dst_hi[i], c));
                const int tk = int(pack128_get(pl.tok_lo[i], pl.tok_hi[i], c));
                if (d < 0 || d >= rr) throw std::runtime_error(std::string("R3_DST_OOB:") + name);
                if (tk != (d >> 3)) throw std::runtime_error(std::string("R3_TOK_MISMATCH:") + name);
                if (ids_ref[d] != pl.eid[i]) throw std::runtime_error(std::string("R3_EID_MISMATCH:") + name);
                dst_seen[size_t(d)]++;
            }
        } else {
            if (pl.eid[i] != -1 || pl.cnt[i] != 0 || pl.dst_lo[i] != 0ULL || pl.dst_hi[i] != 0ULL ||
                pl.tok_lo[i] != 0ULL || pl.tok_hi[i] != 0ULL) {
                std::ostringstream os;
                os << "R3_TAIL_SLOT_NOT_CLEARED[" << name << "] slot=" << i
                   << " eid=" << pl.eid[i] << " cnt=" << pl.cnt[i];
                throw std::runtime_error(os.str());
            }
        }
    }
    for (int d = 0; d < rr; ++d) {
        if (dst_seen[size_t(d)] != 1) {
            std::ostringstream os;
            os << "R3_BIJECTION_BROKEN[" << name << "] dst=" << d << " seen=" << dst_seen[size_t(d)];
            throw std::runtime_error(os.str());
        }
    }
}

static void verify_route128(const Route128Case& rc, int sched_seed, GuardedBuf* reused_plan = nullptr) {
    const int n = rc.n, E = rc.n_expert, rr = n * 8;
    std::vector<float> rl_v;
    fill_logits128(rc, rl_v);
    GuardedBuf rl, ids_ref, wts_ref, ids_got, wts_got, local_plan;
    rl.alloc(rl_v.size() * sizeof(float));
    std::memcpy(rl.as<float>(), rl_v.data(), rl_v.size() * sizeof(float));
    ids_ref.alloc(size_t(rr) * sizeof(int32_t));
    wts_ref.alloc(size_t(rr) * sizeof(float));
    ids_got.alloc(size_t(rr) * sizeof(int32_t));
    wts_got.alloc(size_t(rr) * sizeof(float));
    GuardedBuf* plan = reused_plan;
    if (!plan) {
        local_plan.alloc(sizeof(ImmaCompactDedupPlan128));
        std::memset(local_plan.as<uint8_t>(), 0xA5, sizeof(ImmaCompactDedupPlan128));
        plan = &local_plan;
    }
    for (int tok = 0; tok < n; ++tok) {
        execute_cta_n(256, {unsigned(tok), 0, 0}, {unsigned(n), 1, 1}, [&]() {
            imma_u4_route_top8_batch_kernel(rl.as<float>(), E, ids_ref.as<int32_t>(), wts_ref.as<float>());
        }, sched_seed + tok);
    }
    execute_cta_n(256, {0, 0, 0}, {1, 1, 1}, [&]() {
        imma_u4_route_top8_and_compact_dedup_r16_kernel(
            rl.as<float>(), E, n, ids_got.as<int32_t>(), wts_got.as<float>(),
            plan->as<ImmaCompactDedupPlan128>());
    }, sched_seed);
    check_plan128(rc.name, n, ids_ref.as<int32_t>(), wts_ref.as<float>(),
                  ids_got.as<int32_t>(), wts_got.as<float>(), *plan->as<ImmaCompactDedupPlan128>());
}

int main() {
    static CtaRuntime rt;
    cta = &rt;
    const Route128Case cases[] = {
        {"r01_n16_repeated_p4x4_cnt16_full_hi", 16, 256, 0, 101u},
        {"r02_n16_all_disjoint_u128",           16, 256, 1, 202u},
        {"r03_n9_overlap_tid_ge_ucnt",           9, 256, 2, 303u},
        {"r04_n16_exact_ties",                  16, 256, 3, 404u},
        {"r05_n16_mixed_repeated_hot",          16, 256, 4, 505u},
        {"r06_n9_disjoint_u72_tail_clear",       9, 256, 5, 606u},
        {"r07_n10_mixed",                       10, 256, 4, 707u},
    };
    int count = 0;
    for (const auto& c : cases) { verify_route128(c, count + 11); ++count; }
    {
        GuardedBuf reused;
        reused.alloc(sizeof(ImmaCompactDedupPlan128));
        std::memset(reused.as<uint8_t>(), 0xEE, sizeof(ImmaCompactDedupPlan128));
        verify_route128({"r08a_fill_u128_same_buf", 16, 256, 1, 808u}, 3, &reused);
        verify_route128({"r08b_shrink_n9_tail_clear_same_buf", 9, 256, 5, 809u}, 4, &reused);
        ++count;
    }
    // Negative witness: corrupt tail slot eid on a valid plan -> comparator MUST throw
    {
        GuardedBuf rl, ids_ref, wts_ref, ids_got, wts_got, plan;
        const Route128Case rc{"neg_tail", 9, 256, 5, 919u};
        std::vector<float> rl_v; fill_logits128(rc, rl_v);
        rl.alloc(rl_v.size() * sizeof(float));
        std::memcpy(rl.as<float>(), rl_v.data(), rl_v.size() * sizeof(float));
        ids_ref.alloc(72 * sizeof(int32_t)); wts_ref.alloc(72 * sizeof(float));
        ids_got.alloc(72 * sizeof(int32_t)); wts_got.alloc(72 * sizeof(float));
        plan.alloc(sizeof(ImmaCompactDedupPlan128));
        std::memset(plan.as<uint8_t>(), 0xA5, sizeof(ImmaCompactDedupPlan128));
        for (int tok = 0; tok < 9; ++tok) {
            execute_cta_n(256, {unsigned(tok), 0, 0}, {9u, 1, 1}, [&]() {
                imma_u4_route_top8_batch_kernel(rl.as<float>(), 256, ids_ref.as<int32_t>(), wts_ref.as<float>());
            }, tok);
        }
        execute_cta_n(256, {0, 0, 0}, {1, 1, 1}, [&]() {
            imma_u4_route_top8_and_compact_dedup_r16_kernel(
                rl.as<float>(), 256, 9, ids_got.as<int32_t>(), wts_got.as<float>(),
                plan.as<ImmaCompactDedupPlan128>());
        }, 5);
        plan.as<ImmaCompactDedupPlan128>()->eid[100] = 7; // simulate missed tail clear (else-if bug)
        bool threw = false;
        try {
            check_plan128("neg_tail", 9, ids_ref.as<int32_t>(), wts_ref.as<float>(),
                          ids_got.as<int32_t>(), wts_got.as<float>(), *plan.as<ImmaCompactDedupPlan128>());
        } catch (const std::runtime_error&) { threw = true; }
        if (!threw) { std::fprintf(stderr, "NEG_WITNESS_TAIL_NOT_CAUGHT\n"); return 7; }
    }
    std::printf("R3_ROUTE128_ALL_OK count=%d\n", count);
    return 0;
}
'''


def run_route128_oracle(u4_src: str) -> Tuple[bool, str]:
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    needed = {
        "sortable": extract_function_def(dev, K_SORTABLE, required=False),
        "put": extract_function_def(dev, K_PACK_PUT, required=False),
        "get": extract_function_def(dev, K_PACK_GET, required=False),
        "plan128": extract_struct_def(dev, K_PLAN128, required=False),
        "leg_rt": extract_function_def(dev, LEGACY_ROUTE_BATCH, required=False),
        "new_rt": extract_function_def(dev, K_ROUTE128, required=False),
    }
    missing = [k for k, v in needed.items() if not v]
    if missing:
        return False, f"R3A_MISSING_SYMBOLS:{missing}"
    h_rw = "\n".join([
        re.sub(r"\b(?:__device__|__forceinline__|__restrict__)\b", "", needed["sortable"]),
        re.sub(r"\b(?:__device__|__forceinline__|__restrict__)\b", "", needed["put"]),
        re.sub(r"\b(?:__device__|__forceinline__|__restrict__)\b", "", needed["get"]),
    ])
    leg_rw, aid = _rewrite_for_oracle(needed["leg_rt"], 0)
    new_rw, _ = _rewrite_for_oracle(needed["new_rt"], aid)
    cpp = "\n".join([FIBER_PRELUDE, needed["plan128"], h_rw, leg_rw, new_rw, R3_ROUTE_DRIVER])
    try:
        res = compile_ubsan(cpp, "x36b_r3a_route128")
    except Exception as exc:
        return False, f"R3A_COMPILE_EXC:{exc}"
    if res.returncode != 0:
        return False, f"R3A_COMPILE_OR_RUN_FAIL rc={res.returncode} out={res.stdout[-400:]} err={res.stderr[-1200:]}"
    ok = "R3_ROUTE128_ALL_OK count=8" in res.stdout
    return ok, f"rc={res.returncode} out={res.stdout.strip()!r}"


# ============================================================================
# R3B: E2E R16 Legacy vs Plan GU/DOWN 0-ULP Oracle
# ============================================================================
R3_E2E_DRIVER = r'''
static uint32_t rng32(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
static float rng_f(uint32_t& s) { return (float(rng32(s) & 0xFFFFu) / 32768.0f - 1.0f) * 1.5f; }

static void pack128_put2(uint64_t& lo, uint64_t& hi, int pos, uint32_t val) {
    if (pos < 8) lo |= uint64_t(val & 0xFFu) << (pos * 8);
    else hi |= uint64_t(val & 0xFFu) << ((pos - 8) * 8);
}
static uint32_t pack128_get2(uint64_t lo, uint64_t hi, int pos) {
    if (pos < 8) return uint32_t((lo >> (pos * 8)) & 0xFFu);
    return uint32_t((hi >> ((pos - 8) * 8)) & 0xFFu);
}

static void pack_contig64_u4_16(const std::vector<uint8_t>& q4, int n_out, int n_in,
                                std::vector<uint8_t>& w_out, std::vector<uint32_t>& wsums) {
    require((n_out % 64) == 0 && (n_in % 128) == 0, "pack_contig64_u4 alignment");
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

struct E2e16Case {
    const char* name;
    int n;
    bool has_shared;
    bool split_proj;
    bool prefetch_w;
    bool serial_tile;
    bool prequant_h;
    int pattern; // 0=mixed, 1=all_same_cnt16, 2=all_disjoint_u128, 3=partial_u8_9
    float clamp_lim;
    bool null_one_expert;
    uint32_t seed;
};

static void verify_early_exit_guards16() {
    GuardedBuf poison0;
    poison0.alloc(0);
    ImmaCompactDedupPlan128 p_zero{};
    p_zero.cnt[0] = 0; p_zero.eid[0] = 0;
    ImmaCompactDedupPlan128 p_neg_cnt{};
    p_neg_cnt.cnt[0] = -3; p_neg_cnt.eid[0] = 0;
    ImmaCompactDedupPlan128 p_neg_eid{};
    p_neg_eid.cnt[0] = 2; p_neg_eid.eid[0] = -1;
    ImmaCompactDedupPlan128 p_null_slot{};
    p_null_slot.cnt[0] = 4; p_null_slot.eid[0] = 5;
    const void* slots_null[32] = {};

    auto check_zero = [](const CtaStats& st, const char* lbl) {
        require_s(st.barriers == 0, std::string("R3_EARLY_EXIT_BARRIER:") + lbl);
        require_s(st.smem_writes == 0, std::string("R3_EARLY_EXIT_SMEM_WRITE:") + lbl);
        require_s(st.sel_untouched, std::string("R3_EARLY_EXIT_SEL_MUTATED:") + lbl);
    };
    const ImmaCompactDedupPlan128* bad_plans[3] = {&p_zero, &p_neg_cnt, &p_neg_eid};
    const char* bad_names[3] = {"cnt_zero", "cnt_neg", "eid_neg"};
    for (int i = 0; i < 3; ++i) {
        check_zero(execute_cta_n(256, {0, 0, 0}, {16, 136, 1}, [&]() {
            imma_u4_moe_decode_gu_sk2_plan_subr2_r16_256_kernel<false, true, true>(
                poison0.as<const void* const>(), bad_plans[i],
                poison0.as<uint32_t>(), poison0.as<float>(), poison0.as<uint32_t>(), poison0.as<float>(),
                0, 0, 0, 0, 16, 128, 3.0f,
                poison0.as<uint8_t>(), 0, 0, poison0.as<uint8_t>(), 0, 0, poison0.as<float>(), 0.0f, 1.0f, 1.0f);
        }, i), bad_names[i]);
        check_zero(execute_cta_n(256, {0, 0, 0}, {2, 136, 1}, [&]() {
            imma_u4_moe_decode_down_fw256_plan_subr2_r16_inline_q512_kernel<false, true, true>(
                poison0.as<const void* const>(), bad_plans[i], poison0.as<float>(), poison0.as<float>(),
                0, 0, 0, 256, 16, 128,
                poison0.as<uint8_t>(), 0, 0, poison0.as<float>(), poison0.as<float>(), 1.0f,
                poison0.as<uint32_t>(), poison0.as<float>(), poison0.as<uint32_t>());
        }, i + 1), bad_names[i]);
    }
    check_zero(execute_cta_n(256, {0, 8, 0}, {16, 136, 1}, [&]() {
        imma_u4_moe_decode_gu_sk2_plan_subr2_r16_256_kernel<true, true, false>(
            slots_null, &p_null_slot,
            poison0.as<uint32_t>(), poison0.as<float>(), poison0.as<uint32_t>(), poison0.as<float>(),
            0, 0, 0, 0, 16, 128, 3.0f,
            poison0.as<uint8_t>(), 0, 0, poison0.as<uint8_t>(), 0, 0, poison0.as<float>(), 0.0f, 1.0f, 1.0f);
    }, 3), "gu_null_exp_slot");
    check_zero(execute_cta_n(256, {0, 8, 0}, {2, 136, 1}, [&]() {
        imma_u4_moe_decode_down_fw256_plan_subr2_r16_inline_q512_kernel<true, false, false>(
            slots_null, &p_null_slot, poison0.as<float>(), poison0.as<float>(),
            0, 0, 0, 256, 16, 128,
            poison0.as<uint8_t>(), 0, 0, poison0.as<float>(), poison0.as<float>(), 1.0f,
            poison0.as<uint32_t>(), poison0.as<float>(), poison0.as<uint32_t>());
    }, 4), "down_null_exp_slot");
}

template <bool HAS_SHARED, bool SPLIT_PROJ, bool PREFETCH_W, bool SERIAL_TILE, bool PREQUANT_H>
static void run_e2e16_impl(const E2e16Case& tc) {
    constexpr int kNEmbd = 256;
    constexpr int kGuIn = 2048;
    constexpr int kNFF = 512;
    const int n = tc.n;
    const int rr = n * 8;
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const int y_lpt = rr + sh_slots;
    const int E = (tc.pattern == 2) ? 256 : 256;
    uint32_t rng = tc.seed;

    std::vector<float> rl(size_t(n) * size_t(E), -8.0f);
    if (tc.pattern == 1) {
        const int picks[8] = {200, 201, 202, 203, 204, 205, 206, 207};
        for (int t = 0; t < n; ++t)
            for (int k = 0; k < 8; ++k)
                rl[size_t(t) * E + picks[k]] = 12.0f - 0.3f * float(k);
    } else if (tc.pattern == 2) {
        for (int t = 0; t < n; ++t) {
            for (int e = 0; e < E; ++e) rl[size_t(t) * E + e] = -10.0f - 0.001f * float(e);
            for (int k = 0; k < 8; ++k) rl[size_t(t) * E + ((t * 8 + k) % E)] = 20.0f - 0.2f * float(k);
        }
    } else if (tc.pattern == 3) {
        // n=9 overlap boundary (active tid >= n_u)
        for (int t = 0; t < n; ++t) {
            for (int e = 0; e < E; ++e) rl[size_t(t) * E + e] = -15.0f - 0.001f * float(e);
            if (t < 8) {
                for (int k = 0; k < 8; ++k) rl[size_t(t) * E + k] = 12.0f - 0.4f * float(k);
            } else {
                for (int k = 0; k < 7; ++k) rl[size_t(t) * E + k] = 12.0f - 0.4f * float(k);
                rl[size_t(t) * E + 100] = 14.0f;
            }
        }
    } else {
        for (int t = 0; t < n; ++t) {
            for (int e = 0; e < E; ++e) rl[size_t(t) * E + e] = rng_f(rng);
            for (int k = 0; k < 4; ++k) rl[size_t(t) * E + ((t / 4) * 4 + k) % E] = 7.0f - 0.2f * float(k);
        }
    }

    std::vector<int32_t> d_ids_ref(size_t(rr), -1), d_ids_got(size_t(rr), -1);
    std::vector<float> d_wts_ref(size_t(rr), 0.0f), d_wts_got(size_t(rr), 0.0f);
    ImmaCompactDedupPlan128 plan{};
    std::memset(&plan, 0x5A, sizeof(plan));

    for (int t = 0; t < n; ++t) {
        execute_cta_n(256, {unsigned(t), 0, 0}, {unsigned(n), 1, 1}, [&]() {
            imma_u4_route_top8_batch_kernel(rl.data(), E, d_ids_ref.data(), d_wts_ref.data());
        }, int(tc.seed) + t);
    }
    execute_cta_n(256, {0, 0, 0}, {1, 1, 1}, [&]() {
        imma_u4_route_top8_and_compact_dedup_r16_kernel(rl.data(), E, n, d_ids_got.data(), d_wts_got.data(), &plan);
    }, int(tc.seed));
    require_s(d_ids_ref == d_ids_got, std::string("R3_IDS16_MISMATCH:") + tc.name);
    for (int i = 0; i < rr; ++i)
        require_s(eq_f32_bits(d_wts_ref[size_t(i)], d_wts_got[size_t(i)]),
                  std::string("R3_WTS16_0ULP_MISMATCH:") + tc.name);

    constexpr int kNumSlabs = 4;
    std::vector<std::vector<uint8_t>> slabs(kNumSlabs);
    size_t gate_off = 0, up_off = 0, gu_sc_off = 0, gu_su_off = 0, down_off = 0, d_sc_off = 0, d_su_off = 0;
    for (int s = 0; s < kNumSlabs; ++s) {
        std::vector<uint8_t> g_q(size_t(kNFF) * kGuIn), u_q(size_t(kNFF) * kGuIn), d_q(size_t(kNEmbd) * kNFF);
        for (auto& v : g_q) v = uint8_t(rng32(rng) & 15u);
        for (auto& v : u_q) v = uint8_t(rng32(rng) & 15u);
        for (auto& v : d_q) v = uint8_t(rng32(rng) & 15u);
        std::vector<uint8_t> gw, uw, dw;
        std::vector<uint32_t> gsu, usu, dsu;
        pack_contig64_u4_16(g_q, kNFF, kGuIn, gw, gsu);
        pack_contig64_u4_16(u_q, kNFF, kGuIn, uw, usu);
        pack_contig64_u4_16(d_q, kNEmbd, kNFF, dw, dsu);
        std::vector<float> gsc(kNFF), usc(kNFF), dsc(kNEmbd);
        for (int i = 0; i < kNFF; ++i) {
            gsc[size_t(i)] = 0.01f + 0.02f * std::fabs(rng_f(rng));
            usc[size_t(i)] = 0.01f + 0.02f * std::fabs(rng_f(rng));
        }
        for (int i = 0; i < kNEmbd; ++i) dsc[size_t(i)] = 0.01f + 0.03f * std::fabs(rng_f(rng));
        gate_off = 0;
        gu_sc_off = gw.size();
        gu_su_off = gu_sc_off + gsc.size() * sizeof(float);
        const size_t block_gu = gu_su_off + gsu.size() * sizeof(uint32_t);
        up_off = block_gu;
        down_off = up_off + block_gu;
        d_sc_off = dw.size();
        d_su_off = d_sc_off + dsc.size() * sizeof(float);
        const size_t total_b = down_off + d_su_off + dsu.size() * sizeof(uint32_t);
        slabs[size_t(s)].assign(total_b, 0u);
        uint8_t* p = slabs[size_t(s)].data();
        std::memcpy(p + gate_off, gw.data(), gw.size());
        std::memcpy(p + gate_off + gu_sc_off, gsc.data(), gsc.size() * sizeof(float));
        std::memcpy(p + gate_off + gu_su_off, gsu.data(), gsu.size() * sizeof(uint32_t));
        std::memcpy(p + up_off, uw.data(), uw.size());
        std::memcpy(p + up_off + gu_sc_off, usc.data(), usc.size() * sizeof(float));
        std::memcpy(p + up_off + gu_su_off, usu.data(), usu.size() * sizeof(uint32_t));
        std::memcpy(p + down_off, dw.data(), dw.size());
        std::memcpy(p + down_off + d_sc_off, dsc.data(), dsc.size() * sizeof(float));
        std::memcpy(p + down_off + d_su_off, dsu.data(), dsu.size() * sizeof(uint32_t));
    }
    std::vector<const void*> slots_layer(size_t(E), nullptr);
    for (int e = 0; e < E; ++e) slots_layer[size_t(e)] = slabs[size_t(e % kNumSlabs)].data();
    if (tc.null_one_expert && plan.eid[0] >= 0) slots_layer[size_t(plan.eid[0])] = nullptr;

    const uint8_t* sh_g = slabs[0].data() + gate_off;
    const uint8_t* sh_u = slabs[0].data() + up_off;
    const uint8_t* sh_d = slabs[0].data() + down_off;

    GuardedBuf x_u32_g, x_sc_g, x_su_g, h_ref_g, h_got_g, sh_h_ref_g, sh_h_got_g, d_ref_g, d_got_g, sh_d_ref_g, sh_d_got_g;
    x_u32_g.alloc(size_t(n) * 512u * sizeof(uint32_t));
    x_sc_g.alloc(size_t(n) * sizeof(float));
    x_su_g.alloc(size_t(n) * sizeof(uint32_t));
    for (int t = 0; t < n; ++t) {
        x_sc_g.as<float>()[t] = 0.02f + 0.02f * std::fabs(rng_f(rng));
        uint32_t s = 0u;
        for (int w = 0; w < 512; ++w) {
            uint32_t b0 = 1u + (rng32(rng) % 254u), b1 = 1u + (rng32(rng) % 254u);
            uint32_t b2 = 1u + (rng32(rng) % 254u), b3 = 1u + (rng32(rng) % 254u);
            x_u32_g.as<uint32_t>()[size_t(t) * 512u + size_t(w)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            s += b0 + b1 + b2 + b3;
        }
        x_su_g.as<uint32_t>()[t] = s;
    }

    const size_t h_cnt = size_t(rr) * kNFF;
    const size_t sh_h_cnt = size_t(n) * kNFF;
    const size_t d_cnt = size_t(rr) * kNEmbd;
    const size_t sh_d_cnt = size_t(n) * kNEmbd;
    h_ref_g.alloc(h_cnt * sizeof(float)); h_got_g.alloc(h_cnt * sizeof(float));
    sh_h_ref_g.alloc(sh_h_cnt * sizeof(float)); sh_h_got_g.alloc(sh_h_cnt * sizeof(float));
    d_ref_g.alloc(d_cnt * sizeof(float)); d_got_g.alloc(d_cnt * sizeof(float));
    sh_d_ref_g.alloc(sh_d_cnt * sizeof(float)); sh_d_got_g.alloc(sh_d_cnt * sizeof(float));
    std::fill_n(h_ref_g.as<float>(), h_cnt, -77.0f); std::fill_n(h_got_g.as<float>(), h_cnt, -77.0f);
    std::fill_n(sh_h_ref_g.as<float>(), sh_h_cnt, -88.0f); std::fill_n(sh_h_got_g.as<float>(), sh_h_cnt, -88.0f);
    std::fill_n(d_ref_g.as<float>(), d_cnt, -55.0f); std::fill_n(d_got_g.as<float>(), d_cnt, -55.0f);
    std::fill_n(sh_d_ref_g.as<float>(), sh_d_cnt, -66.0f); std::fill_n(sh_d_got_g.as<float>(), sh_d_cnt, -66.0f);

    GuardedBuf poison0;
    poison0.alloc(0);
    int empty_gu = 0, empty_dn = 0;

    // Legacy GU
    for (int bx = 0; bx < 16; ++bx) {
        for (int by = 0; by < y_lpt; ++by) {
            execute_cta_n(256, {unsigned(bx), unsigned(by), 0}, {16u, unsigned(y_lpt), 1u}, [&]() {
                imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel<HAS_SHARED, SPLIT_PROJ, PREFETCH_W>(
                    slots_layer.data(), d_ids_ref.data(),
                    x_u32_g.as<uint32_t>(), x_sc_g.as<float>(), x_su_g.as<uint32_t>(), h_ref_g.as<float>(),
                    gate_off, up_off, gu_sc_off, gu_su_off, n, rr, tc.clamp_lim,
                    HAS_SHARED ? sh_g : nullptr, gu_sc_off, gu_su_off,
                    HAS_SHARED ? sh_u : nullptr, gu_sc_off, gu_su_off,
                    HAS_SHARED ? sh_h_ref_g.as<float>() : nullptr, tc.clamp_lim, 0.9f, 1.1f);
            }, int(tc.seed) + bx * 3 + by);
        }
    }
    // Plan GU
    for (int bx = 0; bx < 16; ++bx) {
        for (int by = 0; by < y_lpt; ++by) {
            const bool is_sh = HAS_SHARED && (by < sh_slots);
            const int a = by - sh_slots;
            const bool is_empty_slot = (!is_sh) && (plan.cnt[a] <= 0);
            if (is_empty_slot) {
                CtaStats st = execute_cta_n(256, {unsigned(bx), unsigned(by), 0}, {16u, unsigned(y_lpt), 1u}, [&]() {
                    imma_u4_moe_decode_gu_sk2_plan_subr2_r16_256_kernel<HAS_SHARED, SPLIT_PROJ, PREFETCH_W>(
                        poison0.as<const void* const>(), &plan,
                        poison0.as<uint32_t>(), poison0.as<float>(), poison0.as<uint32_t>(), poison0.as<float>(),
                        gate_off, up_off, gu_sc_off, gu_su_off, n, rr, tc.clamp_lim,
                        poison0.as<uint8_t>(), gu_sc_off, gu_su_off,
                        poison0.as<uint8_t>(), gu_sc_off, gu_su_off,
                        poison0.as<float>(), tc.clamp_lim, 0.9f, 1.1f);
                }, int(tc.seed) + bx * 3 + by);
                require_s(st.barriers == 0, std::string("R3_GU16_EMPTY_BARRIERS:") + tc.name);
                require_s(st.smem_writes == 0, std::string("R3_GU16_EMPTY_SMEM_WRITES:") + tc.name);
                require_s(st.sel_untouched, std::string("R3_GU16_EMPTY_SEL_MUT:") + tc.name);
                ++empty_gu;
            } else {
                execute_cta_n(256, {unsigned(bx), unsigned(by), 0}, {16u, unsigned(y_lpt), 1u}, [&]() {
                    imma_u4_moe_decode_gu_sk2_plan_subr2_r16_256_kernel<HAS_SHARED, SPLIT_PROJ, PREFETCH_W>(
                        slots_layer.data(), &plan,
                        x_u32_g.as<uint32_t>(), x_sc_g.as<float>(), x_su_g.as<uint32_t>(), h_got_g.as<float>(),
                        gate_off, up_off, gu_sc_off, gu_su_off, n, rr, tc.clamp_lim,
                        HAS_SHARED ? sh_g : nullptr, gu_sc_off, gu_su_off,
                        HAS_SHARED ? sh_u : nullptr, gu_sc_off, gu_su_off,
                        HAS_SHARED ? sh_h_got_g.as<float>() : nullptr, tc.clamp_lim, 0.9f, 1.1f);
                }, int(tc.seed) + bx * 3 + by);
            }
        }
    }
    for (size_t i = 0; i < h_cnt; ++i) {
        if (!eq_f32_bits(h_got_g.as<float>()[i], h_ref_g.as<float>()[i])) {
            std::ostringstream os;
            os << "R3_GU16_0ULP_MISMATCH[" << tc.name << "] idx=" << i
               << " got=" << h_got_g.as<float>()[i] << " ref=" << h_ref_g.as<float>()[i];
            throw std::runtime_error(os.str());
        }
    }
    if (HAS_SHARED) {
        for (size_t i = 0; i < sh_h_cnt; ++i)
            require_s(eq_f32_bits(sh_h_got_g.as<float>()[i], sh_h_ref_g.as<float>()[i]),
                      std::string("R3_GU16_SH_0ULP_MISMATCH:") + tc.name);
    }

    const int tot_h = rr + (HAS_SHARED ? n : 0);
    GuardedBuf h_u32_g, h_sc_g, h_su_g;
    if constexpr (PREQUANT_H) {
        h_u32_g.alloc(size_t(tot_h) * 128u * sizeof(uint32_t));
        h_sc_g.alloc(size_t(tot_h) * sizeof(float));
        h_su_g.alloc(size_t(tot_h) * sizeof(uint32_t));
        for (int b = 0; b < tot_h; ++b) {
            execute_cta_n(128, {unsigned(b), 0, 0}, {unsigned(tot_h), 1, 1}, [&]() {
                imma_u4_quant_h512_batch_kernel(
                    h_got_g.as<float>(), HAS_SHARED ? sh_h_got_g.as<float>() : nullptr, rr, HAS_SHARED ? n : 0,
                    h_u32_g.as<uint32_t>(), h_sc_g.as<float>(), h_su_g.as<uint32_t>());
            }, int(tc.seed) + b);
        }
    }

    const int n_bx = kNEmbd / 128;
    for (int bx = 0; bx < n_bx; ++bx) {
        for (int by = 0; by < y_lpt; ++by) {
            execute_cta_n(256, {unsigned(bx), unsigned(by), 0}, {unsigned(n_bx), unsigned(y_lpt), 1u}, [&]() {
                imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel<HAS_SHARED, SERIAL_TILE, PREQUANT_H>(
                    slots_layer.data(), d_ids_ref.data(), h_ref_g.as<float>(), d_ref_g.as<float>(),
                    down_off, d_sc_off, d_su_off, kNEmbd, n, rr,
                    HAS_SHARED ? sh_d : nullptr, d_sc_off, d_su_off,
                    HAS_SHARED ? sh_h_ref_g.as<float>() : nullptr, HAS_SHARED ? sh_d_ref_g.as<float>() : nullptr, 0.85f,
                    PREQUANT_H ? h_u32_g.as<uint32_t>() : nullptr,
                    PREQUANT_H ? h_sc_g.as<float>() : nullptr,
                    PREQUANT_H ? h_su_g.as<uint32_t>() : nullptr);
            }, int(tc.seed) + bx * 17 + by);

            const bool is_sh = HAS_SHARED && (by < sh_slots);
            const int a = by - sh_slots;
            const bool is_empty_slot = (!is_sh) && (plan.cnt[a] <= 0);
            if (is_empty_slot) {
                CtaStats st = execute_cta_n(256, {unsigned(bx), unsigned(by), 0}, {unsigned(n_bx), unsigned(y_lpt), 1u}, [&]() {
                    imma_u4_moe_decode_down_fw256_plan_subr2_r16_inline_q512_kernel<HAS_SHARED, SERIAL_TILE, PREQUANT_H>(
                        poison0.as<const void* const>(), &plan, poison0.as<float>(), poison0.as<float>(),
                        down_off, d_sc_off, d_su_off, kNEmbd, n, rr,
                        poison0.as<uint8_t>(), d_sc_off, d_su_off,
                        poison0.as<float>(), poison0.as<float>(), 0.85f,
                        poison0.as<uint32_t>(), poison0.as<float>(), poison0.as<uint32_t>());
                }, int(tc.seed) + bx * 17 + by);
                require_s(st.barriers == 0, std::string("R3_DN16_EMPTY_BARRIERS:") + tc.name);
                require_s(st.smem_writes == 0, std::string("R3_DN16_EMPTY_SMEM_WRITES:") + tc.name);
                require_s(st.sel_untouched, std::string("R3_DN16_EMPTY_SEL_MUT:") + tc.name);
                ++empty_dn;
            } else {
                execute_cta_n(256, {unsigned(bx), unsigned(by), 0}, {unsigned(n_bx), unsigned(y_lpt), 1u}, [&]() {
                    imma_u4_moe_decode_down_fw256_plan_subr2_r16_inline_q512_kernel<HAS_SHARED, SERIAL_TILE, PREQUANT_H>(
                        slots_layer.data(), &plan, h_got_g.as<float>(), d_got_g.as<float>(),
                        down_off, d_sc_off, d_su_off, kNEmbd, n, rr,
                        HAS_SHARED ? sh_d : nullptr, d_sc_off, d_su_off,
                        HAS_SHARED ? sh_h_got_g.as<float>() : nullptr, HAS_SHARED ? sh_d_got_g.as<float>() : nullptr, 0.85f,
                        PREQUANT_H ? h_u32_g.as<uint32_t>() : nullptr,
                        PREQUANT_H ? h_sc_g.as<float>() : nullptr,
                        PREQUANT_H ? h_su_g.as<uint32_t>() : nullptr);
                }, int(tc.seed) + bx * 17 + by);
            }
        }
    }
    for (size_t i = 0; i < d_cnt; ++i) {
        if (!eq_f32_bits(d_got_g.as<float>()[i], d_ref_g.as<float>()[i])) {
            std::ostringstream os;
            os << "R3_DN16_0ULP_MISMATCH[" << tc.name << "] idx=" << i
               << " got=" << d_got_g.as<float>()[i] << " ref=" << d_ref_g.as<float>()[i];
            throw std::runtime_error(os.str());
        }
    }
    if (HAS_SHARED) {
        for (size_t i = 0; i < sh_d_cnt; ++i)
            require_s(eq_f32_bits(sh_d_got_g.as<float>()[i], sh_d_ref_g.as<float>()[i]),
                      std::string("R3_DN16_SH_0ULP_MISMATCH:") + tc.name);
    }
    if (tc.pattern == 1 || tc.pattern == 3 || tc.pattern == 2) {
        if (!(empty_gu > 0 && empty_dn > 0))
            fprintf(stderr, "NOTE_EMPTY_CTAS[%s]: gu=%d dn=%d\n", tc.name, empty_gu, empty_dn);
    }
}

int main() {
    static CtaRuntime rt;
    cta = &rt;
    verify_early_exit_guards16();
    // Table-driven Algorithm G witnesses across HAS_SHARED x SPLIT_PROJ x PREFETCH_W x SERIAL_TILE x PREQUANT_H x n x pattern
    run_e2e16_impl<true,  true,  true,  true,  true >({"e01_n16_sh_split_preq_p4x4_cnt16", 16, true,  true,  true,  true,  true,  1, 3.0f, false, 11u});
    run_e2e16_impl<true,  false, false, false, false>({"e02_n16_sh_nosplit_nopreq_mixed",  16, true,  false, false, false, false, 0, 2.5f, false, 22u});
    run_e2e16_impl<false, true,  true,  true,  true >({"e03_n16_nosh_split_preq_mixed",    16, false, true,  true,  true,  true,  0, 3.5f, false, 33u});
    run_e2e16_impl<true,  true,  false, true,  false>({"e04_n9_odd_sh_overlap_no_preq",     9, true,  true,  false, true,  false, 3, 2.0f, false, 44u});
    run_e2e16_impl<false, false, true,  false, true >({"e05_n10_nosh_nosplit_preq_null",   10, false, false, true,  false, true,  0, 3.0f, true,  55u});
    run_e2e16_impl<true,  true,  true,  true,  true >({"e06_n16_sh_u128_all_disjoint",     16, true,  true,  true,  true,  true,  2, 2.75f, false, 66u});
    run_e2e16_impl<true,  true,  true,  true,  false>({"e07_n16_sh_preq_mixed_odd_cnt",    16, true,  true,  true,  true,  false, 0, 3.0f, false, 77u});
    std::printf("R3_E2E16_ALL_OK count=7\n");
    return 0;
}
'''


def run_e2e16_oracle(u4_src: str) -> Tuple[bool, str]:
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    syms = {
        "plan128": extract_struct_def(dev, K_PLAN128, required=False),
        "put": extract_function_def(dev, K_PACK_PUT, required=False),
        "get": extract_function_def(dev, K_PACK_GET, required=False),
        "sortable": extract_function_def(dev, K_SORTABLE, required=False),
        "leg_rt": extract_function_def(dev, LEGACY_ROUTE_BATCH, required=False),
        "new_rt": extract_function_def(dev, K_ROUTE128, required=False),
        "leg_gu": extract_function_def(dev, LEGACY_GU16, required=False),
        "leg_dn": extract_function_def(dev, LEGACY_DN16, required=False),
        "new_gu": extract_function_def(dev, K_PLAN_GU16, required=False),
        "new_dn": extract_function_def(dev, K_PLAN_DN16, required=False),
        "h512": extract_function_def(dev, LEGACY_QUANT_H512, required=False, param_substr="int rr"),
    }
    missing = [k for k, v in syms.items() if not v]
    if missing:
        return False, f"R3B_MISSING_SYMBOLS:{missing}"
    helpers = "\n".join([
        re.sub(r"\b(?:__device__|__forceinline__|__restrict__)\b", "", syms["put"]),
        re.sub(r"\b(?:__device__|__forceinline__|__restrict__)\b", "", syms["get"]),
        re.sub(r"\b(?:__device__|__forceinline__|__restrict__)\b", "", syms["sortable"]),
    ])
    parts: List[str] = [FIBER_PRELUDE, syms["plan128"], helpers]
    aid = 0
    for key in ("leg_rt", "new_rt", "leg_gu", "leg_dn", "new_gu", "new_dn", "h512"):
        rw, aid = _rewrite_for_oracle(syms[key], aid)
        parts.append(rw)
    parts.append(R3_E2E_DRIVER)
    cpp = "\n".join(parts)
    try:
        res = compile_ubsan(cpp, "x36b_r3b_e2e16")
    except Exception as exc:
        return False, f"R3B_COMPILE_EXC:{exc}"
    if res.returncode != 0:
        return False, f"R3B_COMPILE_OR_RUN_FAIL rc={res.returncode} out={res.stdout[-400:]} err={res.stderr[-1500:]}"
    ok = "R3_E2E16_ALL_OK count=7" in res.stdout
    return ok, f"rc={res.returncode} out={res.stdout.strip()!r}"


# ============================================================================
# R4: Surgical Single-Fault Adversarial Mutants (>= 18, 100% killed)
# ============================================================================
def _replace_in_fn(src: str, fn_name: str, tr: Callable[[str], str], label: str) -> str:
    fn = extract_function_def(src, fn_name, required=False)
    if fn is None:
        raise AssertionError(f"Mutant {label}: function {fn_name} not found")
    mut = tr(fn)
    if mut == fn:
        raise AssertionError(f"Mutant {label}: transform no-op in {fn_name}")
    return src.replace(fn, mut, 1)


def _replace_in_struct(src: str, sname: str, tr: Callable[[str], str], label: str) -> str:
    st = extract_struct_def(src, sname, required=False)
    if st is None:
        raise AssertionError(f"Mutant {label}: struct {sname} not found")
    mut = tr(st)
    if mut == st:
        raise AssertionError(f"Mutant {label}: transform no-op in {sname}")
    return src.replace(st, mut, 1)


@dataclass(frozen=True)
class MutantSpec:
    name: str
    desc: str
    mutate: Callable[[str], str]
    gate: str  # "r1" | "env" | "r3a" | "r3b"


def _mu(s: str) -> str:
    return re.sub(r"\s+", " ", s)


MUTANTS: Tuple[MutantSpec, ...] = (
    MutantSpec("M01_ENV_DEFAULT_TRUE", "Env default false -> true",
               lambda s: _replace_in_fn(s, K_ENV_FN, lambda f: re.sub(
                   r"(if\s*\(\s*!\s*v\b[^;{]*?\)\s*(?:\{\s*)?return\s+)false\s*;", r"\1true;", f, count=1), "M01"), "r1"),
    MutantSpec("M02_ENV_NO_ABORT", "Remove abort() from env toggle",
               lambda s: _replace_in_fn(s, K_ENV_FN, lambda f: re.sub(
                   r"\b(?:std::)?abort\s*\(\s*\)\s*;", "return false;", f, count=1), "M02"), "env"),
    MutantSpec("M03_ENV_WRONG_VAR", "Env var name typo",
               lambda s: _replace_in_fn(s, K_ENV_FN, lambda f: f.replace(ENV_VAR, "HERD_WRONG_R16_PLAN_ENV"), "M03"), "r1"),
    MutantSpec("M04_ENV_NO_STDERR", "Redirect env diagnostic from stderr to stdout",
               lambda s: _replace_in_fn(s, K_ENV_FN, lambda f: f.replace("stderr", "stdout", 1), "M04"), "r1"),
    MutantSpec("M05_PLAN128_FIELD_SIZE", "Truncate plan128 eid[128] -> eid[64]",
               lambda s: _replace_in_struct(s, K_PLAN128, lambda st: st.replace("eid[128]", "eid[64]", 1), "M05"), "r1"),
    MutantSpec("M06_PLAN128_OFF_OVERLAP", "Move plan128 offset into preq scratch (64000)",
               lambda s: re.sub(rf"(static\s+constexpr\s+size_t\s+{K_PLAN128_OFF}\s*=\s*)[^;]+;", r"\g<1>64000u;", s, count=1), "r1"),
    MutantSpec("M07_LEGACY_PLAN_MODIFIED", "Pollute legacy 64-slot ImmaCompactDedupPlan",
               lambda s: _replace_in_struct(s, LEGACY_PLAN, lambda st: st.replace("eid[64]", "eid[32]", 1), "M07"), "r1"),
    MutantSpec("M08_ROUTE128_SHFL", "Inject __shfl_xor_sync into route128",
               lambda s: _replace_in_fn(s, K_ROUTE128, lambda f: f.replace("__syncthreads();", "(void)__shfl_xor_sync(0xffffffffu, tid, 1);\n    __syncthreads();", 1), "M08"), "r1"),
    MutantSpec("M09_ROUTE128_ATOMIC", "Inject atomicAdd into route128",
               lambda s: _replace_in_fn(s, K_ROUTE128, lambda f: f.replace("__syncthreads();", "(void)atomicAdd((unsigned*)0, 0u);\n    __syncthreads();", 1), "M09"), "r1"),
    MutantSpec("M10_ROUTE128_SMEM_BLOAT", "Add 200-float __shared__ to route128 (SMEM > 2560)",
               lambda s: _replace_in_fn(s, K_ROUTE128, lambda f: f.replace("{", "{\n    __shared__ float s_bloat[200];", 1), "M10"), "r1"),
    MutantSpec("M11_ROUTE128_SOFTMAX_FLOOR", "Corrupt 6.103515625e-5f softmax floor",
               lambda s: _replace_in_fn(s, K_ROUTE128, lambda f: f.replace("6.103515625e-5f", "0.0f", 1), "M11"), "r1"),
    MutantSpec("M12_ROUTE128_TAIL_EID", "Corrupt tail plan->eid[tid] = -1 -> -2 (behavioral plan mismatch)",
               lambda s: _replace_in_fn(s, K_ROUTE128, lambda f: re.sub(r"plan\s*->\s*eid\s*\[\s*tid\s*\]\s*=\s*-1\s*;", "plan->eid[tid] = -2;", f, count=1), "M12"), "r3a"),
    MutantSpec("M13_ROUTE128_DROP_LAUNCH_BOUNDS", "Remove __launch_bounds__(256, 4) from route128",
               lambda s: _replace_in_fn(s, K_ROUTE128, lambda f: f.replace("__launch_bounds__(256, 4)", "", 1), "M13"), "r1"),
    MutantSpec("M14_GU16_NO_EARLY_EXIT", "Disable `if (cnt <= 0) return;` in plan GU R16",
               lambda s: _replace_in_fn(s, K_PLAN_GU16, lambda f: f.replace("if (cnt <= 0) return;", "if (false) return;"), "M14"), "r3b"),
    MutantSpec("M15_DN16_NO_EARLY_EXIT", "Disable `if (cnt <= 0) return;` in plan DOWN R16",
               lambda s: _replace_in_fn(s, K_PLAN_DN16, lambda f: f.replace("if (cnt <= 0) return;", "if (false) return;"), "M15"), "r3b"),
    MutantSpec("M16_GU16_SYNC_BEFORE_EXIT", "Inject __syncthreads() before early exit in plan GU R16",
               lambda s: _replace_in_fn(s, K_PLAN_GU16, lambda f: f.replace("{", "{\n    __syncthreads();", 1), "M16"), "r1"),
    MutantSpec("M17_DN16_SMEM_BLOAT", "Add 256-float __shared__ to plan DOWN R16 (SMEM > 1800)",
               lambda s: _replace_in_fn(s, K_PLAN_DN16, lambda f: f.replace("{", "{\n    __shared__ float s_bloat[256];", 1), "M17"), "r1"),
    MutantSpec("M18_GU16_DROP_PREFETCH_W", "Strip PREFETCH_W from plan GU R16",
               lambda s: _replace_in_fn(s, K_PLAN_GU16, lambda f: f.replace("PREFETCH_W", "false"), "M18"), "r1"),
    MutantSpec("M19_DN16_DROP_PREQUANT_H", "Strip PREQUANT_H from plan DOWN R16",
               lambda s: _replace_in_fn(s, K_PLAN_DN16, lambda f: f.replace("PREQUANT_H", "false"), "M19"), "r1"),
    MutantSpec("M20_TRY16_DROP_GUARD_N", "Relax n > 16 / n <= 16 guard in try_launch_plan_r16",
               lambda s: _replace_in_fn(s, K_TRY16, lambda f: re.sub(r"\bn\s*>\s*16\b", "n > 8", re.sub(r"\bn\s*<=\s*16\b", "n <= 8", f, count=1), count=1), "M20"), "r1"),
    MutantSpec("M21_TRY16_CUDAMALLOC", "Inject cudaMalloc into try_launch_plan_r16",
               lambda s: _replace_in_fn(s, K_TRY16, lambda f: f.replace("{", "{\n    (void)cudaMalloc(nullptr, 1024);", 1), "M21"), "r1"),
    MutantSpec("M22_LAUNCH16_DROP_TRY", "Remove try_launch_plan_r16 interception from launch_moe_dedup_r16",
               lambda s: _replace_in_fn(s, LEGACY_LAUNCH16, lambda f: f.replace(K_TRY16 + "(", K_TRY16 + "_off(", 1), "M22"), "r1"),
    MutantSpec("M23_X36C_ADD_ACC_PIN", "Re-inject accumulator `+R`(a0) pin in u3_dp12_u4_r2",
               lambda s: _replace_in_fn(s, K_DP12, lambda f: f.replace('asm volatile("" : "+R"(w0));', 'asm volatile("" : "+R"(w0));\n    asm volatile("" : "+R"(a0));', 1), "M23"), "r1"),
    MutantSpec("M24_X36C_DROP_W1_PIN", "Remove weight w1 `+R` pin in u3_dp12_u4_r2",
               lambda s: _replace_in_fn(s, K_DP12, lambda f: f.replace('asm volatile("" : "+R"(w1));', "", 1), "M24"), "r1"),
    MutantSpec("M25_X36C_MULTI_OPERAND_PIN", "Make weight pin multi-operand `+R`(w0), `+R`(w1)",
               lambda s: _replace_in_fn(s, K_DP12, lambda f: f.replace('asm volatile("" : "+R"(w0));', 'asm volatile("" : "+R"(w0), "+R"(w1));', 1), "M25"), "r1"),
    MutantSpec("M26_TRY16_DROP_PLAN_OFF", "Wrong plan offset constant inside try_launch_plan_r16",
               lambda s: _replace_in_fn(s, K_TRY16, lambda f: f.replace(K_PLAN128_OFF, LEGACY_PLAN_OFF) if K_PLAN128_OFF in f else f, "M26"), "r1"),
    MutantSpec("M27_ROUTE128_DROP_SYNC", "Drop first __syncthreads() in route128 (behavioral race/mismatch)",
               lambda s: _replace_in_fn(s, K_ROUTE128, lambda f: re.sub(r"__syncthreads\s*\(\s*\)\s*;", "/* dropped sync */", f, count=1), "M27"), "r3a"),
)


# ============================================================================
# Unittest Suite
# ============================================================================
class TestWaveX36bMoeR16CompactPlan(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = U4_SRC_PATH.read_text(encoding="utf-8")

    def test_r1_env_failclosed_plan128_layout_dispatch_static_and_x36c_pins(self) -> None:
        errs = audit_r1_static(self.raw_src)
        if errs:
            self.fail("Wave X36-B/C R1 static audit failed:\n" +
                      "\n".join(f"  [{rid}] {msg}" for rid, msg in errs))

    def test_r2_env_fail_closed_cct(self) -> None:
        errs = run_env_cct(self.raw_src)
        if errs:
            self.fail("Wave X36-B env CCT failed:\n" +
                      "\n".join(f"  [{rid}] {msg}" for rid, msg in errs))

    def test_r3_route128_and_r16_plan_consumers_0ulp_oracle(self) -> None:
        ok, msg = run_route128_oracle(self.raw_src)
        self.assertTrue(ok, f"R3A route128 256-fiber oracle failed: {msg}")
        ok2, msg2 = run_e2e16_oracle(self.raw_src)
        self.assertTrue(ok2, f"R3B R16 plan GU/DOWN E2E 0-ULP oracle failed: {msg2}")

    def test_r4_adversarial_single_fault_mutants(self) -> None:
        self.assertGreaterEqual(len(MUTANTS), 18, f"expected >=18 mutants, got {len(MUTANTS)}")
        base_errs = audit_r1_static(self.raw_src) + run_env_cct(self.raw_src)
        if base_errs:
            self.fail("Baseline R1/R2 must be GREEN before mutant hunt:\n" +
                      "\n".join(f"  [{rid}] {msg}" for rid, msg in base_errs))
        survivors: List[str] = []
        for m in MUTANTS:
            try:
                mut_src = m.mutate(self.raw_src)
            except AssertionError as exc:
                survivors.append(f"{m.name}: mutation failed: {exc}")
                continue
            if mut_src == self.raw_src:
                survivors.append(f"{m.name}: no-op mutation")
                continue
            if m.gate == "r1":
                killed = bool(audit_r1_static(mut_src))
            elif m.gate == "env":
                killed = bool(run_env_cct(mut_src))
            elif m.gate == "r3a":
                okm, _ = run_route128_oracle(mut_src)
                killed = not okm
            elif m.gate == "r3b":
                okm, _ = run_e2e16_oracle(mut_src)
                killed = not okm
            else:
                raise AssertionError(f"unknown gate {m.gate}")
            if not killed:
                survivors.append(f"{m.name} ({m.desc})")
        self.assertEqual([], survivors, "Surviving mutants:\n" + "\n".join(survivors))


if __name__ == "__main__":
    unittest.main(verbosity=2)
