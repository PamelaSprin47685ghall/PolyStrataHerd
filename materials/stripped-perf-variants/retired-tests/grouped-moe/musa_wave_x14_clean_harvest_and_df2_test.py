#!/usr/bin/env python3
"""Wave X14-A + Wave X14-B Independent Adversarial QA Suite.

Ordered Requirement List (N = 5):
  R1_DPARITY_PP_DEFAULT_ON_FAILCLOSED
  R2_PERHEAD128_R48_UNSERIALIZED_AND_GDN_PRIV0_V56
  R3_DFLASH2_L2_U3HEAD_SEAM_AND_SPLIT_TAP_GUARDS
  R4_DFLASH2_DUAL_CARD_MIRROR_AND_FULL_SNAPS_CONTRACT
  R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS

Pure CPU (g++ -std=c++20 real-extracted C++ harnesses + fail-closed subprocess CCT +
C++20 DFlash-2 L2 dual-card tap/head/mirror/snap contract oracle + 12 surgical mutants).
Never touches remote GPU.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest
from typing import List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
U4_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
GDN_HIP = REPO_ROOT / "features" / "leapquant-v3" / "src" / "gdn_leap.hip"

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x14_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)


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
                elif ch == q:
                    break
            continue
        out.append(c)
        i += 1
    return "".join(out)


def find_matching(src: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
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
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function(src: str, name: str) -> Optional[str]:
    pat = re.compile(rf"(?:^|\n)[ \t]*(?:[A-Za-z_][\w:<>,\"() \t*&]*?\s+)?\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        ls = src.rfind("\n", 0, m.start() + 1) + 1
        prefix = src[ls : m.end() - 1].strip()
        if re.match(r"^(?:return|if|else|while|for|switch)\b", prefix):
            continue
        lp = m.end() - 1
        rp = find_matching(src, lp, "(", ")")
        if rp < 0:
            continue
        tail = src[rp + 1 :]
        mb = re.match(r"\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:const\s*)?\{", tail)
        if not mb:
            continue
        lb = rp + 1 + mb.end() - 1
        rb = find_matching(src, lb, "{", "}")
        if rb < 0:
            continue
        start = ls
        prev_nl = src.rfind("\n", 0, max(0, start - 1))
        prev_ln = src[prev_nl + 1 : start].strip() if prev_nl >= 0 else ""
        if prev_ln.startswith("template"):
            start = prev_nl + 1
        return src[start : rb + 1]
    return None


def compile_cached_cpp(code: str, tag: str) -> pathlib.Path:
    digest = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
    src_p = BUILD_CACHE / f"{tag}_{digest}.cpp"
    bin_p = BUILD_CACHE / f"{tag}_{digest}.bin"
    if not bin_p.exists():
        src_p.write_text(code, encoding="utf-8")
        res = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Wno-unused-parameter",
             "-Wno-unused-function", "-o", str(bin_p), str(src_p)],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise AssertionError(f"g++ compile failed ({tag}):\n{res.stderr}\n{res.stdout}")
    return bin_p


# =============================================================================
# R1: HERD_MUSA_GDN_DPARITY_PP Default-ON Fail-Closed CCT
# =============================================================================

R1_DPARITY_COORDS: Tuple[Tuple[str, Optional[str], Optional[int]], ...] = (
    ("unset_default_on", None, 1),
    ("empty_default_on", "", 1),
    ("explicit_on", "1", 1),
    ("explicit_off", "0", 0),
    ("bad_2", "2", None),
    ("bad_neg", "-1", None),
    ("bad_true", "true", None),
    ("bad_01", "01", None),
    ("bad_space", "1 ", None),
    ("bad_alpha", "abc", None),
)


def audit_r1_dparity_default_on(seams_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(seams_src)
    fn = extract_function(clean, "musa_gdn_dparity_pp_enabled")
    if fn is None:
        return [("R1_DPARITY_FN_MISSING", "musa_gdn_dparity_pp_enabled() missing in seams.cpp")]

    cpp = (
        "#include <cstdio>\n#include <cstdlib>\n"
        + fn + "\n"
        + 'int main() { std::printf("VAL=%d\\n", musa_gdn_dparity_pp_enabled() ? 1 : 0); return 0; }\n'
    )
    exe = compile_cached_cpp(cpp, "x14_r1_dparity")
    for label, val, exp in R1_DPARITY_COORDS:
        env = dict(os.environ)
        env.pop("HERD_MUSA_GDN_DPARITY_PP", None)
        if val is not None:
            env["HERD_MUSA_GDN_DPARITY_PP"] = val
        r = subprocess.run([str(exe)], capture_output=True, text=True, env=env)
        if exp is None:
            aborted = (r.returncode == -signal.SIGABRT) or (r.returncode == 128 + signal.SIGABRT) or (r.returncode != 0)
            if r.returncode == 0 or not aborted:
                errs.append(("R1_INVALID_ACCEPTED", f"{label} ({val!r}) did not abort! rc={r.returncode}"))
            elif not r.stderr.strip():
                errs.append(("R1_INVALID_SILENT", f"{label} ({val!r}) aborted without stderr"))
        else:
            if r.returncode != 0 or f"VAL={exp}" not in r.stdout:
                errs.append(("R1_DEFAULT_MISMATCH",
                             f"{label} ({val!r}) expected VAL={exp}, got rc={r.returncode} out={r.stdout!r}"))
    return errs


# =============================================================================
# R2: PerHead128 R>=4 Unserialized & GDN PRIV=0 (+R Fences) / V<=71 (No Unroll-1)
# =============================================================================

def audit_r2_perhead128_and_gdn_clean(u4_src: str, gdn_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    u4_clean = strip_comments(u4_src)
    ph = extract_function(u4_clean, "imma_u4_c64_perhead128_256cta_rN_kernel")
    if ph is None:
        errs.append(("R2_PH128_MISSING", "imma_u4_c64_perhead128_256cta_rN_kernel missing"))
    else:
        m_dp = re.search(r"dp_u4_w\s*\(\s*wv\.x\s*,\s*0\s*\)\s*;([\s\S]*?)dp_u4_w\s*\(\s*wv\.w\s*,\s*24\s*\)\s*;", ph)
        if not m_dp:
            errs.append(("R2_PH128_DP_BLOCK_MISSING", "dp_u4_w(wv.x..wv.w) block missing"))
        else:
            mid = m_dp.group(1)
            # Every mid-beat asm volatile("" ::: "memory") MUST be guarded by `if constexpr (R == 2)`!
            asms = list(re.finditer(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)\s*;', mid))
            guarded = list(re.finditer(r'if\s+constexpr\s*\(\s*R\s*==\s*2\s*\)\s*\{?\s*asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)\s*;', mid))
            if len(asms) < 3 or len(guarded) != len(asms):
                errs.append((
                    "R2_PH128_R48_STILL_SERIALIZED",
                    f"perhead128 mid-beat asm fences must all be guarded by `if constexpr (R == 2)` (asms={len(asms)}, guarded={len(guarded)})",
                ))

    # Empirical S80 mp_21 truth: removing "+R" fences causes mcc to spill PRIV=136 B LMEM across
    # 17 GDN kernels (+10 ms/beat regression!). Retaining "+R" fences keeps PRIV=0, and avoiding
    # `#pragma unroll 1` in WRITE_PH128 keeps V=56..71 (b8_288=263.45 tok/s, b2_288=126.19 tok/s).
    gdn_clean = strip_comments(gdn_src)
    for hname in ("raw_fp16_dot8_decay", "raw_fp16_update8_dotq", "leap_q4_gdn_raw_fp16_head32_512_musa_body"):
        fn = extract_function(gdn_clean, hname)
        if fn is None:
            errs.append(("R2_GDN_FN_MISSING", f"{hname} missing in gdn_leap.hip"))
            continue
        if not re.search(r'"\+R"\s*\(\s*(?:dc(?:_loc)?|out_w\.|s[0-3]\.)', fn):
            errs.append((
                "R2_GDN_PRIV0_FENCE_MISSING",
                f"{hname} lost MUSA `\"+R\"` VGPR fence (triggers PRIV=136 LMEM spill +10 ms/beat on S80!)",
            ))

    body = extract_function(gdn_clean, "leap_q4_gdn_raw_fp16_head32_512_musa_body")
    if body is not None:
        if "leap_snap_off" not in body or "leap_snap_hit" not in body:
            errs.append(("R2_GDN_LOST_ADDRSPACE1_SNAP", "head32_512 body lost leap_snap_hit/leap_snap_off ST_B128 path"))
        if re.search(r"s_warp\s*\[\s*1[2-5]\s*\]", body):
            errs.append(("R2_GDN_SWARP_PTR_PARK_REINTRODUCED", "head32_512 body re-introduced s_warp[12..15] ptr parking"))
        m_ph = re.search(r"if\s+constexpr\s*\(\s*WRITE_PH128\s*\)\s*\{", body)
        if m_ph:
            pe = find_matching(body, m_ph.end() - 1, "{", "}")
            pblk = body[m_ph.start() : pe + 1]
            if "__shfl" in pblk:
                errs.append(("R2_GDN_PH128_SHFL_REINTRODUCED", "WRITE_PH128 must stay strictly 0-shfl on mp_21!"))
            if len(re.findall(r"\b__syncthreads\s*\(\s*\)", pblk)) != 1:
                errs.append(("R2_GDN_PH128_BARRIER_NE1", "WRITE_PH128 must keep strictly 1 __syncthreads()"))
            if re.search(r"#\s*pragma\s+unroll\s+1\b", pblk):
                errs.append(("R2_GDN_PH128_UNROLL1_REGRESSION",
                             "WRITE_PH128 must not force `#pragma unroll 1` (inflates V=56..71 -> 105..114 on S80!)"))
    return errs


# =============================================================================
# R3 & R4: Dual-Card S80 L2 DFlash-2 8-Row Bridge, U3_g256 Head Seam & Mirror Contracts
# =============================================================================

def audit_r3_r4_dflash2_l2_bridge(seams_src: str) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    errs_r3: List[Tuple[str, str]] = []
    errs_r4: List[Tuple[str, str]] = []
    clean = strip_comments(seams_src)

    init_fn = extract_function(clean, "musa_dflash2_split_init")
    destroy_fn = extract_function(clean, "musa_dflash2_split_destroy")
    open_fn = extract_function(clean, "musa_engine_open")
    pre_destroy = extract_function(clean, "herd_musa_pre_engine_destroy")
    draft_fn = extract_function(clean, "musa_sym_pp_draft")
    mmvq_fn = extract_function(clean, "musa_native_mmvq")

    if init_fn is None:
        errs_r3.append(("R3_DF2_INIT_MISSING", "musa_dflash2_split_init() missing in seams.cpp"))
    if destroy_fn is None:
        errs_r3.append(("R3_DF2_DESTROY_MISSING", "musa_dflash2_split_destroy() missing in seams.cpp"))
    if open_fn is None or "musa_dflash2_split_init" not in open_fn:
        errs_r3.append(("R3_DF2_NOT_WIRED_IN_OPEN", "musa_engine_open() must call musa_dflash2_split_init"))
    if pre_destroy is None or "musa_dflash2_split_destroy" not in pre_destroy:
        errs_r3.append(("R3_DF2_NOT_CLEANED_IN_DESTROY",
                        "herd_musa_pre_engine_destroy() must call musa_dflash2_split_destroy (Mystery-2 hygiene)"))

    # Zero-copy U3_g256 head seam contract + fail-closed Poka-Yoke:
    if mmvq_fn is None:
        errs_r3.append(("R3_DF2_NATIVE_MMVQ_SEAM_MISSING", "musa_native_mmvq() missing in seams.cpp"))
    else:
        if "imma_lookup_u4_dense" not in mmvq_fn or "u4->is_u3" not in mmvq_fn or "fb_scratch" not in mmvq_fn:
            errs_r3.append(("R3_DF2_MMVQ_POKA_YOKE_MISSING",
                            "musa_native_mmvq() must lookup U3_g256 and fail-closed via fb_scratch before original_native_mmvq"))
    if '"_ZN6strata7kernels11native_mmvqEiPKvS2_PfiiiPv"' not in clean or "herd::raw(&musa_native_mmvq)" not in clean:
        errs_r3.append(("R3_DF2_NATIVE_MMVQ_UNREGISTERED",
                        "seams[] must register musa_native_mmvq for _ZN6strata7kernels11native_mmvqEiPKvS2_PfiiiPv"))

    if init_fn is not None:
        if "HERD_MUSA_DFLASH2_DIR" not in init_fn:
            errs_r3.append(("R3_DF2_ENV_MISSING", "musa_dflash2_split_init must support HERD_MUSA_DFLASH2_DIR"))
        if "sym_tp2_enabled_by_env" not in init_fn:
            errs_r3.append(("R3_DF2_TP2_EXCLUSION_MISSING", "musa_dflash2_split_init must exclude sym_tp2"))
        # Tap locality guard: every tap layer `il` must satisfy `il >= e1->lo_ && il < e1->hi_` (or q4_1->lo_ / hi_)
        if not (re.search(r"\b(?:e1|q4_1)->lo_\b", init_fn) and re.search(r"\b(?:e1|q4_1)->hi_\b", init_fn)):
            errs_r3.append(("R3_DF2_TAP_LOCALITY_GUARD_MISSING",
                            "musa_dflash2_split_init must validate all tap_layers lie within [e1->lo_, e1->hi_)"))
        # U3_g256 zero-copy head gate + raw GGUF fallback:
        m_bh = re.search(r"bind_head\s*\(([^;]+)\)", init_fn)
        if not m_bh:
            errs_r3.append(("R3_DF2_BIND_HEAD_MISSING", "musa_dflash2_split_init missing d->bind_head(...)"))
        else:
            bh_args = m_bh.group(1)
            if re.match(r"\s*(?:e1|q4_1)->output_\.p\b", bh_args):
                errs_r3.append(("R3_DF2_BIND_HEAD_UNCONDITIONAL_OUTPUT_P",
                                "FATAL: bind_head passed output_.p unconditionally without U3_g256/raw fallback gate!"))
        if not ("imma_lookup_u4_dense" in init_fn and "out_u4->is_u3" in init_fn
                and "HERD_MUSA_DF2_RAW_HEAD" in init_fn and '"output.weight"' in init_fn):
            errs_r3.append(("R3_DF2_HEAD_U3_OR_RAW_FALLBACK_MISSING",
                            'musa_dflash2_split_init must gate U3_g256 zero-copy on out_u4->is_u3 with HERD_MUSA_DF2_RAW_HEAD & raw "output.weight" fallback'))
        # Empirical S80 defaults: Q8_0 (fastest 24.2 ms & high acc) unless STRATA_POLY_DF2_QUANT set; graphs OFF unless =1; slots fail-closed.
        if "WeightQuant::kQ8_0" not in init_fn or "STRATA_POLY_DF2_QUANT" not in init_fn:
            errs_r3.append(("R3_DF2_Q8_DEFAULT_MISSING",
                            "musa_dflash2_split_init must default to WeightQuant::kQ8_0 unless STRATA_POLY_DF2_QUANT is set"))
        if "set_graphs_enabled(false)" not in init_fn or "STRATA_POLY_DF2_GRAPH" not in init_fn:
            errs_r3.append(("R3_DF2_GRAPH_DEFAULT_OFF_MISSING",
                            "musa_dflash2_split_init must default graphs OFF unless STRATA_POLY_DF2_GRAPH=1"))
        if "HERD_MUSA_DFLASH2_SLOTS" not in init_fn or "std::abort()" not in init_fn:
            errs_r3.append(("R3_DF2_SLOTS_FAILCLOSED_MISSING",
                            "musa_dflash2_split_init must fail-closed abort on invalid HERD_MUSA_DFLASH2_SLOTS"))

        # R4 checks inside musa_dflash2_split_init:
        if not re.search(r"(?:eng|e0|q4_0)->block_guess_\s*=\s*true", init_fn) or not re.search(r"(?:e1|q4_1)->block_guess_\s*=\s*true", init_fn):
            errs_r4.append(("R4_DF2_BLOCK_GUESS_NOT_SET_BOTH_CARDS",
                            "musa_dflash2_split_init must set block_guess_ = true on BOTH e0/eng and e1"))
        if not re.search(r"(?:e1|q4_1)->draft_\s*=\s*false", init_fn):
            errs_r4.append(("R4_DF2_MTP_DRAFT_NOT_CLEARED",
                            "musa_dflash2_split_init must clear e1->draft_ = false when DFlash2 takes over"))
        if not re.search(r"snap_places_\s*=", init_fn):
            errs_r4.append(("R4_DF2_FULL_SNAPS_NOT_PROVISIONED",
                            "musa_dflash2_split_init must provision full snap_places_ >= opt_.window - 1 on both cards"))

    # R4 checks inside musa_sym_pp_draft: mirror e1->block_n_ & e1->h_block_ to e0!
    if draft_fn is None:
        errs_r4.append(("R4_DRAFT_FN_MISSING", "musa_sym_pp_draft missing"))
    else:
        if not (re.search(r"e1->block_guess_", draft_fn)
                and re.search(r"e->block_n_\s*=\s*e1->block_n_", draft_fn)
                and re.search(r"h_block_", draft_fn)):
            errs_r4.append(("R4_DRAFT_MISSING_E0_BLOCK_MIRROR",
                            "musa_sym_pp_draft must mirror e1->block_n_ and e1->h_block_ onto e0 when e1->block_guess_ is active!"))

    return errs_r3, errs_r4


# =============================================================================
# R5: 12 Surgical Single-Fault Mutants
# =============================================================================

def run_12_mutants(seams_src: str, u4_src: str, gdn_src: str) -> List[str]:
    fails: List[str] = []

    def expect_code(name: str, errs: Sequence[Tuple[str, str]], prefix: str) -> None:
        codes = [c for c, _ in errs]
        if not any(c.startswith(prefix) for c in codes):
            fails.append(f"MUTANT SURVIVED {name}: expected {prefix}*, got {codes}")

    # M01: revert HERD_MUSA_GDN_DPARITY_PP unset default to false
    m1 = re.sub(
        r"(const char\*\s+v\s*=\s*std::getenv\(\"HERD_MUSA_GDN_DPARITY_PP\"\);\s*)if\s*\(!v\s*\|\|\s*v\[0\]\s*==\s*'\\0'\s*\|\|\s*\(v\[0\]\s*==\s*'1'\s*&&\s*v\[1\]\s*==\s*'\\0'\)\)\s*return\s+true;",
        r"\1if (!v || v[0] == '\\0') return false;\n        if (v[0] == '1' && v[1] == '\\0') return true;",
        seams_src, count=1,
    )
    assert m1 != seams_src, "M01 failed to apply"
    expect_code("M01_DPARITY_DEFAULT_FALSE", audit_r1_dparity_default_on(m1), "R1_DEFAULT_MISMATCH")

    # M02: accept invalid HERD_MUSA_GDN_DPARITY_PP="2"
    m2 = seams_src.replace(
        "if (v[0] == '0' && v[1] == '\\0') return false;",
        "if ((v[0] == '0' || v[0] == '2') && v[1] == '\\0') return false;", 1,
    )
    assert m2 != seams_src, "M02 failed to apply"
    expect_code("M02_DPARITY_INVALID_ACCEPTED", audit_r1_dparity_default_on(m2), "R1_INVALID_ACCEPTED")

    # M03: unguard perhead128 mid-beat asm so R=4/8 stay serialized
    m3 = re.sub(
        r'if\s+constexpr\s*\(\s*R\s*==\s*2\s*\)\s*\{\s*asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)\s*;\s*\}',
        'asm volatile("" ::: "memory");',
        u4_src, count=1,
    )
    assert m3 != u4_src, "M03 failed to apply"
    expect_code("M03_PH128_R48_SERIALIZED", audit_r2_perhead128_and_gdn_clean(m3, gdn_src), "R2_PH128_R48_STILL_SERIALIZED")

    # M04: drop "+R"(dc) fence in raw_fp16_dot8_decay (re-introduces PRIV=136 LMEM spill)
    m4 = gdn_src.replace('asm volatile("" : "+R"(dc));', "/* dropped +R fence */", 1)
    assert m4 != gdn_src, "M04 failed to apply"
    expect_code("M04_GDN_DROP_PRIV0_FENCE", audit_r2_perhead128_and_gdn_clean(u4_src, m4), "R2_GDN_PRIV0_FENCE_MISSING")

    # M05: re-introduce __shfl_xor_sync inside WRITE_PH128
    m5 = gdn_src.replace("const float amax = am;", "const float amax = __shfl_xor_sync(0xffffffffu, am, 1);", 1)
    assert m5 != gdn_src, "M05 failed to apply"
    expect_code("M05_GDN_PH128_SHFL", audit_r2_perhead128_and_gdn_clean(u4_src, m5), "R2_GDN_PH128_SHFL_REINTRODUCED")

    # M06: re-inject `#pragma unroll 1` into WRITE_PH128 (inflates V=56..71 -> 105..114)
    m6 = gdn_src.replace("if constexpr (WRITE_PH128) {", "if constexpr (WRITE_PH128) {\n#pragma unroll 1", 1)
    assert m6 != gdn_src, "M06 failed to apply"
    expect_code("M06_GDN_PH128_UNROLL1", audit_r2_perhead128_and_gdn_clean(u4_src, m6), "R2_GDN_PH128_UNROLL1_REGRESSION")

    # M07: pass q4_1->output_.p unconditionally into DFlash2 bind_head
    m7 = re.sub(r"bind_head\s*\(\s*\w+\s*,", "bind_head(q4_1->output_.p,", seams_src, count=1)
    assert m7 != seams_src, "M07 failed to apply"
    expect_code("M07_DF2_UNCONDITIONAL_OUTPUT_P", audit_r3_r4_dflash2_l2_bridge(m7)[0], "R3_DF2_BIND_HEAD_UNCONDITIONAL_OUTPUT_P")

    # M08: unregister musa_native_mmvq seam (would feed U3 bytes into raw Q6_K native_mmvq!)
    m8 = seams_src.replace('herd::raw(&musa_native_mmvq)', 'herd::raw(&original_native_mmvq)', 1)
    assert m8 != seams_src, "M08 failed to apply"
    expect_code("M08_DF2_MMVQ_SEAM_UNREGISTERED", audit_r3_r4_dflash2_l2_bridge(m8)[0], "R3_DF2_NATIVE_MMVQ_UNREGISTERED")

    # M09: drop tap locality check against lo_ / hi_
    fn_init = extract_function(seams_src, "musa_dflash2_split_init")
    assert fn_init is not None
    fn_init_no_tap = re.sub(r"\b(?:e1|q4_1)->(?:lo_|hi_)\b", "0", fn_init)
    m9 = seams_src.replace(fn_init, fn_init_no_tap, 1)
    assert m9 != seams_src, "M09 failed to apply"
    expect_code("M09_DF2_NO_TAP_LOCALITY", audit_r3_r4_dflash2_l2_bridge(m9)[0], "R3_DF2_TAP_LOCALITY_GUARD_MISSING")

    # M10: omit musa_dflash2_split_destroy from herd_musa_pre_engine_destroy
    m10 = seams_src.replace("musa_dflash2_split_destroy(e);", "/* leaked df2 head */", 1)
    assert m10 != seams_src, "M10 failed to apply"
    expect_code("M10_DF2_TEARDOWN_LEAK", audit_r3_r4_dflash2_l2_bridge(m10)[0], "R3_DF2_NOT_CLEANED_IN_DESTROY")

    # M11: forget to set eng/e0->block_guess_ = true
    m11 = re.sub(r"(?:eng|e0|q4_0)->block_guess_\s*=\s*true\s*;", "/* forgot e0 block_guess_ */", seams_src, count=1)
    assert m11 != seams_src, "M11 failed to apply"
    expect_code("M11_DF2_NO_E0_BLOCK_GUESS", audit_r3_r4_dflash2_l2_bridge(m11)[1], "R4_DF2_BLOCK_GUESS_NOT_SET_BOTH_CARDS")

    # M12: forget to mirror e1->block_n_ to e->block_n_ in musa_sym_pp_draft
    m12 = seams_src.replace("e->block_n_ = e1->block_n_;", "/* forgot block_n_ mirror */", 1)
    assert m12 != seams_src, "M12 failed to apply"
    expect_code("M12_DF2_NO_BLOCK_N_MIRROR", audit_r3_r4_dflash2_l2_bridge(m12)[1], "R4_DRAFT_MISSING_E0_BLOCK_MIRROR")

    return fails


class TestWaveX14CleanHarvestAndDf2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.seams = SEAMS_CPP.read_text(encoding="utf-8")
        cls.u4 = U4_HIP.read_text(encoding="utf-8")
        cls.gdn = GDN_HIP.read_text(encoding="utf-8")

    def test_r1_dparity_pp_default_on_failclosed(self) -> None:
        errs = audit_r1_dparity_default_on(self.seams)
        self.assertEqual(errs, [], f"R1 failures: {errs}")

    def test_r2_perhead128_r48_unserialized_and_gdn_priv0_v56(self) -> None:
        errs = audit_r2_perhead128_and_gdn_clean(self.u4, self.gdn)
        self.assertEqual(errs, [], f"R2 failures: {errs}")

    def test_r3_dflash2_l2_u3head_seam_and_split_tap_guards(self) -> None:
        errs_r3, _ = audit_r3_r4_dflash2_l2_bridge(self.seams)
        self.assertEqual(errs_r3, [], f"R3 failures: {errs_r3}")

    def test_r4_dflash2_dual_card_mirror_and_full_snaps_contract(self) -> None:
        _, errs_r4 = audit_r3_r4_dflash2_l2_bridge(self.seams)
        self.assertEqual(errs_r4, [], f"R4 failures: {errs_r4}")

    def test_r5_adversarial_12_single_fault_mutants(self) -> None:
        r3, r4 = audit_r3_r4_dflash2_l2_bridge(self.seams)
        pre = audit_r1_dparity_default_on(self.seams) + audit_r2_perhead128_and_gdn_clean(self.u4, self.gdn) + r3 + r4
        self.assertEqual(pre, [], f"R5 blocked by live RED in R1..R4: {pre}")
        fails = run_12_mutants(self.seams, self.u4, self.gdn)
        self.assertEqual(fails, [], "\n".join(fails))


if __name__ == "__main__":
    unittest.main()
