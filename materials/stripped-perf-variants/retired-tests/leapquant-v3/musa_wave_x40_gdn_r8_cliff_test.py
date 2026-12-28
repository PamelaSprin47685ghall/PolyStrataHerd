#!/usr/bin/env python3
"""Wave X40-2b independent adversarial QA: GDN rows in [5..8] cliff fix.

Pure local CPU + C++20 UBSan test suite (no source edits, no remote GPU).

Ordered Requirement List (N=5) & Constrained Combinatorial Testing (CCT) with Algorithm G axes:
  R1_STATIC_AND_LOCKS
      Static contract audit of `features/leapquant-v3/src/gdn_leap.hip` and
      `features/leapquant-v3/src/seams_qwen4.cpp` plus backward compatibility with existing
      `x1` / `x2` / `m10d` static locks:
        - `leap_q4_gdn_raw_fp16_head32_512_musa_kernel` retains
          `static_assert(!(WRITE_Q8 && WRITE_PH128))`, preserves literal
          `(FIXED_ROWS >= 1 && FIXED_ROWS <= 4)` (`x1`/`x2` lock), extends `FIXED_ROWS`
          to `[5..8]` under `!USE_SEQS && INLINE_L2_QK && !WRITE_Q8`, and leaves
          `leap_q4_gdn_fp16_splitv_scaled_musa_kernel` `FIXED_ROWS == 0 || FIXED_ROWS == 2`
          untouched (`x1` lock);
        - `leap_q4_gdn_raw_fp16_head32_512_musa_body` retains `loop_rows` and `#pragma unroll 1`
          on the row loop (prevents R=8 full unroll VGPR explosion);
        - `musa_gdn_fp16_fixed_rows_r8_enabled()` fail-closed switch for
          `HERD_MUSA_GDN_FP16_FIXED_R8`;
        - `leap_q4_gdn_raw_fp16_state_only_rN` preserves rows 1..4 dispatch, adds
          `rows >= 5 && rows <= 8 && musa_gdn_fp16_fixed_rows_enabled() && musa_gdn_fp16_fixed_rows_r8_enabled()`
          for `FIXED_ROWS in {5,6,7,8}` x `WRITE_PH128 in {false,true}`, and keeps
          dynamic `FIXED_ROWS=0` fallback (both `WRITE_PH128=true` and `false`);
        - `seams_qwen4.cpp` keeps `r1`/`r2`/`rN` weak declarations and `dlsym` fallbacks
          untouched (`m10d` lock), adds independent weak `herd_imma_gdn_mixed2_conv_gates_r8`
          + `dlsym(RTLD_DEFAULT, "herd_imma_gdn_mixed2_conv_gates_r8")`, adds fail-closed
          `musa_gdn_fuse_conv_r8_enabled()` (`HERD_MUSA_GDN_FUSE_CONV_R8`), keeps literal
          `n >= 1 && n <= 4` (`m10d` lock) inside `!e->rows_of_` single-seq fence, extends
          `n >= 5 && n <= 8 && musa_gdn_fuse_conv_r8_enabled()` routing to `r8` ->
          `state_only_rN` (`use_ph128` reachable for `n <= 8`) and safe fallback to
          `lin_mixed + leap_q4_gdn_raw_fp16_decode_fused`.

  R2_DUAL_ENV_CCT
      Live-extracted C++20 UBSan subprocess CCT on both `musa_gdn_fp16_fixed_rows_r8_enabled()`
      and `musa_gdn_fuse_conv_r8_enabled()`:
        - Valid values `{unset, "", "1"} -> 1`, `{"0"} -> 0`, crossed with sibling env-isolation
          axes (`HERD_MUSA_GDN_FP16_FIXED=0`, `HERD_MUSA_GDN_FUSE_CONV_EPILOGUE=0`, etc.);
        - 14 malformed values asserting SIGABRT and stderr naming the exact env variable and value.

  R3_GDN_STATE_ONLY_RN_CCT_AND_STATIC_ASSERT
      Live-extracted C++20 UBSan host-dispatch CCT for `leap_q4_gdn_raw_fp16_state_only_rN`
      (and `state_only_r1` forwarding) across Algorithm G axes:
      `rows in {1,2,3,4,5,6,7,8,9,15}` x `write_ph128 in {0,1}` x `out_xq in {null,nonnull}` x
      `HERD_MUSA_GDN_FP16_FIXED in {unset,1,0}` x `HERD_MUSA_GDN_FP16_FIXED_R8 in {unset,"",1,0}`
      x `snap_state in {null,nonnull}` x `output_sigmoid in {0,1}`, plus invalid-arg rejections
      (`rows<=0`, `s_dim!=128`, `v_heads<=0`, `k_heads<=0`).
      PLUS real C++20 `-fsyntax-only` positive (17 combos) & negative (14 combos) compilation
      matrix on the live-extracted `static_assert` statements from
      `leap_q4_gdn_raw_fp16_head32_512_musa_kernel` (catching `FIXED_ROWS=9`, `-1`, `16`,
      `USE_SEQS=true`, `INLINE_L2_QK=false`, `WRITE_Q8=true`, `WRITE_Q8 && WRITE_PH128`, and
      `||`/`&&` precedence bugs on both `1..4` and `5..8`).

  R4_SEAMS_QWEN4_R8_DISPATCH_AND_FALLBACK_CCT
      Live-extracted C++20 UBSan execution harness compiling real `seams_qwen4.cpp` weak
      declarations (with `static_assert(std::is_same_v<decltype(&r8), decltype(&rN)>)`),
      `musa_gdn_fuse_conv_epilogue_enabled`, `musa_gdn_fuse_conv_r8_enabled`, and the full
      single-seq `if (!e->rows_of_ && ...)` block under BOTH strong-linked `r8` and unresolved
      weak (`nullptr` + `dlsym`) binaries across `n in {0,1,2,3,4,5,6,7,8,9,15,16}`, env switches,
      `r8` return `{true, false}` / `dlsym {null, true, false}`, `use_ph128` eligibility,
      `skip_wo_q8`, `raw_fp16`, `conv_epilogue_allowed`, `rows_of != null`, and `lin_mixed`
      fallback.

  R5_SINGLE_FAULT_MUTATION_KILL
      14 static single-fault mutants (killed by exact rule ID) + 10 live-compiled dynamic
      single-fault mutants (R8 bypassing `FP16_FIXED=0`, wrong `FIXED_ROWS` constant,
      `WRITE_Q8`/`WRITE_PH128` mixup, loose `static_assert <= 9`, `||`/`&&` precedence bug,
      `seams` routing `n=5..8` to `rN`, `seams` allowing `n=9`, `FUSE_CONV_R8=0` breaking `n=1..4`,
      env non-abort, env empty-string abort).
"""
from __future__ import annotations

import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
GDN_HIP = ROOT / "features/leapquant-v3/src/gdn_leap.hip"
SEAMS_QWEN4 = ROOT / "features/leapquant-v3/src/seams_qwen4.cpp"

ENV_FIXED = "HERD_MUSA_GDN_FP16_FIXED"
ENV_FIXED_R8 = "HERD_MUSA_GDN_FP16_FIXED_R8"
ENV_FUSE_EPILOGUE = "HERD_MUSA_GDN_FUSE_CONV_EPILOGUE"
ENV_FUSE_R8 = "HERD_MUSA_GDN_FUSE_CONV_R8"

CXX = os.environ.get("CXX", "c++")
MALFORMED_ENV_VALUES: Tuple[str, ...] = (
    "2", "-1", "01", "10", "1 ", " 1", "0 ", " 0",
    "true", "false", "yes", "on", "off", "r8",
)


# ============================================================================
# Comment-aware C++/HIP parsing & extraction helpers
# ============================================================================

def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def match_pair(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_def(src: str, name: str, *, require_global: bool = False) -> Optional[str]:
    clean = strip_comments(src)
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean):
        pos = m.start()
        start = pos
        while start > 0 and clean[start - 1] not in ";{}":
            start -= 1
        prefix = clean[start:pos]
        if re.search(r"\b(?:return|if|while|for|switch|sizeof|decltype)\b\s*$", prefix):
            continue
        if re.search(r"(?:->|\.|::|=|\(|!|,|\?|&|\|)\s*$", prefix):
            continue
        if require_global and "__global__" not in prefix:
            continue
        hdr = prefix.lstrip()
        real_start = start + (len(prefix) - len(hdr))
        op = m.end() - 1
        cp = match_pair(clean, op, "(", ")")
        if cp < 0:
            continue
        j = cp + 1
        while j < len(clean) and clean[j] in " \t\r\n":
            j += 1
        tail = clean[j:j + 200]
        mb = re.match(
            r"(?:(?:const|noexcept|override|final|__attribute__\s*\(\([^)]*\)\))\s*)*\{",
            tail,
        )
        if not mb:
            continue
        bo = j + mb.end() - 1
        bc = match_pair(clean, bo, "{", "}")
        if bc < 0:
            continue
        lines = clean[real_start:bc + 1].splitlines(keepends=True)
        while lines and (lines[0].strip() == "" or lines[0].lstrip().startswith("#")):
            lines.pop(0)
        return "".join(lines)
    return None


def extract_static_asserts(fn_src: str) -> List[str]:
    res: List[str] = []
    for m in re.finditer(r"\bstatic_assert\s*\(", fn_src):
        op = m.end() - 1
        cp = match_pair(fn_src, op, "(", ")")
        if cp < 0:
            continue
        semi = fn_src.find(";", cp)
        if semi < 0:
            continue
        res.append(fn_src[m.start():semi + 1])
    return res


def extract_weak_extern_decl(src: str, symbol: str) -> Optional[str]:
    clean = strip_comments(src)
    pat = re.compile(
        r'extern\s+"C"\s+__attribute__\s*\(\(\s*weak\s*\)\)\s+bool\s+'
        + re.escape(symbol) + r"\s*\("
    )
    m = pat.search(clean)
    if not m:
        return None
    op = m.end() - 1
    cp = match_pair(clean, op, "(", ")")
    if cp < 0:
        return None
    semi = clean.find(";", cp)
    if semi < 0:
        return None
    return clean[m.start():semi + 1]


def extract_single_seq_gdn_if_block(seams_src: str) -> Optional[str]:
    gdn_fn = extract_function_def(seams_src, "gdn")
    if not gdn_fn:
        return None
    m = re.search(
        r"if\s*\(\s*!e->rows_of_\s*&&\s*b\.wqkv_gate\.p\s*&&\s*b\.beta_alpha\.p",
        gdn_fn,
    )
    if not m:
        return None
    op = gdn_fn.find("(", m.start())
    cp = match_pair(gdn_fn, op, "(", ")")
    if cp < 0:
        return None
    bo = gdn_fn.find("{", cp)
    if bo < 0:
        return None
    bc = match_pair(gdn_fn, bo, "{", "}")
    if bc < 0:
        return None
    return gdn_fn[m.start():bc + 1]


def iter_if_conditions(block: str) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for m in re.finditer(r"\bif\s*\(", block):
        op = m.end() - 1
        cp = match_pair(block, op, "(", ")")
        if cp < 0:
            continue
        cond = block[op + 1:cp]
        j = cp + 1
        while j < len(block) and block[j] in " \t\r\n":
            j += 1
        body = ""
        if j < len(block) and block[j] == "{":
            bc = match_pair(block, j, "{", "}")
            if bc > j:
                body = block[j + 1:bc]
        out.append((cond, body))
    return out


def replace_once(text: str, old: str, new: str) -> str:
    idx = text.find(old)
    if idx < 0:
        raise AssertionError(f"mutant anchor not found: {old!r}")
    if text.find(old, idx + 1) >= 0:
        raise AssertionError(f"mutant anchor not unique: {old!r}")
    return text[:idx] + new + text[idx + len(old):]


def is_sigabrt(rc: int) -> bool:
    return rc == -signal.SIGABRT or rc == (128 + signal.SIGABRT)


def compile_cpp(
    src: str,
    workdir: pathlib.Path,
    tag: str,
    *,
    syntax_only: bool = False,
    extra_flags: Sequence[str] = (),
) -> Tuple[int, Optional[pathlib.Path], str, str]:
    cpp = workdir / f"{tag}.cpp"
    cpp.write_text(src, encoding="utf-8")
    if syntax_only:
        cmd = [CXX, "-std=c++20", "-fsyntax-only", *extra_flags, str(cpp)]
        exe = None
    else:
        exe = workdir / f"{tag}.bin"
        cmd = [
            CXX, "-std=c++20", "-O2",
            "-fsanitize=undefined", "-fno-sanitize-recover=all",
            *extra_flags, "-o", str(exe), str(cpp),
        ]
    comp = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    return comp.returncode, exe, comp.stdout, comp.stderr


# ============================================================================
# R1: Static contract + x1/x2/m10d lock compatibility audit
# ============================================================================

def audit_r1_static(gdn_src: str, seams_src: str) -> Dict[str, List[str]]:
    errs: Dict[str, List[str]] = {}

    def add(rule: str, msg: str) -> None:
        errs.setdefault(rule, []).append(msg)

    # --- 1A. gdn_leap.hip: kernel static_assert + x1/x2 lock + body unroll 1 ---
    kern = extract_function_def(
        gdn_src, "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", require_global=True
    )
    if not kern:
        add("R1_KERNEL_MISSING", "leap_q4_gdn_raw_fp16_head32_512_musa_kernel not found")
    else:
        asserts = extract_static_asserts(kern)
        joined_asserts = "\n".join(asserts)
        if not re.search(r"!\s*\(\s*WRITE_Q8\s*&&\s*WRITE_PH128\s*\)", joined_asserts):
            add("R1_KERNEL_Q8_PH128_MUTEX_MISSING",
                "head32_512_musa_kernel missing static_assert(!(WRITE_Q8 && WRITE_PH128))")
        fixed_asserts = [a for a in asserts if "FIXED_ROWS" in a]
        if not fixed_asserts:
            add("R1_KERNEL_STATIC_ASSERT_NO_5_8",
                "head32_512_musa_kernel missing FIXED_ROWS static_assert")
        else:
            fa = " ".join(fixed_asserts[0].split())
            # x1 (R3_KERNEL_FIXED_ROWS_ASSERT) and x2 (R1_WAVE_X1_FIXED_ROWS) literal lock:
            if not re.search(r"FIXED_ROWS\s*>=\s*1\s*&&\s*FIXED_ROWS\s*<=\s*4", fa):
                add("R1_X1_X2_FIXED_1_4_LOCK_BROKEN",
                    f"static_assert dropped literal `FIXED_ROWS >= 1 && FIXED_ROWS <= 4` needed by x1/x2 locks: {fa}")
            if not re.search(r"FIXED_ROWS\s*>=\s*5\s*&&\s*FIXED_ROWS\s*<=\s*8", fa):
                add("R1_KERNEL_STATIC_ASSERT_NO_5_8",
                    f"static_assert does not extend FIXED_ROWS to 5..8: {fa}")
            for guard in ("!USE_SEQS", "INLINE_L2_QK", "!WRITE_Q8"):
                if guard not in fa:
                    add("R1_KERNEL_STATIC_ASSERT_GUARDS",
                        f"static_assert missing mandatory guard `{guard}`: {fa}")

    # x1 lock: splitv_scaled static_assert untouched
    splitv = extract_function_def(
        gdn_src, "leap_q4_gdn_fp16_splitv_scaled_musa_kernel", require_global=True
    )
    if not splitv or not re.search(
        r"static_assert\s*\(\s*FIXED_ROWS\s*==\s*0\s*\|\|\s*FIXED_ROWS\s*==\s*2", splitv
    ):
        add("R1_X1_SPLITV_LOCK_BROKEN",
            "leap_q4_gdn_fp16_splitv_scaled_musa_kernel lost static_assert(FIXED_ROWS == 0 || FIXED_ROWS == 2)")

    # body: loop_rows & #pragma unroll 1 protect R=8 from register explosion
    body = extract_function_def(gdn_src, "leap_q4_gdn_raw_fp16_head32_512_musa_body")
    if not body:
        add("R1_BODY_MISSING", "leap_q4_gdn_raw_fp16_head32_512_musa_body not found")
    else:
        if not re.search(r"loop_rows\s*=\s*\(\s*FIXED_ROWS\s*==\s*0\s*\)\s*\?\s*rows\s*:\s*FIXED_ROWS\s*;", body):
            add("R1_BODY_LOOP_ROWS_MISSING",
                "head32_512_musa_body missing `loop_rows = (FIXED_ROWS == 0) ? rows : FIXED_ROWS;`")
        if not re.search(r"#pragma\s+unroll\s+1\s+for\s*\(\s*int\s+t\s*=\s*0\s*;\s*t\s*<\s*loop_rows\s*;\s*\+\+t\s*\)", body):
            add("R1_BODY_LOOP_UNROLL1_MISSING",
                "head32_512_musa_body missing `#pragma unroll 1` immediately before `for (int t = 0; t < loop_rows; ++t)`")

    # --- 1B. gdn_leap.hip: musa_gdn_fp16_fixed_rows_r8_enabled + state_only_rN ---
    fixed_fn = extract_function_def(gdn_src, "musa_gdn_fp16_fixed_rows_enabled")
    if not fixed_fn or ENV_FIXED not in fixed_fn:
        add("R1_MASTER_FIXED_SWITCH_MISSING",
            "musa_gdn_fp16_fixed_rows_enabled missing or broken")

    fixed_r8_fn = extract_function_def(gdn_src, "musa_gdn_fp16_fixed_rows_r8_enabled")
    if not fixed_r8_fn:
        add("R1_FIXED_R8_SWITCH_MISSING",
            "musa_gdn_fp16_fixed_rows_r8_enabled() missing in gdn_leap.hip")
    else:
        if f'"{ENV_FIXED_R8}"' not in fixed_r8_fn or "std::abort()" not in fixed_r8_fn:
            add("R1_FIXED_R8_SWITCH_MISSING",
                "musa_gdn_fp16_fixed_rows_r8_enabled() must read HERD_MUSA_GDN_FP16_FIXED_R8 and fail-closed std::abort()")

    rN_fn = extract_function_def(gdn_src, "leap_q4_gdn_raw_fp16_state_only_rN")
    if not rN_fn:
        add("R1_STATE_ONLY_RN_MISSING", "leap_q4_gdn_raw_fp16_state_only_rN missing")
    else:
        if not re.search(r"rows\s*>=\s*1\s*&&\s*rows\s*<=\s*4", rN_fn):
            add("R1_X1_STATE_ONLY_1_4_LOCK_BROKEN",
                "state_only_rN lost `rows >= 1 && rows <= 4` branch")
        for rv in (1, 2, 3, 4):
            if not re.search(rf"integral_constant\s*<\s*int\s*,\s*{rv}\s*>", rN_fn):
                add("R1_X1_STATE_ONLY_1_4_LOCK_BROKEN",
                    f"state_only_rN lost integral_constant<int, {rv}>")
        if not re.search(
            r"rows\s*>=\s*5\s*&&\s*rows\s*<=\s*8\s*&&\s*musa_gdn_fp16_fixed_rows_enabled\s*\(\s*\)\s*&&\s*musa_gdn_fp16_fixed_rows_r8_enabled\s*\(\s*\)",
            rN_fn,
        ):
            add("R1_STATE_ONLY_R8_DISPATCH_INCOMPLETE",
                "state_only_rN missing `rows >= 5 && rows <= 8 && musa_gdn_fp16_fixed_rows_enabled() && musa_gdn_fp16_fixed_rows_r8_enabled()` gate")
        for rv in (5, 6, 7, 8):
            if not re.search(rf"integral_constant\s*<\s*int\s*,\s*{rv}\s*>", rN_fn):
                add("R1_STATE_ONLY_R8_DISPATCH_INCOMPLETE",
                    f"state_only_rN missing integral_constant<int, {rv}> dispatch")
        if not re.search(r"leap_q4_gdn_raw_fp16_head32_512_musa_kernel\s*<\s*false\s*,\s*true\s*,\s*false\s*,\s*0\s*,\s*true\s*(?:,\s*(?:true|false)\s*)?>", rN_fn):
            add("R1_STATE_ONLY_DYNAMIC_PH128_MISSING",
                "state_only_rN missing dynamic FIXED_ROWS=0, WRITE_PH128=true fallback")
        if not re.search(r"leap_q4_gdn_raw_fp16_head32_512_musa_kernel\s*<\s*false\s*,\s*true\s*,\s*false\s*(?:,\s*0\s*,\s*false\s*,\s*(?:true|false)\s*)?>", rN_fn):
            add("R1_STATE_ONLY_DYNAMIC_FALLBACK_MISSING",
                "state_only_rN missing dynamic FIXED_ROWS=0, WRITE_PH128=false fallback")

    # --- 1C. seams_qwen4.cpp: weak r8 ABI + dlsym + env switch + m10d lock ---
    clean_seams = strip_comments(seams_src)
    rN_decl = extract_weak_extern_decl(seams_src, "herd_imma_gdn_mixed2_conv_gates_rN")
    r8_decl = extract_weak_extern_decl(seams_src, "herd_imma_gdn_mixed2_conv_gates_r8")
    if not rN_decl or not re.search(r'dlsym\s*\(\s*RTLD_DEFAULT\s*,\s*"herd_imma_gdn_mixed2_conv_gates_rN"\s*\)', clean_seams):
        add("R1_M10D_RN_LOCK_BROKEN",
            "seams_qwen4.cpp broke weak decl or dlsym fallback for herd_imma_gdn_mixed2_conv_gates_rN")
    if not r8_decl:
        add("R1_SEAMS_WEAK_R8_DECL_MISSING",
            "seams_qwen4.cpp missing weak C ABI declaration for herd_imma_gdn_mixed2_conv_gates_r8")
    elif rN_decl:
        # Signature equality check (modulo symbol name)
        norm_rN = " ".join(rN_decl.replace("herd_imma_gdn_mixed2_conv_gates_rN", "SYM").split())
        norm_r8 = " ".join(r8_decl.replace("herd_imma_gdn_mixed2_conv_gates_r8", "SYM").split())
        if norm_r8 != norm_rN:
            add("R1_SEAMS_R8_SIG_MISMATCH",
                f"herd_imma_gdn_mixed2_conv_gates_r8 signature drifts from rN:\n  rN={norm_rN}\n  r8={norm_r8}")

    if not re.search(r'dlsym\s*\(\s*RTLD_DEFAULT\s*,\s*"herd_imma_gdn_mixed2_conv_gates_r8"\s*\)', clean_seams):
        add("R1_SEAMS_DLSYM_R8_MISSING",
            'seams_qwen4.cpp missing dlsym(RTLD_DEFAULT, "herd_imma_gdn_mixed2_conv_gates_r8") fallback')

    fuse_r8_fn = extract_function_def(seams_src, "musa_gdn_fuse_conv_r8_enabled")
    if not fuse_r8_fn or f'"{ENV_FUSE_R8}"' not in fuse_r8_fn or "std::abort()" not in fuse_r8_fn:
        add("R1_SEAMS_FUSE_R8_SWITCH_MISSING",
            "seams_qwen4.cpp missing fail-closed musa_gdn_fuse_conv_r8_enabled() reading HERD_MUSA_GDN_FUSE_CONV_R8")

    single_blk = extract_single_seq_gdn_if_block(seams_src)
    if not single_blk:
        add("R1_SEAMS_SINGLE_SEQ_FENCE_BROKEN",
            "seams_qwen4.cpp missing `!e->rows_of_ && b.wqkv_gate.p && b.beta_alpha.p` single-seq fence")
    else:
        if "herd_imma_gdn_mixed2_conv_gates_r1" not in single_blk or "herd_imma_gdn_mixed2_conv_gates_r2" not in single_blk:
            add("R1_SEAMS_R1_R2_PRESERVED",
                "seams_qwen4.cpp lost r1/r2 dispatch inside single-seq GDN block")
        if "herd_imma_gdn_mixed2_conv_gates_rN" not in single_blk:
            add("R1_M10D_RN_LOCK_BROKEN",
                "seams_qwen4.cpp lost rN dispatch inside single-seq GDN block")
        if "herd_imma_gdn_mixed2_conv_gates_r8" not in single_blk:
            add("R1_SEAMS_R8_DISPATCH_MISSING",
                "seams_qwen4.cpp missing r8 dispatch inside single-seq GDN block")

        # Inspect fused gate condition inside single-seq block
        fuse_gates = [
            (" ".join(c.split()), body)
            for c, body in iter_if_conditions(single_blk)
            if "musa_gdn_fuse_conv_epilogue_enabled" in c
        ]
        if not fuse_gates:
            add("R1_SEAMS_FUSE_GATE_MISSING",
                "seams_qwen4.cpp missing musa_gdn_fuse_conv_epilogue_enabled() gate in single-seq block")
        else:
            cond_txt, fuse_body = fuse_gates[0]
            if not re.search(r"\bn\s*>=\s*1\s*&&\s*n\s*<=\s*4\b", cond_txt):
                add("R1_M10D_N_1_4_LOCK_BROKEN",
                    f"seams_qwen4.cpp fused condition dropped literal `n >= 1 && n <= 4` (m10d lock): {cond_txt}")
            if not re.search(
                r"\bn\s*>=\s*5\s*&&\s*n\s*<=\s*8\s*&&\s*musa_gdn_fuse_conv_r8_enabled\s*\(\s*\)",
                cond_txt,
            ):
                add("R1_SEAMS_FUSE_R8_GATE_MISSING",
                    f"seams_qwen4.cpp fused condition missing `n >= 5 && n <= 8 && musa_gdn_fuse_conv_r8_enabled()`: {cond_txt}")
            if "raw_fp16" not in cond_txt or "leap_q4_gdn_raw_fp16_conv_epilogue_allowed()" not in cond_txt:
                add("R1_SEAMS_FUSE_GATE_MISSING",
                    f"seams_qwen4.cpp fused condition missing raw_fp16 or conv_epilogue_allowed(): {cond_txt}")
            if "leap_q4_gdn_raw_fp16_state_only_r1(" not in fuse_body or "leap_q4_gdn_raw_fp16_state_only_rN(" not in fuse_body:
                add("R1_SEAMS_STATE_ONLY_CHAIN_BROKEN",
                    "seams_qwen4.cpp fused block missing state_only_r1 / state_only_rN chain")
            if not re.search(r"\bn\s*>=\s*1\s*&&\s*n\s*<=\s*8\b", fuse_body) and not re.search(
                r"q4_ph128_decide\s*\([\s\S]{0,220}?,\s*(?:8|16)\s*\)", fuse_body
            ):
                add("R1_SEAMS_PH128_R8_UNREACHABLE",
                    "seams_qwen4.cpp fused block does not allow use_ph128 for n in 1..8")
        if "e->lin_mixed(" not in single_blk or "leap_q4_gdn_raw_fp16_decode_fused(" not in single_blk:
            add("R1_SEAMS_FALLBACK_MISSING",
                "seams_qwen4.cpp single-seq block lost lin_mixed + leap_q4_gdn_raw_fp16_decode_fused fallback")

    return errs


# ============================================================================
# R2: Live-extracted C++20 UBSan dual env CCT harness builders
# ============================================================================

def build_env_probe_cpp(src: str, fn_name: str) -> str:
    fn = extract_function_def(src, fn_name)
    if not fn:
        raise AssertionError(f"could not extract {fn_name}")
    return (
        "#include <cstdio>\n"
        "#include <cstdlib>\n"
        f"{fn}\n"
        "int main() {\n"
        f"    const bool enabled = {fn_name}();\n"
        '    std::printf("%d\\n", enabled ? 1 : 0);\n'
        "    return 0;\n"
        "}\n"
    )


def run_env_cct_probe(
    exe: pathlib.Path,
    env_var: str,
    val: Optional[str],
    sibling_overrides: Dict[str, Optional[str]],
) -> Tuple[int, str, str]:
    env = dict(os.environ)
    for k in (ENV_FIXED, ENV_FIXED_R8, ENV_FUSE_EPILOGUE, ENV_FUSE_R8):
        env.pop(k, None)
    for k, v in sibling_overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    if val is None:
        env.pop(env_var, None)
    else:
        env[env_var] = val
    proc = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30, env=env)
    return proc.returncode, proc.stdout.strip(), proc.stderr


# ============================================================================
# R3: Live-extracted C++20 UBSan state_only_rN dispatch + static_assert matrix
# ============================================================================

R3_DISPATCH_PREAMBLE = r'''
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

constexpr int kHeadDim = 128;
using hipStream_t = void*;
struct SeqBatch { int n = 0; };
static inline hipStream_t as_stream(void* s) { return s; }
static inline int hipGetLastError() { return 0; }
static inline void check_hip(int, const char*) {}
static inline void require_arg(bool ok, const char* msg) {
    if (!ok) throw std::invalid_argument(msg);
}

struct LaunchRec {
    int launches = 0;
    int grid_x = -1;
    int block_x = -1;
    int shmem = -1;
    void* stream = nullptr;
    int use_seqs = -1;
    int inline_l2 = -1;
    int write_q8 = -1;
    int fixed_rows = -1;
    int write_ph128 = -1;
    int out_q8_nonnull = -1;
    int rows_in = -1;
    std::ptrdiff_t z_off = -1;
    std::size_t z_stride = 0;
    unsigned sn_s = 0;
    int output_sigmoid = -1;
};

static LaunchRec g_rec{};

static inline bool musa_gdn_int8_state_env() { return false; }

template <bool USE_SEQS = false, bool INLINE_L2_QK = false, bool WRITE_Q8 = true,
          int FIXED_ROWS = 0, bool WRITE_PH128 = false,
          bool INT8_STATE = false, bool PARK_ARGS = false, bool TID_FENCE = false>
static void stub_launch_head32(
    int grid_x, int block_x, int shmem, void* stream,
    const float* /*qkv*/, const float* /*decay*/, const float* /*share*/,
    float* /*state_fp16*/, SeqBatch /*seqs*/, float* /*out*/,
    const float* z_base, std::size_t z_row_stride,
    const float* /*o_norm*/, void* out_q8,
    int /*k_heads*/, int /*v_heads*/, int rows_in,
    float /*eps*/, bool output_sigmoid,
    float* /*snap_state*/, std::size_t /*snap_stride*/, unsigned snaps_in,
    const float* qkv_gate_origin) {
    g_rec.launches++;
    g_rec.grid_x = grid_x;
    g_rec.block_x = block_x;
    g_rec.shmem = shmem;
    g_rec.stream = stream;
    g_rec.use_seqs = USE_SEQS ? 1 : 0;
    g_rec.inline_l2 = INLINE_L2_QK ? 1 : 0;
    g_rec.write_q8 = WRITE_Q8 ? 1 : 0;
    g_rec.fixed_rows = FIXED_ROWS;
    g_rec.write_ph128 = WRITE_PH128 ? 1 : 0;
    g_rec.out_q8_nonnull = (out_q8 != nullptr) ? 1 : 0;
    g_rec.rows_in = rows_in;
    g_rec.z_off = z_base - qkv_gate_origin;
    g_rec.z_stride = z_row_stride;
    g_rec.sn_s = snaps_in;
    g_rec.output_sigmoid = output_sigmoid ? 1 : 0;
}
'''

R3_DISPATCH_MAIN = r'''
int main(int argc, char** argv) {
    // Mode "invalid": verify require_arg rejects degenerate arguments with 0 launches.
    if (argc == 2 && std::strcmp(argv[1], "invalid") == 0) {
        alignas(16) float dummy[64] = {};
        struct BadCase { const char* name; int s_dim; int v_heads; int k_heads; int rows; };
        const BadCase bad[] = {
            {"rows_0", 128, 32, 16, 0},
            {"rows_neg", 128, 32, 16, -3},
            {"sdim_64", 64, 32, 16, 5},
            {"vheads_0", 128, 0, 16, 5},
            {"kheads_0", 128, 32, 0, 5},
        };
        for (const auto& c : bad) {
            g_rec = LaunchRec{};
            bool threw = false;
            try {
                leap_q4_gdn_raw_fp16_state_only_rN(
                    dummy, dummy, dummy, dummy, dummy, dummy, dummy, nullptr,
                    c.s_dim, c.v_heads, c.k_heads, c.rows, 1e-6f, nullptr,
                    nullptr, 0, 0u, true, false);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            if (!threw || g_rec.launches != 0) {
                std::fprintf(stderr, "BAD_CASE_FAILED:%s threw=%d launches=%d\n",
                             c.name, threw ? 1 : 0, g_rec.launches);
                return 2;
            }
        }
        std::printf("INVALID_OK\n");
        return 0;
    }

    // Mode "r1": verify state_only_r1 forwards to state_only_rN with rows=1.
    if (argc == 2 && std::strcmp(argv[1], "r1") == 0) {
        alignas(16) float qg[64] = {}, tmp[16] = {}, st_buf[16] = {}, out[16] = {}, snap[16] = {};
        alignas(16) uint8_t xq[64] = {};
        void* stream_tag = reinterpret_cast<void*>(std::uintptr_t(0x12340u));
        for (int wp = 0; wp <= 1; ++wp) {
            g_rec = LaunchRec{};
            leap_q4_gdn_raw_fp16_state_only_r1(
                qg, tmp, tmp, tmp, st_buf, tmp, wp ? nullptr : out, wp ? xq : nullptr,
                128, 32, 16, 1e-6f, stream_tag, snap, 1024u, 0x3u, true, wp != 0);
            std::printf("r1 wp=%d L=%d g=%d b=%d st=%d u=%d l2=%d q8=%d fr=%d ph=%d xq=%d ri=%d zo=%td zs=%zu sn=%u sig=%d\n",
                        wp, g_rec.launches, g_rec.grid_x, g_rec.block_x,
                        (g_rec.stream == stream_tag) ? 1 : 0,
                        g_rec.use_seqs, g_rec.inline_l2, g_rec.write_q8, g_rec.fixed_rows,
                        g_rec.write_ph128, g_rec.out_q8_nonnull, g_rec.rows_in,
                        g_rec.z_off, g_rec.z_stride, g_rec.sn_s, g_rec.output_sigmoid);
        }
        return 0;
    }

    // Default matrix mode: sweep rows x write_ph128 x out_xq_nonnull x snap_nonnull x output_sigmoid
    alignas(16) float qg[64] = {}, tmp[16] = {}, st_buf[16] = {}, out[16] = {}, snap[16] = {};
    alignas(16) uint8_t xq[64] = {};
    void* stream_tag = reinterpret_cast<void*>(std::uintptr_t(0xabcd0u));
    const int rows_list[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 15};
    for (int r : rows_list) {
        for (int wp = 0; wp <= 1; ++wp) {
            for (int has_xq = 0; has_xq <= 1; ++has_xq) {
                const bool has_snap = ((r + wp) & 1) != 0;
                const bool sig = ((r + has_xq) & 1) != 0;
                const unsigned sn_in = 0xA5u;
                g_rec = LaunchRec{};
                leap_q4_gdn_raw_fp16_state_only_rN(
                    qg, tmp, tmp, tmp, st_buf, tmp, out, has_xq ? xq : nullptr,
                    128, 32, 16, r, 1e-6f, stream_tag,
                    has_snap ? snap : nullptr, 2048u, sn_in, sig, wp != 0);
                std::printf("r=%d wp=%d hx=%d hs=%d sig=%d | L=%d g=%d b=%d st=%d u=%d l2=%d q8=%d fr=%d ph=%d xq=%d ri=%d zo=%td zs=%zu sn=%u os=%d\n",
                            r, wp, has_xq, has_snap ? 1 : 0, sig ? 1 : 0,
                            g_rec.launches, g_rec.grid_x, g_rec.block_x,
                            (g_rec.stream == stream_tag) ? 1 : 0,
                            g_rec.use_seqs, g_rec.inline_l2, g_rec.write_q8, g_rec.fixed_rows,
                            g_rec.write_ph128, g_rec.out_q8_nonnull, g_rec.rows_in,
                            g_rec.z_off, g_rec.z_stride, g_rec.sn_s, g_rec.output_sigmoid);
            }
        }
    }
    return 0;
}
'''


def rewrite_kernel_launches_for_r3(fn_src: str) -> str:
    """Replace CUDA/HIP triple-chevron head32 kernel launches with stub_launch_head32 calls."""
    out = fn_src
    pat = re.compile(
        r"\bleap_q4_gdn_raw_fp16_head32_512_musa_kernel\s*<([^>]+)>\s*<<<([^>]+)>>>\s*\("
    )
    # Match each call and also append `, qkv_gate` as the final origin pointer argument.
    result: List[str] = []
    pos = 0
    for m in pat.finditer(out):
        result.append(out[pos:m.start()])
        targs = m.group(1)
        largs = m.group(2)
        op = m.end() - 1
        cp = match_pair(out, op, "(", ")")
        if cp < 0:
            raise AssertionError("unbalanced kernel call parens in state_only_rN")
        call_args = out[op + 1:cp]
        result.append(f"stub_launch_head32<{targs}>({largs}, {call_args}, qkv_gate)")
        pos = cp + 1
    result.append(out[pos:])
    return "".join(result)


def build_r3_dispatch_cpp(gdn_src: str) -> str:
    fixed = extract_function_def(gdn_src, "musa_gdn_fp16_fixed_rows_enabled")
    fixed_r8 = extract_function_def(gdn_src, "musa_gdn_fp16_fixed_rows_r8_enabled")
    rN = extract_function_def(gdn_src, "leap_q4_gdn_raw_fp16_state_only_rN")
    r1 = extract_function_def(gdn_src, "leap_q4_gdn_raw_fp16_state_only_r1")
    for name, val in (
        ("musa_gdn_fp16_fixed_rows_enabled", fixed),
        ("musa_gdn_fp16_fixed_rows_r8_enabled", fixed_r8),
        ("leap_q4_gdn_raw_fp16_state_only_rN", rN),
        ("leap_q4_gdn_raw_fp16_state_only_r1", r1),
    ):
        if not val:
            raise AssertionError(f"R3 missing function in gdn_leap.hip: {name}")
    assert fixed and fixed_r8 and rN and r1
    rN_stubbed = rewrite_kernel_launches_for_r3(rN)
    return "\n".join([R3_DISPATCH_PREAMBLE, fixed, fixed_r8, rN_stubbed, r1, R3_DISPATCH_MAIN])


def build_static_assert_check_cpp(
    gdn_src: str,
    instantiations: Sequence[Tuple[bool, bool, bool, int, bool]],
) -> str:
    kern = extract_function_def(
        gdn_src, "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", require_global=True
    )
    if not kern:
        raise AssertionError("head32_512_musa_kernel not found")
    asserts = extract_static_asserts(kern)
    if not asserts:
        raise AssertionError("no static_assert found in head32_512_musa_kernel")
    lines = [
        "template <bool USE_SEQS, bool INLINE_L2_QK, bool WRITE_Q8, int FIXED_ROWS, bool WRITE_PH128>",
        "void check_sa() {",
    ]
    for a in asserts:
        lines.append("    " + a)
    lines.append("}")
    lines.append("void driver() {")
    for u, l2, q8, fr, ph in instantiations:
        b = lambda v: "true" if v else "false"
        lines.append(f"    check_sa<{b(u)}, {b(l2)}, {b(q8)}, {fr}, {b(ph)}>();")
    lines.append("}")
    return "\n".join(lines) + "\n"


def expected_r3_signature(
    r: int, wp: int, hx: int, hs: int, sig: int, fixed_on: bool, r8_on: bool
) -> Dict[str, int]:
    do_ph128 = (wp == 1) and (hx == 1)
    if (not do_ph128) and (hx == 1):
        write_q8, fixed_rows, write_ph128, out_q8_nonnull = 1, 0, 0, 1
    elif 1 <= r <= 4 and fixed_on:
        write_q8, fixed_rows, write_ph128, out_q8_nonnull = 0, r, int(do_ph128), int(do_ph128)
    elif 5 <= r <= 8 and fixed_on and r8_on:
        write_q8, fixed_rows, write_ph128, out_q8_nonnull = 0, r, int(do_ph128), int(do_ph128)
    elif do_ph128:
        write_q8, fixed_rows, write_ph128, out_q8_nonnull = 0, 0, 1, 1
    else:
        write_q8, fixed_rows, write_ph128, out_q8_nonnull = 0, 0, 0, 0
    return {
        "L": 1, "g": 32, "b": 512, "st": 1,
        "u": 0, "l2": 1, "q8": write_q8, "fr": fixed_rows, "ph": write_ph128,
        "xq": out_q8_nonnull, "ri": r,
        "zo": (2 * 16 + 32) * 128,
        "zs": (2 * 16 + 32) * 128 + 32 * 128,
        "sn": 0xA5 if hs else 0,
        "os": sig,
    }


# ============================================================================
# R4: Live-extracted C++20 UBSan seams_qwen4.cpp single-seq dispatch harness
# ============================================================================

R4_SEAMS_PREAMBLE = r'''
#define __MUSA_BUILD__ 1
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#define RTLD_DEFAULT ((void*)0)

struct SeamsTrace {
    int c_r1 = 0, c_r2 = 0, c_rN = 0, c_r8 = 0;
    int rN_rows = -1, r8_rows = -1;
    unsigned r8_snaps = 0;
    std::size_t r8_snap_stride = 0;
    int c_state_r1 = 0, c_state_rN = 0;
    int state_rN_rows = -1, state_rN_wph128 = -1;
    int state_rN_out_fp32_null = -1;
    int state_rN_out_q_kind = 0; // 0=null, 1=q8_, 2=wo_q8_other
    int state_rN_sig = -1;
    unsigned state_rN_snaps = 0;
    int c_arm_ph128 = 0, arm_rows = -1;
    int c_lin_mixed = 0, c_lin_wqkv = 0, c_lin_ba = 0, c_lin_wo = 0;
    int lin_wo_q_null = -1;
    int c_decode_fused = 0, decode_fused_rows = -1;
    int c_decode_nonraw = 0;
    int fell_past_single_seq = 0;
};

struct SeamsCfg {
    int r1_ret = 1, r2_ret = 1, rN_ret = 1, r8_ret = 1;
    int dlsym_r8_mode = 0; // 0=null, 1=true, 2=false
    int conv_allowed = 1;
    int skip_wo_q8 = 1;
    int wo_ph128_env = 1;
    int can_ph128_ret = 1;
    int lin_mixed_ret = 1;
};

static SeamsTrace g_tr{};
static SeamsCfg g_cfg{};

static float g_dummy_q8_buf[16];
static float g_dummy_wo_q8_buf[16];
static float g_dummy_gated_buf[16];
static float g_dummy_wqkv_p[4];
static float g_dummy_ba_p[4];
static float g_dummy_wo_p[4];

namespace strata::poly {
struct Dev {
    const void* p = nullptr;
    float scale = 1.0f;
    std::size_t n_in = 0;
    std::size_t n_out = 0;
    int type = 0;
};
static inline const float* fp(const Dev& d) { return static_cast<const float*>(d.p); }

struct Opt { bool dump = false; };
struct Qwen4 {
    struct Block {
        Dev wqkv_gate, beta_alpha, conv, dt, a, o_norm, wo;
    };
    const void* rows_of_ = nullptr;
    int s_dim_ = 128;
    int k_heads_ = 16;
    int v_heads_ = 32;
    const float* xn_ = nullptr;
    float* qkv_gate_ = nullptr;
    float* beta_alpha_ = nullptr;
    float* qkv_ = nullptr;
    float* alpha_ = nullptr;
    float* beta_ = nullptr;
    float* gated_ = nullptr;
    void* q8_ = nullptr;
    void* xq_ = nullptr;
    float* ao_ = nullptr;
    std::size_t rec_n_ = 0;
    unsigned snap_bits_ = 0;
    float rms_eps_ = 1e-6f;
    void* st_ = nullptr;
    Opt opt_{};

    bool lin_mixed(const Dev* const*, float* const*, int, int) {
        g_tr.c_lin_mixed++;
        return g_cfg.lin_mixed_ret != 0;
    }
    void lin(const Dev& w, const float*, float*, int, void* q) {
        if (w.p == g_dummy_wqkv_p) g_tr.c_lin_wqkv++;
        else if (w.p == g_dummy_ba_p) g_tr.c_lin_ba++;
        else if (w.p == g_dummy_wo_p) {
            g_tr.c_lin_wo++;
            g_tr.lin_wo_q_null = (q == nullptr) ? 1 : 0;
        }
    }
};
} // namespace strata::poly

namespace herd::leapquant {
constexpr int kHeadDim = 128;
struct Config { bool output_sigmoid = true; };

static bool leap_q4_gdn_raw_fp16_conv_epilogue_allowed() noexcept {
    return g_cfg.conv_allowed != 0;
}

template <typename... Args>
static void leap_q4_gdn_raw_fp16_state_only_hamax_r2(Args&&...) {}

template <typename... Args>
static bool leap_q4_gdn_raw_fp16_state_only_vsplit2_256_r2(Args&&...) { return false; }

template <typename... Args>
static bool leap_q4_gdn_raw_fp16_state_only_sibling_rN(Args&&...) { return false; }

static void leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN(
    const float*, const float*, const float*, const float*,
    float*, const float*, float*, float*,
    int, int, int, int, float, void*,
    float*, std::size_t, unsigned, bool, int) {}

static void leap_q4_gdn_raw_fp16_state_only_r1(
    const float*, const float*, const float*, const float*,
    float*, const float*, float* out, void* out_xq,
    int, int, int, float, void*,
    float*, std::size_t, unsigned snaps, bool sig, bool write_ph128) {
    g_tr.c_state_r1++;
    g_tr.state_rN_wph128 = write_ph128 ? 1 : 0;
    g_tr.state_rN_out_fp32_null = (out == nullptr) ? 1 : 0;
    g_tr.state_rN_out_q_kind = (out_xq == nullptr) ? 0 : (out_xq == g_dummy_q8_buf ? 1 : 2);
    g_tr.state_rN_sig = sig ? 1 : 0;
    g_tr.state_rN_snaps = snaps;
}

static void leap_q4_gdn_raw_fp16_state_only_rN(
    const float*, const float*, const float*, const float*,
    float*, const float*, float* out, void* out_xq,
    int, int, int, int rows, float, void*,
    float*, std::size_t, unsigned snaps, bool sig, bool write_ph128) {
    g_tr.c_state_rN++;
    g_tr.state_rN_rows = rows;
    g_tr.state_rN_wph128 = write_ph128 ? 1 : 0;
    g_tr.state_rN_out_fp32_null = (out == nullptr) ? 1 : 0;
    g_tr.state_rN_out_q_kind = (out_xq == nullptr) ? 0 : (out_xq == g_dummy_q8_buf ? 1 : 2);
    g_tr.state_rN_sig = sig ? 1 : 0;
    g_tr.state_rN_snaps = snaps;
}

static void leap_q4_gdn_raw_fp16_decode_fused(
    const float*, const float*, const float*, float*,
    float*, float*, float*, const float*, const float*,
    float*, const float*, float*, void*,
    int, int, int, int rows, float, void*,
    float*, float*, std::size_t, unsigned, bool) {
    g_tr.c_decode_fused++;
    g_tr.decode_fused_rows = rows;
}

static void leap_q4_gdn_decode_fused(
    const float*, const float*, const float*, float*,
    float*, float*, float*, const float*, const float*,
    float*, const float*, float*, void*,
    int, int, int, int, float, void*,
    float*, float*, std::size_t, unsigned, Config, bool) {
    g_tr.c_decode_nonraw++;
}
} // namespace herd::leapquant

using strata::poly::Qwen4;
using herd::leapquant::Config;

static bool musa_gdn_skip_wo_q8(const Qwen4*, const Qwen4::Block&, int) noexcept {
    return g_cfg.skip_wo_q8 != 0;
}
static int musa_gdn_vsplit_wo_mode() noexcept { return 0; }
static bool musa_gdn_vsplit_wo_eligible(const void*, int, int, int) noexcept { return false; }
static bool musa_gdn_vsplit_gate_in_splitv_enabled() noexcept { return false; }
static void* resolve_u4_dense_gdn_scale_gate_decode() noexcept { return nullptr; }
static bool musa_gdn_vsplit_wo_gate_decode(
    const void*, float, int, int, const float*, const float*, const float*,
    const float*, std::size_t, bool, float*, int, float, void*) noexcept { return false; }
static bool musa_gdn_vsplit_wo_decode(
    const void*, float, int, int, const float*, const float*, float*, int, float, void*) noexcept { return false; }
static void* resolve_u4_dense_decode_from_hamax_r2() noexcept { return nullptr; }
static bool musa_has_u4_dense_ptr(const void*) noexcept { return false; }
template <typename... Args>
static bool musa_u4_dense_decode_from_hamax_r2(Args&&...) noexcept { return false; }
template <typename... Args>
static bool musa_try_staged_gdn_r2(Args&&...) noexcept { return false; }
static bool q4_rec_sibling_tree_is_armed(const Qwen4*, int) noexcept { return false; }
static bool musa_gdn_head_amax_quant_enabled() noexcept { return false; }
static bool musa_wo_perhead128_enabled() noexcept { return g_cfg.wo_ph128_env != 0; }

using CanPerHead128WoFn = bool (*)(const void*, int, int, int) noexcept;
using ArmPendingPerHead128Fn = void (*)(const void*, void*, int, int, void*) noexcept;

static bool stub_can_ph128(const void*, int, int, int rows) noexcept {
    return g_cfg.can_ph128_ret != 0 && rows >= 1 && rows <= 8;
}
static void stub_arm_ph128(const void*, void*, int, int rows, void*) noexcept {
    g_tr.c_arm_ph128++;
    g_tr.arm_rows = rows;
}
static CanPerHead128WoFn resolve_can_perhead128_wo() noexcept { return &stub_can_ph128; }
static ArmPendingPerHead128Fn resolve_arm_pending_perhead128() noexcept { return &stub_arm_ph128; }

static bool stub_dlsym_r8_true(
    const void*, float, int, int, const void*, float, int, int,
    const float*, int rows, float*, const float*, float*, float*,
    const float*, const float*, float*, float*, int, int,
    float*, std::size_t snap_stride, unsigned snaps, void*) noexcept {
    g_tr.c_r8++;
    g_tr.r8_rows = rows;
    g_tr.r8_snap_stride = snap_stride;
    g_tr.r8_snaps = snaps;
    return true;
}

static bool stub_dlsym_r8_false(
    const void*, float, int, int, const void*, float, int, int,
    const float*, int rows, float*, const float*, float*, float*,
    const float*, const float*, float*, float*, int, int,
    float*, std::size_t snap_stride, unsigned snaps, void*) noexcept {
    g_tr.c_r8++;
    g_tr.r8_rows = rows;
    g_tr.r8_snap_stride = snap_stride;
    g_tr.r8_snaps = snaps;
    return false;
}

static void* dlsym(void*, const char* sym) noexcept {
    if (std::strcmp(sym, "herd_imma_gdn_mixed2_conv_gates_r8") == 0) {
        if (g_cfg.dlsym_r8_mode == 1) return reinterpret_cast<void*>(&stub_dlsym_r8_true);
        if (g_cfg.dlsym_r8_mode == 2) return reinterpret_cast<void*>(&stub_dlsym_r8_false);
        return nullptr;
    }
    return nullptr;
}
'''

R4_STRONG_STUBS = r'''
extern "C" bool herd_imma_gdn_mixed2_conv_gates_r1(
    const void*, float, int, int, const void*, float, int, int,
    const float*, float*, const float*, float*, float*,
    const float*, const float*, float*, float*, int, int,
    float*, std::size_t, unsigned, void*) noexcept {
    g_tr.c_r1++;
    return g_cfg.r1_ret != 0;
}

extern "C" bool herd_imma_gdn_mixed2_conv_gates_r2(
    const void*, float, int, int, const void*, float, int, int,
    const float*, float*, const float*, float*, float*,
    const float*, const float*, float*, float*, int, int,
    float*, std::size_t, unsigned, void*) noexcept {
    g_tr.c_r2++;
    return g_cfg.r2_ret != 0;
}

extern "C" bool herd_imma_gdn_mixed2_conv_gates_rN(
    const void*, float, int, int, const void*, float, int, int,
    const float*, int rows, float*, const float*, float*, float*,
    const float*, const float*, float*, float*, int, int,
    float*, std::size_t, unsigned, void*) noexcept {
    g_tr.c_rN++;
    g_tr.rN_rows = rows;
    return g_cfg.rN_ret != 0;
}

#if PROVIDE_STRONG_R8
extern "C" bool herd_imma_gdn_mixed2_conv_gates_r8(
    const void*, float, int, int, const void*, float, int, int,
    const float*, int rows, float*, const float*, float*, float*,
    const float*, const float*, float*, float*, int, int,
    float*, std::size_t snap_stride, unsigned snaps, void*) noexcept {
    g_tr.c_r8++;
    g_tr.r8_rows = rows;
    g_tr.r8_snap_stride = snap_stride;
    g_tr.r8_snaps = snaps;
    return g_cfg.r8_ret != 0;
}
#endif
'''

R4_SEAMS_MAIN = r'''
static_assert(std::is_same_v<
                  decltype(&herd_imma_gdn_mixed2_conv_gates_r8),
                  decltype(&herd_imma_gdn_mixed2_conv_gates_rN)>,
              "herd_imma_gdn_mixed2_conv_gates_r8 ABI must match rN verbatim");

int main(int argc, char** argv) {
    // Args: n raw_fp16 conv_allowed r8_ret dlsym_r8_mode skip_wo_q8 ph128_env can_ph128 dump rows_of lin_mixed_ret
    if (argc != 12) {
        std::fprintf(stderr, "expected 11 args, got %d\n", argc - 1);
        return 2;
    }
    const int n = std::atoi(argv[1]);
    const bool raw_fp16 = std::atoi(argv[2]) != 0;
    g_cfg.conv_allowed = std::atoi(argv[3]);
    g_cfg.r8_ret = std::atoi(argv[4]);
    g_cfg.dlsym_r8_mode = std::atoi(argv[5]);
    g_cfg.skip_wo_q8 = std::atoi(argv[6]);
    g_cfg.wo_ph128_env = std::atoi(argv[7]);
    g_cfg.can_ph128_ret = std::atoi(argv[8]);
    const bool dump = std::atoi(argv[9]) != 0;
    const bool rows_of_nonnull = std::atoi(argv[10]) != 0;
    g_cfg.lin_mixed_ret = std::atoi(argv[11]);

    g_tr = SeamsTrace{};
    Qwen4 e{};
    Qwen4::Block b{};
    int dummy_rows_of = 1;
    e.rows_of_ = rows_of_nonnull ? &dummy_rows_of : nullptr;
    e.s_dim_ = 128;
    e.k_heads_ = 16;
    e.v_heads_ = 32;
    e.gated_ = g_dummy_gated_buf;
    e.q8_ = g_dummy_q8_buf;
    e.rec_n_ = 4096u;
    e.snap_bits_ = 0x5Au;
    e.opt_.dump = dump;
    b.wqkv_gate.p = g_dummy_wqkv_p;
    b.wqkv_gate.n_in = 2048;
    b.wqkv_gate.n_out = 12288;
    b.beta_alpha.p = g_dummy_ba_p;
    b.beta_alpha.n_in = 2048;
    b.beta_alpha.n_out = 64;
    b.wo.p = g_dummy_wo_p;
    b.wo.n_in = 4096;
    b.wo.n_out = 2048;

    float cur_past[4] = {}, snap_past[4] = {}, cur_s[4] = {}, snap_s[4] = {};
    Config cfg{};
    cfg.output_sigmoid = true;
    run_single_seq(&e, b, n, raw_fp16, g_dummy_wo_q8_buf, cur_past, snap_past, cur_s, snap_s, cfg, false);

    std::printf(
        "r1=%d r2=%d rN=%d r8=%d rNr=%d r8r=%d r8sn=%u r8ss=%zu "
        "sr1=%d srN=%d srNr=%d wph=%d fp32n=%d qk=%d ssn=%u "
        "arm=%d armr=%d lm=%d lwq=%d lba=%d lwo=%d lwoqn=%d df=%d dfr=%d dnr=%d past=%d\n",
        g_tr.c_r1, g_tr.c_r2, g_tr.c_rN, g_tr.c_r8, g_tr.rN_rows, g_tr.r8_rows,
        g_tr.r8_snaps, g_tr.r8_snap_stride,
        g_tr.c_state_r1, g_tr.c_state_rN, g_tr.state_rN_rows, g_tr.state_rN_wph128,
        g_tr.state_rN_out_fp32_null, g_tr.state_rN_out_q_kind, g_tr.state_rN_snaps,
        g_tr.c_arm_ph128, g_tr.arm_rows,
        g_tr.c_lin_mixed, g_tr.c_lin_wqkv, g_tr.c_lin_ba, g_tr.c_lin_wo, g_tr.lin_wo_q_null,
        g_tr.c_decode_fused, g_tr.decode_fused_rows, g_tr.c_decode_nonraw,
        g_tr.fell_past_single_seq);
    return 0;
}
'''


def build_r4_seams_cpp(seams_src: str) -> str:
    decls = [
        extract_weak_extern_decl(seams_src, sym)
        for sym in (
            "herd_imma_gdn_mixed2_conv_gates_r1",
            "herd_imma_gdn_mixed2_conv_gates_r2",
            "herd_imma_gdn_mixed2_conv_gates_rN",
            "herd_imma_gdn_mixed2_conv_gates_r8",
        )
    ]
    if any(d is None for d in decls):
        raise AssertionError("R4 missing one or more weak herd_imma_gdn_mixed2_conv_gates_* decls")
    ep_fn = extract_function_def(seams_src, "musa_gdn_fuse_conv_epilogue_enabled")
    r8_fn = extract_function_def(seams_src, "musa_gdn_fuse_conv_r8_enabled")
    single_blk = extract_single_seq_gdn_if_block(seams_src)
    if not ep_fn or not r8_fn or not single_blk:
        raise AssertionError("R4 could not extract env switches or single-seq GDN block from seams_qwen4.cpp")
    m_ph_struct = re.search(r"struct\s+Q4Ph128Decision\s*\{.*?\};", seams_src, re.DOTALL)
    ph_decide_fn = extract_function_def(seams_src, "q4_ph128_decide")
    if not m_ph_struct or not ph_decide_fn:
        raise AssertionError("R4 could not extract Q4Ph128Decision/q4_ph128_decide from seams_qwen4.cpp")
    ph_helpers = m_ph_struct.group(0) + "\n\n" + ph_decide_fn + "\n"

    wrapper = (
        "static void run_single_seq(Qwen4* e, Qwen4::Block& b, int n, bool raw_fp16, void* wo_q8,\n"
        "                           float* cur_past, float* snap_past, float* cur_s, float* snap_s,\n"
        "                           Config cfg, bool need_repair) {\n"
        "    const bool int8_state = false;\n"
        f"{single_blk}\n"
        "    g_tr.fell_past_single_seq = 1;\n"
        "}\n"
    )
    return "\n".join([
        R4_SEAMS_PREAMBLE,
        *[d for d in decls if d is not None],
        R4_STRONG_STUBS,
        ep_fn,
        r8_fn,
        ph_helpers,
        wrapper,
        R4_SEAMS_MAIN,
    ])


def parse_kv_line(line: str) -> Dict[str, int]:
    res: Dict[str, int] = {}
    for tok in line.replace("|", " ").split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            res[k] = int(v)
    return res


def run_r4_case(
    exe: pathlib.Path,
    *,
    n: int,
    env_overrides: Dict[str, Optional[str]],
    raw_fp16: int = 1,
    conv_allowed: int = 1,
    r8_ret: int = 1,
    dlsym_r8_mode: int = 0,
    skip_wo_q8: int = 1,
    ph128_env: int = 1,
    can_ph128: int = 1,
    dump: int = 0,
    rows_of: int = 0,
    lin_mixed_ret: int = 1,
) -> Tuple[int, Dict[str, int], str]:
    env = dict(os.environ)
    for k in (ENV_FUSE_EPILOGUE, ENV_FUSE_R8):
        env.pop(k, None)
    for k, v in env_overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    args = [
        str(exe),
        str(n), str(raw_fp16), str(conv_allowed), str(r8_ret), str(dlsym_r8_mode),
        str(skip_wo_q8), str(ph128_env), str(can_ph128), str(dump), str(rows_of), str(lin_mixed_ret),
    ]
    proc = subprocess.run(args, capture_output=True, text=True, timeout=30, env=env)
    kv = parse_kv_line(proc.stdout.strip()) if proc.returncode == 0 and proc.stdout.strip() else {}
    return proc.returncode, kv, proc.stderr


# ============================================================================
# Unittest Suite: R1..R5
# ============================================================================

class TestWaveX40GdnR8Cliff(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gdn_src = GDN_HIP.read_text(encoding="utf-8")
        cls.seams_src = SEAMS_QWEN4.read_text(encoding="utf-8")
        cls.tmpdir_obj = tempfile.TemporaryDirectory(prefix="herd_x40_gdn_r8_qa_")
        cls.workdir = pathlib.Path(cls.tmpdir_obj.name)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmpdir_obj.cleanup()

    # ------------------------------------------------------------------
    # R1: Static contract + x1/x2/m10d lock compatibility audit
    # ------------------------------------------------------------------
    def test_r1_static_contract_and_legacy_locks(self) -> None:
        errs = audit_r1_static(self.gdn_src, self.seams_src)
        self.assertEqual(errs, {}, f"R1 static contract / lock violations: {errs}")

    # ------------------------------------------------------------------
    # R2: Dual fail-closed env CCT (real C++20 UBSan subprocesses)
    # ------------------------------------------------------------------
    def test_r2_dual_env_fail_closed_cct(self) -> None:
        switches = [
            ("fixed_r8", self.gdn_src, "musa_gdn_fp16_fixed_rows_r8_enabled", ENV_FIXED_R8,
             [
                 ({}, "clean"),
                 ({ENV_FIXED: "0", ENV_FUSE_R8: "0", ENV_FUSE_EPILOGUE: "0"}, "siblings_off"),
                 ({ENV_FIXED: "1", ENV_FUSE_R8: "1", ENV_FUSE_EPILOGUE: "1"}, "siblings_on"),
             ]),
            ("fuse_r8", self.seams_src, "musa_gdn_fuse_conv_r8_enabled", ENV_FUSE_R8,
             [
                 ({}, "clean"),
                 ({ENV_FUSE_EPILOGUE: "0", ENV_FIXED: "0", ENV_FIXED_R8: "0"}, "siblings_off"),
                 ({ENV_FUSE_EPILOGUE: "1", ENV_FIXED: "1", ENV_FIXED_R8: "1"}, "siblings_on"),
             ]),
        ]
        valid_table: List[Tuple[Optional[str], str]] = [
            (None, "1"),
            ("", "1"),
            ("1", "1"),
            ("0", "0"),
        ]
        for tag, src, fn_name, env_var, sibling_sets in switches:
            cpp = build_env_probe_cpp(src, fn_name)
            rc, exe, out, err = compile_cpp(cpp, self.workdir, f"r2_{tag}")
            self.assertEqual(rc, 0, f"R2 compile failed for {fn_name}:\n{out}\n{err}")
            assert exe is not None

            for val, expected in valid_table:
                for sib_env, sib_label in sibling_sets:
                    with self.subTest(switch=tag, val=val, siblings=sib_label):
                        prc, pout, perr = run_env_cct_probe(exe, env_var, val, sib_env)
                        self.assertEqual(prc, 0, f"{env_var}={val!r} ({sib_label}) failed rc={prc} err={perr!r}")
                        self.assertEqual(pout, expected, f"{env_var}={val!r} ({sib_label}) returned {pout!r}")
                        self.assertEqual(perr, "", f"{env_var}={val!r} unexpected stderr: {perr!r}")

            for bad in MALFORMED_ENV_VALUES:
                with self.subTest(switch=tag, malformed=bad):
                    prc, pout, perr = run_env_cct_probe(exe, env_var, bad, {})
                    self.assertTrue(
                        is_sigabrt(prc),
                        f"{env_var}={bad!r} must fail-closed SIGABRT, got rc={prc}, out={pout!r}, err={perr!r}",
                    )
                    self.assertIn(env_var, perr, f"stderr missing {env_var}: {perr!r}")
                    self.assertIn(bad, perr, f"stderr missing invalid value {bad!r}: {perr!r}")

    # ------------------------------------------------------------------
    # R3: state_only_rN real C++20 UBSan dispatch CCT + static_assert matrix
    # ------------------------------------------------------------------
    def test_r3_state_only_rN_host_dispatch_cct(self) -> None:
        cpp = build_r3_dispatch_cpp(self.gdn_src)
        rc, exe, out, err = compile_cpp(cpp, self.workdir, "r3_state_only_dispatch")
        self.assertEqual(rc, 0, f"R3 dispatch compile failed:\n{out}\n{err}")
        assert exe is not None

        # 3a. Invalid argument rejections (rows<=0, s_dim!=128, v_heads<=0, k_heads<=0)
        p_inv = subprocess.run([str(exe), "invalid"], capture_output=True, text=True, timeout=30)
        self.assertEqual(p_inv.returncode, 0, f"R3 invalid-arg checks failed: {p_inv.stderr}")
        self.assertEqual(p_inv.stdout.strip(), "INVALID_OK")

        # 3b. Full Algorithm G matrix across env switch combinations
        env_matrix: List[Tuple[str, Optional[str], Optional[str], bool, bool]] = [
            ("default_unset_unset", None, None, True, True),
            ("default_unset_empty", None, "", True, True),
            ("fixed1_r8_1", "1", "1", True, True),
            ("fixed1_r8_0", "1", "0", True, False),
            ("fixed0_r8_1", "0", "1", False, True),
            ("fixed0_r8_0", "0", "0", False, False),
        ]
        for label, v_fixed, v_r8, fixed_on, r8_on in env_matrix:
            env = dict(os.environ)
            env.pop(ENV_FIXED, None)
            env.pop(ENV_FIXED_R8, None)
            if v_fixed is not None:
                env[ENV_FIXED] = v_fixed
            if v_r8 is not None:
                env[ENV_FIXED_R8] = v_r8

            with self.subTest(env_case=label):
                proc = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30, env=env)
                self.assertEqual(proc.returncode, 0, f"{label} crashed rc={proc.returncode} err={proc.stderr}")
                lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
                self.assertEqual(len(lines), 40, f"{label}: expected 10 rows x 2 wp x 2 hx = 40 rows, got {len(lines)}")
                for ln in lines:
                    kv = parse_kv_line(ln)
                    exp = expected_r3_signature(
                        kv["r"], kv["wp"], kv["hx"], kv["hs"], kv["sig"], fixed_on, r8_on
                    )
                    actual = {k: kv[k] for k in exp}
                    self.assertEqual(actual, exp, f"{label} mismatch on line `{ln}`")

                # state_only_r1 forwarding witness
                pr1 = subprocess.run([str(exe), "r1"], capture_output=True, text=True, timeout=30, env=env)
                self.assertEqual(pr1.returncode, 0, f"{label} r1 failed: {pr1.stderr}")
                r1_lines = [ln.strip() for ln in pr1.stdout.splitlines() if ln.strip()]
                self.assertEqual(len(r1_lines), 2)
                for ln in r1_lines:
                    kv = parse_kv_line(ln)
                    wp = kv["wp"]
                    self.assertEqual(kv["L"], 1)
                    self.assertEqual(kv["ri"], 1)
                    self.assertEqual(kv["fr"], 1 if fixed_on else 0)
                    self.assertEqual(kv["ph"], wp)
                    self.assertEqual(kv["q8"], 0)
                    self.assertEqual(kv["xq"], wp)
                    self.assertEqual(kv["sn"], 3)

    def test_r3_kernel_static_assert_compile_matrix(self) -> None:
        # Positive matrix: all 17 valid combinations must compile cleanly together
        pos_cases: List[Tuple[bool, bool, bool, int, bool]] = [
            # Dynamic FIXED_ROWS=0 across USE_SEQS / INLINE_L2_QK / WRITE_Q8 / WRITE_PH128
            (False, False, False, 0, False),
            (False, False, True,  0, False),
            (False, True,  False, 0, False),
            (False, True,  True,  0, False),
            (False, True,  False, 0, True),
            (True,  False, False, 0, False),
            (True,  True,  True,  0, False),
            (True,  True,  False, 0, True),
            # Fixed rows 1..4 & 5..8 x WRITE_PH128 in {false, true}
            *[(False, True, False, fr, ph) for fr in range(1, 9) for ph in (False, True)],
        ]
        pos_cpp = build_static_assert_check_cpp(self.gdn_src, pos_cases)
        rc, _, out, err = compile_cpp(pos_cpp, self.workdir, "r3_sa_pos", syntax_only=True)
        self.assertEqual(rc, 0, f"Valid static_assert matrix failed to compile:\n{out}\n{err}")

        # Negative matrix: every forbidden template combo MUST be rejected by the compiler
        neg_cases: List[Tuple[str, Tuple[bool, bool, bool, int, bool]]] = [
            ("fixed_9_no_ph128",        (False, True,  False,  9, False)),
            ("fixed_9_with_ph128",      (False, True,  False,  9, True)),
            ("fixed_16",                (False, True,  False, 16, False)),
            ("fixed_neg1",              (False, True,  False, -1, False)),
            ("use_seqs_fixed_4",        (True,  True,  False,  4, False)),
            ("use_seqs_fixed_5",        (True,  True,  False,  5, False)),
            ("use_seqs_fixed_8",        (True,  True,  False,  8, False)),
            ("no_inline_l2_fixed_1",    (False, False, False,  1, False)),
            ("no_inline_l2_fixed_5",    (False, False, False,  5, False)),
            ("no_inline_l2_fixed_8",    (False, False, False,  8, False)),
            ("write_q8_fixed_2",        (False, True,  True,   2, False)),
            ("write_q8_fixed_5",        (False, True,  True,   5, False)),
            ("write_q8_fixed_8",        (False, True,  True,   8, False)),
            ("q8_ph128_mutex_fixed_0",  (False, True,  True,   0, True)),
            ("q8_ph128_mutex_fixed_8",  (False, True,  True,   8, True)),
        ]
        for tag, combo in neg_cases:
            with self.subTest(neg_static_assert=tag, combo=combo):
                neg_cpp = build_static_assert_check_cpp(self.gdn_src, [combo])
                nrc, _, _, nerr = compile_cpp(neg_cpp, self.workdir, f"r3_sa_neg_{tag}", syntax_only=True)
                self.assertNotEqual(
                    nrc, 0,
                    f"Forbidden template instantiation {tag} {combo} MUST fail static_assert!",
                )
                self.assertIn("static assertion failed", nerr.lower())

    # ------------------------------------------------------------------
    # R4: seams_qwen4.cpp single-seq rows=5..8 dispatch & safe fallback CCT
    # ------------------------------------------------------------------
    def test_r4_seams_qwen4_r8_dispatch_and_fallback_cct(self) -> None:
        cpp = build_r4_seams_cpp(self.seams_src)
        rc_s, exe_strong, out_s, err_s = compile_cpp(
            cpp, self.workdir, "r4_seams_strong", extra_flags=("-DPROVIDE_STRONG_R8=1",)
        )
        self.assertEqual(rc_s, 0, f"R4 strong compile failed:\n{out_s}\n{err_s}")
        rc_w, exe_weak, out_w, err_w = compile_cpp(
            cpp, self.workdir, "r4_seams_weak", extra_flags=("-DPROVIDE_STRONG_R8=0",)
        )
        self.assertEqual(rc_w, 0, f"R4 weak compile failed:\n{out_w}\n{err_w}")
        assert exe_strong is not None and exe_weak is not None

        # Compact table-driven CCT: each row maps Algorithm G coordinates -> exact observable signature
        # Tuple: (label, use_weak, kwargs, expected_subset_of_kv)
        cases: List[Tuple[str, bool, Dict[str, object], Dict[str, int]]] = [
            # --- Direct strong r8 success across all rows 5..8 with use_ph128=true ---
            *[
                (
                    f"strong_r8_n{n}_ph128_on",
                    False,
                    dict(n=n, env_overrides={}, r8_ret=1, skip_wo_q8=1, ph128_env=1, can_ph128=1),
                    dict(r1=0, r2=0, rN=0, r8=1, r8r=n, r8sn=0x5A, r8ss=4096,
                         sr1=0, srN=1, srNr=n, wph=1, fp32n=1, qk=1, ssn=0x5A,
                         arm=1, armr=n, lm=0, df=0, lwo=1, lwoqn=1, past=0),
                )
                for n in (5, 6, 7, 8)
            ],
            # --- Strong r8 success with empty-string env "" (default ON) & ph128 disabled (dump=1) ---
            (
                "strong_r8_n6_empty_env_dump_no_ph128",
                False,
                dict(n=6, env_overrides={ENV_FUSE_R8: ""}, r8_ret=1, dump=1),
                dict(r8=1, r8r=6, srN=1, srNr=6, wph=0, fp32n=0, qk=0, arm=0, lm=0, df=0, lwo=1, past=0),
            ),
            # --- Strong r8 success with skip_wo_q8=0 -> raw_wo_q8 != null -> use_ph128=0, pass wo_q8 ---
            (
                "strong_r8_n8_no_skip_wo_q8",
                False,
                dict(n=8, env_overrides={ENV_FUSE_R8: "1"}, r8_ret=1, skip_wo_q8=0),
                dict(r8=1, r8r=8, srN=1, srNr=8, wph=0, fp32n=0, qk=2, arm=0, lm=0, df=0, lwo=1, lwoqn=0, past=0),
            ),
            # --- Strong r8 returns false -> safe fallback to lin_mixed + decode_fused ---
            (
                "strong_r8_n5_returns_false_fallback",
                False,
                dict(n=5, env_overrides={}, r8_ret=0, lin_mixed_ret=1),
                dict(r8=1, r8r=5, rN=0, srN=0, arm=0, lm=1, lwq=0, lba=0, df=1, dfr=5, lwo=1, past=0),
            ),
            # --- Strong r8 returns false AND lin_mixed returns false -> split lin + decode_fused ---
            (
                "strong_r8_n8_false_and_lin_mixed_false",
                False,
                dict(n=8, env_overrides={}, r8_ret=0, lin_mixed_ret=0),
                dict(r8=1, r8r=8, srN=0, arm=0, lm=1, lwq=1, lba=1, df=1, dfr=8, lwo=1, past=0),
            ),
            # --- Unresolved weak r8 + dlsym returns nullptr -> safe fallback (0 calls to r8) ---
            (
                "weak_null_dlsym_null_n7_fallback",
                True,
                dict(n=7, env_overrides={}, dlsym_r8_mode=0),
                dict(r1=0, r2=0, rN=0, r8=0, srN=0, arm=0, lm=1, df=1, dfr=7, lwo=1, past=0),
            ),
            # --- Unresolved weak r8 + dlsym resolves true -> hits r8 + state_only_rN + use_ph128 ---
            (
                "weak_null_dlsym_true_n7_fused_ph128",
                True,
                dict(n=7, env_overrides={}, dlsym_r8_mode=1),
                dict(r1=0, r2=0, rN=0, r8=1, r8r=7, srN=1, srNr=7, wph=1, fp32n=1, qk=1, arm=1, armr=7, lm=0, df=0, lwo=1, past=0),
            ),
            # --- Unresolved weak r8 + dlsym resolves false -> safe fallback ---
            (
                "weak_null_dlsym_false_n6_fallback",
                True,
                dict(n=6, env_overrides={}, dlsym_r8_mode=2),
                dict(r8=1, r8r=6, srN=0, arm=0, lm=1, df=1, dfr=6, lwo=1, past=0),
            ),
            # --- HERD_MUSA_GDN_FUSE_CONV_R8=0 disables n=5..8 without touching n=1..4 ---
            *[
                (
                    f"fuse_r8_off_blocks_n{n}",
                    False,
                    dict(n=n, env_overrides={ENV_FUSE_R8: "0"}, r8_ret=1),
                    dict(r1=0, r2=0, rN=0, r8=0, sr1=0, srN=0, arm=0, lm=1, df=1, dfr=n, lwo=1, past=0),
                )
                for n in (5, 8)
            ],
            (
                "fuse_r8_off_preserves_n1",
                False,
                dict(n=1, env_overrides={ENV_FUSE_R8: "0"}),
                dict(r1=1, r2=0, rN=0, r8=0, sr1=1, srN=0, wph=1, arm=1, armr=1, lm=0, df=0, lwo=1, past=0),
            ),
            (
                "fuse_r8_off_preserves_n2",
                False,
                dict(n=2, env_overrides={ENV_FUSE_R8: "0"}),
                dict(r1=0, r2=1, rN=0, r8=0, sr1=0, srN=1, srNr=2, wph=1, arm=1, armr=2, lm=0, df=0, lwo=1, past=0),
            ),
            (
                "fuse_r8_off_preserves_n3",
                False,
                dict(n=3, env_overrides={ENV_FUSE_R8: "0"}),
                dict(r1=0, r2=0, rN=1, rNr=3, r8=0, srN=1, srNr=3, wph=1, arm=1, armr=3, lm=0, df=0, lwo=1, past=0),
            ),
            (
                "fuse_r8_off_preserves_n4",
                False,
                dict(n=4, env_overrides={ENV_FUSE_R8: "0"}),
                dict(r1=0, r2=0, rN=1, rNr=4, r8=0, srN=1, srNr=4, wph=1, arm=1, armr=4, lm=0, df=0, lwo=1, past=0),
            ),
            # --- Master switch HERD_MUSA_GDN_FUSE_CONV_EPILOGUE=0 blocks BOTH n=4 and n=5..8 ---
            (
                "master_epilogue_off_blocks_n4",
                False,
                dict(n=4, env_overrides={ENV_FUSE_EPILOGUE: "0", ENV_FUSE_R8: "1"}),
                dict(rN=0, r8=0, srN=0, lm=1, df=1, dfr=4, lwo=1, past=0),
            ),
            (
                "master_epilogue_off_blocks_n8",
                False,
                dict(n=8, env_overrides={ENV_FUSE_EPILOGUE: "0", ENV_FUSE_R8: "1"}),
                dict(rN=0, r8=0, srN=0, lm=1, df=1, dfr=8, lwo=1, past=0),
            ),
            # --- Out-of-range rows & boundary fences ---
            (
                "n9_rejected_from_r8_and_rN",
                False,
                dict(n=9, env_overrides={ENV_FUSE_R8: "1"}),
                dict(r1=0, r2=0, rN=0, r8=0, srN=0, arm=0, lm=1, df=1, dfr=9, lwo=1, past=0),
            ),
            (
                "n15_rejected_from_r8",
                False,
                dict(n=15, env_overrides={ENV_FUSE_R8: "1"}),
                dict(r1=0, r2=0, rN=0, r8=0, srN=0, lm=1, df=1, dfr=15, lwo=1, past=0),
            ),
            (
                "n0_rejected_from_fused",
                False,
                dict(n=0, env_overrides={ENV_FUSE_R8: "1"}),
                dict(r1=0, r2=0, rN=0, r8=0, sr1=0, srN=0, lm=1, df=1, dfr=0, lwo=1, past=0),
            ),
            (
                "n16_skips_single_seq_block",
                False,
                dict(n=16, env_overrides={ENV_FUSE_R8: "1"}),
                dict(r1=0, r2=0, rN=0, r8=0, srN=0, lm=0, df=0, lwo=0, past=1),
            ),
            (
                "multiseq_rows_of_nonnull_blocked_n6",
                False,
                dict(n=6, env_overrides={ENV_FUSE_R8: "1"}, rows_of=1),
                dict(r1=0, r2=0, rN=0, r8=0, srN=0, lm=0, df=0, lwo=0, past=1),
            ),
            (
                "conv_epilogue_not_allowed_n6_fallback",
                False,
                dict(n=6, env_overrides={ENV_FUSE_R8: "1"}, conv_allowed=0),
                dict(r8=0, srN=0, lm=1, df=1, dfr=6, lwo=1, past=0),
            ),
            (
                "raw_fp16_off_n6_nonraw_fallback",
                False,
                dict(n=6, env_overrides={ENV_FUSE_R8: "1"}, raw_fp16=0),
                dict(r8=0, srN=0, lm=1, df=0, dnr=1, lwo=1, past=0),
            ),
        ]

        for label, use_weak, kwargs, expected in cases:
            with self.subTest(seams_case=label):
                exe = exe_weak if use_weak else exe_strong
                prc, kv, perr = run_r4_case(exe, **kwargs)  # type: ignore[arg-type]
                self.assertEqual(prc, 0, f"{label} failed rc={prc} err={perr!r}")
                actual = {k: kv[k] for k in expected}
                self.assertEqual(actual, expected, f"{label} signature mismatch:\n  got={kv}\n  exp={expected}")

        # Negative witness: malformed HERD_MUSA_GDN_FUSE_CONV_R8 on n=5 aborts fail-closed,
        # while n=4 short-circuits `n >= 1 && n <= 4` without aborting.
        prc_bad, _, perr_bad = run_r4_case(
            exe_strong, n=5, env_overrides={ENV_FUSE_R8: "bogus"}
        )
        self.assertTrue(
            is_sigabrt(prc_bad) and ENV_FUSE_R8 in perr_bad,
            f"n=5 with malformed {ENV_FUSE_R8} must SIGABRT, got rc={prc_bad} err={perr_bad!r}",
        )
        prc_n4, kv_n4, perr_n4 = run_r4_case(
            exe_strong, n=4, env_overrides={ENV_FUSE_R8: "bogus"}
        )
        self.assertEqual(prc_n4, 0, f"n=4 short-circuit failed: rc={prc_n4} err={perr_n4!r}")
        self.assertEqual((kv_n4["rN"], kv_n4["r8"], kv_n4["srNr"]), (1, 0, 4))

    # ------------------------------------------------------------------
    # R5: Single-fault mutation kill (14 static + 10 dynamic compiled)
    # ------------------------------------------------------------------
    def test_r5_static_mutation_kill(self) -> None:
        static_mutants: List[Tuple[str, str, str, str, str]] = [
            # (id, target, old, new, expected_rule)
            (
                "M_STA_01_merge_1_8_breaks_x1_x2",
                "gdn",
                "((FIXED_ROWS >= 1 && FIXED_ROWS <= 4) || (FIXED_ROWS >= 5 && FIXED_ROWS <= 8))",
                "(FIXED_ROWS >= 1 && FIXED_ROWS <= 8)",
                "R1_X1_X2_FIXED_1_4_LOCK_BROKEN",
            ),
            (
                "M_STA_02_drop_5_8_support",
                "gdn",
                "((FIXED_ROWS >= 1 && FIXED_ROWS <= 4) || (FIXED_ROWS >= 5 && FIXED_ROWS <= 8))",
                "(FIXED_ROWS >= 1 && FIXED_ROWS <= 4)",
                "R1_KERNEL_STATIC_ASSERT_NO_5_8",
            ),
            (
                "M_STA_03_drop_not_use_seqs",
                "gdn",
                "!USE_SEQS && INLINE_L2_QK && !WRITE_Q8",
                "INLINE_L2_QK && !WRITE_Q8",
                "R1_KERNEL_STATIC_ASSERT_GUARDS",
            ),
            (
                "M_STA_04_drop_q8_ph128_mutex",
                "gdn",
                'static_assert(!(WRITE_Q8 && WRITE_PH128), "WRITE_Q8 and WRITE_PH128 are mutually exclusive");\n    static_assert(FIXED_ROWS == 0 ||\n                  (((FIXED_ROWS >= 1 && FIXED_ROWS <= 4) || (FIXED_ROWS >= 5 && FIXED_ROWS <= 8)) &&\n                   !USE_SEQS && INLINE_L2_QK && !WRITE_Q8),\n                  "FIXED_ROWS requires single-sequence inline-L2 no-Q8 rows 1..8");\n    const int h = int(blockIdx.x);',
                'static_assert(FIXED_ROWS == 0 ||\n                  (((FIXED_ROWS >= 1 && FIXED_ROWS <= 4) || (FIXED_ROWS >= 5 && FIXED_ROWS <= 8)) &&\n                   !USE_SEQS && INLINE_L2_QK && !WRITE_Q8),\n                  "FIXED_ROWS requires single-sequence inline-L2 no-Q8 rows 1..8");\n    const int h = int(blockIdx.x);',
                "R1_KERNEL_Q8_PH128_MUTEX_MISSING",
            ),
            (
                "M_STA_05_drop_fixed_r8_switch",
                "gdn",
                'const char* value = std::getenv("HERD_MUSA_GDN_FP16_FIXED_R8");',
                'const char* value = "1";',
                "R1_FIXED_R8_SWITCH_MISSING",
            ),
            (
                "M_STA_06_drop_state_only_r7",
                "gdn",
                "else if (rows == 7) launch_with_ph(std::integral_constant<int, 7>{});",
                "",
                "R1_STATE_ONLY_R8_DISPATCH_INCOMPLETE",
            ),
            (
                "M_STA_07_drop_body_unroll1",
                "gdn",
                "const int k_off0 = g << 3;\n\n#pragma unroll 1\n    for (int t = 0; t < loop_rows; ++t)",
                "const int k_off0 = g << 3;\n\n    for (int t = 0; t < loop_rows; ++t)",
                "R1_BODY_LOOP_UNROLL1_MISSING",
            ),
            (
                "M_STA_08_merge_seams_n_1_8_breaks_m10d",
                "seams",
                "((n >= 1 && n <= 4) || (n >= 5 && n <= 8 && musa_gdn_fuse_conv_r8_enabled()))",
                "(n >= 1 && n <= 8 && musa_gdn_fuse_conv_r8_enabled())",
                "R1_SEAMS_FUSE_R8_GATE_MISSING",
            ),
            (
                "M_STA_09_drop_weak_r8_decl",
                "seams",
                'extern "C" __attribute__((weak)) bool herd_imma_gdn_mixed2_conv_gates_r8(',
                'extern "C" __attribute__((weak)) bool herd_imma_gdn_mixed2_conv_gates_r8_BROKEN(',
                "R1_SEAMS_WEAK_R8_DECL_MISSING",
            ),
            (
                "M_STA_10_drop_dlsym_r8",
                "seams",
                'dlsym(RTLD_DEFAULT, "herd_imma_gdn_mixed2_conv_gates_r8")',
                "nullptr",
                "R1_SEAMS_DLSYM_R8_MISSING",
            ),
            (
                "M_STA_11_drop_fuse_r8_switch",
                "seams",
                'const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_R8");',
                'const char* v = "1";',
                "R1_SEAMS_FUSE_R8_SWITCH_MISSING",
            ),
            (
                "M_STA_12_break_rN_dlsym_lock",
                "seams",
                'dlsym(RTLD_DEFAULT, "herd_imma_gdn_mixed2_conv_gates_rN")',
                "nullptr",
                "R1_M10D_RN_LOCK_BROKEN",
            ),
            (
                "M_STA_13_break_single_seq_fence",
                "seams",
                "if (!e->rows_of_ && b.wqkv_gate.p && b.beta_alpha.p &&",
                "if (b.wqkv_gate.p && b.beta_alpha.p &&",
                "R1_SEAMS_SINGLE_SEQ_FENCE_BROKEN",
            ),
            (
                "M_STA_14_drop_r1_r2_wiring",
                "seams",
                "",
                "",
                "R1_SEAMS_R1_R2_PRESERVED",
            ),
        ]
        for mid, target, old, new, exp_rule in static_mutants:
            with self.subTest(static_mutant=mid):
                g_mut, s_mut = self.gdn_src, self.seams_src
                if target == "gdn":
                    g_mut = replace_once(g_mut, old, new)
                else:
                    if mid == "M_STA_14_drop_r1_r2_wiring":
                        # Remove r2 call inside single-seq block
                        s_mut = replace_once(
                            s_mut,
                            "herd_imma_gdn_mixed2_conv_gates_r2 != nullptr ? &herd_imma_gdn_mixed2_conv_gates_r2 : gdn_mixed2_conv_r2",
                            "nullptr",
                        )
                        s_mut = replace_once(
                            s_mut,
                            'if (herd_imma_gdn_mixed2_conv_gates_r2 != nullptr) return &herd_imma_gdn_mixed2_conv_gates_r2;\n                return reinterpret_cast<GdnMixedConvFn>(dlsym(RTLD_DEFAULT, "herd_imma_gdn_mixed2_conv_gates_r2"));',
                            "return nullptr;",
                        )
                    else:
                        s_mut = replace_once(s_mut, old, new)
                errs = audit_r1_static(g_mut, s_mut)
                self.assertIn(
                    exp_rule, errs,
                    f"Static mutant {mid} escaped expected rule {exp_rule}! got={list(errs.keys())}",
                )

    def test_r5_dynamic_compiled_mutation_kill(self) -> None:
        # 1. R8 bypasses master HERD_MUSA_GDN_FP16_FIXED=0 -> killed by R3 dispatch oracle
        g1 = replace_once(
            self.gdn_src,
            "rows >= 5 && rows <= 8 && musa_gdn_fp16_fixed_rows_enabled() &&\n                   musa_gdn_fp16_fixed_rows_r8_enabled()",
            "rows >= 5 && rows <= 8 && musa_gdn_fp16_fixed_rows_r8_enabled()",
        )
        rc, exe, _, err = compile_cpp(build_r3_dispatch_cpp(g1), self.workdir, "m_dyn_01")
        self.assertEqual(rc, 0, err)
        assert exe is not None
        env = dict(os.environ, **{ENV_FIXED: "0", ENV_FIXED_R8: "1"})
        p = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30, env=env)
        self.assertEqual(p.returncode, 0)
        mismatches = [
            ln for ln in p.stdout.splitlines()
            if ln.strip() and parse_kv_line(ln)["fr"] != expected_r3_signature(
                parse_kv_line(ln)["r"], parse_kv_line(ln)["wp"], parse_kv_line(ln)["hx"],
                parse_kv_line(ln)["hs"], parse_kv_line(ln)["sig"], False, True
            )["fr"]
        ]
        self.assertGreater(len(mismatches), 0, "M_DYN_01 (R8 bypass master FIXED=0) escaped R3!")

        # 2. rows == 8 mis-dispatched to integral_constant<int, 4> -> killed by R3
        g2 = replace_once(
            self.gdn_src,
            "else launch_with_ph(std::integral_constant<int, 8>{});",
            "else launch_with_ph(std::integral_constant<int, 4>{});",
        )
        rc, exe, _, err = compile_cpp(build_r3_dispatch_cpp(g2), self.workdir, "m_dyn_02")
        self.assertEqual(rc, 0, err)
        assert exe is not None
        env = dict(os.environ, **{ENV_FIXED: "1", ENV_FIXED_R8: "1"})
        p = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30, env=env)
        r8_fr = [parse_kv_line(ln)["fr"] for ln in p.stdout.splitlines() if ln.strip() and parse_kv_line(ln)["r"] == 8 and parse_kv_line(ln)["wp"] == 1 and parse_kv_line(ln)["hx"] == 1]
        self.assertEqual(r8_fr, [4], "M_DYN_02 mutant did not perturb fr for r=8")
        self.assertNotEqual(r8_fr[0], 8)

        # 3. WRITE_Q8 / WRITE_PH128 mixup (drop !do_ph128 on WRITE_Q8 branch) -> killed by R3
        g3 = replace_once(
            self.gdn_src,
            "if (!do_ph128 && out_xq != nullptr) {\n        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true, true>",
            "if (out_xq != nullptr) {\n        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true, true>",
        )
        rc, exe, _, err = compile_cpp(build_r3_dispatch_cpp(g3), self.workdir, "m_dyn_03")
        self.assertEqual(rc, 0, err)
        assert exe is not None
        p = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30, env=env)
        bad_ph = [
            parse_kv_line(ln) for ln in p.stdout.splitlines()
            if ln.strip() and parse_kv_line(ln)["r"] == 8 and parse_kv_line(ln)["wp"] == 1 and parse_kv_line(ln)["hx"] == 1
        ]
        self.assertEqual(len(bad_ph), 1)
        self.assertEqual((bad_ph[0]["q8"], bad_ph[0]["ph"]), (1, 0), "M_DYN_03 must hijack PH128 into WRITE_Q8")

        # 4. Loose static_assert allowing FIXED_ROWS=9 -> killed by R3 negative compile check
        g4 = replace_once(
            self.gdn_src,
            "(FIXED_ROWS >= 5 && FIXED_ROWS <= 8)",
            "(FIXED_ROWS >= 5 && FIXED_ROWS <= 9)",
        )
        rc4, _, _, _ = compile_cpp(
            build_static_assert_check_cpp(g4, [(False, True, False, 9, False)]),
            self.workdir, "m_dyn_04", syntax_only=True,
        )
        self.assertEqual(rc4, 0, "M_DYN_04 mutant should compile FIXED_ROWS=9 (proving R3 neg check kills it)")

        # 5. Operator precedence bug in static_assert allowing USE_SEQS=true, FIXED_ROWS=8 -> killed by R3
        g5 = replace_once(
            self.gdn_src,
            "(((FIXED_ROWS >= 1 && FIXED_ROWS <= 4) || (FIXED_ROWS >= 5 && FIXED_ROWS <= 8)) &&\n                   !USE_SEQS && INLINE_L2_QK && !WRITE_Q8)",
            "(((FIXED_ROWS >= 1 && FIXED_ROWS <= 4) && !USE_SEQS && INLINE_L2_QK && !WRITE_Q8) || (FIXED_ROWS >= 5 && FIXED_ROWS <= 8))",
        )
        rc5, _, _, _ = compile_cpp(
            build_static_assert_check_cpp(g5, [(True, True, False, 8, False)]),
            self.workdir, "m_dyn_05", syntax_only=True,
        )
        self.assertEqual(rc5, 0, "M_DYN_05 precedence mutant should compile USE_SEQS=true,FIXED_ROWS=8 (proving R3 neg check kills it)")

        # 6. seams_qwen4.cpp routes n=5..8 to rN instead of r8 -> killed by R4
        s6 = replace_once(
            self.seams_src,
            ": (herd_imma_gdn_mixed2_conv_gates_r8 != nullptr ? &herd_imma_gdn_mixed2_conv_gates_r8 : gdn_mixed2_conv_r8);",
            ": (herd_imma_gdn_mixed2_conv_gates_rN != nullptr ? &herd_imma_gdn_mixed2_conv_gates_rN : gdn_mixed2_conv_rN);",
        )
        rc, exe, _, err = compile_cpp(build_r4_seams_cpp(s6), self.workdir, "m_dyn_06", extra_flags=("-DPROVIDE_STRONG_R8=1",))
        self.assertEqual(rc, 0, err)
        assert exe is not None
        prc, kv, _ = run_r4_case(exe, n=6, env_overrides={})
        self.assertEqual(prc, 0)
        self.assertEqual((kv["rN"], kv["r8"]), (1, 0), "M_DYN_06 (n=6 misrouted to rN) must diverge from expected (0,1)")

        # 7. seams_qwen4.cpp over-wide allows n=9 into r8 -> killed by R4
        s7 = replace_once(
            self.seams_src,
            "(n >= 5 && n <= 8 && musa_gdn_fuse_conv_r8_enabled())",
            "(n >= 5 && n <= 9 && musa_gdn_fuse_conv_r8_enabled())",
        )
        rc, exe, _, err = compile_cpp(build_r4_seams_cpp(s7), self.workdir, "m_dyn_07", extra_flags=("-DPROVIDE_STRONG_R8=1",))
        self.assertEqual(rc, 0, err)
        assert exe is not None
        prc, kv, _ = run_r4_case(exe, n=9, env_overrides={})
        self.assertEqual(prc, 0)
        self.assertEqual(kv["r8"], 1, "M_DYN_07 (n=9 allowed into r8) must diverge from expected r8=0")

        # 8. seams_qwen4.cpp FUSE_CONV_R8=0 mistakenly kills n=1..4 -> killed by R4
        s8 = replace_once(
            self.seams_src,
            "((n >= 1 && n <= 4) || (n >= 5 && n <= 8 && musa_gdn_fuse_conv_r8_enabled()))",
            "(((n >= 1 && n <= 4) || (n >= 5 && n <= 8)) && musa_gdn_fuse_conv_r8_enabled())",
        )
        rc, exe, _, err = compile_cpp(build_r4_seams_cpp(s8), self.workdir, "m_dyn_08", extra_flags=("-DPROVIDE_STRONG_R8=1",))
        self.assertEqual(rc, 0, err)
        assert exe is not None
        prc, kv, _ = run_r4_case(exe, n=4, env_overrides={ENV_FUSE_R8: "0"})
        self.assertEqual(prc, 0)
        self.assertEqual(kv["rN"], 0, "M_DYN_08 (FUSE_CONV_R8=0 killing n=4) must diverge from expected rN=1")

        # 9. FIXED_R8 env switch silently returns false instead of SIGABRT -> killed by R2
        g9 = replace_once(
            self.gdn_src,
            '                     "[herd-musa] invalid HERD_MUSA_GDN_FP16_FIXED_R8=\'%s\' "\n                     "(expected 0|1); refusing to guess\\n",\n                     value);\n        std::abort();',
            '                     "ignored");\n        return false;',
        )
        rc, exe, _, err = compile_cpp(build_env_probe_cpp(g9, "musa_gdn_fp16_fixed_rows_r8_enabled"), self.workdir, "m_dyn_09")
        self.assertEqual(rc, 0, err)
        assert exe is not None
        prc, _, _ = run_env_cct_probe(exe, ENV_FIXED_R8, "bogus", {})
        self.assertFalse(is_sigabrt(prc), "M_DYN_09 (non-aborting env) must fail R2 SIGABRT check")

        # 10. FUSE_CONV_R8 env switch rejects empty string "" -> killed by R2
        s10 = replace_once(
            self.seams_src,
            'const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_R8");\n        if (!v || !*v || (v[0] == \'1\' && v[1] == \'\\0\')) return true;',
            'const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_R8");\n        if (!v || (v[0] == \'1\' && v[1] == \'\\0\')) return true;',
        )
        rc, exe, _, err = compile_cpp(build_env_probe_cpp(s10, "musa_gdn_fuse_conv_r8_enabled"), self.workdir, "m_dyn_10")
        self.assertEqual(rc, 0, err)
        assert exe is not None
        prc, _, _ = run_env_cct_probe(exe, ENV_FUSE_R8, "", {})
        self.assertTrue(is_sigabrt(prc), "M_DYN_10 (rejecting empty string) must fail R2 valid empty-string check")

        # 11. state_only_rN mixes WRITE_Q8=true + WRITE_PH128=true on FIXED_ROWS=5..8 ->
        #     caught by live head32_512_musa_kernel static_assert compile check AND R3 oracle
        g11 = replace_once(
            self.gdn_src,
            "leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true, false, fixed_rows, ph128, false, false, false><<<v_heads, 512, 0, st>>>(\n                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, empty_seqs, out, qkv_gate + conv_dim, qg_stride,\n                    o_norm, xq, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);\n            } else if (park_args && !tid_fence) {",
            "leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true, ph128, fixed_rows, ph128, false, false, false><<<v_heads, 512, 0, st>>>(\n                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, empty_seqs, out, qkv_gate + conv_dim, qg_stride,\n                    o_norm, xq, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);\n            } else if (park_args && !tid_fence) {",
        )
        rc, exe, _, err = compile_cpp(build_r3_dispatch_cpp(g11), self.workdir, "m_dyn_11")
        self.assertEqual(rc, 0, err)
        assert exe is not None
        p11 = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30,
                             env=dict(os.environ, **{ENV_FIXED: "1", ENV_FIXED_R8: "1"}))
        mix_rows = [
            parse_kv_line(ln) for ln in p11.stdout.splitlines()
            if ln.strip() and parse_kv_line(ln)["r"] == 8 and parse_kv_line(ln)["wp"] == 1 and parse_kv_line(ln)["hx"] == 1
        ]
        self.assertEqual(len(mix_rows), 1)
        self.assertEqual((mix_rows[0]["q8"], mix_rows[0]["ph"]), (1, 1),
                         "M_DYN_11 must emit forbidden (WRITE_Q8=1, WRITE_PH128=1) caught by R3")

        # 12. seams_qwen4.cpp drops arm_ph128 after state_only_rN on n=5..8 -> killed by R4
        s12 = replace_once(
            self.seams_src,
            "                        e->rec_n_, e->snap_bits_, cfg.output_sigmoid, use_ph128);\n                }\n                if (use_ph128) {\n                    ph128.arm(e->gated_, e->q8_, int(b.wo.n_in), n, e->st_);\n                }",
            "                        e->rec_n_, e->snap_bits_, cfg.output_sigmoid, use_ph128);\n                }",
        )
        rc, exe, _, err = compile_cpp(build_r4_seams_cpp(s12), self.workdir, "m_dyn_12", extra_flags=("-DPROVIDE_STRONG_R8=1",))
        self.assertEqual(rc, 0, err)
        assert exe is not None
        prc, kv, _ = run_r4_case(exe, n=7, env_overrides={})
        self.assertEqual(prc, 0)
        self.assertEqual((kv["wph"], kv["arm"]), (1, 0), "M_DYN_12 (missing arm_ph128) must diverge from expected arm=1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
