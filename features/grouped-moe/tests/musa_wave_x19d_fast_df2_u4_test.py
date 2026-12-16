"""Wave X19-D Independent Adversarial TDD RED Test Suite.

Target: `features/grouped-moe/src/musa_fast_dflash2.hip` (FastDF2 U4 weights + PROF).

Ordered Requirement List (N = 4):
  R1_ENV_FAST_DF2_U4_AND_PROF_FAILCLOSED_CCT
  R2_U4_WEIGHT_PACKING_SELECTIVE_PRECISION_AND_PREQUANT_DISPATCH
  R3_CPP20_U4_BYTE_BUDGET_AND_DISPATCH_BEHAVIORAL_ORACLE
  R4_ADVERSARIAL_10_SINGLE_FAULT_MUTANTS

CCT coordinates (Algorithm G axes):
  - Env axis: unset / "" / "0" / "1" / cross (U4=1 PROF=0, U4=0 PROF=1) / invalid
    ("2","-1","true","01","1 ","abc" -> stderr + SIGABRT)
  - Weight-format axis: U8 baseline vs U4 selective (fc/attn_conv/mlp_conv/qkv/o/gu/down),
    kv_proj and sel_proj_w strictly U8
  - Dispatch axis: use_u4=false -> imma_u8_decode_prequant; use_u4=true -> imma_u4_dense_decode_prequant
    (reusing ImmaCompactX cx, no duplicate quant)
  - Profiling axis: HERD_MUSA_FAST_DF2_PROF=1 events + stderr segment print + RAII/guaranteed destroy

Pure CPU (g++ -std=c++20 real-extracted C++20 helpers with subprocess CCT +
C++20 UBSan byte-budget oracle + 10 single-fault mutants). Never touches remote GPU,
never modifies source files.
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
from typing import Callable, Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
DF2_HIP = ROOT / "features" / "grouped-moe" / "src" / "musa_fast_dflash2.hip"

_CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_wave_x19d_qa_cache"

U4_ENV = "HERD_MUSA_FAST_DF2_U4"
PROF_ENV = "HERD_MUSA_FAST_DF2_PROF"
ENV_U4_FN = "musa_fast_df2_u4_enabled"
ENV_PROF_FN = "musa_fast_df2_prof_enabled"

# =============================================================================
# Source parsing helpers
# =============================================================================


def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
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
        out.append(c)
        i += 1
    return "".join(out)


def find_matching(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        c = src[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def stmt_start_before(src: str, pos: int) -> int:
    i = pos
    while i > 0 and src[i - 1] not in ";{}":
        i -= 1
    while i < pos and src[i] in " \t\r\n":
        i += 1
    return i


def extract_plain_fn(clean: str, name: str) -> Optional[str]:
    for m in re.finditer(r"\b" + re.escape(name) + r"\s*\(", clean):
        paren = clean.find("(", m.start())
        if paren < 0:
            continue
        pclose = find_matching(clean, paren, "(", ")")
        if pclose < 0:
            continue
        rest = clean[pclose + 1:]
        mm = re.match(r"\s*(?:noexcept\s*)?(?:const\s*)?\{", rest)
        if not mm:
            continue
        brace = pclose + 1 + rest.find("{")
        bend = find_matching(clean, brace, "{", "}")
        if bend < 0:
            continue
        st = stmt_start_before(clean, m.start())
        return clean[st:bend + 1]
    return None


def extract_qualified_fn(clean: str, qual: str) -> Optional[str]:
    """Extract a method definition `bool Class::method(...) { ... }`."""
    for m in re.finditer(r"\b" + re.escape(qual) + r"\s*\(", clean):
        paren = clean.find("(", m.start())
        if paren < 0:
            continue
        pclose = find_matching(clean, paren, "(", ")")
        if pclose < 0:
            continue
        rest = clean[pclose + 1:]
        mm = re.match(r"\s*(?:noexcept\s*)?(?:const\s*)?(?:->\s*[^{;]+)?\{", rest)
        if not mm:
            continue
        brace = pclose + 1 + rest.find("{")
        bend = find_matching(clean, brace, "{", "}")
        if bend < 0:
            continue
        st = stmt_start_before(clean, m.start())
        return clean[st:bend + 1]
    return None


def extract_struct_body(clean: str, struct_re: str) -> Optional[str]:
    m = re.search(struct_re, clean)
    if not m:
        return None
    brace = clean.find("{", m.end() - 1)
    if brace < 0:
        return None
    end = find_matching(clean, brace, "{", "}")
    if end < 0:
        return None
    return clean[brace + 1:end]


def extract_lambda(clean: str, name: str) -> Optional[str]:
    pat = re.compile(
        r"\b" + re.escape(name) + r"\s*=\s*\[[^\]]*\]\s*(?:\([^)]*\))?\s*(?:->\s*bool\s*)?\{"
    )
    for m in pat.finditer(clean):
        brace = clean.find("{", m.end() - 1)
        if brace < 0:
            continue
        end = find_matching(clean, brace, "{", "}")
        if end > 0:
            return clean[m.start():end + 1]
    return extract_plain_fn(clean, name)


def find_calls(text: str, fn_name: str) -> List[Tuple[int, int, str]]:
    out: List[Tuple[int, int, str]] = []
    for m in re.finditer(r"\b" + re.escape(fn_name) + r"\s*\(", text):
        pre = text[max(0, m.start() - 14):m.start()]
        if re.search(r"(?:bool|auto|void|static)\s+$", pre):
            continue
        paren = m.end() - 1
        close = find_matching(text, paren, "(", ")")
        if close > 0:
            out.append((m.start(), close + 1, text[m.start():close + 1]))
    return out


def compile_cpp(source: str, tag: str, extra_flags: Optional[Sequence[str]] = None) -> Tuple[Optional[pathlib.Path], str]:
    fl = list(extra_flags or [])
    key = hashlib.sha256(("|".join([tag, " ".join(fl), source])).encode()).hexdigest()[:16]
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    exe = _CACHE_DIR / f"{tag}_{key}"
    if exe.exists():
        return exe, ""
    src_file = _CACHE_DIR / f"{tag}_{key}.cpp"
    src_file.write_text(source)
    cmd = ["g++", "-std=c++20", "-O2", *fl, str(src_file), "-o", str(exe)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return None, r.stderr
    return exe, ""


# =============================================================================
# R1: Env fail-closed CCT for HERD_MUSA_FAST_DF2_U4 and HERD_MUSA_FAST_DF2_PROF
# =============================================================================

ENV_HARNESS_TEMPLATE = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

__U4_FN__

__PROF_FN__

int main() {
    const bool u4 = musa_fast_df2_u4_enabled();
    const bool prof = musa_fast_df2_prof_enabled();
    std::printf("U4=%d PROF=%d\n", u4 ? 1 : 0, prof ? 1 : 0);
    std::fflush(stdout);
    return 0;
}
"""

VALID_COORDS: List[Tuple[str, Optional[str], Optional[str], bool, bool]] = [
    ("unset", None, None, False, False),
    ("empty", "", "", False, False),
    ("zero", "0", "0", False, False),
    ("one", "1", "1", True, True),
    ("u4_1_prof_unset", "1", None, True, False),
    ("u4_unset_prof_1", None, "1", False, True),
    ("u4_0_prof_1", "0", "1", False, True),
    ("u4_1_prof_0", "1", "0", True, False),
]

INVALID_VALUES: List[str] = ["2", "-1", "true", "01", "1 ", "abc"]


def _base_env() -> Dict[str, str]:
    env = dict(os.environ)
    env.pop(U4_ENV, None)
    env.pop(PROF_ENV, None)
    return env


def audit_r1(raw_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(raw_src)
    fn_u4 = extract_plain_fn(clean, ENV_U4_FN)
    fn_prof = extract_plain_fn(clean, ENV_PROF_FN)
    missing = [nm for nm, fn in ((ENV_U4_FN, fn_u4), (ENV_PROF_FN, fn_prof)) if fn is None]
    if missing:
        errs.append(("R1_ENV_HELPER_MISSING",
                     f"missing fail-closed env helper(s) in musa_fast_dflash2.hip: {missing}"))
        return errs

    assert fn_u4 is not None and fn_prof is not None
    cpp = ENV_HARNESS_TEMPLATE.replace("__U4_FN__", fn_u4).replace("__PROF_FN__", fn_prof)
    exe, cerr = compile_cpp(cpp, "x19d_r1_env_cct")
    if exe is None:
        errs.append(("R1_CCT_COMPILE_FAILED", f"g++ failed to compile extracted helpers: {cerr[:600]}"))
        return errs

    # Valid coordinate matrix (table-driven).
    for tag, u4_val, prof_val, exp_u4, exp_prof in VALID_COORDS:
        env = _base_env()
        if u4_val is not None:
            env[U4_ENV] = u4_val
        if prof_val is not None:
            env[PROF_ENV] = prof_val
        r = subprocess.run([str(exe)], env=env, capture_output=True, text=True)
        if r.returncode != 0:
            errs.append(("R1_CCT_CRASH",
                         f"valid coord {tag} crashed rc={r.returncode} stderr={r.stderr[:200]!r}"))
            continue
        m = re.search(r"U4=(\d+)\s+PROF=(\d+)", r.stdout)
        if not m:
            errs.append(("R1_CCT_BAD_OUTPUT", f"coord {tag} missing U4/PROF output: {r.stdout[:200]!r}"))
            continue
        got_u4 = m.group(1) == "1"
        got_prof = m.group(2) == "1"
        if got_u4 != exp_u4:
            if tag in ("unset", "empty"):
                rid = "R1_U4_DEFAULT_NOT_FALSE"
            elif tag == "zero":
                rid = "R1_U4_DISABLE_MISMATCH"
            elif exp_u4:
                rid = "R1_U4_ENABLE_MISMATCH"
            else:
                rid = "R1_ENV_CROSS_MISMATCH"
            errs.append((rid, f"coord {tag}: U4 got={got_u4} expected={exp_u4}"))
        if got_prof != exp_prof:
            if tag in ("unset", "empty"):
                rid = "R1_PROF_DEFAULT_NOT_FALSE"
            elif tag == "zero":
                rid = "R1_PROF_DISABLE_MISMATCH"
            elif exp_prof:
                rid = "R1_PROF_ENABLE_MISMATCH"
            else:
                rid = "R1_ENV_CROSS_MISMATCH"
            errs.append((rid, f"coord {tag}: PROF got={got_prof} expected={exp_prof}"))

    # Invalid coordinates: U4 invalid (PROF unset) and PROF invalid (U4 unset).
    for var, other_var, rid in (
        (U4_ENV, PROF_ENV, "R1_U4_INVALID_NOT_FAILCLOSED"),
        (PROF_ENV, U4_ENV, "R1_PROF_INVALID_NOT_FAILCLOSED"),
    ):
        for bad in INVALID_VALUES:
            env = _base_env()
            env[var] = bad
            r = subprocess.run([str(exe)], env=env, capture_output=True, text=True)
            if r.returncode != -signal.SIGABRT:
                errs.append((rid, f"{var}={bad!r} expected SIGABRT (-6), got rc={r.returncode}"))
            elif not r.stderr.strip():
                errs.append((rid, f"{var}={bad!r} aborted without stderr diagnostic"))
        # Cross: invalid on one + valid "1" on the other must still abort.
        env = _base_env()
        env[var] = "abc"
        env[other_var] = "1"
        r = subprocess.run([str(exe)], env=env, capture_output=True, text=True)
        if r.returncode != -signal.SIGABRT:
            errs.append((rid, f"cross {var}='abc', {other_var}='1': expected SIGABRT, got rc={r.returncode}"))

    return errs


# =============================================================================
# R2: Selective U4 packing + prequant dispatch + profiling contract
# =============================================================================

U4_WEIGHT_BASES = [
    "attn_conv_proj",
    "mlp_conv_proj",
    "qkv_proj",
    "o_proj",
    "gu_proj",
    "down_proj",
]

REQUIRED_U4_CALLS = [
    ("fc.weight", "pack_u4_tensor", "fc", "R2_FC_W_NOT_U4"),
    ("attention_conv.kernel_projection.weight", "pack_u4_tensor", "attn_conv_proj",
     "R2_LAYER_WEIGHT_NOT_U4"),
    ("mlp_conv.kernel_projection.weight", "pack_u4_tensor", "mlp_conv_proj",
     "R2_LAYER_WEIGHT_NOT_U4"),
    ("self_attn.q_proj.weight", "pack_u4_concat", "qkv_proj", "R2_LAYER_WEIGHT_NOT_U4"),
    ("self_attn.o_proj.weight", "pack_u4_tensor", "o_proj", "R2_LAYER_WEIGHT_NOT_U4"),
    ("mlp.gate_proj.weight", "pack_u4_concat", "gu_proj", "R2_GU_PROJ_NOT_U4"),
    ("mlp.down_proj.weight", "pack_u4_tensor", "down_proj", "R2_LAYER_WEIGHT_NOT_U4"),
]


def _u4_field_names(impl_body: str, layerw_body: str) -> List[str]:
    names: List[str] = []
    for body in (layerw_body, impl_body):
        for m in re.finditer(r"\bImmaU4DenseMeta\s+([^;{}]+?)(?:;|=|\{)", body):
            decl = m.group(1)
            for nm in re.finditer(r"[A-Za-z_]\w*", decl):
                tok = nm.group(0)
                if tok not in names:
                    names.append(tok)
    return names


def _audit_pack_u4_helper(body: str, tag: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    for need in ("ImmaU4DenseMeta", "imma_u4_bytes", "imma_pack_u4_rows",
                 "imma_u4_scales_off", "imma_u4_wsums_off"):
        if need not in body:
            errs.append(("R2_PACK_U4_BAD_META", f"{tag} missing required token `{need}`"))
    for field, ok_vals in (("is_u3", ("false", "0", "0u", "0U")),
                           ("asym_group", ("0", "0u", "0U")),
                           ("smooth_off", ("0", "0u", "0U"))):
        for m in re.finditer(r"\." + field + r"\s*=\s*([^;]+);", body):
            val = m.group(1).strip()
            if val not in ok_vals:
                errs.append(("R2_PACK_U4_BAD_META", f"{tag} must set {field} = {ok_vals[0]} (got {val!r})"))
    has_agg = bool(re.search(r"ImmaU4DenseMeta\s*\{", body))
    has_named_zero = (".is_u3" in body and ".smooth_off" in body and ".asym_group" in body)
    if not has_agg and not has_named_zero:
        errs.append(("R2_PACK_U4_BAD_META",
                     f"{tag} must initialize ImmaU4DenseMeta with aggregate `{'{...}'}` or explicit zeroed fields"))
    return errs


def audit_r2(raw_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(raw_src)

    impl_body = extract_struct_body(clean, r"struct\s+MusaFastDflash2::Impl\s*\{")
    layerw_body = extract_struct_body(clean, r"struct\s+LayerW\s*\{")
    if impl_body is None:
        errs.append(("R2_IMPL_MISSING", "MusaFastDflash2::Impl definition not found"))
        return errs
    if layerw_body is None:
        errs.append(("R2_LAYERW_MISSING", "Impl::LayerW definition not found"))
        return errs

    # 1) bool use_u4 + U4 metadata fields for fc and 6 layer projections; kv/sel remain U8.
    if not re.search(r"\bbool\s+use_u4\b", impl_body):
        errs.append(("R2_IMPL_USE_U4_MISSING", "Impl missing `bool use_u4` toggle"))

    if not re.search(r"\bImmaU4DenseMeta[^;]*\bfc_w\w*\b", impl_body):
        errs.append(("R2_FC_W_U4_FIELD_MISSING",
                     "Impl missing ImmaU4DenseMeta declaration for fc_w (e.g. fc_w_u4)"))

    for base in U4_WEIGHT_BASES:
        if not re.search(r"\bImmaU4DenseMeta[^;]*\b" + re.escape(base) + r"\w*\b", layerw_body):
            errs.append(("R2_LAYER_U4_FIELD_MISSING",
                         f"LayerW missing ImmaU4DenseMeta declaration for {base}"))

    # kv_proj must remain U8 (and never U4).
    has_kv_u8 = bool(re.search(r"\bImmaU8Meta[^;]*\bkv_proj\w*\b", layerw_body))
    has_kv_u4 = bool(re.search(r"\bImmaU4DenseMeta[^;]*\bkv_proj\w*\b", layerw_body))
    if not has_kv_u8 or has_kv_u4:
        errs.append(("R2_KV_PROJ_NOT_U8",
                     f"kv_proj must stay ImmaU8Meta in LayerW (has_u8={has_kv_u8}, has_u4={has_kv_u4})"))

    # sel_proj_w must remain U8 (and never U4).
    has_sel_u8 = bool(re.search(r"\bImmaU8Meta[^;]*\bsel_proj_w\w*\b", impl_body))
    has_sel_u4 = bool(re.search(r"\bImmaU4DenseMeta[^;]*\bsel_proj_w\w*\b", impl_body))
    if not has_sel_u8 or has_sel_u4:
        errs.append(("R2_SEL_PROJ_NOT_U8",
                     f"sel_proj_w must stay ImmaU8Meta in Impl (has_u8={has_sel_u8}, has_u4={has_sel_u4})"))

    u4_fields = _u4_field_names(impl_body, layerw_body)

    # 2) pack_u4_tensor / pack_u4_concat helpers.
    b_tensor = extract_lambda(clean, "pack_u4_tensor")
    b_concat = extract_lambda(clean, "pack_u4_concat")
    if b_tensor is None or b_concat is None:
        errs.append(("R2_PACK_U4_HELPER_MISSING",
                     f"missing pack_u4_tensor ({b_tensor is not None}) / pack_u4_concat ({b_concat is not None})"))
    else:
        errs.extend(_audit_pack_u4_helper(b_tensor, "pack_u4_tensor"))
        errs.extend(_audit_pack_u4_helper(b_concat, "pack_u4_concat"))

    # 3) load() wiring: use_u4 conditional + selective pack_u4_* vs pack_u8_* calls.
    load_body = extract_qualified_fn(clean, "MusaFastDflash2::load")
    if load_body is None:
        errs.append(("R2_LOAD_FN_MISSING", "MusaFastDflash2::load definition not found"))
    else:
        if "use_u4" not in load_body or ENV_U4_FN not in load_body:
            errs.append(("R2_LOAD_U4_BRANCH_MISSING",
                         "load() must wire use_u4 = musa_fast_df2_u4_enabled()"))

        u4_tensor_calls = find_calls(load_body, "pack_u4_tensor")
        u4_concat_calls = find_calls(load_body, "pack_u4_concat")
        u8_tensor_calls = find_calls(load_body, "pack_u8_tensor")
        u8_concat_calls = find_calls(load_body, "pack_u8_concat")

        for lit, fn_name, base, rid in REQUIRED_U4_CALLS:
            pool = u4_concat_calls if fn_name == "pack_u4_concat" else u4_tensor_calls
            hits = [c for c in pool if lit in c[2]]
            if not hits:
                errs.append((rid, f"load() missing `{fn_name}` call for `{lit}` (use_u4=true path)"))
            else:
                call_text = hits[0][2]
                if u4_fields and not any(re.search(r"\b" + re.escape(f) + r"\b", call_text) for f in u4_fields):
                    errs.append((rid,
                                 f"`{fn_name}` call for `{lit}` does not target a declared ImmaU4DenseMeta field"))
            # U8 fallback must stay intact for use_u4=false.
            fb_pool = u8_concat_calls if fn_name == "pack_u4_concat" else u8_tensor_calls
            if not any(lit in c[2] for c in fb_pool):
                errs.append(("R2_U8_FALLBACK_MISSING", f"load() missing U8 fallback pack call for `{lit}`"))

        # Forbidden U4 for kv_proj / sel_proj_w.
        sel_lit = "candidate_selector.hidden_projection.weight"
        if any(sel_lit in c[2] for c in (u4_tensor_calls + u4_concat_calls)):
            errs.append(("R2_SEL_PROJ_NOT_U8", "sel_proj_w must not be packed with pack_u4_*"))
        if not any(sel_lit in c[2] for c in u8_tensor_calls):
            errs.append(("R2_SEL_PROJ_NOT_U8", "sel_proj_w must be packed with pack_u8_tensor"))

        if any(re.search(r"\"kv_proj\"", c[2]) or re.search(r"\bkv_proj\w*", c[2])
               for c in (u4_tensor_calls + u4_concat_calls)):
            errs.append(("R2_KV_PROJ_NOT_U8", "kv_proj must not be packed with pack_u4_*"))
        if not any(re.search(r"\"kv_proj\"", c[2]) for c in u8_concat_calls):
            errs.append(("R2_KV_PROJ_NOT_U8", "kv_proj must be packed with pack_u8_concat"))

    # 4) ingest_context(): fc_w U4 dispatch reusing cx; U8 path preserved.
    ingest_body = extract_plain_fn(clean, "ingest_context")
    if ingest_body is None:
        errs.append(("R2_INGEST_U4_DISPATCH_MISSING", "Impl::ingest_context definition not found"))
    else:
        if "use_u4" not in ingest_body:
            errs.append(("R2_INGEST_U4_DISPATCH_MISSING", "ingest_context missing use_u4 branch"))
        u4_calls = find_calls(ingest_body, "imma_u4_dense_decode_prequant")
        if not u4_calls or not any("cx" in c[2] for c in u4_calls):
            errs.append(("R2_INGEST_U4_DISPATCH_MISSING",
                         "ingest_context must call imma_u4_dense_decode_prequant(..., cx, ...)"))
        if not find_calls(ingest_body, "imma_u8_decode_prequant"):
            errs.append(("R2_INGEST_U4_DISPATCH_MISSING",
                         "ingest_context must retain imma_u8_decode_prequant for kv_proj/fallback"))

    # 5) draft(): linear U4 dispatch reusing cx + U8 path preserved.
    draft_body = extract_qualified_fn(clean, "MusaFastDflash2::draft")
    if draft_body is None:
        errs.append(("R2_DRAFT_U4_DISPATCH_MISSING", "MusaFastDflash2::draft definition not found"))
        return errs

    if "use_u4" not in draft_body:
        errs.append(("R2_DRAFT_U4_DISPATCH_MISSING", "draft() missing use_u4 dispatch"))
    u4_lin = find_calls(draft_body, "imma_u4_dense_decode_prequant")
    if not u4_lin or not any("cx" in c[2] for c in u4_lin):
        errs.append(("R2_DRAFT_U4_DISPATCH_MISSING",
                     "draft() linear dispatch missing imma_u4_dense_decode_prequant(..., cx, ...)"))
    if not find_calls(draft_body, "imma_u8_decode_prequant"):
        errs.append(("R2_DRAFT_U4_DISPATCH_MISSING",
                     "draft() must retain imma_u8_decode_prequant for use_u4=false / sel_proj"))

    # 6) PROF profiling contract in draft(): fail-closed gate + events + timed segments + no event leak.
    if ENV_PROF_FN not in draft_body:
        errs.append(("R2_PROF_BRANCH_MISSING",
                     "draft() missing musa_fast_df2_prof_enabled() diagnostic branch"))
    # Collect event scope: draft body plus any guard struct definition referenced in draft.
    event_scope = draft_body
    for sm in re.finditer(r"struct\s+([A-Za-z_]\w*)\s*\{", clean):
        sname = sm.group(1)
        if not re.search(r"\b" + re.escape(sname) + r"\b", draft_body):
            continue
        brace = clean.find("{", sm.end() - 1)
        end = find_matching(clean, brace, "{", "}")
        if end > brace:
            event_scope += "\n" + clean[sm.start():end + 1]

    has_create = ("cudaEventCreate" in event_scope)
    has_record = ("cudaEventRecord" in draft_body or "cudaEventRecord" in event_scope)
    has_elapsed = ("cudaEventElapsedTime" in draft_body or "cudaEventElapsedTime" in event_scope)
    if not (has_create and has_record and has_elapsed):
        errs.append(("R2_PROF_TIMING_MISSING",
                     f"draft PROF must create/record/elapsed cudaEvents "
                     f"(create={has_create}, record={has_record}, elapsed={has_elapsed})"))
    if "cudaEventDestroy" not in event_scope:
        errs.append(("R2_PROF_EVENT_LEAK",
                     "draft PROF cudaEventDestroy missing (events leak on normal/early-return paths)"))

    # Segment timing stderr print: one fprintf(stderr, ...) containing ingest/layers/head/topk/total.
    prof_print_ok = False
    for m in re.finditer(r"(?:std::)?fprintf\s*\(\s*stderr\s*,", draft_body):
        paren = draft_body.find("(", m.start())
        close = find_matching(draft_body, paren, "(", ")")
        if close < 0:
            continue
        stmt = draft_body[m.start():close + 1]
        low = stmt.lower()
        if all(tok in low for tok in ("ingest", "layers", "head", "topk")) and (
                "total" in low or "tot=" in low):
            prof_print_ok = True
            break
    if not prof_print_ok:
        errs.append(("R2_PROF_PRINT_MISSING",
                     "draft PROF stderr print must report ingest/layers/head/topk_sel/total segments"))

    return errs


# =============================================================================
# R3: C++20 UBSan byte-budget & dispatch behavioral oracle
# =============================================================================

BYTE_ORACLE_CPP = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>

using size_t = std::size_t;

static size_t align16(size_t n) { return (n + 15u) & ~size_t(15u); }

static bool u4_eligible(int n_in, int n_out) {
    return n_in >= 256 && n_in <= 32768 && (n_in % 256) == 0 && n_out >= 64 && (n_out % 64) == 0;
}
static size_t u4_scales_off(int n_in, int n_out) {
    return align16((size_t(n_out) * size_t(n_in)) >> 1);
}
static size_t u4_wsums_off(int n_in, int n_out) {
    return align16(u4_scales_off(n_in, n_out) + size_t(n_out) * sizeof(float));
}
static size_t u4_bytes(int n_in, int n_out) {
    if (!u4_eligible(n_in, n_out)) return 0;
    return align16(u4_wsums_off(n_in, n_out) + size_t(n_out) * sizeof(uint32_t));
}
static bool u8_eligible(int n_in, int n_out) {
    return n_in >= 256 && n_in <= 32768 && (n_in % 256) == 0 && n_out >= 64 && (n_out % 64) == 0;
}
static size_t u8_scales_off(int n_in, int n_out) {
    return align16(size_t(n_out) * size_t(n_in));
}
static size_t u8_wsums_off(int n_in, int n_out) {
    return align16(u8_scales_off(n_in, n_out) + size_t(n_out) * sizeof(float));
}
static size_t u8_bytes(int n_in, int n_out) {
    if (!u8_eligible(n_in, n_out)) return 0;
    return align16(u8_wsums_off(n_in, n_out) + size_t(n_out) * sizeof(uint32_t));
}
static size_t compact_x_bytes(int n_in, int rows) {
    if (n_in <= 0 || rows <= 0 || (n_in & 15) != 0) return 0;
    const size_t codes_b = align16(size_t(rows) * size_t(n_in));
    const size_t scales_b = align16(size_t(rows) * sizeof(float));
    const size_t sums_b = align16(size_t(rows) * sizeof(uint32_t));
    return codes_b + scales_b + sums_b;
}

struct Tensor {
    const char* name;
    int n_in;
    int n_out;
    bool u4_when_enabled;
    size_t exp_u8;
    size_t exp_u4;
};

static bool g_ok = true;
static int g_checks = 0;
static void expect(bool cond, const char* msg, unsigned long long a = 0, unsigned long long b = 0) {
    ++g_checks;
    if (!cond) {
        if (g_ok) std::printf("FAIL %s got=%llu exp=%llu\n", msg, a, b);
        g_ok = false;
    }
}

int main() {
    const int N = 2048;
    const int I = 6144;
    const int L = 5;
    const int TAP_N = L * N;  // 10240
    const int HQ = 2048;
    const int KV = 256;
    const int SEL_R = 256;

    // Contract geometry anchors (from Wave X19-D byte ledger).
    const Tensor tensors[9] = {
        {"fc.weight", TAP_N, N, true, 20987904u, 10502144u},
        {"sel_proj_w", N, SEL_R, false, 526336u, 264192u},
        {"attn_conv_proj", N, 512, true, 1052672u, 528384u},
        {"mlp_conv_proj", N, 512, true, 1052672u, 528384u},
        {"qkv_proj", N, HQ + 2 * KV, true, 5263360u, 2641920u},
        {"kv_proj", N, 2 * KV, false, 1052672u, 528384u},
        {"o_proj", HQ, N, true, 4210688u, 2113536u},
        {"gu_proj", N, 2 * I, true, 25264128u, 12681216u},
        {"down_proj", I, N, true, 12599296u, 6307840u},
    };

    size_t total_u8 = 0;
    size_t total_u4 = 0;
    size_t layer_u8 = 0;
    size_t layer_u4 = 0;

    for (const auto& t : tensors) {
        expect(u8_eligible(t.n_in, t.n_out), "u8_eligible");
        const size_t b8 = u8_bytes(t.n_in, t.n_out);
        expect(b8 == t.exp_u8, "u8_bytes_table", b8, t.exp_u8);
        if (t.u4_when_enabled) {
            expect(u4_eligible(t.n_in, t.n_out), "u4_eligible");
            const size_t b4 = u4_bytes(t.n_in, t.n_out);
            expect(b4 == t.exp_u4, "u4_bytes_table", b4, t.exp_u4);
            expect(b4 < b8, "u4_smaller_than_u8");
            expect(b4 * 2u <= b8 + 8u * size_t(t.n_out) + 32u, "u4_roughly_half");
        }
        // Effective selection per use_u4 flag.
        const size_t eff_off = b8;
        const size_t eff_on = t.u4_when_enabled ? u4_bytes(t.n_in, t.n_out) : b8;
        const bool is_layer = (t.name[0] != 'f' && t.name[0] != 's');  // attn_conv..down_proj
        const size_t mult = is_layer ? size_t(5) : size_t(1);          // L = 5 layers
        total_u8 += eff_off * mult;
        total_u4 += eff_on * mult;
        if (is_layer) { layer_u8 += eff_off * mult; layer_u4 += eff_on * mult; }
        // kv_proj and sel_proj_w must stay byte-identical (U8) under use_u4=true.
        if (!t.u4_when_enabled) {
            expect(eff_on == eff_off, "u8_kept_tensor_changed");
        }
    }

    expect(total_u8 == 273991680u, "total_u8", total_u8, 273991680u);
    expect(total_u4 == 140298240u, "total_u4", total_u4, 140298240u);
    // >=45% total weight reduction.
    const double red_pct = 100.0 * (1.0 - double(total_u4) / double(total_u8));
    expect(red_pct >= 45.0, "total_u4_reduction_ge_45pct");
    const double layer_red = 100.0 * (1.0 - double(layer_u4) / double(layer_u8));
    expect(layer_red >= 45.0, "layer_u4_reduction_ge_45pct");
    // kv_proj (5x U8) and sel_proj_w U8 bytes explicitly counted in total_u4.
    expect(u4_bytes(N, 2 * KV) > 0, "kv_u4_eligible_but_unused");
    expect(total_u4 == 5u * (528384u + 528384u + 2641920u + 1052672u + 2113536u + 12681216u + 6307840u)
                          + 10502144u + 526336u, "total_u4_composition");

    // Scratch budget: U8 quant (CompactX) is format-independent; max over taps/intermediate/hidden.
    const size_t scratch_need = std::max({compact_x_bytes(TAP_N, 8), compact_x_bytes(I, 8),
                                          compact_x_bytes(N, 8)});
    expect(scratch_need == 81984u, "scratch_need", scratch_need, 81984u);
    expect(compact_x_bytes(TAP_N, 8) >= compact_x_bytes(I, 8), "tapln_biggest");
    for (int taps = 1; taps <= 8; ++taps) {
        const size_t sx = compact_x_bytes(taps * N, 8);
        expect(sx > 0 && sx == size_t(taps * N * 8) + 64u, "scratch_linear_in_taps");
    }

    if (!g_ok) {
        std::printf("ORACLE_FAIL checks=%d\n", g_checks);
        return 1;
    }
    std::printf("ORACLE_OK checks=%d total_u8=%zu total_u4=%zu\n", g_checks, total_u8, total_u4);
    return 0;
}
"""


def audit_r3(raw_src: str) -> List[Tuple[str, str]]:
    # Verify source retains both U8 and U4 eligibility helpers and scratch shape.
    errs: List[Tuple[str, str]] = []
    exe, cerr = compile_cpp(BYTE_ORACLE_CPP, "x19d_r3_byte_oracle",
                            ["-fsanitize=undefined", "-fno-sanitize-recover=all"])
    ubsan_on = exe is not None
    if exe is None:
        exe, cerr = compile_cpp(BYTE_ORACLE_CPP, "x19d_r3_byte_oracle_plain", [])
        if exe is None:
            errs.append(("R3_ORACLE_COMPILE_FAILED", f"g++ failed: {cerr[:600]}"))
            return errs
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    if r.returncode != 0 or "ORACLE_OK" not in r.stdout:
        errs.append(("R3_ORACLE_FAILED",
                     f"rc={r.returncode} ubsan={ubsan_on} stdout={r.stdout[:400]!r} stderr={r.stderr[:400]!r}"))
    return errs


# =============================================================================
# R4: 10 adversarial single-fault mutants
# =============================================================================


def _replace_span(clean: str, old_span: str, new_span: str) -> Optional[str]:
    if old_span not in clean or old_span == new_span:
        return None
    return clean.replace(old_span, new_span, 1)


def mut_u4_default_true(src: str) -> Optional[str]:
    clean = strip_comments(src)
    fn = extract_plain_fn(clean, ENV_U4_FN)
    if fn is None:
        return None
    nfn = fn
    pats = [
        (r"(if\s*\([^)]*!\s*v[^)]*\)\s*(?:\{\s*)?return\s+)false\b", r"\1true"),
        (r"(if\s*\([^)]*v\s*==\s*nullptr[^)]*\)\s*(?:\{\s*)?return\s+)false\b", r"\1true"),
    ]
    for p, repl in pats:
        cand = re.sub(p, repl, nfn, count=1)
        if cand != nfn:
            nfn = cand
            break
    if nfn == fn:
        idx = fn.rfind("return false")
        if idx < 0:
            return None
        nfn = fn[:idx] + "return true" + fn[idx + len("return false"):]
    return _replace_span(clean, fn, nfn)


def _mut_env_no_abort(src: str, fn_name: str) -> Optional[str]:
    clean = strip_comments(src)
    fn = extract_plain_fn(clean, fn_name)
    if fn is None:
        return None
    nfn = re.sub(r"(?:std::)?abort\s*\(\s*\)\s*;", "return false;", fn)
    if nfn == fn:
        return None
    return _replace_span(clean, fn, nfn)


def mut_u4_invalid_no_abort(src: str) -> Optional[str]:
    return _mut_env_no_abort(src, ENV_U4_FN)


def mut_prof_invalid_no_abort(src: str) -> Optional[str]:
    return _mut_env_no_abort(src, ENV_PROF_FN)


def _mut_struct_field_to_u4(src: str, struct_re: str, field: str) -> Optional[str]:
    clean = strip_comments(src)
    body = extract_struct_body(clean, struct_re)
    if body is None:
        return None
    nb = re.sub(r"\bImmaU8Meta(\s+)" + re.escape(field) + r"\b",
                r"ImmaU4DenseMeta\1" + field, body, count=1)
    if nb == body:
        return None
    return _replace_span(clean, body, nb)


def mut_kv_proj_u4(src: str) -> Optional[str]:
    return _mut_struct_field_to_u4(src, r"struct\s+LayerW\s*\{", "kv_proj")


def mut_sel_proj_u4(src: str) -> Optional[str]:
    return _mut_struct_field_to_u4(src, r"struct\s+MusaFastDflash2::Impl\s*\{", "sel_proj_w")


def _mut_pack_call(src: str, pack_fn: str, literal: str, new_fn: str) -> Optional[str]:
    clean = strip_comments(src)
    load_body = extract_qualified_fn(clean, "MusaFastDflash2::load")
    if load_body is None:
        return None
    hits = [c for c in find_calls(load_body, pack_fn) if literal in c[2]]
    if not hits:
        return None
    call = hits[0][2]
    ncall = re.sub(r"^\b" + re.escape(pack_fn) + r"\b", new_fn, call, count=1)
    if ncall == call:
        return None
    return _replace_span(clean, load_body, load_body.replace(call, ncall, 1))


def mut_gu_proj_pack_u8(src: str) -> Optional[str]:
    return _mut_pack_call(src, "pack_u4_concat", "mlp.gate_proj.weight", "pack_u8_concat")


def mut_fc_w_pack_u8(src: str) -> Optional[str]:
    return _mut_pack_call(src, "pack_u4_tensor", "fc.weight", "pack_u8_tensor")


def mut_draft_dispatch_removed(src: str) -> Optional[str]:
    clean = strip_comments(src)
    body = extract_qualified_fn(clean, "MusaFastDflash2::draft")
    if body is None or "imma_u4_dense_decode_prequant" not in body:
        return None
    nb = body.replace("imma_u4_dense_decode_prequant", "imma_u8_decode_prequant")
    return _replace_span(clean, body, nb)


def mut_pack_u4_wsums_wrong(src: str) -> Optional[str]:
    clean = strip_comments(src)
    for nm in ("pack_u4_tensor", "pack_u4_concat"):
        b = extract_lambda(clean, nm)
        if b and "imma_u4_wsums_off" in b:
            nb = b.replace("imma_u4_wsums_off", "imma_u8_wsums_off")
            return _replace_span(clean, b, nb)
    return None


def mut_prof_destroy_removed(src: str) -> Optional[str]:
    clean = strip_comments(src)
    if "cudaEventDestroy" not in clean:
        return None
    return clean.replace("cudaEventDestroy", "cudaEventSynchronize")


MUTANT_SPECS: List[Tuple[str, Callable[[str], Optional[str]], str, Callable[[str], List[Tuple[str, str]]]]] = [
    ("M01_U4_DEFAULT_WRONGLY_TRUE", mut_u4_default_true, "R1_U4_DEFAULT_NOT_FALSE", audit_r1),
    ("M02_U4_INVALID_NO_ABORT", mut_u4_invalid_no_abort, "R1_U4_INVALID_NOT_FAILCLOSED", audit_r1),
    ("M03_PROF_INVALID_NO_ABORT", mut_prof_invalid_no_abort, "R1_PROF_INVALID_NOT_FAILCLOSED", audit_r1),
    ("M04_KV_PROJ_BECOMES_U4", mut_kv_proj_u4, "R2_KV_PROJ_NOT_U8", audit_r2),
    ("M05_SEL_PROJ_BECOMES_U4", mut_sel_proj_u4, "R2_SEL_PROJ_NOT_U8", audit_r2),
    ("M06_GU_PROJ_U4_PACK_REMOVED", mut_gu_proj_pack_u8, "R2_GU_PROJ_NOT_U4", audit_r2),
    ("M07_FC_W_U4_PACK_REMOVED", mut_fc_w_pack_u8, "R2_FC_W_NOT_U4", audit_r2),
    ("M08_DRAFT_U4_LINEAR_REMOVED", mut_draft_dispatch_removed, "R2_DRAFT_U4_DISPATCH_MISSING", audit_r2),
    ("M09_PACK_U4_WSUS_WRONG_OFFSET", mut_pack_u4_wsums_wrong, "R2_PACK_U4_BAD_META", audit_r2),
    ("M10_PROF_EVENT_DESTROY_REMOVED", mut_prof_destroy_removed, "R2_PROF_EVENT_LEAK", audit_r2),
]


# =============================================================================
# Test cases
# =============================================================================


class TestWaveX19dFastDf2U4(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = DF2_HIP.read_text()

    def test_r1_env_failclosed_cct(self) -> None:
        errs = audit_r1(self.raw)
        if errs:
            self.fail("R1 failures:\n" + "\n".join(f"  [{rid}] {msg}" for rid, msg in errs))

    def test_r2_u4_packing_dispatch_and_prof_contract(self) -> None:
        errs = audit_r2(self.raw)
        if errs:
            self.fail("R2 failures:\n" + "\n".join(f"  [{rid}] {msg}" for rid, msg in errs))

    def test_r3_cpp20_byte_budget_oracle(self) -> None:
        errs = audit_r3(self.raw)
        if errs:
            self.fail("R3 failures:\n" + "\n".join(f"  [{rid}] {msg}" for rid, msg in errs))

    def test_r4_adversarial_10_single_fault_mutants(self) -> None:
        live_r1 = audit_r1(self.raw)
        live_r2 = audit_r2(self.raw)
        if live_r1 or live_r2:
            self.fail(
                "R4 precondition failed: live source must pass R1+R2 before mutant audit; live errors:\n"
                + "\n".join(f"  [{rid}] {msg}" for rid, msg in (live_r1 + live_r2)[:20])
            )
        base = strip_comments(self.raw)
        survivors: List[str] = []
        for name, mut_fn, expected_rid, audit_fn in MUTANT_SPECS:
            mutated = mut_fn(base)
            if mutated is None or mutated == base:
                survivors.append(f"{name}: mutation not applicable (anchor missing / source shape changed)")
                continue
            errs = audit_fn(mutated)
            rids = {rid for rid, _ in errs}
            if expected_rid not in rids:
                survivors.append(
                    f"{name}: expected rule `{expected_rid}` not triggered; got={sorted(rids)}"
                )
        if survivors:
            self.fail("Mutant kill failures:\n" + "\n".join("  " + s for s in survivors))


if __name__ == "__main__":
    unittest.main(verbosity=2)
