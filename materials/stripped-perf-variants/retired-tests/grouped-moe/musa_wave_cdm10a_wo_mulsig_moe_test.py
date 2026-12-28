#!/usr/bin/env python3
"""Adversarial CCT + live 256/512-lane ucontext CTA + MMU-trapped + single-fault mutant suite
for Wave CDM-10A-1/3B/4 (`features/grouped-moe/src/imma_u4_experts.hip`).

Ordered requirements (Algorithm G axes):
  R1_ENV_FAILCLOSED      : HERD_MUSA_WO_256CTA_INLINE & HERD_MUSA_MULSIG_256CTA_INLINE default ON ("1"),
                           "0" OFF, any other value SIGABRT naming the env var;
                           HERD_MUSA_MOE_DEDUP_INLINE_ROUTE retains default OFF compatibility.
  R1_HOST_DISPATCH       : imma_u4_dense_decode, imma_u4_dense_decode_mulsig, imma_launch_moe_dedup_rN<2>
                           constrained combinatorial dispatch matrix (boundaries, lm_head anti-hijack,
                           misalignment, smooth_off, xq, rows, SPLIT_PROJ=(r2_layout & 1u)).
  R2_SMEM_VGPR_STATIC    : imma_u4_c64_inline_quant_256cta_r2_kernel __launch_bounds__(256, 4),
                           sizeof(__shared__) <= 2112 B (+560 <= 3072 B ELF cliff), 0 atomics,
                           0 local stack arrays (2-pass streaming Strategy 1A);
                           gu_sk2_dedup static_assert(!SPLIT_PROJ || R == 2) and no hoisted `uint4 u`
                           live across `dp_u4_r2(g)` in !SPLIT_PROJ.
  R3_INLINE_256CTA_0ULP  : Live 256/512-lane ucontext CTA + byte-granularity TrackedSmem + MMU PROT_NONE
                           0-ULP witness vs fast_quant_compact_u8 / imma_quant_compact_mulsig_4096 +
                           imma_u4_c64_prequant_256cta_rN_kernel<2> across WITH_MULSIG in {false, true}.
  R3_MOE_INLINE_TOP8_0ULP: Live 256-lane ucontext CTA + TrackedSmem + MMU PROT_READ 0-ULP witness for
                           gu_sk2_dedup_rN_256_kernel<2, HAS_SHARED, true, SPLIT_PROJ> across all 4
                           (HAS_SHARED x SPLIT_PROJ) quadrants vs route_top8_batch + INLINE_TOP8=false.
  R4_SINGLE_FAULT_MUTANTS: 10 single-fault adversarial mutants deterministically killed.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest

SRC_U4 = pathlib.Path(__file__).resolve().parents[1] / "src" / "imma_u4_experts.hip"
HDR_U4 = pathlib.Path(__file__).resolve().parents[1] / "src" / "imma_u4_experts.hpp"
SRC_REPACK = pathlib.Path(__file__).resolve().parents[1] / "src" / "imma_repack.hip"

INLINE_256CTA_KERNEL = "imma_u4_c64_inline_quant_256cta_r2_kernel"
PREQ_256CTA_KERNEL = "imma_u4_c64_prequant_256cta_rN_kernel"
MULSIG_QUANT_KERNEL = "imma_quant_compact_mulsig_4096_kernel"
FAST_QUANT_KERNEL = "fast_quant_compact_u8_kernel"
MOE_GU_KERNEL = "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel"
MOE_ROUTE_KERNEL = "imma_u4_route_top8_batch_kernel"

ENV_WO = "HERD_MUSA_WO_256CTA_INLINE"
ENV_MULSIG = "HERD_MUSA_MULSIG_256CTA_INLINE"
ENV_MOE_INLINE = "HERD_MUSA_MOE_DEDUP_INLINE_ROUTE"
ENV_MOE_LAYOUT = "HERD_MUSA_MOE_R2_LAYOUT"

ORDERED_REQS = (
    "R1_ENV_FAILCLOSED",
    "R1_HOST_DISPATCH",
    "R2_SMEM_VGPR_STATIC",
    "R3_INLINE_256CTA_0ULP",
    "R3_MOE_INLINE_TOP8_0ULP",
    "R4_SINGLE_FAULT_MUTANTS",
)

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_cdm10a_wo_mulsig_moe_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)


# ============================================================================
# 1. Source extraction, signature introspection, and build helpers
# ============================================================================

def strip_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL)
    code = re.sub(r"//[^\n]*", "", code)
    return code


def extract_definition(text: str, name: str, include_template: bool = True) -> str:
    ret_tok = (
        r"(?:__device__|__global__|__forceinline__|__launch_bounds__\s*\([^)]*\)|"
        r"static|inline|constexpr|unsigned|const|bool|void|float|float4|size_t|"
        r"uint32_t|uint64_t|int32_t|int|struct)"
    )
    pat = re.compile(
        rf"(?m)^(?:template\s*<[^\n]+>\s*\n)?(?:{ret_tok}\s+)+\b{re.escape(name)}\b\s*\("
    )
    for m in pat.finditer(text):
        pos = m.end() - 1
        paren = 0
        brace_open = -1
        while pos < len(text):
            ch = text[pos]
            if ch == "(":
                paren += 1
            elif ch == ")":
                paren -= 1
            elif ch == "{" and paren == 0:
                brace_open = pos
                break
            elif ch == ";" and paren == 0:
                break
            pos += 1
        if brace_open < 0:
            continue
        depth = 1
        end_idx = brace_open + 1
        while end_idx < len(text) and depth > 0:
            if text[end_idx] == "{":
                depth += 1
            elif text[end_idx] == "}":
                depth -= 1
            end_idx += 1
        if depth != 0:
            raise AssertionError(f"Unclosed definition: {name}")
        raw = text[m.start():end_idx]
        if not include_template and raw.lstrip().startswith("template"):
            lines = raw.splitlines()
            while lines and lines[0].lstrip().startswith("template"):
                lines.pop(0)
            raw = "\n".join(lines)
        return raw
    raise AssertionError(f"Missing definition: {name}")


def extract_env_probe_snippet(text: str, env_name: str) -> tuple[str, str]:
    """Locate either a helper function or an inline static const bool lambda reading `env_name`.

    Returns (cpp_code_fragment, eval_expr_returning_bool).
    """
    needle = f'std::getenv("{env_name}")'
    idx = text.find(needle)
    if idx < 0:
        needle2 = f'getenv("{env_name}")'
        idx = text.find(needle2)
        if idx < 0:
            raise AssertionError(f"Missing getenv(\"{env_name}\") in {SRC_U4.name}")

    # Walk backwards to nearest enclosing `static const bool <var> = [` OR `static inline bool <fn>(`
    window_start = max(0, idx - 600)
    prefix = text[window_start:idx]

    # Case 1: standalone helper function `static inline bool foo() noexcept { ... }`
    fn_matches = list(re.finditer(r"(?m)^static\s+(?:inline\s+)?bool\s+(\w+)\s*\(\s*\)[^{]*\{", prefix))
    if fn_matches:
        fm = fn_matches[-1]
        abs_start = window_start + fm.start()
        brace_open = text.find("{", window_start + fm.start(), idx)
        depth = 1
        pos = brace_open + 1
        while pos < len(text) and depth > 0:
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
            pos += 1
        if pos > idx:
            return text[abs_start:pos], f"{fm.group(1)}()"

    # Case 2: inline `static const bool <var> = []() ... { ... }();`
    lam_matches = list(re.finditer(r"static\s+const\s+bool\s+(\w+)\s*=\s*\[[^\]]*\]\s*(?:\(\s*\))?[^{]*\{", prefix))
    if lam_matches:
        lm = lam_matches[-1]
        abs_start = window_start + lm.start()
        brace_open = text.find("{", abs_start, idx)
        depth = 1
        pos = brace_open + 1
        while pos < len(text) and depth > 0:
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
            pos += 1
        tail = text[pos:pos + 24]
        semi = tail.find(";")
        if semi < 0:
            raise AssertionError(f"Malformed static const bool lambda for {env_name}")
        return text[abs_start:pos + semi + 1], lm.group(1)

    raise AssertionError(f"Could not extract boolean parser enclosing getenv(\"{env_name}\")")


def extract_shared_decls(kernel_src: str) -> list[str]:
    clean = strip_comments(kernel_src)
    decls = []
    pos = 0
    for m in re.finditer(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+", clean):
        if m.start() < pos:
            continue
        i = m.end()
        brace = 0
        while i < len(clean):
            ch = clean[i]
            if ch == "{":
                brace += 1
            elif ch == "}":
                brace -= 1
            elif ch == ";" and brace == 0:
                decls.append(clean[m.start():i + 1].strip())
                pos = i + 1
                break
            i += 1
    return decls


def parse_kernel_params(kernel_src: str, name: str) -> list[tuple[str, str]]:
    """Return list of (type_str, param_name) for `name`."""
    clean = strip_comments(kernel_src)
    m = re.search(rf"\b{re.escape(name)}\s*\(", clean)
    if not m:
        raise AssertionError(f"Cannot locate parameter list of {name}")
    i = m.end()
    depth = 1
    while i < len(clean) and depth > 0:
        if clean[i] == "(":
            depth += 1
        elif clean[i] == ")":
            depth -= 1
        i += 1
    plist = clean[m.end():i - 1]
    parts = []
    cur = []
    ang = 0
    for ch in plist:
        if ch == "<":
            ang += 1
        elif ch == ">":
            ang -= 1
        if ch == "," and ang == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur and "".join(cur).strip():
        parts.append("".join(cur).strip())
    out = []
    for p in parts:
        p_no_def = p.split("=")[0].strip()
        p_no_rest = re.sub(r"\b__restrict__\b", "", p_no_def).strip()
        mm = re.match(r"^(.*?)(\b[A-Za-z_]\w*)$", p_no_rest)
        if not mm:
            raise AssertionError(f"Unparseable parameter '{p}' in {name}")
        out.append((re.sub(r"\s+", " ", mm.group(1).strip()), mm.group(2).strip()))
    return out


def bind_inline_256cta_call_args(params: list[tuple[str, str]]) -> str:
    """Adaptively map standard test variables onto whatever valid parameter order DevOps picked."""
    args = []
    const_float_ptrs = 0
    for ty, nm in params:
        low = nm.lower()
        tcompact = ty.replace(" ", "")
        if "uint4*" in tcompact:
            args.append("w_u4")
        elif "constuint32_t*" in tcompact:
            args.append("w_sums")
        elif "constfloat*" in tcompact:
            if "scale" in low or low in ("w_sc", "ws", "wsc"):
                args.append("w_scales")
            elif "qg" in low or "gate" in low:
                args.append("qg")
            elif any(k in low for k in ("att", "x", "in", "src")):
                args.append("x_or_att")
            else:
                # Fallback by position among const float* (w_scales, x_or_att, qg)
                args.append(["w_scales", "x_or_att", "qg"][min(const_float_ptrs, 2)])
            const_float_ptrs += 1
        elif "float*" in tcompact:
            args.append("y")
        elif tcompact == "float":
            args.append("out_scale")
        elif tcompact in ("int", "int32_t"):
            if "in" in low:
                args.append("n_in")
            elif "out" in low:
                args.append("logical_n_out")
            elif "row" in low or low == "n":
                args.append("rows")
            else:
                raise AssertionError(f"Ambiguous int parameter '{ty} {nm}' in {INLINE_256CTA_KERNEL}")
        else:
            raise AssertionError(f"Unexpected parameter '{ty} {nm}' in {INLINE_256CTA_KERNEL}")
    return ", ".join(args)


def mutate_once(text: str, pattern: str, repl: str, desc: str) -> str:
    out, cnt = re.subn(pattern, repl, text, count=1, flags=re.MULTILINE | re.DOTALL)
    if cnt != 1:
        raise AssertionError(f"Mutant anchor '{desc}' matched {cnt} times (expected 1)")
    return out


def compile_cached_cpp(cpp_src: str, tag: str) -> pathlib.Path:
    digest = hashlib.sha256(cpp_src.encode("utf-8")).hexdigest()[:16]
    exe = BUILD_CACHE / f"{tag}_{digest}"
    if exe.exists():
        return exe
    cpp_path = BUILD_CACHE / f"{tag}_{digest}.cpp"
    tmp_exe = BUILD_CACHE / f".tmp_{tag}_{digest}_{os.getpid()}"
    cpp_path.write_text(cpp_src, encoding="utf-8")
    res = subprocess.run(
        [
            "g++",
            "-O2",
            "-std=c++17",
            "-fno-strict-aliasing",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
            "-Wno-unused-function",
            "-Wno-unused-variable",
            "-Wno-missing-field-initializers",
            "-Werror=return-type",
            str(cpp_path),
            "-o",
            str(tmp_exe),
        ],
        text=True,
        capture_output=True,
    )
    if res.returncode != 0:
        raise AssertionError(f"g++ compile failed for {tag} ({cpp_path}):\n{res.stderr}")
    tmp_exe.replace(exe)
    return exe


# ============================================================================
# 2. Generic host-launch rewriter & tracked shared-memory instrumentor
# ============================================================================

def rewrite_host_launches(fn_src: str) -> str:
    """Rewrite CUDA `kernel<...>(...) <<<grid, blk, ...>>>(...)` calls into mock recorder calls."""
    out = []
    i = 0
    pat = re.compile(r"\b(imma_[A-Za-z0-9_]+)(?:\s*<([^>]+)>)?\s*<<<")
    while i < len(fn_src):
        m = pat.search(fn_src, i)
        if not m:
            out.append(fn_src[i:])
            break
        out.append(fn_src[i:m.start()])
        kname = m.group(1)
        targs = (m.group(2) or "").strip()
        j = m.end()
        paren = 0
        chev = -1
        while j < len(fn_src) - 2:
            c = fn_src[j]
            if c == "(":
                paren += 1
            elif c == ")":
                paren -= 1
            elif paren == 0 and fn_src[j:j + 3] == ">>>":
                chev = j
                break
            j += 1
        if chev < 0:
            raise AssertionError(f"Unclosed <<< for {kname}")
        cfg = fn_src[m.end():chev]
        parts = []
        cur = []
        dp = 0
        for c in cfg:
            if c == "(":
                dp += 1
            elif c == ")":
                dp -= 1
            if c == "," and dp == 0:
                parts.append("".join(cur).strip())
                cur = []
            else:
                cur.append(c)
        if cur:
            parts.append("".join(cur).strip())
        grid_expr = parts[0]
        blk_expr = parts[1]
        rest = fn_src[chev + 3:].lstrip()
        ws = len(fn_src[chev + 3:]) - len(rest)
        if fn_src[chev + 3 + ws] != "(":
            raise AssertionError(f"Expected '(' after >>> for {kname}")
        # Evaluate template arguments at C++ compile/runtime via fmt_targs(...) so constexpr vars like `sp`/`R` resolve accurately!
        targs_expr = f"fmt_targs({targs})" if targs else 'std::string("")'
        out.append(f'record_kernel_launch("{kname}", {targs_expr}, to_dim3({grid_expr}), unsigned({blk_expr}))(')
        i = chev + 3 + ws + 1
    return "".join(out)


def instrument_shared_arrays_in_kernel(
    kernel_src: str, arena_prefix: str, named_types: str = ""
) -> tuple[str, list[str]]:
    """Instrument every `__shared__` block inside `kernel_src` into byte-tracked TrackedArena proxies.

    Supports arbitrary names for `union { ... } var;`, `struct { ... } var;`,
    named aggregates `TYPE var;` / `TYPE var[N];` / `TYPE var[N][M];` (TYPE must have a
    verbatim union/struct definition in `named_types`; unknown named types stay
    fail-closed red, never silently skipped), and 1D/2D `T var[N];`
    so we never overfit DevOps's private identifier choices.
    Returns (rewritten_src, list_of_arena_names_created).
    """
    s = strip_comments(kernel_src)
    s = re.sub(r"(?m)^\s*#pragma\s+unroll[^\n]*\n", "", s)
    # Remove asm volatile fences that carry MUSA register constraints "+R" not valid on x86_64
    s = re.sub(r'asm\s+volatile\s*\([^;]*\)\s*;', "/* asm barrier elided on host */", s)
    # Remove static_assert on sizeof(__shared__) since TrackedProxy size differs from raw bytes
    # (R2 compiles the raw __shared__ declarations separately with g++ to verify exact raw byte size!)
    s = re.sub(r'static_assert\s*\(\s*sizeof\s*\([^;]+\);', "/* sizeof assert checked in R2 */", s)

    arena_names: list[str] = []
    out = []
    pos = 0
    idx_counter = 0

    for m in re.finditer(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+", s):
        if m.start() < pos:
            continue
        out.append(s[pos:m.start()])
        i = m.end()
        brace = 0
        while i < len(s):
            ch = s[i]
            if ch == "{":
                brace += 1
            elif ch == "}":
                brace -= 1
            elif ch == ";" and brace == 0:
                break
            i += 1
        decl_body = s[m.end():i].strip()
        pos = i + 1
        aname = f"{arena_prefix}_{idx_counter}"
        idx_counter += 1
        arena_names.append(aname)

        # Case A: union { ... } varname
        um = re.match(r"^union\s*\{(.*)\}\s*(\w+)$", decl_body, flags=re.DOTALL)
        if um:
            body_inner = um.group(1).strip()
            vname = um.group(2).strip()
            proxy_code = _build_tracked_union_proxy(body_inner, vname, aname)
            out.append(proxy_code)
            continue

        # Case A2: named aggregate `TYPE var;` / `TYPE var[N];` / `TYPE var[N][M];`
        # (e.g. `__shared__ U4Red256Smem s_red;` with `union U4Red256Smem {...}` in named_types).
        # Only taken when TYPE has a verbatim union/struct definition in named_types; otherwise
        # falls through to the plain-array cases / fail-closed raise below.
        nm_named = re.match(r"^([A-Za-z_]\w*)\s+(\w+)\s*(\[[^\]]*\](?:\s*\[[^\]]*\])?)?$", decl_body)
        if (
            nm_named
            and nm_named.group(1) not in ("union", "struct")
            and named_types
            and re.search(rf"(?m)^\s*(?:union|struct)\s+{re.escape(nm_named.group(1))}\s*\{{", named_types)
        ):
            _dims = (nm_named.group(3) or "").strip()
            if _dims and not re.fullmatch(r"\[\s*\w+\s*\](?:\s*\[\s*\w+\s*\])?", _dims):
                raise AssertionError(
                    f"Unsupported dimension shape for named __shared__ {decl_body!r} in {arena_prefix}"
                )
            out.append(_build_tracked_named_aggregate(named_types, nm_named.group(1), nm_named.group(2), aname, _dims))
            continue

        # Case B: simple 2D array `T name[A][B]`
        m2d = re.match(r"^((?:unsigned\s+|const\s+)?[A-Za-z_]\w*)\s+(\w+)\s*\[([^\]]+)\]\s*\[([^\]]+)\]$", decl_body)
        if m2d:
            ty, vname, d0, d1 = m2d.group(1).strip(), m2d.group(2), m2d.group(3).strip(), m2d.group(4).strip()
            out.append(f"TrackedArray2D<{ty}> {vname}(cta->get_arena(\"{aname}\"), 0u, size_t({d0}), size_t({d1}));")
            continue

        # Case C: simple 1D array `T name[N]`
        m1d = re.match(r"^((?:unsigned\s+|const\s+)?[A-Za-z_]\w*)\s+(\w+)\s*\[([^\]]+)\]$", decl_body)
        if m1d:
            ty, vname, d0 = m1d.group(1).strip(), m1d.group(2), m1d.group(3).strip()
            out.append(f"TrackedArray1D<{ty}> {vname}(cta->get_arena(\"{aname}\"), 0u, size_t({d0}));")
            continue

        raise AssertionError(f"Unsupported __shared__ declaration shape in {arena_prefix}: {decl_body!r}")

    out.append(s[pos:])
    rewritten = "".join(out)

    # Relax `const uint32_t*` / `float*` / `uint32_t*` local pointers pointing into TrackedArray to `auto`
    rewritten = re.sub(r"const\s+uint32_t\s*\*\s*const\s+(xp\w*)\s*=", r"auto \1 =", rewritten)
    rewritten = re.sub(r"const\s+uint32_t\s*\*\s+(xp\w*)\s*=", r"auto \1 =", rewritten)
    rewritten = re.sub(r"const\s+uint32_t\s*\*\s*xp\b", "auto xp", rewritten)
    # Named-aggregate reduction helpers read via `const float* p = red.f + ...` where `red.f`
    # is a TrackedArray1D whose `operator+` yields TrackedPtr<T>; relax these locals to `auto`
    # (member-access source only, never a plain global pointer).
    rewritten = re.sub(
        r"const\s+(?:float|uint32_t|unsigned\s+int|uint16_t)\s*\*\s*(p\w*)\s*=\s*(\w+)\.",
        r"auto \1 = \2.",
        rewritten,
    )
    # In MOE GU, `s_ti_u.selected` is read via `const volatile auto& sel = s_ti_u.selected;`
    rewritten = rewritten.replace("const volatile auto& sel = s_ti_u.selected;", "auto& sel = s_ti_u.selected;")
    return rewritten, arena_names


def _split_top_level_decls(inner: str) -> list[str]:
    decls = []
    cur = []
    brace = 0
    for ch in inner:
        if ch == "{":
            brace += 1
        elif ch == "}":
            brace -= 1
        cur.append(ch)
        if ch == ";" and brace == 0:
            s = "".join(cur).strip()
            if s:
                decls.append(s)
            cur = []
    return decls


def _build_tracked_struct_members(
    struct_inner: str, arena_expr: str, base_off_expr: str = "size_t(0)"
) -> tuple[str, str]:
    """Build C++ fields + constructor init for a tracked struct overlaying `arena_expr` at sequential offsets."""
    decls = _split_top_level_decls(struct_inner)
    fields = []
    inits = []
    off_expr = "size_t(0)"
    for d in decls:
        d_s = d.rstrip(";").strip()
        m2d = re.match(r"^((?:unsigned\s+|const\s+)?[A-Za-z_]\w*)\s+(\w+)\s*\[([^\]]+)\]\s*\[([^\]]+)\]$", d_s)
        m1d = re.match(r"^((?:unsigned\s+|const\s+)?[A-Za-z_]\w*)\s+(\w+)\s*\[([^\]]+)\]$", d_s)
        if m2d:
            ty, nm, d0, d1 = m2d.group(1).strip(), m2d.group(2), m2d.group(3).strip(), m2d.group(4).strip()
            fields.append(f"TrackedArray2D<{ty}> {nm};")
            inits.append(f"{nm}(a, {off_expr}, size_t({d0}), size_t({d1}))")
            off_expr = f"(({off_expr}) + size_t({d0}) * size_t({d1}) * sizeof({ty}))"
        elif m1d:
            ty, nm, d0 = m1d.group(1).strip(), m1d.group(2), m1d.group(3).strip()
            fields.append(f"TrackedArray1D<{ty}> {nm};")
            inits.append(f"{nm}(a, {off_expr}, size_t({d0}))")
            off_expr = f"(({off_expr}) + size_t({d0}) * sizeof({ty}))"
        else:
            # Scalar or pointer member (e.g. `const float* wg_sc;` or `int count;`)
            mm = re.match(r"^(.*?)(\b[A-Za-z_]\w*)$", d_s)
            if not mm:
                raise AssertionError(f"Unsupported struct field inside __shared__ union: {d_s!r}")
            ty = re.sub(r"\s+", " ", mm.group(1).strip())
            nm = mm.group(2).strip()
            # Align offset to alignof(ty)
            aligned_off = f"((({off_expr}) + alignof({ty}) - 1u) & ~(alignof({ty}) - 1u))"
            fields.append(f"TrackedScalar<{ty}> {nm};")
            inits.append(f"{nm}(a, {aligned_off})")
            off_expr = f"({aligned_off} + sizeof({ty}))"
    return "\n        ".join(fields), ", ".join(inits)


def _build_tracked_union_proxy(union_inner: str, vname: str, aname: str) -> str:
    """Emit a local C++ struct whose members alias the SAME ByteTrackedArena at byte offset 0."""
    decls = _split_top_level_decls(union_inner)
    member_defs = []
    member_inits = []
    nested_types = []
    idx = 0
    for d in decls:
        d_s = d.rstrip(";").strip()
        sm = re.match(r"^struct\s*\{(.*)\}\s*(\w+)$", d_s, flags=re.DOTALL)
        if sm:
            st_inner, st_name = sm.group(1).strip(), sm.group(2).strip()
            f_defs, f_inits = _build_tracked_struct_members(st_inner, "a")
            tname = f"Sub_{aname}_{idx}"
            idx += 1
            # Also generate braced assignment operator = { ... } for aggregate assignment like `s_ti_u.selected = {...};`
            raw_fields = _split_top_level_decls(st_inner)
            assign_params = []
            assign_stmts = []
            for rf in raw_fields:
                rf_s = rf.rstrip(";").strip()
                if "[" in rf_s:
                    assign_params = []
                    break
                mm = re.match(r"^(.*?)(\b[A-Za-z_]\w*)$", rf_s)
                if not mm:
                    assign_params = []
                    break
                ty = re.sub(r"\s+", " ", mm.group(1).strip())
                nm = mm.group(2).strip()
                assign_params.append((ty, nm))
                assign_stmts.append(f"this->{nm} = v.{nm};")
            agg_helper = ""
            if assign_params:
                raw_struct_fields = " ".join(f"{ty} {nm};" for ty, nm in assign_params)
                assign_body = " ".join(assign_stmts)
                agg_helper = (
                    f"struct RawVal {{ {raw_struct_fields} }};\n"
                    f"        {tname}& operator=(const RawVal& v) {{ {assign_body} return *this; }}"
                )
            nested_types.append(
                f"struct {tname} {{\n"
                f"        {f_defs}\n"
                f"        explicit {tname}(TrackedByteArena* a) : {f_inits} {{}}\n"
                f"        {agg_helper}\n"
                f"    }};"
            )
            member_defs.append(f"{tname} {st_name};")
            member_inits.append(f"{st_name}(a)")
            continue

        m2d = re.match(r"^((?:unsigned\s+|const\s+)?[A-Za-z_]\w*)\s+(\w+)\s*\[([^\]]+)\]\s*\[([^\]]+)\]$", d_s)
        m1d = re.match(r"^((?:unsigned\s+|const\s+)?[A-Za-z_]\w*)\s+(\w+)\s*\[([^\]]+)\]$", d_s)
        if m2d:
            ty, nm, d0, d1 = m2d.group(1).strip(), m2d.group(2), m2d.group(3).strip(), m2d.group(4).strip()
            member_defs.append(f"TrackedArray2D<{ty}> {nm};")
            member_inits.append(f"{nm}(a, 0u, size_t({d0}), size_t({d1}))")
        elif m1d:
            ty, nm, d0 = m1d.group(1).strip(), m1d.group(2), m1d.group(3).strip()
            member_defs.append(f"TrackedArray1D<{ty}> {nm};")
            member_inits.append(f"{nm}(a, 0u, size_t({d0}))")
        else:
            raise AssertionError(f"Unsupported member inside __shared__ union '{vname}': {d_s!r}")

    utype = f"Union_{aname}"
    nested_str = "\n    ".join(nested_types)
    mdefs_str = "\n    ".join(member_defs)
    minits_str = ", ".join(member_inits)
    return (
        f"struct {utype} {{\n"
        f"    {nested_str}\n"
        f"    {mdefs_str}\n"
        f"    explicit {utype}(TrackedByteArena* a) : {minits_str} {{}}\n"
        f"}} {vname}(cta->get_arena(\"{aname}\"));"
    )


# ============================================================================
# 3. C++ Runtime Templates: Common CUDA Types, Guarded MMU, ucontext CTA + TrackedByteArena
# ============================================================================

COMMON_CPP_HEAD = r'''
#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <type_traits>
#include <ucontext.h>
#include <unistd.h>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__ __restrict

using std::expf;
using std::fabsf;
using std::fmaf;
using std::fmaxf;
using std::fminf;
using std::max;
using std::min;

#define __expf(x) (std::expf(float(x)))
static inline int __float2int_rn(float x) { return int(std::nearbyint(x)); }
static inline uint32_t __float_as_uint(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }

struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) uint2 { uint32_t x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
static inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }
static inline uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return {a, b, c, d}; }

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned vx = 1, unsigned vy = 1, unsigned vz = 1) : x(vx), y(vy), z(vz) {}
};
static inline dim3 to_dim3(unsigned x) { return dim3(x, 1, 1); }
static inline dim3 to_dim3(int x) { return dim3(unsigned(x), 1, 1); }
static inline dim3 to_dim3(dim3 d) { return d; }

using cudaStream_t = void*;
struct half2 { uint16_t x, y; };
using __half = uint16_t;
static inline __half __low2half(half2 h) { return h.x; }
static inline float __half2float(__half v) {
    const uint32_t s = (uint32_t(v) & 0x8000u) << 16;
    const uint32_t e = (uint32_t(v) >> 10) & 0x1fu;
    const uint32_t m = uint32_t(v) & 0x3ffu;
    uint32_t bits = 0;
    if (e == 0) {
        if (m == 0) bits = s;
        else {
            float val = std::ldexp(float(m), -24);
            std::memcpy(&bits, &val, 4);
            bits |= s;
        }
    } else if (e == 31) {
        bits = s | 0x7f800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}
struct block_q8_1 { half2 ds; int8_t qs[32]; };

static inline unsigned int __dp4a(uint32_t a, uint32_t b, unsigned int c) {
    unsigned int acc = c;
    for (int i = 0; i < 4; ++i) {
        acc += ((a >> (8 * i)) & 0xFFu) * ((b >> (8 * i)) & 0xFFu);
    }
    return acc;
}

template <typename T>
struct GuardedBuf {
    T* ptr = nullptr;
    void* map_base = nullptr;
    size_t map_len = 0;
    size_t count = 0;
    size_t page_sz = 0;
    size_t rw_len = 0;

    explicit GuardedBuf(size_t n, bool tail_guard = false) : count(n) {
        page_sz = size_t(sysconf(_SC_PAGESIZE));
        const size_t bytes = std::max<size_t>(1, n * sizeof(T));
        rw_len = ((bytes + page_sz - 1u) / page_sz) * page_sz;
        map_len = rw_len + (tail_guard ? page_sz : 0u);
        map_base = mmap(nullptr, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (map_base == MAP_FAILED) std::abort();
        if (tail_guard) {
            if (mprotect(static_cast<uint8_t*>(map_base) + rw_len, page_sz, PROT_NONE) != 0) std::abort();
            // Place exact end of `n` elements flush against the PROT_NONE guard page!
            // Keep natural alignment of T (4B for float, 4B for int32).
            ptr = reinterpret_cast<T*>(static_cast<uint8_t*>(map_base) + rw_len - bytes);
        } else {
            ptr = reinterpret_cast<T*>(map_base);
        }
    }
    void lock_readonly() {
        if (mprotect(map_base, rw_len, PROT_READ) != 0) std::abort();
    }
    ~GuardedBuf() {
        if (map_base && map_base != MAP_FAILED) munmap(map_base, map_len);
    }
};
'''


CTA_SIM_CPP = r'''
// ============================================================================
// Live 256/512-lane ucontext CTA simulator with adversarial warp interleaving
// and byte-granularity SMEM epoch hazard (UNINIT / RAW / WAW / WAR) detector.
// ============================================================================
struct TrackedByteArena {
    std::string name;
    std::vector<uint8_t> data;
    std::vector<bool> initialized;
    std::vector<int> write_epoch;
    std::vector<int> write_tid;
    std::vector<int> read_epoch;
    std::vector<std::bitset<512>> read_tids;

    explicit TrackedByteArena(std::string n, size_t sz = 8192)
        : name(std::move(n)), data(sz, 0u), initialized(sz, false),
          write_epoch(sz, -1), write_tid(sz, -1), read_epoch(sz, -1), read_tids(sz) {}

    void reset() {
        std::fill(data.begin(), data.end(), 0u);
        std::fill(initialized.begin(), initialized.end(), false);
        std::fill(write_epoch.begin(), write_epoch.end(), -1);
        std::fill(write_tid.begin(), write_tid.end(), -1);
        std::fill(read_epoch.begin(), read_epoch.end(), -1);
        for (auto& b : read_tids) b.reset();
    }

    void ensure(size_t end_off) {
        if (end_off <= data.size()) return;
        size_t ns = std::max(end_off, data.size() * 2u);
        data.resize(ns, 0u);
        initialized.resize(ns, false);
        write_epoch.resize(ns, -1);
        write_tid.resize(ns, -1);
        read_epoch.resize(ns, -1);
        read_tids.resize(ns);
    }

    template <typename T>
    T load(size_t off, int tid, int epoch) {
        ensure(off + sizeof(T));
        for (size_t k = 0; k < sizeof(T); ++k) {
            const size_t idx = off + k;
            if (!initialized[idx]) {
                throw std::runtime_error("SMEM_UNINIT_READ arena=" + name + " off=" + std::to_string(off) + " tid=" + std::to_string(tid));
            }
            if (write_epoch[idx] == epoch && write_tid[idx] != tid) {
                throw std::runtime_error("SMEM_RAW_RACE arena=" + name + " off=" + std::to_string(off) + " writer=" + std::to_string(write_tid[idx]) + " reader=" + std::to_string(tid) + " epoch=" + std::to_string(epoch));
            }
            if (read_epoch[idx] != epoch) {
                read_epoch[idx] = epoch;
                read_tids[idx].reset();
            }
            read_tids[idx].set(size_t(tid));
        }
        T val;
        std::memcpy(&val, &data[off], sizeof(T));
        return val;
    }

    template <typename T>
    void store(size_t off, const T& val, int tid, int epoch) {
        ensure(off + sizeof(T));
        for (size_t k = 0; k < sizeof(T); ++k) {
            const size_t idx = off + k;
            if (write_epoch[idx] == epoch && write_tid[idx] != tid) {
                throw std::runtime_error("SMEM_WAW_RACE arena=" + name + " off=" + std::to_string(off) + " t1=" + std::to_string(write_tid[idx]) + " t2=" + std::to_string(tid) + " epoch=" + std::to_string(epoch));
            }
            if (read_epoch[idx] == epoch) {
                auto others = read_tids[idx];
                others.reset(size_t(tid));
                if (others.any()) {
                    throw std::runtime_error("SMEM_WAR_RACE arena=" + name + " off=" + std::to_string(off) + " writer=" + std::to_string(tid) + " epoch=" + std::to_string(epoch));
                }
            }
            initialized[idx] = true;
            write_epoch[idx] = epoch;
            write_tid[idx] = tid;
        }
        std::memcpy(&data[off], &val, sizeof(T));
    }
};

struct CtaRuntime {
    static constexpr int kMaxThreads = 512;
    static constexpr size_t kStackSize = 64 * 1024;
    int nthreads = 256;
    dim3 bidx{0, 0, 0};
    dim3 gdim{1, 1, 1};
    dim3 bdim{256, 1, 1};

    ucontext_t main_ctx{};
    std::array<ucontext_t, kMaxThreads> ctx{};
    std::vector<std::vector<uint8_t>> stacks;
    std::array<bool, kMaxThreads> done{};
    std::array<bool, kMaxThreads> at_bar{};
    std::array<bool, kMaxThreads> at_shfl{};
    std::array<uint32_t, kMaxThreads> shfl_in{};
    std::array<uint32_t, kMaxThreads> shfl_out{};
    std::array<int, kMaxThreads> shfl_xor{};
    std::array<int, kMaxThreads> shfl_width{};

    int cur_tid = 0;
    int epoch = 0;
    std::string fatal_err;
    std::function<void()> fn;
    std::map<std::string, std::unique_ptr<TrackedByteArena>> arenas;

    CtaRuntime() {
        stacks.resize(kMaxThreads);
        for (int i = 0; i < kMaxThreads; ++i) stacks[i].resize(kStackSize);
    }

    TrackedByteArena* get_arena(const std::string& nm) {
        auto it = arenas.find(nm);
        if (it == arenas.end()) {
            auto p = std::make_unique<TrackedByteArena>(nm);
            auto* raw = p.get();
            arenas.emplace(nm, std::move(p));
            return raw;
        }
        return it->second.get();
    }

    void reset_arenas() {
        for (auto& kv : arenas) kv.second->reset();
    }
};

static CtaRuntime* cta = nullptr;
static dim3 blockIdx{0, 0, 0};
static dim3 gridDim{1, 1, 1};
static dim3 blockDim{256, 1, 1};
struct ThreadIdxProxy {
    int x_val() const { return cta->cur_tid; }
    operator int() const { return cta->cur_tid; }
};
struct ThreadIdxStruct { ThreadIdxProxy x; } threadIdx;

static void cta_trampoline(int tid) {
    try {
        cta->fn();
    } catch (const std::exception& ex) {
        if (cta->fatal_err.empty()) cta->fatal_err = ex.what();
    }
    cta->done[size_t(tid)] = true;
    swapcontext(&cta->ctx[size_t(tid)], &cta->main_ctx);
}

static void __syncthreads() {
    cta->at_bar[size_t(cta->cur_tid)] = true;
    swapcontext(&cta->ctx[size_t(cta->cur_tid)], &cta->main_ctx);
}

template <typename T>
static T __shfl_xor_sync(uint32_t mask, T val, int lane_mask, int width = 32) {
    (void)mask;
    uint32_t bits = 0u;
    static_assert(sizeof(T) == 4);
    std::memcpy(&bits, &val, 4);
    const int tid = cta->cur_tid;
    cta->shfl_in[size_t(tid)] = bits;
    cta->shfl_xor[size_t(tid)] = lane_mask;
    cta->shfl_width[size_t(tid)] = width;
    cta->at_shfl[size_t(tid)] = true;
    swapcontext(&cta->ctx[size_t(tid)], &cta->main_ctx);
    uint32_t ob = cta->shfl_out[size_t(tid)];
    T out;
    std::memcpy(&out, &ob, 4);
    return out;
}

static void execute_cta(int nthreads, dim3 bidx, std::function<void()> body) {
    cta->nthreads = nthreads;
    cta->bidx = bidx;
    blockIdx = bidx;
    blockDim = dim3(unsigned(nthreads), 1, 1);
    cta->bdim = blockDim;
    cta->epoch = 0;
    cta->fatal_err.clear();
    cta->fn = std::move(body);
    cta->reset_arenas();
    for (int t = 0; t < nthreads; ++t) {
        cta->done[size_t(t)] = false;
        cta->at_bar[size_t(t)] = false;
        cta->at_shfl[size_t(t)] = false;
        getcontext(&cta->ctx[size_t(t)]);
        cta->ctx[size_t(t)].uc_stack.ss_sp = cta->stacks[size_t(t)].data();
        cta->ctx[size_t(t)].uc_stack.ss_size = CtaRuntime::kStackSize;
        cta->ctx[size_t(t)].uc_link = &cta->main_ctx;
        makecontext(&cta->ctx[size_t(t)], reinterpret_cast<void (*)()>(cta_trampoline), 1, t);
    }

    const int nwarps = nthreads / 32;
    while (true) {
        // Adversarial warp scheduling permutation rotated per barrier epoch!
        std::vector<int> worder(static_cast<size_t>(nwarps));
        if ((cta->epoch % 3) == 0) {
            for (int w = 0; w < nwarps; ++w) worder[size_t(w)] = nwarps - 1 - w;
        } else if ((cta->epoch % 3) == 1) {
            int p = 0;
            for (int w = 1; w < nwarps; w += 2) worder[size_t(p++)] = w;
            for (int w = 0; w < nwarps; w += 2) worder[size_t(p++)] = w;
        } else {
            for (int w = 0; w < nwarps; ++w) worder[size_t(w)] = (w + cta->epoch) % nwarps;
        }

        // Advance each warp individually until it hits barrier or terminates
        for (int w : worder) {
            while (true) {
                bool any_running = false;
                bool any_shfl = false;
                for (int l = 0; l < 32; ++l) {
                    const int t = w * 32 + l;
                    if (cta->done[size_t(t)] || cta->at_bar[size_t(t)]) continue;
                    if (cta->at_shfl[size_t(t)]) { any_shfl = true; continue; }
                    any_running = true;
                    cta->cur_tid = t;
                    swapcontext(&cta->main_ctx, &cta->ctx[size_t(t)]);
                    if (!cta->fatal_err.empty()) throw std::runtime_error(cta->fatal_err);
                }
                if (any_running) continue;
                if (any_shfl) {
                    for (int l = 0; l < 32; ++l) {
                        const int t = w * 32 + l;
                        if (!cta->at_shfl[size_t(t)]) continue;
                        const int width = cta->shfl_width[size_t(t)] > 0 ? cta->shfl_width[size_t(t)] : 32;
                        const int base = (t / width) * width;
                        const int peer = base + ((t - base) ^ cta->shfl_xor[size_t(t)]);
                        cta->shfl_out[size_t(t)] = cta->shfl_in[size_t(peer)];
                    }
                    for (int l = 0; l < 32; ++l) cta->at_shfl[size_t(w * 32 + l)] = false;
                    continue;
                }
                break;
            }
        }

        int n_done = 0, n_bar = 0;
        for (int t = 0; t < nthreads; ++t) {
            if (cta->done[size_t(t)]) ++n_done;
            else if (cta->at_bar[size_t(t)]) ++n_bar;
        }
        if (n_done == nthreads) break;
        if (n_done > 0 && n_bar > 0) {
            throw std::runtime_error("DIVERGENT_BARRIER_DEADLOCK done=" + std::to_string(n_done) + " bar=" + std::to_string(n_bar));
        }
        for (int t = 0; t < nthreads; ++t) cta->at_bar[size_t(t)] = false;
        cta->epoch++;
    }
}

template <typename T>
struct TrackedRef {
    TrackedByteArena* arena;
    size_t byte_off;
    operator T() const { return arena->load<T>(byte_off, cta->cur_tid, cta->epoch); }
    TrackedRef& operator=(const T& v) {
        arena->store<T>(byte_off, v, cta->cur_tid, cta->epoch);
        return *this;
    }
    TrackedRef& operator=(const TrackedRef& o) {
        T v = static_cast<T>(o);
        arena->store<T>(byte_off, v, cta->cur_tid, cta->epoch);
        return *this;
    }
};

template <typename T>
struct TrackedScalar {
    TrackedByteArena* arena;
    size_t byte_off;
    TrackedScalar(TrackedByteArena* a, size_t off) : arena(a), byte_off(off) {}
    operator T() const { return arena->load<T>(byte_off, cta->cur_tid, cta->epoch); }
    TrackedScalar& operator=(const T& v) {
        arena->store<T>(byte_off, v, cta->cur_tid, cta->epoch);
        return *this;
    }
    template <typename U = T, std::enable_if_t<std::is_pointer_v<U>, int> = 0>
    auto operator[](ptrdiff_t idx) const -> decltype(std::declval<U>()[idx]) {
        U p = arena->load<U>(byte_off, cta->cur_tid, cta->epoch);
        return p[idx];
    }
};

template <typename T>
struct TrackedPtr {
    TrackedByteArena* arena;
    size_t base_off;
    TrackedPtr(TrackedByteArena* a, size_t off) : arena(a), base_off(off) {}
    TrackedRef<T> operator[](ptrdiff_t idx) const {
        return TrackedRef<T>{arena, size_t(ptrdiff_t(base_off) + idx * ptrdiff_t(sizeof(T)))};
    }
    TrackedPtr operator+(ptrdiff_t d) const {
        return TrackedPtr(arena, size_t(ptrdiff_t(base_off) + d * ptrdiff_t(sizeof(T))));
    }
};

template <typename T>
struct TrackedArray1D {
    TrackedByteArena* arena;
    size_t base_off;
    size_t len;
    TrackedArray1D(TrackedByteArena* a, size_t off, size_t n) : arena(a), base_off(off), len(n) {}
    TrackedRef<T> operator[](ptrdiff_t idx) const {
        if (idx < 0 || size_t(idx) >= len) {
            throw std::runtime_error("SMEM_OOB_1D arena=" + arena->name + " idx=" + std::to_string(idx) + " len=" + std::to_string(len));
        }
        return TrackedRef<T>{arena, base_off + size_t(idx) * sizeof(T)};
    }
    TrackedPtr<T> operator+(ptrdiff_t d) const { return TrackedPtr<T>(arena, base_off + size_t(d) * sizeof(T)); }
    operator TrackedPtr<T>() const { return TrackedPtr<T>(arena, base_off); }
};

template <typename T>
struct TrackedArray2D {
    TrackedByteArena* arena;
    size_t base_off;
    size_t d0, d1;
    TrackedArray2D(TrackedByteArena* a, size_t off, size_t n0, size_t n1)
        : arena(a), base_off(off), d0(n0), d1(n1) {}
    TrackedArray1D<T> operator[](ptrdiff_t r) const {
        if (r < 0 || size_t(r) >= d0) {
            throw std::runtime_error("SMEM_OOB_2D arena=" + arena->name + " row=" + std::to_string(r) + " d0=" + std::to_string(d0));
        }
        return TrackedArray1D<T>(arena, base_off + size_t(r) * d1 * sizeof(T), d1);
    }
};
'''


# ============================================================================
# 4. Builders for Host Dispatch Harness, Inline 256CTA CTA Witness, and MoE CTA Witness
# ============================================================================

def build_dispatch_harness_cpp(src_u4: str, hdr_u4: str, mutant: str | None = None) -> str:
    dense_raw = extract_definition(src_u4, "imma_u4_dense_decode")
    if mutant == "M6_wo_hijack_lmhead_npad_gt4096":
        dense_raw = mutate_once(
            dense_raw,
            r"&&\s*n_pad\s*<=\s*4096",
            "&& n_pad <= 1000000",
            "M6_wo_hijack_lmhead_npad_gt4096",
        )

    dense_fn = rewrite_host_launches(dense_raw)
    mulsig_fn = rewrite_host_launches(extract_definition(src_u4, "imma_u4_dense_decode_mulsig"))
    moe_inline_en = extract_definition(src_u4, "imma_musa_moe_dedup_inline_route_enabled")
    moe_inline_fn = rewrite_host_launches(extract_definition(src_u4, "imma_launch_moe_dedup_gu_inline_r2"))
    moe_rn_fn = rewrite_host_launches(extract_definition(src_u4, "imma_launch_moe_dedup_rN"))

    # Also bring any standalone env helper if defined outside dense/mulsig
    extra_helpers = []
    for env_name in (ENV_WO, ENV_MULSIG):
        frag, expr = extract_env_probe_snippet(src_u4, env_name)
        if expr.endswith("()"):
            fn_nm = expr[:-2]
            if fn_nm not in dense_fn and fn_nm not in mulsig_fn:
                extra_helpers.append(frag)

    # Extract struct definitions from hdr_u4
    hdr_clean = hdr_u4
    hdr_clean = re.sub(r'#pragma once|#include\s+"imma_repack\.hpp"|#include\s+<[^>]+>', "", hdr_clean)
    cut = hdr_clean.find("#if defined(__MUSA_BUILD__)")
    if cut >= 0:
        hdr_clean = hdr_clean[:cut]

    return COMMON_CPP_HEAD + hdr_clean + r'''
struct ImmaCompactX {
    uint32_t* x_u32 = nullptr;
    float* x_scales = nullptr;
    uint32_t* x_sums = nullptr;
    int n_in = 0;
    int rows = 0;
};
struct ImmaU4InlineRoute {
    const float* rl = nullptr;
    int n_expert = 0;
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
};
struct ImmaU4SharedAppend {
    const ImmaU4DenseMeta* w_down = nullptr;
    float* sh_h_buf = nullptr;
    float* sh_out = nullptr;
    float down_scale = 1.0f;
};

static inline size_t imma_align16(size_t n) noexcept { return (n + 15u) & ~size_t(15u); }

struct LaunchEv { std::string k, t; dim3 g; unsigned b; };
static std::vector<LaunchEv> g_evs;

struct LaunchRecorder {
    std::string k, t; dim3 g; unsigned b;
    template <typename... Args>
    void operator()(Args&&...) const {
        g_evs.push_back({k, t, g, b});
    }
};
static std::string fmt_targ(bool v) { return v ? "true" : "false"; }
static std::string fmt_targ(int v) { return std::to_string(v); }
static std::string fmt_targ(unsigned v) { return std::to_string(v); }
static std::string fmt_targs() { return ""; }
template <typename T, typename... Rest>
static std::string fmt_targs(T first, Rest... rest) {
    std::string s = fmt_targ(first);
    if constexpr (sizeof...(Rest) > 0) s += "," + fmt_targs(rest...);
    return s;
}

static LaunchRecorder record_kernel_launch(const char* k, std::string t, dim3 g, unsigned b) {
    return {k, std::move(t), g, b};
}

// Host helper mocks
static bool imma_quant_compact_u8(const float*, const void*, int n_in, int rows, void* scratch, size_t, void*, ImmaCompactX* cx, const uint16_t* = nullptr) {
    g_evs.push_back({"imma_quant_compact_u8", "", dim3(unsigned(rows), 1, 1), 256u});
    cx->x_u32 = reinterpret_cast<uint32_t*>(scratch);
    cx->x_scales = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + 4096);
    cx->x_sums = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(scratch) + 8192);
    cx->n_in = n_in;
    cx->rows = rows;
    return true;
}
static bool imma_u4_dense_decode_prequant(const ImmaU4DenseMeta&, const ImmaCompactX& cx, float*, void*, float) {
    g_evs.push_back({"imma_u4_dense_decode_prequant", "", dim3(unsigned(cx.rows), 1, 1), 256u});
    return true;
}
static bool imma_launch_u4_f32_4096_r4_sk4(const uint4*, const float*, const uint32_t*, const float*, float*, int, int, int, float, cudaStream_t) {
    g_evs.push_back({"imma_launch_u4_f32_4096_r4_sk4", "", dim3(1, 1, 1), 512u});
    return true;
}
static bool imma_launch_u4_mulsig_4096_r4_sk4(const uint4*, const float*, const uint32_t*, const float*, const float*, float*, int, int, int, float, cudaStream_t) {
    g_evs.push_back({"imma_launch_u4_mulsig_4096_r4_sk4", "", dim3(1, 1, 1), 512u});
    return true;
}
static unsigned imma_musa_moe_r2_layout() noexcept {
    const char* v = std::getenv("HERD_MUSA_MOE_R2_LAYOUT");
    if (!v || !*v) return 1u;
    return unsigned(std::strtoul(v, nullptr, 10));
}
static bool imma_musa_moe_dedup_subr2_enabled() noexcept { return false; }
static bool imma_musa_moe_dedup_down_r64_enabled() noexcept { return false; }
template <int R>
static void imma_launch_moe_dedup_subr2_compute(...) { g_evs.push_back({"subr2", "", dim3(1,1,1), 256u}); }
template <int R>
static bool imma_launch_moe_dedup_down_r64(...) { return false; }
static bool imma_maybe_prequant_h512_r2(const float*, const ImmaU4SharedAppend*, bool, int, int, cudaStream_t, uint32_t**, float**, uint32_t**) noexcept { return false; }

''' + "\n".join(extra_helpers) + "\n" + dense_fn + "\n" + mulsig_fn + "\n" + moe_inline_en + "\n" + moe_inline_fn + "\n" + moe_rn_fn + r'''

static void print_json(int ret) {
    std::printf("{\"ret\":%d,\"launches\":[", ret);
    for (size_t i = 0; i < g_evs.size(); ++i) {
        if (i) std::printf(",");
        const auto& e = g_evs[i];
        std::printf("{\"k\":\"%s\",\"t\":\"%s\",\"g\":[%u,%u,%u],\"b\":%u}",
                    e.k.c_str(), e.t.c_str(), e.g.x, e.g.y, e.g.z, e.b);
    }
    std::printf("]}\n");
}
} // namespace herd::grouped_moe

int main(int argc, char** argv) {
    using namespace herd::grouped_moe;
    if (argc < 2) return 2;
    std::string mode = argv[1];
    alignas(64) static uint8_t dummy_w[1024]{};
    alignas(64) static uint8_t dummy_x[65536]{};
    alignas(64) static uint8_t dummy_qg[65536]{};
    alignas(64) static uint8_t dummy_y[65536]{};
    alignas(64) static uint8_t dummy_scratch[65536]{};
    int dummy_stream = 1;
    g_evs.clear();

    if (mode == "dense") {
        // args: rows n_in n_out n_pad smooth_off has_xq misalign_x
        int rows = std::atoi(argv[2]);
        int n_in = std::atoi(argv[3]);
        int n_out = std::atoi(argv[4]);
        int n_pad = std::atoi(argv[5]);
        size_t smooth_off = size_t(std::atoll(argv[6]));
        int has_xq = std::atoi(argv[7]);
        int misalign = std::atoi(argv[8]);
        ImmaU4DenseMeta w{};
        w.base = dummy_w;
        w.n_in = n_in;
        w.n_out = n_out;
        w.n_out_padded = n_pad;
        w.scales_off = 64;
        w.wsums_off = 128;
        w.smooth_off = smooth_off;
        w.is_u3 = false;
        const float* x = reinterpret_cast<const float*>(dummy_x + (misalign ? 4 : 0));
        const void* xq = has_xq ? static_cast<const void*>(dummy_qg) : nullptr;
        bool ok = imma_u4_dense_decode(w, x, reinterpret_cast<float*>(dummy_y), rows, &dummy_stream,
                                       dummy_scratch, sizeof(dummy_scratch), xq, 1.0f);
        print_json(ok ? 1 : 0);
        return 0;
    } else if (mode == "mulsig") {
        // args: rows n_out n_pad misalign_att misalign_qg
        int rows = std::atoi(argv[2]);
        int n_out = std::atoi(argv[3]);
        int n_pad = std::atoi(argv[4]);
        int mis_a = std::atoi(argv[5]);
        int mis_q = std::atoi(argv[6]);
        ImmaU4DenseMeta w{};
        w.base = dummy_w;
        w.n_in = 4096;
        w.n_out = n_out;
        w.n_out_padded = n_pad;
        w.scales_off = 64;
        w.wsums_off = 128;
        w.is_u3 = false;
        const float* att = reinterpret_cast<const float*>(dummy_x + (mis_a ? 4 : 0));
        const float* qg = reinterpret_cast<const float*>(dummy_qg + (mis_q ? 4 : 0));
        bool ok = imma_u4_dense_decode_mulsig(w, att, qg, reinterpret_cast<float*>(dummy_y), rows,
                                              &dummy_stream, 1.0f, dummy_scratch, sizeof(dummy_scratch));
        print_json(ok ? 1 : 0);
        return 0;
    } else if (mode == "moe_r2") {
        // args: run_sh_gu
        int run_sh_gu = std::atoi(argv[2]);
        ImmaU4ExpertLayer info{};
        info.n_embd = 2048; info.n_ff = 512; info.n_expert = 256;
        ImmaCompactX cx{reinterpret_cast<uint32_t*>(dummy_x), reinterpret_cast<float*>(dummy_qg),
                        reinterpret_cast<uint32_t*>(dummy_scratch), 2048, 2};
        int32_t ids[16]{}; float wts[16]{};
        ImmaU4InlineRoute ir{reinterpret_cast<const float*>(dummy_x), 256, ids, wts};
        const void* slots[1]{dummy_w};
        imma_launch_moe_dedup_rN<2>(
            slots, info, cx, ids, &ir, /*do_inline_route=*/true,
            nullptr, false, run_sh_gu != 0,
            reinterpret_cast<float*>(dummy_y), reinterpret_cast<float*>(dummy_y),
            2, 16, 0.0f,
            dummy_w, 64, 128, dummy_w, 64, 128,
            reinterpret_cast<float*>(dummy_y), 0.0f, 1.0f, 1.0f,
            &dummy_stream, /*gu_only=*/true);
        print_json(1);
        return 0;
    }
    return 2;
}
'''


def build_inline_256cta_witness_cpp(src_u4: str, src_repack: str, mutant: str | None = None) -> str:
    # Extract reference helpers + kernels
    u4_pack = extract_definition(src_u4, "u4_pack4_u8")
    u4_max256 = extract_definition(src_u4, "u4_block_max_256_shfl")
    u4_sum256 = extract_definition(src_u4, "u4_block_sum_256_shfl")
    u4_max512 = extract_definition(src_u4, "u4_block_max_512_shfl")
    u4_sum512 = extract_definition(src_u4, "u4_block_sum_512_shfl")
    preq_256 = extract_definition(src_u4, PREQ_256CTA_KERNEL)
    mulsig_q = extract_definition(src_u4, MULSIG_QUANT_KERNEL)
    inline_256 = extract_definition(src_u4, INLINE_256CTA_KERNEL)

    # Also extract fast_quant_compact_u8_kernel & its helpers from imma_repack.hip
    rp_pack = extract_definition(src_repack, "pack4_u8_from_f4")
    rp_q81 = extract_definition(src_repack, "load_q81_f4")
    rp_smooth = extract_definition(src_repack, "imma_apply_smooth_f4")
    rp_fq = extract_definition(src_repack, FAST_QUANT_KERNEL)

    # Apply single-fault mutant to `inline_256` if requested
    if mutant == "M3a_wo_zero_row_uninit_smem":
        # Remove the zero-row `sm.sx[...] = 0x80808080u;` fallback write -> triggers SMEM_UNINIT_READ on zero row
        inline_256 = mutate_once(
            inline_256,
            r"sm\.sx\s*\[\s*tid\s*\]\s*=\s*0x80808080u\s*;",
            "/* MUTANT M3a: dropped zero-row 0x80808080u SMEM init */",
            "M3a_wo_zero_row_uninit_smem",
        )
    elif mutant == "M3b_wo_xsum_bias_shift_corrupt":
        # Corrupt the xsum zero-point bias subtraction `<< 3` -> `<< 2` on active row
        inline_256 = mutate_once(
            inline_256,
            r"\(\s*xsu0\s*<<\s*3\s*\)",
            "(xsu0 << 2)",
            "M3b_wo_xsum_bias_shift_corrupt",
        )
    elif mutant == "M4_wo_drop_wsum_sra_barrier":
        # Remove the WAR __syncthreads() immediately before writing sm.sr_a (after K-loop shfl_xor)
        inline_256 = mutate_once(
            inline_256,
            r"__syncthreads\(\);\s*(?=(?:if\s*\(\s*k4\s*==\s*0\s*\)|[^\n;]*sm\.sr_a))",
            "/* MUTANT M4: dropped WAR sync before sr_a */\n",
            "M4_wo_drop_wsum_sra_barrier",
        )
    elif mutant == "M4b_wo_drop_smeta_wmax_barrier":
        # Remove the __syncthreads() immediately after publishing s_meta.wmax
        inline_256 = mutate_once(
            inline_256,
            r"(s_meta\.wmax[^\n;]+;\s*\}\s*)__syncthreads\(\);",
            r"\1/* MUTANT M4b: dropped sync after s_meta.wmax */",
            "M4b_wo_drop_smeta_wmax_barrier",
        )
    elif mutant == "M5_mulsig_wrong_qg_stride_or_offset":
        if re.search(r"\b8192u?\b", inline_256):
            inline_256 = mutate_once(inline_256, r"\b8192u?\b", "4096u", "M5_mulsig_wrong_qg_stride")
        elif re.search(r"\b2048u?\b", inline_256):
            inline_256 = mutate_once(inline_256, r"\b2048u?\b", "1024u", "M5_mulsig_wrong_qg_f4_stride")
        else:
            raise AssertionError("M5_mulsig_wrong_qg_stride_or_offset could not locate qg stride literal")
    elif mutant == "M7_wo_oob_logical_n_out_guard":
        inline_256 = mutate_once(
            inline_256,
            r"if\s*\(\s*mr\s*<\s*logical_n_out\s*\)",
            "if (true)",
            "M7_wo_oob_logical_n_out_guard",
        )

    # Parse actual parameters of inline_256 BEFORE instrumenting
    params = parse_kernel_params(inline_256, INLINE_256CTA_KERNEL)
    call_args = bind_inline_256cta_call_args(params)

    # Generalize helper pointer args for TrackedPtr compatibility
    def relax_sw_ptr(fn_str: str) -> str:
        fn_str = re.sub(
            r"(__device__\s+__forceinline__\s+(?:float|uint32_t)\s+\w+)\((float|uint32_t)\s+v,\s*(?:float|uint32_t)\*\s*sw\)",
            r"template <typename SwPtr>\n\1(\2 v, SwPtr sw)",
            fn_str,
        )
        return fn_str

    helpers_cpp = "\n".join([
        u4_pack,
        relax_sw_ptr(u4_max256),
        relax_sw_ptr(u4_sum256),
        relax_sw_ptr(u4_max512),
        relax_sw_ptr(u4_sum512),
        "template <typename SwPtr> static inline float imma_block_max_256_shfl(float v, SwPtr sw) { return u4_block_max_256_shfl(v, sw); }",
        "template <typename SwPtr> static inline uint32_t imma_block_sum_u_256_shfl(uint32_t v, SwPtr sw) { return u4_block_sum_256_shfl(v, sw); }",
        rp_pack,
        rp_q81,
        rp_smooth,
    ])

    preq_inst, _ = instrument_shared_arrays_in_kernel(preq_256, "preq")
    mulsig_inst, _ = instrument_shared_arrays_in_kernel(mulsig_q, "msq")
    fq_inst, _ = instrument_shared_arrays_in_kernel(rp_fq, "fq")
    inl_inst, _ = instrument_shared_arrays_in_kernel(inline_256, "inl")

    driver = r'''
static uint32_t xorsh(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
static float det_f(uint32_t& s, float amp) {
    return (float(int32_t(xorsh(s) & 0xFFFFu) - 32768) / 32768.0f) * amp;
}

static bool bit_eq_f(const float* a, const float* b, size_t n, std::string& err, const char* tag) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, a + i, 4);
        std::memcpy(&ub, b + i, 4);
        if (ua != ub) {
            std::ostringstream oss;
            oss << tag << " mismatch at idx=" << i << " ref=" << a[i] << " (0x" << std::hex << ua
                << ") got=" << b[i] << " (0x" << ub << ")";
            err = oss.str();
            return false;
        }
    }
    return true;
}

struct InlineCase {
    const char* name;
    bool with_mulsig;
    int logical_n_out;
    int n_pad;
    int b8;
    int row0_mode; // 0=normal, 1=zero, 2=pos_extreme, 3=neg_extreme, 4=qg_neg100_underflow
    int row1_mode;
    float out_scale;
    uint32_t seed;
};

static constexpr InlineCase kCases[] = {
    {"wo_normal_2048_b0",              false, 2048, 2048,   0, 0, 0, 1.0f,   101u},
    {"wo_both_zero_rows",              false, 2048, 2048,   5, 1, 1, 0.75f,  202u},
    {"wo_row0_zero_row1_extreme",      false, 2048, 2048,  17, 1, 2, 1.25f,  303u},
    {"wo_row0_neg_extreme_row1_zero",  false, 2048, 2048, 127, 3, 1, 0.5f,   404u},
    {"wo_tail_non_mult8_mmu",          false, 1021, 1024, 127, 0, 2, 0.875f, 505u},
    {"mulsig_normal_2048_b0",          true,  2048, 2048,   0, 0, 0, 1.0f,   606u},
    {"mulsig_both_zero_att",           true,  2048, 2048,   3, 1, 1, 0.625f, 707u},
    {"mulsig_neg_huge_qg_underflow",   true,  2048, 2048,  19, 4, 2, 1.125f, 808u},
    {"mulsig_row0_zero_row1_posneg",   true,  2048, 2048,  64, 1, 3, 0.375f, 909u},
    {"mulsig_tail_non_mult8_mmu",      true,  2043, 2048, 255, 0, 3, 0.9f,  1010u},
};

template <bool WITH_MULSIG>
static void invoke_inline_kernel(
    const uint4* w_u4, const float* w_scales, const uint32_t* w_sums,
    const float* x_or_att, const float* qg, float* y,
    int n_in, int logical_n_out, int rows, float out_scale) {
    @INLINE_KERNEL@<WITH_MULSIG>(@CALL_ARGS@);
}

static bool run_case(const InlineCase& c, std::string& err) {
    const int n_in = 4096;
    const int rows = 2;
    const int k128 = n_in >> 7; // 32
    uint32_t rng = c.seed;

    // Only allocate enough weights up to (b64 + 1) blocks to stay fast in unit tests
    const int b64 = c.b8 >> 3;
    const int n_b64 = b64 + 1;
    std::vector<uint4> w_u4(size_t(n_b64) * size_t(k128) * 256u);
    for (size_t i = 0; i < w_u4.size(); ++i) {
        w_u4[i] = make_uint4(xorsh(rng), xorsh(rng), xorsh(rng), xorsh(rng));
    }
    std::vector<float> w_scales(size_t(c.n_pad));
    std::vector<uint32_t> w_sums(size_t(c.n_pad));
    for (int i = 0; i < c.n_pad; ++i) {
        w_scales[size_t(i)] = 0.005f + std::fabs(det_f(rng, 0.03f));
        w_sums[size_t(i)] = 4096u * 7u + (xorsh(rng) % 1024u);
    }

    std::vector<float> x_or_att(size_t(rows) * size_t(n_in), 0.0f);
    std::vector<float> qg(size_t(rows) * 8192u, 0.0f);

    auto fill_row = [&](int r, int mode) {
        // Fill poison into Q-half [head*512 + 0..255] of qg so wrong stride/offset explodes immediately!
        for (int h = 0; h < 16; ++h) {
            for (int k = 0; k < 256; ++k) {
                qg[size_t(r) * 8192u + size_t(h) * 512u + size_t(k)] = (k & 1) ? 1e6f : -1e6f;
                float gval = det_f(rng, 3.5f);
                if (mode == 4) gval = -100.0f;
                else if (mode == 2) gval = 12.0f + det_f(rng, 4.0f);
                qg[size_t(r) * 8192u + size_t(h) * 512u + 256u + size_t(k)] = gval;
            }
        }
        for (int k = 0; k < n_in; ++k) {
            float v = 0.0f;
            if (mode == 0) v = det_f(rng, 4.0f);
            else if (mode == 1) v = 0.0f;
            else if (mode == 2) v = (k == 17) ? 9500.0f : ((k == 3001) ? -8700.0f : det_f(rng, 1e-3f));
            else if (mode == 3) v = -std::fabs(det_f(rng, 500.0f)) - 0.1f;
            else if (mode == 4) v = det_f(rng, 2.0f);
            x_or_att[size_t(r) * size_t(n_in) + size_t(k)] = v;
        }
    };
    fill_row(0, c.row0_mode);
    fill_row(1, c.row1_mode);

    // Reference path: fast_quant / mulsig_quant -> prequant_256cta_rN<2>
    std::vector<uint32_t> cx_u32(size_t(rows) * 1024u, 0u);
    std::vector<float> cx_sc(size_t(rows), 0.0f);
    std::vector<uint32_t> cx_su(size_t(rows), 0u);
    for (int r = 0; r < rows; ++r) {
        if (c.with_mulsig) {
            execute_cta(512, dim3(unsigned(r), 1, 1), [&]() {
                imma_quant_compact_mulsig_4096_kernel(
                    x_or_att.data(), qg.data(), cx_u32.data(), cx_sc.data(), cx_su.data());
            });
        } else {
            execute_cta(256, dim3(unsigned(r), 1, 1), [&]() {
                fast_quant_compact_u8_kernel<false>(
                    x_or_att.data(), nullptr, 0, cx_u32.data(), cx_sc.data(), cx_su.data(), n_in, nullptr);
            });
        }
    }

    // Output buffers: guard `y_tst` tail against PROT_NONE page!
    const size_t y_cnt = size_t(rows) * size_t(c.logical_n_out);
    GuardedBuf<float> y_ref(y_cnt, true);
    GuardedBuf<float> y_tst(y_cnt, true);
    for (size_t i = 0; i < y_cnt; ++i) { y_ref.ptr[i] = -777.0f; y_tst.ptr[i] = -777.0f; }

    execute_cta(256, dim3(unsigned(c.b8), 1, 1), [&]() {
        imma_u4_c64_prequant_256cta_rN_kernel<2>(
            w_u4.data(), w_scales.data(), w_sums.data(),
            cx_u32.data(), cx_sc.data(), cx_su.data(),
            y_ref.ptr, n_in, c.logical_n_out, rows, c.out_scale);
    });

    execute_cta(256, dim3(unsigned(c.b8), 1, 1), [&]() {
        if (c.with_mulsig) {
            invoke_inline_kernel<true>(
                w_u4.data(), w_scales.data(), w_sums.data(),
                x_or_att.data(), qg.data(), y_tst.ptr,
                n_in, c.logical_n_out, rows, c.out_scale);
        } else {
            invoke_inline_kernel<false>(
                w_u4.data(), w_scales.data(), w_sums.data(),
                x_or_att.data(), nullptr, y_tst.ptr,
                n_in, c.logical_n_out, rows, c.out_scale);
        }
    });

    // Check 0-ULP across entire y buffer (untouched columns stay -777.0f, CTA columns match bit-for-bit!)
    if (!bit_eq_f(y_ref.ptr, y_tst.ptr, y_cnt, err, c.name)) return false;

    // Also assert zero rows produce exact finite +/-0.0f on CTA columns (no NaN/Inf!)
    const int col_beg = c.b8 * 8;
    const int col_end = std::min(col_beg + 8, c.logical_n_out);
    for (int r = 0; r < rows; ++r) {
        for (int col = col_beg; col < col_end; ++col) {
            float v = y_tst.ptr[size_t(r) * size_t(c.logical_n_out) + size_t(col)];
            if (std::isnan(v) || std::isinf(v)) {
                err = std::string(c.name) + " produced NaN/Inf";
                return false;
            }
            const int rm = (r == 0) ? c.row0_mode : c.row1_mode;
            if ((rm == 1 || (c.with_mulsig && rm == 4)) && v != 0.0f) {
                err = std::string(c.name) + " zero-effective row produced non-zero=" + std::to_string(v);
                return false;
            }
        }
    }
    return true;
}

int main(int argc, char** argv) {
    auto rt = std::make_unique<CtaRuntime>();
    cta = rt.get();
    const int nc = int(sizeof(kCases) / sizeof(kCases[0]));
    int beg = 0, end = nc;
    if (argc >= 2) {
        int s = std::atoi(argv[1]);
        if (s < 0 || s >= nc) return 2;
        beg = s; end = s + 1;
    }
    for (int i = beg; i < end; ++i) {
        std::string err;
        try {
            if (!run_case(kCases[i], err)) {
                std::fprintf(stderr, "FAIL inline[%d] %s: %s\n", i, kCases[i].name, err.c_str());
                return 1;
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "EXC inline[%d] %s: %s\n", i, kCases[i].name, ex.what());
            return 1;
        }
    }
    return 0;
}
'''.replace("@INLINE_KERNEL@", INLINE_256CTA_KERNEL).replace("@CALL_ARGS@", call_args)

    return COMMON_CPP_HEAD + CTA_SIM_CPP + helpers_cpp + "\n" + preq_inst + "\n" + mulsig_inst + "\n" + fq_inst + "\n" + inl_inst + "\n" + driver


def build_moe_gu_inline_witness_cpp(src_u4: str, mutant: str | None = None) -> str:
    route_u32 = extract_definition(src_u4, "u4_route_float_to_sortable_u32")
    shfl_u64 = extract_definition(src_u4, "u4_shfl_xor_u64")
    route_k = extract_definition(src_u4, MOE_ROUTE_KERNEL)
    gu_k = extract_definition(src_u4, MOE_GU_KERNEL)

    if mutant == "M8_moe_split_inline_drop_selected_barrier":
        gu_k = mutate_once(
            gu_k,
            r"__syncthreads\(\);\s*(?=// This barrier retires|if\s*\(\s*tid\s*==\s*0\s*\)\s*\{\s*if\s+constexpr\s*\(\s*SPLIT_PROJ\s*\))",
            "/* MUTANT M8: dropped barrier before writing s_ti_u.selected */\n",
            "M8_moe_split_inline_drop_selected_barrier",
        )
    elif mutant == "M9_moe_inline_corrupt_dids_write":
        gu_k = mutate_once(
            gu_k,
            r"if\s*\(\s*b32\s*==\s*0\s*&&\s*a\s*==\s*0\s*\)",
            "if (true)",
            "M9_moe_inline_corrupt_dids_write",
        )
    elif mutant == "M10_moe_nonsplit_drop_wup_advance":
        gu_k = mutate_once(
            gu_k,
            r"wup\s*\+=\s*256u\s*;",
            "wup += 0u;",
            "M10_moe_nonsplit_drop_wup_advance",
        )

    route_inst, _ = instrument_shared_arrays_in_kernel(route_k, "rtk")
    gu_ref_raw = extract_definition(src_u4, MOE_GU_KERNEL).replace(MOE_GU_KERNEL, MOE_GU_KERNEL + "_ref")
    gu_ref_inst, _ = instrument_shared_arrays_in_kernel(gu_ref_raw, "guref")
    gu_inst, _ = instrument_shared_arrays_in_kernel(gu_k, "gu")

    driver = r'''
static uint32_t xorsh(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
static float det_f(uint32_t& s, float amp) {
    return (float(int32_t(xorsh(s) & 0xFFFFu) - 32768) / 32768.0f) * amp;
}
static bool bit_eq_f(const float* a, const float* b, size_t n, std::string& err, const char* tag) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, a + i, 4);
        std::memcpy(&ub, b + i, 4);
        if (ua != ub) {
            std::ostringstream oss;
            oss << tag << " mismatch idx=" << i << " ref=" << a[i] << " got=" << b[i];
            err = oss.str();
            return false;
        }
    }
    return true;
}

struct MoeCase {
    const char* name;
    bool has_shared;
    bool split_proj;
    int n_rows;      // 1 or 2
    int b32;         // 0 or 1
    int by_mode;     // 0=all CTAs, 1=only non-leader CTA with d_ids/d_wts PROT_READ!
    bool tie_heavy;
    bool force_overlap;
    float clamp_lim;
    uint32_t seed;
};

static constexpr MoeCase kMoeCases[] = {
    {"sh0_sp0_overlap_ties",    false, false, 2, 0, 0, true,  true,  0.0f,  11u},
    {"sh0_sp1_overlap_ties",    false, true,  2, 0, 0, true,  true,  7.0f,  22u},
    {"sh1_sp0_overlap_clamp",   true,  false, 2, 0, 0, false, true,  5.0f,  33u},
    {"sh1_sp1_overlap_ties",    true,  true,  2, 0, 0, true,  true,  6.5f,  44u},
    {"sh1_sp1_disjoint_b1",     true,  true,  2, 1, 0, false, false, 0.0f,  55u},
    {"sh0_sp1_n1_degenerate",   false, true,  1, 0, 0, true,  false, 4.0f,  66u},
    {"sh1_sp0_n1_degenerate",   true,  false, 1, 1, 0, false, false, 4.0f,  77u},
    {"sh1_sp1_nonleader_ro_mmu",true,  true,  2, 1, 1, true,  true,  0.0f,  88u},
};

template <bool HAS_SHARED, bool INLINE_TOP8, bool SPLIT_PROJ>
static void call_gu_ref(
    const void* const* slots, const float* rl, int n_expert,
    int32_t* d_ids, float* d_wts,
    const uint32_t* x_u32, const float* x_sc, const uint32_t* x_su,
    float* h_buf, size_t gate_off, size_t up_off, size_t sc_off, size_t su_off,
    int n, int rr, float cl,
    const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
    const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
    float* sh_h, float sh_cl, float sh_gs, float sh_us) {
    imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel_ref<2, HAS_SHARED, INLINE_TOP8, SPLIT_PROJ>(
        slots, rl, n_expert, d_ids, d_wts, x_u32, x_sc, x_su, h_buf,
        gate_off, up_off, sc_off, su_off, n, rr, cl,
        sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
        sh_h, sh_cl, sh_gs, sh_us);
}

template <bool HAS_SHARED, bool INLINE_TOP8, bool SPLIT_PROJ>
static void call_gu(
    const void* const* slots, const float* rl, int n_expert,
    int32_t* d_ids, float* d_wts,
    const uint32_t* x_u32, const float* x_sc, const uint32_t* x_su,
    float* h_buf, size_t gate_off, size_t up_off, size_t sc_off, size_t su_off,
    int n, int rr, float cl,
    const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
    const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
    float* sh_h, float sh_cl, float sh_gs, float sh_us) {
    imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, HAS_SHARED, INLINE_TOP8, SPLIT_PROJ>(
        slots, rl, n_expert, d_ids, d_wts, x_u32, x_sc, x_su, h_buf,
        gate_off, up_off, sc_off, su_off, n, rr, cl,
        sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
        sh_h, sh_cl, sh_gs, sh_us);
}

static bool run_moe_case(const MoeCase& c, std::string& err) {
    uint32_t rng = c.seed;
    const int n_expert = 256;
    const int n = c.n_rows;
    const int rr = n * 8;
    const int y_gu = c.has_shared ? (rr + 1) : rr;

    // Weight buffer layout for 1 expert: gate [512 x 2048 U4] + scales[512] + wsums[512], same for up
    const size_t codes_b = 8u * 16u * 256u * sizeof(uint4); // 512 * 2048 / 2 = 524288 B
    const size_t sc_off = codes_b;
    const size_t su_off = codes_b + 512u * sizeof(float);
    const size_t one_mat_b = su_off + 512u * sizeof(uint32_t);
    const size_t exp_b = one_mat_b * 2u;

    // Allocate 16 distinct synthetic expert buffers and alias 256 slots into them
    std::vector<std::vector<uint8_t>> exp_pool(16, std::vector<uint8_t>(exp_b));
    auto fill_mat = [&](uint8_t* base) {
        auto* wu = reinterpret_cast<uint4*>(base);
        for (size_t i = 0; i < codes_b / sizeof(uint4); ++i)
            wu[i] = make_uint4(xorsh(rng), xorsh(rng), xorsh(rng), xorsh(rng));
        auto* sc = reinterpret_cast<float*>(base + sc_off);
        auto* su = reinterpret_cast<uint32_t*>(base + su_off);
        for (int i = 0; i < 512; ++i) {
            sc[i] = 0.005f + std::fabs(det_f(rng, 0.02f));
            su[i] = 2048u * 7u + (xorsh(rng) % 512u);
        }
    };
    for (int e = 0; e < 16; ++e) {
        fill_mat(exp_pool[size_t(e)].data());
        fill_mat(exp_pool[size_t(e)].data() + one_mat_b);
    }
    std::vector<const void*> slots(static_cast<size_t>(n_expert));
    for (int e = 0; e < n_expert; ++e) slots[size_t(e)] = exp_pool[size_t(e & 15)].data();

    std::vector<uint8_t> sh_g(one_mat_b), sh_u(one_mat_b);
    fill_mat(sh_g.data());
    fill_mat(sh_u.data());

    // Compact X for 2 tokens
    std::vector<uint32_t> x_u32(2u * 512u);
    for (auto& w : x_u32) w = xorsh(rng);
    std::vector<float> x_sc{0.031f, 0.047f};
    std::vector<uint32_t> x_su{2048u * 128u + 131u, 2048u * 128u - 77u};

    // Router logits [n, 256] with controlled ties and overlaps
    std::vector<float> rl(size_t(n) * size_t(n_expert));
    for (int t = 0; t < n; ++t) {
        for (int e = 0; e < n_expert; ++e) {
            rl[size_t(t) * size_t(n_expert) + size_t(e)] = det_f(rng, 2.0f);
        }
        if (c.tie_heavy) {
            // Exact ties across multiple experts (including high & low IDs)
            rl[size_t(t) * size_t(n_expert) + 3] = 5.0f;
            rl[size_t(t) * size_t(n_expert) + 131] = 5.0f;
            rl[size_t(t) * size_t(n_expert) + 255] = 5.0f;
            rl[size_t(t) * size_t(n_expert) + 12] = 4.25f;
            rl[size_t(t) * size_t(n_expert) + 200] = 4.25f;
        }
    }
    if (n == 2 && c.force_overlap) {
        // Force 4 overlapping top experts between tok 0 and tok 1
        for (int k : {7, 42, 130, 240}) {
            rl[size_t(k)] = 8.0f + 0.1f * float(k & 7);
            rl[size_t(n_expert + k)] = 8.0f + 0.1f * float((k + 3) & 7);
        }
    } else if (n == 2 && !c.force_overlap) {
        for (int k = 0; k < 8; ++k) {
            rl[size_t(k)] = 9.0f - 0.1f * k;
            rl[size_t(n_expert + 100 + k)] = 9.0f - 0.1f * k;
        }
    }

    // Reference: imma_u4_route_top8_batch_kernel + INLINE_TOP8=false
    std::vector<int32_t> ids_ref(16, -99), w_dummy(16);
    std::vector<float> wts_ref(16, -99.0f);
    for (int t = 0; t < n; ++t) {
        execute_cta(256, dim3(unsigned(t), 1, 1), [&]() {
            imma_u4_route_top8_batch_kernel(rl.data(), n_expert, ids_ref.data(), wts_ref.data());
        });
    }

    std::vector<float> h_ref(size_t(rr) * 512u, -333.0f), h_tst(size_t(rr) * 512u, -333.0f);
    std::vector<float> sh_h_ref(size_t(n) * 512u, -444.0f), sh_h_tst(size_t(n) * 512u, -444.0f);

    auto run_dispatch = [&](bool inline_top8, int32_t* ids_p, float* wts_p, float* hb, float* shb, int by) {
        execute_cta(256, dim3(unsigned(c.b32), unsigned(by), 1), [&]() {
            if (c.has_shared && inline_top8 && c.split_proj)
                call_gu<true, true, true>(slots.data(), rl.data(), n_expert, ids_p, wts_p, x_u32.data(), x_sc.data(), x_su.data(), hb, 0, one_mat_b, sc_off, su_off, n, rr, c.clamp_lim, sh_g.data(), sc_off, su_off, sh_u.data(), sc_off, su_off, shb, 5.5f, 0.9f, 1.1f);
            else if (c.has_shared && inline_top8 && !c.split_proj)
                call_gu<true, true, false>(slots.data(), rl.data(), n_expert, ids_p, wts_p, x_u32.data(), x_sc.data(), x_su.data(), hb, 0, one_mat_b, sc_off, su_off, n, rr, c.clamp_lim, sh_g.data(), sc_off, su_off, sh_u.data(), sc_off, su_off, shb, 5.5f, 0.9f, 1.1f);
            else if (c.has_shared && !inline_top8 && c.split_proj)
                call_gu_ref<true, false, false>(slots.data(), nullptr, 0, ids_p, nullptr, x_u32.data(), x_sc.data(), x_su.data(), hb, 0, one_mat_b, sc_off, su_off, n, rr, c.clamp_lim, sh_g.data(), sc_off, su_off, sh_u.data(), sc_off, su_off, shb, 5.5f, 0.9f, 1.1f);
            else if (c.has_shared && !inline_top8 && !c.split_proj)
                call_gu_ref<true, false, true>(slots.data(), nullptr, 0, ids_p, nullptr, x_u32.data(), x_sc.data(), x_su.data(), hb, 0, one_mat_b, sc_off, su_off, n, rr, c.clamp_lim, sh_g.data(), sc_off, su_off, sh_u.data(), sc_off, su_off, shb, 5.5f, 0.9f, 1.1f);
            else if (!c.has_shared && inline_top8 && c.split_proj)
                call_gu<false, true, true>(slots.data(), rl.data(), n_expert, ids_p, wts_p, x_u32.data(), x_sc.data(), x_su.data(), hb, 0, one_mat_b, sc_off, su_off, n, rr, c.clamp_lim, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            else if (!c.has_shared && inline_top8 && !c.split_proj)
                call_gu<false, true, false>(slots.data(), rl.data(), n_expert, ids_p, wts_p, x_u32.data(), x_sc.data(), x_su.data(), hb, 0, one_mat_b, sc_off, su_off, n, rr, c.clamp_lim, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            else if (!c.has_shared && !inline_top8 && c.split_proj)
                call_gu_ref<false, false, false>(slots.data(), nullptr, 0, ids_p, nullptr, x_u32.data(), x_sc.data(), x_su.data(), hb, 0, one_mat_b, sc_off, su_off, n, rr, c.clamp_lim, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            else
                call_gu_ref<false, false, true>(slots.data(), nullptr, 0, ids_p, nullptr, x_u32.data(), x_sc.data(), x_su.data(), hb, 0, one_mat_b, sc_off, su_off, n, rr, c.clamp_lim, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
        });
    };

    if (c.by_mode == 1) {
        // Non-leader CTA (b32=1, a=0): lock d_ids/d_wts PROT_READ! Any stray write causes SIGSEGV!
        GuardedBuf<int32_t> ids_ro(16, false);
        GuardedBuf<float> wts_ro(16, false);
        ids_ro.lock_readonly();
        wts_ro.lock_readonly();
        const int by = c.has_shared ? 1 : 0; // a == 0, b32 == 1 -> non-leader!
        run_dispatch(true, ids_ro.ptr, wts_ro.ptr, h_tst.data(), sh_h_tst.data(), by);
        return true;
    }

    GuardedBuf<int32_t> ids_tst(16, false);
    GuardedBuf<float> wts_tst(16, false);
    for (int i = 0; i < 16; ++i) { ids_tst.ptr[i] = -77; wts_tst.ptr[i] = -77.0f; }

    for (int by = 0; by < y_gu; ++by) {
        run_dispatch(false, ids_ref.data(), nullptr, h_ref.data(), sh_h_ref.data(), by);
        run_dispatch(true, ids_tst.ptr, wts_tst.ptr, h_tst.data(), sh_h_tst.data(), by);
    }

    // If b32 == 0, leader CTA (a == 0) MUST have populated d_ids & d_wts bit-identically!
    if (c.b32 == 0) {
        for (int i = 0; i < rr; ++i) {
            if (ids_ref[size_t(i)] != ids_tst.ptr[i]) {
                err = std::string(c.name) + " d_ids mismatch at " + std::to_string(i)
                    + " ref=" + std::to_string(ids_ref[size_t(i)]) + " got=" + std::to_string(ids_tst.ptr[i]);
                return false;
            }
        }
        // Softmax weights match within 1 ULP (or exact) since inline uses warp shfl sum while batch uses pairwise tree
        for (int i = 0; i < rr; ++i) {
            float diff = std::fabs(wts_ref[size_t(i)] - wts_tst.ptr[i]);
            if (!(diff <= 1e-6f)) {
                err = std::string(c.name) + " d_wts mismatch at " + std::to_string(i)
                    + " ref=" + std::to_string(wts_ref[size_t(i)]) + " got=" + std::to_string(wts_tst.ptr[i]);
                return false;
            }
        }
    }

    if (!bit_eq_f(h_ref.data(), h_tst.data(), h_ref.size(), err, (std::string(c.name) + ".h_buf").c_str()))
        return false;
    if (c.has_shared) {
        if (!bit_eq_f(sh_h_ref.data(), sh_h_tst.data(), sh_h_ref.size(), err, (std::string(c.name) + ".sh_h_buf").c_str()))
            return false;
    }
    return true;
}

int main(int argc, char** argv) {
    auto rt = std::make_unique<CtaRuntime>();
    cta = rt.get();
    const int nc = int(sizeof(kMoeCases) / sizeof(kMoeCases[0]));
    int beg = 0, end = nc;
    if (argc >= 2) {
        int s = std::atoi(argv[1]);
        if (s < 0 || s >= nc) return 2;
        beg = s; end = s + 1;
    }
    for (int i = beg; i < end; ++i) {
        std::string err;
        try {
            if (!run_moe_case(kMoeCases[i], err)) {
                std::fprintf(stderr, "FAIL moe[%d] %s: %s\n", i, kMoeCases[i].name, err.c_str());
                return 1;
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "EXC moe[%d] %s: %s\n", i, kMoeCases[i].name, ex.what());
            return 1;
        }
    }
    return 0;
}
'''

    return COMMON_CPP_HEAD + CTA_SIM_CPP + route_u32 + "\n" + shfl_u64 + "\n" + route_inst + "\n" + gu_ref_inst + "\n" + gu_inst + "\n" + driver


# ============================================================================
# 5. Main Adversarial Unit Test Suite
# ============================================================================

class TestWaveCdm10aWoMulsigMoe(unittest.TestCase):
    src_u4: str
    hdr_u4: str
    src_repack: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.src_u4 = SRC_U4.read_text(encoding="utf-8")
        cls.hdr_u4 = HDR_U4.read_text(encoding="utf-8")
        cls.src_repack = SRC_REPACK.read_text(encoding="utf-8")

    def _compile_env_probe(self, src_text: str, env_name: str, tag: str) -> pathlib.Path:
        frag, expr = extract_env_probe_snippet(src_text, env_name)
        if expr.endswith("()"):
            cpp = (
                COMMON_CPP_HEAD
                + frag
                + f'\nint main() {{ std::printf("%d\\n", {expr} ? 1 : 0); return 0; }}\n'
            )
        else:
            cpp = (
                COMMON_CPP_HEAD
                + "int main() {\n"
                + frag
                + f'\n  std::printf("%d\\n", {expr} ? 1 : 0);\n  return 0;\n}}\n'
            )
        return compile_cached_cpp(cpp, tag)

    def _run_env_probe(self, exe: pathlib.Path, env_name: str, val: str | None) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        if val is None:
            env.pop(env_name, None)
        else:
            env[env_name] = val
        return subprocess.run([str(exe)], env=env, text=True, capture_output=True, timeout=15)

    def _run_dispatch(self, exe: pathlib.Path, env_over: dict[str, str | None], args: list[str]) -> dict:
        env = os.environ.copy()
        for k in (
            ENV_WO, ENV_MULSIG, ENV_MOE_INLINE, ENV_MOE_LAYOUT,
            "HERD_MUSA_WO_PREQ_MIN_ROWS", "HERD_MUSA_MULSIG_128CTA",
            "HERD_MUSA_DENSE_256CTA", "HERD_MUSA_DENSE_128CTA",
        ):
            env.pop(k, None)
        for k, v in env_over.items():
            if v is not None:
                env[k] = v
        p = subprocess.run([str(exe)] + args, env=env, text=True, capture_output=True, timeout=15)
        self.assertEqual(p.returncode, 0, f"dispatch harness failed ({args}): {p.stderr}")
        return json.loads(p.stdout.strip())

    # ------------------------------------------------------------------------
    # R1: Fail-Closed Env Parsers + Host Dispatch CCT Matrix
    # ------------------------------------------------------------------------
    def test_r1_env_fail_closed_and_host_dispatch_cct(self) -> None:
        # Part A: Fail-closed table for HERD_MUSA_WO_256CTA_INLINE & HERD_MUSA_MULSIG_256CTA_INLINE (default-OFF opt-in "1")
        strict_table = [
            (None,    "0"),
            ("1",     "1"),
            ("0",     "0"),
            ("",      "ABORT"),
            ("2",     "ABORT"),
            ("true",  "ABORT"),
            ("yes",   "ABORT"),
            ("false", "ABORT"),
            ("01",    "ABORT"),
            ("10",    "ABORT"),
            (" 1",    "ABORT"),
        ]
        for env_name, tag in ((ENV_WO, "env_wo"), (ENV_MULSIG, "env_mulsig")):
            exe = self._compile_env_probe(self.src_u4, env_name, tag)
            for raw_val, expected in strict_table:
                p = self._run_env_probe(exe, env_name, raw_val)
                if expected == "ABORT":
                    self.assertNotEqual(
                        p.returncode, 0,
                        f"[{ORDERED_REQS[0]}] {env_name}={raw_val!r} did not fail-closed abort!",
                    )
                    self.assertIn(
                        env_name, p.stderr,
                        f"[{ORDERED_REQS[0]}] {env_name}={raw_val!r} abort stderr missing var name: {p.stderr!r}",
                    )
                else:
                    self.assertEqual(p.returncode, 0, f"{env_name}={raw_val!r} failed: {p.stderr}")
                    self.assertEqual(p.stdout.strip(), expected, f"{env_name}={raw_val!r} mismatch")

        # Existing HERD_MUSA_MOE_DEDUP_INLINE_ROUTE MUST stay default-OFF to protect m5b/n18a1 regressions
        moe_env_exe = self._compile_env_probe(self.src_u4, ENV_MOE_INLINE, "env_moe_inline")
        for raw_val, expected in ((None, "0"), ("0", "0"), ("1", "1")):
            p = self._run_env_probe(moe_env_exe, ENV_MOE_INLINE, raw_val)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(p.stdout.strip(), expected, f"{ENV_MOE_INLINE}={raw_val!r} broke default-OFF contract")

        # Part B: Constrained Combinatorial Dispatch Matrix
        disp_exe = compile_cached_cpp(
            build_dispatch_harness_cpp(self.src_u4, self.hdr_u4, mutant=None),
            "cdm10a_dispatch_base",
        )

        # Compact table: (cid, req, env, argv, expected_ret, matcher_fn)
        def expect_single_inline(t_arg: str, grid_x: int):
            def _chk(cid: str, res: dict):
                ls = res["launches"]
                self.assertEqual(len(ls), 1, f"[{cid}] expected 1 inline launch, got {ls}")
                self.assertEqual(ls[0]["k"], INLINE_256CTA_KERNEL, f"[{cid}] wrong kernel: {ls}")
                self.assertEqual(ls[0]["t"].replace(" ", ""), t_arg, f"[{cid}] wrong template arg: {ls}")
                self.assertEqual(ls[0]["g"], [grid_x, 1, 1], f"[{cid}] wrong grid: {ls}")
                self.assertEqual(ls[0]["b"], 256, f"[{cid}] wrong block size: {ls}")
            return _chk

        def expect_no_inline_and_valid(forbidden_k: str, required_k: str | None = None):
            def _chk(cid: str, res: dict):
                ls = res["launches"]
                ks = [e["k"] for e in ls]
                self.assertNotIn(forbidden_k, ks, f"[{cid}] unexpectedly hit {forbidden_k}: {ls}")
                if required_k is not None:
                    self.assertIn(required_k, ks, f"[{cid}] expected fallback {required_k}, got {ls}")
            return _chk

        def expect_moe_inline_gu(t_arg: str):
            def _chk(cid: str, res: dict):
                ls = res["launches"]
                self.assertEqual(len(ls), 1, f"[{cid}] expected 1 inline MoE GU launch, got {ls}")
                self.assertEqual(ls[0]["k"], MOE_GU_KERNEL, f"[{cid}] wrong kernel: {ls}")
                self.assertEqual(ls[0]["t"].replace(" ", ""), t_arg, f"[{cid}] wrong targs: {ls}")
            return _chk

        dispatch_rows = [
            # --- imma_u4_dense_decode ---
            ("d00_wo_r2_default_unset_fb",   {}, ["dense", "2", "4096", "2048", "2048", "0", "0", "0"], 1, expect_no_inline_and_valid(INLINE_256CTA_KERNEL, "imma_quant_compact_u8")),
            ("d01_wo_r2_optin_inline",       {ENV_WO: "1"}, ["dense", "2", "4096", "2048", "2048", "0", "0", "0"], 1, expect_single_inline("false", 256)),
            ("d02_wo_r2_npad1024_edge",      {ENV_WO: "1"}, ["dense", "2", "4096", "1000", "1024", "0", "0", "0"], 1, expect_single_inline("false", 128)),
            ("d03_wo_r2_npad4096_edge",      {ENV_WO: "1"}, ["dense", "2", "4096", "4096", "4096", "0", "0", "0"], 1, expect_single_inline("false", 512)),
            ("d04_wo_r2_env0_fallback",      {ENV_WO: "0"}, ["dense", "2", "4096", "2048", "2048", "0", "0", "0"], 1, expect_no_inline_and_valid(INLINE_256CTA_KERNEL, "imma_quant_compact_u8")),
            ("d05_wo_r2_lmhead_no_hijack",   {ENV_WO: "1"}, ["dense", "2", "4096", "248320", "248320", "0", "0", "0"], 1, expect_no_inline_and_valid(INLINE_256CTA_KERNEL, "imma_quant_compact_u8")),
            ("d05b_wo_r2_npad4160_no_hijack",{ENV_WO: "1"}, ["dense", "2", "4096", "4160", "4160", "0", "0", "0"], 1, expect_no_inline_and_valid(INLINE_256CTA_KERNEL, "imma_quant_compact_u8")),
            ("d06_wo_r2_npad512_fallback",   {ENV_WO: "1"}, ["dense", "2", "4096", "512", "512", "0", "0", "0"], 1, expect_no_inline_and_valid(INLINE_256CTA_KERNEL, "imma_quant_compact_u8")),
            ("d07_wo_r2_smooth_fallback",    {ENV_WO: "1"}, ["dense", "2", "4096", "2048", "2048", "256", "0", "0"], 1, expect_no_inline_and_valid(INLINE_256CTA_KERNEL, "imma_quant_compact_u8")),
            ("d08_wo_r2_xq_nonnull_fallback",{ENV_WO: "1"}, ["dense", "2", "4096", "2048", "2048", "0", "1", "0"], 1, expect_no_inline_and_valid(INLINE_256CTA_KERNEL, "imma_u4_c64_fw512_sk2_inline_q81_4096_r2_kernel")),
            ("d09_wo_r2_misaligned_fallback",{ENV_WO: "1"}, ["dense", "2", "4096", "2048", "2048", "0", "0", "1"], 1, expect_no_inline_and_valid(INLINE_256CTA_KERNEL, "imma_quant_compact_u8")),
            ("d10_wo_r2_nin2048_fallback",   {ENV_WO: "1"}, ["dense", "2", "2048", "2048", "2048", "0", "0", "0"], 1, expect_no_inline_and_valid(INLINE_256CTA_KERNEL, "imma_quant_compact_u8")),
            ("d11_wo_r1_fallback",           {ENV_WO: "1"}, ["dense", "1", "4096", "2048", "2048", "0", "0", "0"], 1, expect_no_inline_and_valid(INLINE_256CTA_KERNEL, "imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel")),
            ("d12_wo_r4_fallback",           {ENV_WO: "1"}, ["dense", "4", "4096", "2048", "2048", "0", "0", "0"], 1, expect_no_inline_and_valid(INLINE_256CTA_KERNEL, "imma_quant_compact_u8")),
            # --- imma_u4_dense_decode_mulsig ---
            ("m00_mulsig_r2_default_unset_fb", {}, ["mulsig", "2", "2048", "2048", "0", "0"], 1, expect_no_inline_and_valid(INLINE_256CTA_KERNEL, MULSIG_QUANT_KERNEL)),
            ("m01_mulsig_r2_optin_inline",   {ENV_MULSIG: "1"}, ["mulsig", "2", "2048", "2048", "0", "0"], 1, expect_single_inline("true", 256)),
            ("m02_mulsig_r2_npad4096_edge",  {ENV_MULSIG: "1"}, ["mulsig", "2", "4093", "4096", "0", "0"], 1, expect_single_inline("true", 512)),
            ("m03_mulsig_r2_env0_fallback",  {ENV_MULSIG: "0"}, ["mulsig", "2", "2048", "2048", "0", "0"], 1, expect_no_inline_and_valid(INLINE_256CTA_KERNEL, MULSIG_QUANT_KERNEL)),
            ("m04_mulsig_r2_128cta0_legacy", {"HERD_MUSA_MULSIG_128CTA": "0", ENV_MULSIG: "1"}, ["mulsig", "2", "2048", "2048", "0", "0"], 1, expect_no_inline_and_valid(INLINE_256CTA_KERNEL, "imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel")),
            ("m05_mulsig_r2_npad8192_fb",    {ENV_MULSIG: "1"}, ["mulsig", "2", "8192", "8192", "0", "0"], 1, expect_no_inline_and_valid(INLINE_256CTA_KERNEL, MULSIG_QUANT_KERNEL)),
            ("m06_mulsig_r1_legacy",         {ENV_MULSIG: "1"}, ["mulsig", "1", "2048", "2048", "0", "0"], 1, expect_no_inline_and_valid(INLINE_256CTA_KERNEL, "imma_u4_c64_fw512_sk2_inline_mulsig_4096_r1_kernel")),
            ("m07_mulsig_misaligned_reject", {ENV_MULSIG: "1"}, ["mulsig", "2", "2048", "2048", "1", "0"], 0, lambda cid, r: self.assertEqual(r["launches"], [], cid)),
            # --- imma_launch_moe_dedup_rN<2> with HERD_MUSA_MOE_DEDUP_INLINE_ROUTE=1 ---
            ("g01_moe_sh1_split1_default",   {ENV_MOE_INLINE: "1"}, ["moe_r2", "1"], 1, expect_moe_inline_gu("2,true,true,true")),
            ("g02_moe_sh0_split1_default",   {ENV_MOE_INLINE: "1"}, ["moe_r2", "0"], 1, expect_moe_inline_gu("2,false,true,true")),
            ("g03_moe_sh1_split0_layout0",   {ENV_MOE_INLINE: "1", ENV_MOE_LAYOUT: "0"}, ["moe_r2", "1"], 1, expect_moe_inline_gu("2,true,true,false")),
            ("g04_moe_sh0_split0_layout0",   {ENV_MOE_INLINE: "1", ENV_MOE_LAYOUT: "0"}, ["moe_r2", "0"], 1, expect_moe_inline_gu("2,false,true,false")),
        ]
        for cid, env_over, argv, exp_ret, checker in dispatch_rows:
            res = self._run_dispatch(disp_exe, env_over, argv)
            self.assertEqual(res["ret"], exp_ret, f"[{cid}] ret mismatch: {res}")
            checker(cid, res)

    # ------------------------------------------------------------------------
    # R2: SMEM <= 3,072 B ELF Cliff & Static Resource Invariants
    # ------------------------------------------------------------------------
    def test_r2_smem_cliff_bounds_and_static_invariants(self) -> None:
        inl_src = extract_definition(self.src_u4, INLINE_256CTA_KERNEL)
        inl_clean = strip_comments(inl_src)
        self.assertIn("__launch_bounds__(256, 4)", inl_clean, f"{INLINE_256CTA_KERNEL} missing __launch_bounds__(256, 4)")
        self.assertIsNone(re.search(r"\batomic[A-Za-z0-9_]*\s*\(", inl_clean), f"{INLINE_256CTA_KERNEL} must have 0 atomics")
        self.assertRegex(inl_clean, r"template\s*<\s*bool\s+\w+\s*>", f"{INLINE_256CTA_KERNEL} must be template<bool WITH_MULSIG>")

        # Zero local stack arrays outside __shared__ (catches 1-pass `float4 v[4]` / `uint32_t q[4]` register spill!)
        no_shared = re.sub(
            r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+(?:union|struct)\s*\{[^}]*\}\s*\w+\s*;|"
            r"(?:alignas\s*\([^)]*\)\s*)?__shared__[^;]+;",
            "",
            inl_clean,
            flags=re.DOTALL,
        )
        local_arrs = re.findall(
            r"(?:const\s+)?(?:float4|uint4|uint2|float|uint32_t|int32_t|int|unsigned)\s+\w+\s*\[[^\]]+\]\s*(?:=[^;]*)?;",
            no_shared,
        )
        self.assertEqual(local_arrs, [], f"{INLINE_256CTA_KERNEL} has stack array spill risk (violates 2-pass Strategy 1A): {local_arrs}")

        # Measure real raw sizeof of all __shared__ declarations via g++
        sdecls = extract_shared_decls(inl_src)
        self.assertTrue(sdecls, f"No __shared__ declarations in {INLINE_256CTA_KERNEL}")
        stripped_decls = [re.sub(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+", "", d) for d in sdecls]
        probe_cpp = (
            "#include <cstdint>\n#include <cstdio>\n"
            "struct SmemProbe {\n  " + "\n  ".join(stripped_decls) + "\n};\n"
            'int main() { std::printf("%zu\\n", sizeof(SmemProbe)); return 0; }\n'
        )
        exe = compile_cached_cpp(probe_cpp, "cdm10a_smem_probe")
        sm_bytes = int(subprocess.run([str(exe)], text=True, capture_output=True, check=True).stdout.strip())
        self.assertLessEqual(sm_bytes, 2112, f"{INLINE_256CTA_KERNEL} raw SMEM {sm_bytes} B > 2112 B budget")
        self.assertLessEqual(sm_bytes + 560, 3072, f"{INLINE_256CTA_KERNEL} ELF SMEM {sm_bytes}+560 > 3072 B cliff")

        # MoE GU static invariants: relaxed static_assert + no pre-loop live `uint4 u` in !SPLIT_PROJ
        moe_src = extract_definition(self.src_u4, MOE_GU_KERNEL)
        moe_clean = strip_comments(moe_src)
        self.assertIsNone(re.search(r"\batomic[A-Za-z0-9_]*\s*\(", moe_clean), f"{MOE_GU_KERNEL} must have 0 atomics")
        self.assertNotRegex(
            moe_clean,
            r"static_assert\s*\(\s*!SPLIT_PROJ\s*\|\|\s*\(\s*R\s*==\s*2\s*&&\s*!INLINE_TOP8\s*\)\s*\)",
            f"{MOE_GU_KERNEL} still forbids SPLIT_PROJ && INLINE_TOP8!",
        )
        self.assertRegex(
            moe_clean,
            r"static_assert\s*\(\s*!SPLIT_PROJ\s*\|\|\s*R\s*==\s*2\s*\)",
            f"{MOE_GU_KERNEL} missing relaxed static_assert(!SPLIT_PROJ || R == 2)",
        )
        # Ensure `uint4 u = SPLIT_PROJ ? uint4{} : wup[0];` is NOT hoisted outside the pass loop!
        self.assertNotRegex(
            moe_clean,
            r"uint4\s+u\s*=\s*SPLIT_PROJ\s*\?\s*uint4\s*\{\s*\}\s*:\s*wup\s*\[\s*0\s*\]\s*;",
            f"{MOE_GU_KERNEL} still hoists `uint4 u = SPLIT_PROJ ? uint4{{}} : wup[0]` outside K-loop (+4 VGPR bloat)!",
        )

    # ------------------------------------------------------------------------
    # R3: Live 256/512-lane ucontext CTA + TrackedSmem + MMU 0-ULP Witnesses
    # ------------------------------------------------------------------------
    def test_r3_live_cta256_0ulp_and_smem_race_witness(self) -> None:
        # Part A: imma_u4_c64_inline_quant_256cta_r2_kernel<false/true> (10 CCT rows)
        inl_exe = compile_cached_cpp(
            build_inline_256cta_witness_cpp(self.src_u4, self.src_repack, mutant=None),
            "cdm10a_inline256_cta_base",
        )
        for idx in range(10):
            p = subprocess.run([str(inl_exe), str(idx)], text=True, capture_output=True, timeout=30)
            self.assertEqual(
                p.returncode, 0,
                f"[{ORDERED_REQS[3]}] inline_256cta row {idx} failed (rc={p.returncode}): {p.stderr}",
            )

        # Part B: imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, HAS_SHARED, true, SPLIT_PROJ> (8 CCT rows)
        moe_exe = compile_cached_cpp(
            build_moe_gu_inline_witness_cpp(self.src_u4, mutant=None),
            "cdm10a_moe_inline_cta_base",
        )
        for idx in range(8):
            p = subprocess.run([str(moe_exe), str(idx)], text=True, capture_output=True, timeout=30)
            self.assertEqual(
                p.returncode, 0,
                f"[{ORDERED_REQS[4]}] moe_inline_gu row {idx} failed (rc={p.returncode}): {p.stderr}",
            )

    # ------------------------------------------------------------------------
    # R4: 10 Adversarial Single-Fault Mutants (ALL MUST BE KILLED)
    # ------------------------------------------------------------------------
    def test_r4_adversarial_single_fault_mutants(self) -> None:
        # M1 & M2: Relaxing fail-closed env abort MUST be caught
        for mname, env_name, bad_val in (
            ("M1_relax_wo_env_failclosed", ENV_WO, "2"),
            ("M2_relax_mulsig_env_failclosed", ENV_MULSIG, "yes"),
        ):
            frag, expr = extract_env_probe_snippet(self.src_u4, env_name)
            mut_frag = mutate_once(
                frag,
                r"std::abort\s*\(\s*\)\s*;",
                "return true;",
                mname,
            )
            mut_src = self.src_u4.replace(frag, mut_frag, 1)
            exe = self._compile_env_probe(mut_src, env_name, f"mut_{mname}")
            p = self._run_env_probe(exe, env_name, bad_val)
            self.assertEqual(p.returncode, 0, f"{mname}: mutated binary unexpectedly aborted (mutant not active)")

        # M3a, M3b, M4, M4b, M5, M7: inline_256cta CTA + MMU mutants
        inline_mutants = [
            ("M3a_wo_zero_row_uninit_smem",          1, {1},               "SMEM_UNINIT_READ"), # wo_both_zero_rows
            ("M3b_wo_xsum_bias_shift_corrupt",       0, {1},               "mismatch"),         # wo_normal_2048_b0
            ("M4_wo_drop_wsum_sra_barrier",          0, {1},               "SMEM_"),            # wo_normal_2048_b0 -> race
            ("M4b_wo_drop_smeta_wmax_barrier",       0, {1},               "SMEM_"),            # wo_normal_2048_b0 -> raw/uninit
            ("M5_mulsig_wrong_qg_stride_or_offset",  5, {1},               "mismatch"),         # mulsig_normal_2048_b0
            ("M7_wo_oob_logical_n_out_guard",        4, {-signal.SIGSEGV}, ""),                 # wo_tail_non_mult8_mmu -> SIGSEGV
        ]
        for mname, row_idx, exp_rcs, exp_sub in inline_mutants:
            exe = compile_cached_cpp(
                build_inline_256cta_witness_cpp(self.src_u4, self.src_repack, mutant=mname),
                f"mut_{mname}",
            )
            p = subprocess.run([str(exe), str(row_idx)], text=True, capture_output=True, timeout=30)
            self.assertIn(
                p.returncode, exp_rcs,
                f"Mutant {mname} SURVIVED row={row_idx}! rc={p.returncode}, exp={exp_rcs}, stderr={p.stderr!r}",
            )
            if exp_sub:
                self.assertIn(exp_sub, p.stderr, f"Mutant {mname} failed for wrong reason: {p.stderr!r}")

        # M6: lm_head n_pad > 4096 hijack mutant (with opt-in HERD_MUSA_WO_256CTA_INLINE=1)
        m6_exe = compile_cached_cpp(
            build_dispatch_harness_cpp(self.src_u4, self.hdr_u4, mutant="M6_wo_hijack_lmhead_npad_gt4096"),
            "mut_M6_lmhead",
        )
        m6_res = self._run_dispatch(m6_exe, {ENV_WO: "1"}, ["dense", "2", "4096", "248320", "248320", "0", "0", "0"])
        ks = [e["k"] for e in m6_res["launches"]]
        self.assertIn(INLINE_256CTA_KERNEL, ks, f"M6 mutant did not trigger lm_head hijack as expected: {m6_res}")

        # M8, M9, M10: MoE inline Top-8 + SPLIT_PROJ CTA & MMU mutants
        moe_mutants = [
            ("M8_moe_split_inline_drop_selected_barrier", 1, {1},               "SMEM_"),    # sh0_sp1_overlap_ties -> WAR/RAW race on s_ti_u
            ("M9_moe_inline_corrupt_dids_write",          7, {-signal.SIGSEGV}, ""),         # sh1_sp1_nonleader_ro_mmu -> SIGSEGV
            ("M10_moe_nonsplit_drop_wup_advance",         0, {1},               "mismatch"), # sh0_sp0_overlap_ties -> bit mismatch
        ]
        for mname, row_idx, exp_rcs, exp_sub in moe_mutants:
            exe = compile_cached_cpp(
                build_moe_gu_inline_witness_cpp(self.src_u4, mutant=mname),
                f"mut_{mname}",
            )
            p = subprocess.run([str(exe), str(row_idx)], text=True, capture_output=True, timeout=30)
            self.assertIn(
                p.returncode, exp_rcs,
                f"Mutant {mname} SURVIVED row={row_idx}! rc={p.returncode}, exp={exp_rcs}, stderr={p.stderr!r}",
            )
            if exp_sub:
                self.assertIn(exp_sub, p.stderr, f"Mutant {mname} failed for wrong reason: {p.stderr!r}")


if __name__ == "__main__":
    unittest.main()
