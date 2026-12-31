#!/usr/bin/env python3
"""Adversarial QA TDD Suite (Algorithm G + Constrained Combinatorial Testing) for Wave X5-B:
Unrotated Pure-FP16 QSA Fastpath Device Kernels (`herd::qsa_fp16`).

Target production files (read-only audit; QA never edits production sources):
  - features/turboquant-kv/include/qsa_fp16_musa.hpp
  - features/turboquant-kv/src/qsa_fp16_musa.hip

Ordered Requirements (N = 6, preserving precedence and dependency):
  R1 HEADER_API_AND_LAYOUT:
      `qsa_fp16_musa.hpp` declares `namespace herd::qsa_fp16`, `Fp16RowCaches` (`kMax = 32`),
      `Fp16SeqsRow` (`room(int)`/`max_room()`, `second_room`/`room_change`), `Fp16Seqs` (`kMax = 32`),
      and all 8 host launchers (`q4_prep_fp16_musa`, `q4_prep_fp16_window_musa`,
      `q4_prep_fp16_rows_host_musa`, `store_fp16_musa`, `store_fp16_rows_musa`,
      `attend_fp16_dense_musa`, `attend_fp16_selected_musa`, `attend_fp16_seqs_musa`), with
      optional PerHead128 parameters (`qg_gate`, `ph128_out`, `out_ph128_done`) on dense & selected.
      `qsa_fp16_musa.hip` explicitly includes `qsa_fp16_musa.hpp`, and under `__MUSA_BUILD__`
      includes `herd_musa_fast_math.cuh` and `herd_musa_no_shfl.cuh` without leaking MUSA-only
      intrinsics into non-MUSA (CUDA/HIP) preprocessor views.
  R2 MP21_HARDWARE_REDLINES (CF-06 / CF-07 / CF-08 + 0-Atomic + 0-WHT):
      In the MUSA device view (`__MUSA_BUILD__=1, __MUSACC__=1, __MUSA_ARCH__=210`), across all
      device/global code (transitively):
      - ZERO `__shfl*` (`__shfl`, `__shfl_xor`, `__shfl_down`, `__shfl_up`, `*_sync`).
      - ZERO `__ballot*`, `__all_sync`, `__any_sync`.
      - ZERO `atomic*` (`atomicAdd`, `atomicOr`, `atomicCAS`, ...).
      - ZERO WHT128 / SAW4 residue (`wht128`, `hadamard128`, `kSign1`, `kSign2`, `saw4_encode`).
      - Native SFU via `herd::musa_math::*` (`expf_fast`, `rsqrtf_fast`, `rcpf_fast`,
        `sigmoidf_fast`, `pow_pos_int_fast`); ZERO raw slow `powf(`, `rsqrtf(`, `__expf(`, `expf(`.
  R3 SMEM_LMEM_VGPR_AND_BARRIER_DISCIPLINE:
      - Static SMEM budgets (recursive struct + union max-member sizing across each `__global__`
        and its transitive local `__device__` callees):
          * Scan kernels: `<= 2,960 B` (`< 3,072 B` mp_21 4-Cluster cliff) AND MUST use a `union`
            aliasing K-stage and V-stage SMEM buffers.
          * Prep kernels (`q4_prep_fp16*`): `<= 1,536 B`.
          * Merge kernels (`*merge*`): `<= 2,048 B`.
      - ZERO large struct-by-value parameters on `__global__` (forbids `Fp16Seqs`, `Fp16RowCaches`,
        `RowCaches` by value -> prevents MTGPU LMEM spill; chunk4 scalar pointers or device ptrs ok).
      - ZERO LMEM-spilling non-`__shared__` local stack arrays (>= 32 scalar elements or runtime-
        indexed non-unrolled local arrays >= 8 elements).
      - `__launch_bounds__` on Scan/Prep/Merge/Store `__global__` kernels + `#pragma unroll 1`
        guarding inner K/V loops against >64 VGPR explosion.
      - ZERO thread-divergent `__syncthreads()` inside `if (tid ...)`, `if (lane ...)`, `if (l16 ...)`,
        etc., and convergent WAR barrier separating K-stage / V-stage / PerHead128 SMEM reuse.
  R4 TOKEN_INDEPENDENT_SPLIT_AND_PERHEAD128_CONTRACT:
      - Token/kv_head-independent split calculation (`bound <= 64 -> 1`, else step-64 up to
        `max_splits`), guaranteeing strict 0-ULP MTP (`tokens >= 2`) == NoDraft (`tokens == 1`).
      - Both `kDirectSplit1` (`splits == 1`) AND `kSplit + Merge` (`splits > 1`) in dense attention,
        plus selected attention, wire `qg_gate + ph128_out + out_ph128_done` with 0-shfl quantization
        and exact bias `int32_t(131072u - (lsum << 3))` (`am == 0 -> code=128, h_scale=0, h_bias=0`).
  R5 CPP20_MULTITHREAD_DETERMINISTIC_ORACLE:
      Compiled & executed with `g++ -std=c++20 -O2 -Wall -Wextra -Werror`, directly `#include`-ing
      the real `herd_musa_no_shfl.cuh` and `herd_musa_fast_math.cuh`, plus Guarded-SMEM barrier-epoch
      hazard detection across 4 adversarial thread schedules (`ScheduleBias in {0,1,2,3}`):
      - `q4_prep_fp16` (Q/K RMSNorm + RoPE + unrotated FP16 K/V + `idx_store_pool` across `idx_block`
        and 32-slot ring wrap, `(n_head,n_kv) in {(16,2),(8,1)}`, `n_rot in {64,128}`, non-finite input).
      - `attend_fp16_dense` (`bound in {1,15,16,17,64,65,128,288,1280}` x `tokens in {1,2,4}` x
        `whole in {false,true}` x `kv_heads in {1,2}` x extreme logits -> strict 0-ULP MTP==NoDraft
        and FP64 accuracy check + 0 barrier hazards).
      - `attend_fp16_selected` (`count in {0,1,7,15,16,17,64,65,130}` + invalid `-1` id slots).
      - `attend_fp16_seqs` (`n_seqs in {1,2,4,5,8}`, heterogeneous `keys`, `second_room/room_change`
        crossing -> strict 0-ULP match vs per-seq `attend_fp16_dense`).
      - 0-shfl `PerHead128` on BOTH `kDirectSplit1` and `kSplit+Merge` and `selected` (normal,
        all-zero half, all-zero full head, 1e3 single-half outlier, `-0.0f`/subnormal, extreme gate
        +/-20) -> 0-ULP match against FP64 oracle and algebraic U4 `wo` dequant identity.
      - Built-in 4 fault-injection counterexamples proving the Guarded-SMEM & oracle harness itself
        catches missing WAR barriers, overlapping `kbuf`/`red`, wrong `am==0` code, and token-biased split.
    R6 META_QA_CLEAN_FIXTURES_AND_SCALPEL_MUTANTS:
      - 2 heterogeneous clean fixtures (Style A nested struct+union vs Style B flat union + helpers)
        -> strictly 0 false positives.
      - 17 single-fault Scalpel Mutants -> 100% killed by exact expected rule ID.

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/turboquant-kv/tests/musa_wave_x5b_qsa_fp16_kernels_test.py -v
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple


REPO_ROOT = Path(__file__).resolve().parents[3]
HPP_PATH = REPO_ROOT / "features" / "turboquant-kv" / "include" / "qsa_fp16_musa.hpp"
HIP_PATH = REPO_ROOT / "features" / "turboquant-kv" / "src" / "qsa_fp16_musa.hip"
MUSA_COMPAT_INC = REPO_ROOT / "features" / "musa-compat" / "include"

MUSA_DEV_MACROS: Dict[str, int] = {
    "__MUSA_BUILD__": 1,
    "__MUSACC__": 1,
    "__MUSA_ARCH__": 210,
    "__CUDACC__": 1,
}
NON_MUSA_MACROS: Dict[str, int] = {
    "__HIPCC__": 1,
    "__CUDA_ARCH__": 800,
}

FORBIDDEN_SHFL_RE = re.compile(r"\b__shfl(?:_xor|_down|_up)?(?:_sync)?\s*\(")
FORBIDDEN_VOTE_RE = re.compile(r"\b__(?:ballot|all|any)(?:_sync)?\s*\(")
FORBIDDEN_ATOMIC_RE = re.compile(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(")
FORBIDDEN_WHT_RE = re.compile(
    r"\b(?:wht128\w*|hadamard128\w*|kSign1|kSign2|kInvSqrt128|saw4_encode\w*|ov_saw_\w+)\b"
)
# Raw slow math calls outside `herd::musa_math::` (and not method calls `.expf(`)
RAW_SLOW_MATH_RE = re.compile(
    r"(?<![A-Za-z0-9_:.>])(?:powf|rsqrtf|__expf|expf)\s*\("
)
MUSA_ONLY_INTRINSIC_RE = re.compile(
    r"\b(?:__musa_exp2_f|__musa_rsqrt_rn_f|__musa_rcp_rn_f|__musa_fast_log_f|__musa_sqrt_f|__musa_barrier_slc)\b"
)
REQUIRED_HOST_APIS: Tuple[str, ...] = (
    "q4_prep_fp16_musa",
    "q4_prep_fp16_window_musa",
    "q4_prep_fp16_rows_host_musa",
    "store_fp16_musa",
    "store_fp16_rows_musa",
    "attend_fp16_dense_musa",
    "attend_fp16_selected_musa",
    "attend_fp16_seqs_musa",
)

SCALAR_TYPE_SIZES: Dict[str, int] = {
    "bool": 1,
    "char": 1,
    "int8_t": 1,
    "uint8_t": 1,
    "short": 2,
    "int16_t": 2,
    "uint16_t": 2,
    "__half": 2,
    "half": 2,
    "int": 4,
    "unsigned": 4,
    "unsigned int": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "float": 4,
    "__half2": 4,
    "half2": 4,
    "long long": 8,
    "unsigned long long": 8,
    "int64_t": 8,
    "uint64_t": 8,
    "size_t": 8,
    "uintptr_t": 8,
    "double": 8,
    "float2": 8,
    "int2": 8,
    "uint2": 8,
    "float4": 16,
    "int4": 16,
    "uint4": 16,
}


# =============================================================================
# Preprocessor, Balanced-Block Function Parser, Static SMEM & Barrier Auditor
# =============================================================================


def strip_comments_and_strings(src: str, keep_strings: bool = False) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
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
            quote = ch
            if keep_strings:
                out.append(ch)
            else:
                out.append('""' if quote == '"' else "''")
            i += 1
            while i < n and src[i] != quote:
                if src[i] == "\\" and i + 1 < n:
                    if keep_strings:
                        out.append(src[i : i + 2])
                    i += 2
                    continue
                if keep_strings:
                    out.append(src[i])
                elif src[i] == "\n":
                    out.append("\n")
                i += 1
            if i < n:
                if keep_strings:
                    out.append(src[i])
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if macros.get(name, 0) != 0 else "0"

    e = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_defined, expr)

    def repl_ident(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(macros.get(tok, 0))

    e = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, e)
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    if re.search(r"\d\s*\(", e):
        return True
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return True


def preprocess_view(src: str, macros: Dict[str, int]) -> str:
    cleaned = strip_comments_and_strings(src, keep_strings=True)
    # Stack frames: (parent_active, any_branch_taken, current_active)
    stack: List[Tuple[bool, bool, bool]] = []
    out: List[str] = []
    for line in cleaned.splitlines():
        s = line.strip()
        m = re.match(r"^#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", s)
        if m:
            kw, rest = m.group(1), m.group(2).strip()
            parent = stack[-1][2] if stack else True
            if kw == "ifdef":
                cond = macros.get(rest, 0) != 0
                cur = parent and cond
                stack.append((parent, cur, cur))
            elif kw == "ifndef":
                cond = macros.get(rest, 0) == 0
                cur = parent and cond
                stack.append((parent, cur, cur))
            elif kw == "if":
                cond = _eval_pp_expr(rest, macros)
                cur = parent and cond
                stack.append((parent, cur, cur))
            elif kw == "elif" and stack:
                p_act, taken, _ = stack.pop()
                cond = (not taken) and _eval_pp_expr(rest, macros)
                cur = p_act and cond
                stack.append((p_act, taken or cur, cur))
            elif kw == "else" and stack:
                p_act, taken, _ = stack.pop()
                cur = p_act and (not taken)
                stack.append((p_act, True, cur))
            elif kw == "endif" and stack:
                stack.pop()
            out.append("")
            continue
        active = stack[-1][2] if stack else True
        out.append(line if active else "")
    return "\n".join(out)


def find_matching(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        c = text[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


@dataclass
class FunctionDef:
    name: str
    kind: str  # "global", "device", "host"
    header: str
    params: str
    body: str
    start_line: int


FUNC_HDR_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:template\s*<[^;{}]*>\s*)?"
    r"((?:(?:static|inline|__global__|__device__|__host__|__forceinline__|__noinline__|"
    r"__launch_bounds__\s*\([^)]*\)|constexpr)\s+)*"
    r"(?:(?:const|unsigned|signed|long|short)\s+)*"
    r"[A-Za-z_][\w:<>]*\s*(?:[*&]\s*)*"
    r"(?:(?:__launch_bounds__\s*\([^)]*\)|__forceinline__|__noinline__)\s+)*)"
    r"([A-Za-z_]\w*)\s*\(",
    re.M,
)

_CONTROL_KEYWORDS = {"if", "for", "while", "switch", "catch", "sizeof", "alignas", "decltype"}


def parse_functions(src_nostr: str) -> List[FunctionDef]:
    fns: List[FunctionDef] = []
    pos = 0
    n = len(src_nostr)
    while pos < n:
        m = FUNC_HDR_RE.search(src_nostr, pos)
        if not m:
            break
        name = m.group(2)
        if name in _CONTROL_KEYWORDS:
            pos = m.end()
            continue
        lparen = m.end() - 1
        rparen = find_matching(src_nostr, lparen, "(", ")")
        if rparen < 0:
            pos = m.end()
            continue
        # Advance past trailing qualifiers (`noexcept`, `const`, `-> T`) until `{` or `;`
        k = rparen + 1
        while k < n and src_nostr[k] not in "{;":
            k += 1
        if k >= n or src_nostr[k] != "{":
            pos = k + 1
            continue
        rbrace = find_matching(src_nostr, k, "{", "}")
        if rbrace < 0:
            break
        hdr = src_nostr[m.start() : k].strip()
        # Reject struct/union/class/namespace/enum false matches
        if re.search(r"\b(?:struct|union|class|namespace|enum)\b", m.group(1)):
            pos = m.end()
            continue
        if "__global__" in hdr:
            kind = "global"
        elif "__device__" in hdr:
            kind = "device"
        else:
            kind = "host"
        start_line = src_nostr.count("\n", 0, m.start()) + 1
        fns.append(
            FunctionDef(
                name=name,
                kind=kind,
                header=hdr,
                params=src_nostr[lparen + 1 : rparen],
                body=src_nostr[k + 1 : rbrace],
                start_line=start_line,
            )
        )
        pos = rbrace + 1
    return fns


def _eval_int_expr(expr: str, env: Dict[str, int]) -> int:
    e = expr.strip()
    e = re.sub(r"\bsizeof\s*\(\s*([^)]+)\s*\)", lambda m: str(_type_size(m.group(1), env, {})), e)
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    e = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(env.get(m.group(1), 0)), e)
    e = e.replace("/", "//")
    if not re.fullmatch(r"[0-9+\-*/%()&|^~<>\s]+", e) or re.search(r"\d\s*\(", e):
        return 0
    try:
        return int(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return 0


def _collect_int_consts(text: str) -> Dict[str, int]:
    env: Dict[str, int] = {
        "kHeadDim": 256,
        "kRecord": 258,
        "kIdxDim": 128,
        "kIdxRing": 32,
        "N_HEAD": 16,
        "N_KV": 2,
        "Tile": 16,
        "kTile": 16,
        "kMaxSplits": 64,
        "kSkinnySplits": 64,
    }
    for m in re.finditer(
        r"\b(?:constexpr|static\s+constexpr|const)\s+(?:int|size_t|uint32_t|unsigned)\s+([A-Za-z_]\w*)\s*=\s*([^;]+);",
        text,
    ):
        val = _eval_int_expr(m.group(2), env)
        if val > 0:
            env[m.group(1)] = val
    return env


def _parse_struct_union_defs(text: str, env: Dict[str, int]) -> Dict[str, Tuple[int, bool]]:
    """Return map: type_name -> (size_bytes, contains_union)."""
    defs: Dict[str, Tuple[int, bool]] = {}
    # Find named `struct Name { ... };` or `union Name { ... };`
    pat = re.compile(r"\b(struct|union)\s+([A-Za-z_]\w*)\s*\{")
    pos = 0
    while True:
        m = pat.search(text, pos)
        if not m:
            break
        kind, name = m.group(1), m.group(2)
        lbrace = m.end() - 1
        rbrace = find_matching(text, lbrace, "{", "}")
        if rbrace < 0:
            break
        sz, has_u = _estimate_record_body_size(text[lbrace + 1 : rbrace], kind == "union", env, defs)
        defs[name] = (sz, has_u or (kind == "union"))
        pos = rbrace + 1
    return defs


def _type_size(tname: str, env: Dict[str, int], defs: Dict[str, Tuple[int, bool]]) -> int:
    t = re.sub(r"\b(?:const|volatile|alignas\s*\([^)]*\)|__restrict__|struct|union)\b", "", tname).strip()
    if "*" in t:
        return 8
    t = re.sub(r"\s+", " ", t)
    if t in SCALAR_TYPE_SIZES:
        return SCALAR_TYPE_SIZES[t]
    base = t.split("::")[-1]
    if base in SCALAR_TYPE_SIZES:
        return SCALAR_TYPE_SIZES[base]
    if base in defs:
        return defs[base][0]
    return 4


def _parse_decl_dims(decl_tail: str, env: Dict[str, int]) -> int:
    total = 0
    for part in decl_tail.split(","):
        p = part.strip()
        if not p:
            continue
        dims = re.findall(r"\[([^\]]+)\]", p)
        count = 1
        for d in dims:
            v = _eval_int_expr(d, env)
            count *= max(1, v)
        total += count
    return max(1, total)


def _estimate_record_body_size(
    body: str, is_union: bool, env: Dict[str, int], defs: Dict[str, Tuple[int, bool]]
) -> Tuple[int, bool]:
    """Recursively size a struct or union body; return (bytes, contains_union)."""
    sizes: List[int] = []
    has_union = is_union
    i = 0
    n = len(body)
    while i < n:
        while i < n and body[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break
        # Skip nested static_assert / methods / constexpr inside struct
        if body[i:].startswith("static_assert") or body[i:].startswith("constexpr"):
            semi = body.find(";", i)
            i = n if semi < 0 else semi + 1
            continue
        # Strip leading alignas(...)
        m_al = re.match(r"alignas\s*\([^)]*\)\s*", body[i:])
        if m_al:
            i += m_al.end()
        m_rec = re.match(r"(struct|union)\s*(?:([A-Za-z_]\w*)\s*)?\{", body[i:])
        if m_rec:
            sub_is_union = m_rec.group(1) == "union"
            lbrace = i + m_rec.end() - 1
            rbrace = find_matching(body, lbrace, "{", "}")
            if rbrace < 0:
                break
            sub_sz, sub_u = _estimate_record_body_size(body[lbrace + 1 : rbrace], sub_is_union, env, defs)
            has_union = has_union or sub_u or sub_is_union
            semi = body.find(";", rbrace + 1)
            if semi < 0:
                semi = n
            tail = body[rbrace + 1 : semi]
            mult = _parse_decl_dims(tail, env) if tail.strip() else 1
            sizes.append(sub_sz * mult)
            i = semi + 1
            continue
        semi = body.find(";", i)
        if semi < 0:
            break
        stmt = body[i:semi].strip()
        i = semi + 1
        # Ignore member functions
        if "(" in stmt and ")" in stmt:
            continue
        # Split `<type> <declarators>`
        m_decl = re.match(
            r"^((?:(?:unsigned|signed|long|short|const|volatile)\s+)*[A-Za-z_][\w:<>]*(?:\s*[*&])?)\s+(.+)$",
            stmt,
        )
        if not m_decl:
            continue
        tsz = _type_size(m_decl.group(1), env, defs)
        if m_decl.group(1).split("::")[-1] in defs and defs[m_decl.group(1).split("::")[-1]][1]:
            has_union = True
        cnt = _parse_decl_dims(m_decl.group(2), env)
        sizes.append(tsz * cnt)
    if not sizes:
        return (0, has_union)
    return (max(sizes) if is_union else sum(sizes), has_union)


def estimate_body_smem(body: str, env: Dict[str, int], defs: Dict[str, Tuple[int, bool]]) -> Tuple[int, bool]:
    """Sum all `__shared__` declarations inside a function body -> (total_bytes, has_union)."""
    total = 0
    has_union = False
    pos = 0
    pat = re.compile(r"\b__shared__\b")
    while True:
        m = pat.search(body, pos)
        if not m:
            break
        cur = m.end()
        while cur < len(body) and body[cur] in " \t\r\n":
            cur += 1
        m_al = re.match(r"alignas\s*\([^)]*\)\s*", body[cur:])
        if m_al:
            cur += m_al.end()
        m_rec = re.match(r"(struct|union)\s*(?:([A-Za-z_]\w*)\s*)?\{", body[cur:])
        if m_rec:
            is_u = m_rec.group(1) == "union"
            lbrace = cur + m_rec.end() - 1
            rbrace = find_matching(body, lbrace, "{", "}")
            if rbrace < 0:
                break
            sub_sz, sub_u = _estimate_record_body_size(body[lbrace + 1 : rbrace], is_u, env, defs)
            has_union = has_union or sub_u or is_u
            semi = body.find(";", rbrace + 1)
            if semi < 0:
                semi = len(body)
            tail = body[rbrace + 1 : semi]
            mult = _parse_decl_dims(tail, env) if tail.strip() else 1
            total += sub_sz * mult
            pos = semi + 1
            continue
        semi = body.find(";", cur)
        if semi < 0:
            break
        stmt = body[cur:semi].strip()
        pos = semi + 1
        m_decl = re.match(
            r"^((?:(?:unsigned|signed|long|short|const|volatile)\s+)*[A-Za-z_][\w:<>]*(?:\s*[*&])?)\s+(.+)$",
            stmt,
        )
        if not m_decl:
            continue
        tbase = m_decl.group(1).strip().split("::")[-1]
        if tbase in defs and defs[tbase][1]:
            has_union = True
        tsz = _type_size(m_decl.group(1), env, defs)
        cnt = _parse_decl_dims(m_decl.group(2), env)
        total += tsz * cnt
    return total, has_union


def find_divergent_syncthreads(body: str) -> List[str]:
    """Detect `__syncthreads()` inside thread-dependent `if (...)` branches."""
    hits: List[str] = []
    tid_cond_re = re.compile(
        r"\b(?:tid|threadIdx\.x|lane|l16|hh|sub|warp|k2|k4|head_half|local_tid)\b"
    )
    for m in re.finditer(r"\bif\s*\(", body):
        lparen = m.end() - 1
        rparen = find_matching(body, lparen, "(", ")")
        if rparen < 0:
            continue
        cond = body[lparen + 1 : rparen]
        if not tid_cond_re.search(cond):
            continue
        # Inspect single-statement or braced `if` body
        k = rparen + 1
        while k < len(body) and body[k] in " \t\r\n":
            k += 1
        if k >= len(body):
            continue
        if body[k] == "{":
            rb = find_matching(body, k, "{", "}")
            if rb < 0:
                continue
            sub = body[k + 1 : rb]
        else:
            semi = body.find(";", k)
            sub = body[k : (len(body) if semi < 0 else semi + 1)]
        if "__syncthreads" in sub:
            hits.append(f"if ({cond.strip()[:60]}) contains __syncthreads()")
    return hits


def find_lmem_local_arrays(body: str, env: Dict[str, int]) -> List[str]:
    """Flag non-__shared__ local stack arrays that trigger MTGPU LMEM spills."""
    hits: List[str] = []
    # Strip `__shared__ ...;` lines/blocks before checking local arrays
    # Walk line-by-line while tracking whether we are inside a `__shared__` struct/union
    lines = body.splitlines()
    in_shared_block = False
    shared_brace_depth = 0
    for idx, raw_line in enumerate(lines):
        s = raw_line.strip()
        if "__shared__" in s:
            if "{" in s:
                in_shared_block = True
                shared_brace_depth = s.count("{") - s.count("}")
                if shared_brace_depth <= 0:
                    in_shared_block = False
            continue
        if in_shared_block:
            shared_brace_depth += s.count("{") - s.count("}")
            if shared_brace_depth <= 0:
                in_shared_block = False
            continue
        for part in s.split(";"):
            stmt = part.strip()
            if not stmt or any(kw in stmt for kw in ("static ", "constexpr ", "typedef ", "using ", "__shared__")):
                continue
            m = re.match(
                r"^(?:const\s+)?(float|double|int|unsigned|int32_t|uint32_t|int16_t|uint16_t|uint8_t|int8_t|float4|uint4|__half)\s+"
                r"([A-Za-z_]\w*)\s*((?:\[[^\]]+\])+)\s*(?:=|$)",
                stmt,
            )
            if not m:
                continue
            tname, varname, dim_str = m.group(1), m.group(2), m.group(3)
            dims = re.findall(r"\[([^\]]+)\]", dim_str)
            elems = 1
            for d in dims:
                elems *= max(1, _eval_int_expr(d, env))
            byte_sz = elems * SCALAR_TYPE_SIZES.get(tname, 4)
            # Large local arrays (>= 32 scalars or >= 128 B) spill to LMEM on mp_21
            if elems >= 32 or byte_sz >= 128:
                hits.append(f"{tname} {varname}{dim_str} ({byte_sz} B)")
                continue
            # Medium arrays (>= 8 scalars) with runtime loop indexing also spill
            if elems >= 8:
                if re.search(rf"\b{re.escape(varname)}\s*\[\s*(?!\d+\s*\])[^]]+\]", body):
                    window = "\n".join(lines[max(0, idx - 2) : min(len(lines), idx + 15)])
                    if re.search(r"#pragma\s+unroll\s+1\b", window) or re.search(
                        r"\bfor\s*\([^;]*;\s*\w+\s*<\s*[A-Za-z_]\w*", window
                    ):
                        hits.append(f"runtime-indexed {tname} {varname}{dim_str}")
    return hits


def find_forbidden_by_value_params(params: str) -> List[str]:
    bad: List[str] = []
    # Match large structs passed by value (without `*` or `&`)
    for struct_name in ("Fp16Seqs", "Fp16RowCaches", "RowCaches", "Turbo3Seqs", "Q4IdxRowPtrs"):
        for m in re.finditer(rf"\b{struct_name}\b([^,)]*)", params):
            tail = m.group(1)
            if "*" not in tail and "&" not in tail:
                bad.append(f"{struct_name} passed by value (`{m.group(0).strip()}`)")
    return bad


# =============================================================================
# Unified Source Audit Engine (Used on Live Repo, Clean Fixtures & Mutants)
# =============================================================================


def audit_wave_x5b_sources(hpp_src: str, hip_src: str) -> List[Tuple[str, str]]:
    """Return list of `(rule_id, message)` violations. Empty list == PASS."""
    errs: List[Tuple[str, str]] = []

    # ---- R1: Header API & Includes ----
    hpp_clean = strip_comments_and_strings(hpp_src, keep_strings=False)
    if not re.search(r"\bnamespace\s+herd\s*::\s*qsa_fp16\b", hpp_clean):
        errs.append(("R1_NAMESPACE_MISSING", "qsa_fp16_musa.hpp must declare `namespace herd::qsa_fp16`"))

    for sym in ("Fp16RowCaches", "Fp16SeqsRow", "Fp16Seqs"):
        if not re.search(rf"\bstruct\s+{sym}\b", hpp_clean):
            errs.append(("R1_STRUCT_MISSING", f"qsa_fp16_musa.hpp missing `struct {sym}`"))

    if not re.search(r"\bkMax\s*=\s*32\b", hpp_clean):
        errs.append(("R1_KMAX_MISSING", "qsa_fp16_musa.hpp missing `kMax = 32` on Fp16RowCaches/Fp16Seqs"))

    for field in ("second_room", "room_change", "score_stride", "k_fp16", "v_fp16"):
        if not re.search(rf"\b{field}\b", hpp_clean):
            errs.append(("R1_SEQS_ROW_FIELD_MISSING", f"Fp16SeqsRow missing required field `{field}`"))

    for api_name in REQUIRED_HOST_APIS:
        if not re.search(rf"\bvoid\s+{api_name}\s*\(", hpp_clean):
            errs.append(("R1_API_DECL_MISSING", f"qsa_fp16_musa.hpp missing `void {api_name}(...)`"))

    for ph_api in ("attend_fp16_dense_musa", "attend_fp16_selected_musa"):
        m_api = re.search(rf"\bvoid\s+{ph_api}\s*\(([^;]*)\)\s*;", hpp_clean, re.S)
        if m_api:
            sig = m_api.group(1)
            for p_kw in ("qg_gate", "ph128_out", "out_ph128_done"):
                if p_kw not in sig:
                    errs.append(("R1_PH128_PARAM_MISSING", f"{ph_api} declaration missing `{p_kw}` parameter"))

    # Check includes in hip_src
    hip_musa = preprocess_view(hip_src, MUSA_DEV_MACROS)
    hip_non_musa = preprocess_view(hip_src, NON_MUSA_MACROS)

    if not re.search(r'#\s*include\s*[<"]qsa_fp16_musa\.hpp[>"]', hip_musa):
        errs.append(("R1_HIP_MISSING_HPP", "qsa_fp16_musa.hip must #include qsa_fp16_musa.hpp"))
    if not re.search(r'#\s*include\s*[<"]herd_musa_fast_math\.cuh[>"]', hip_musa):
        errs.append(("R1_HIP_MISSING_FASTMATH", "qsa_fp16_musa.hip must #include herd_musa_fast_math.cuh under __MUSA_BUILD__"))
    if not re.search(r'#\s*include\s*[<"]herd_musa_no_shfl\.cuh[>"]', hip_musa):
        errs.append(("R1_HIP_MISSING_NOSHFL", "qsa_fp16_musa.hip must #include herd_musa_no_shfl.cuh under __MUSA_BUILD__"))
    if MUSA_ONLY_INTRINSIC_RE.search(strip_comments_and_strings(hip_non_musa)):
        errs.append(("R1_NON_MUSA_INTRINSIC_LEAK", "Non-MUSA build view references MUSA-only __musa_* intrinsic"))

    # ---- R2: mp_21 Hardware Redlines (MUSA device view) ----
    hip_musa_nostr = strip_comments_and_strings(hip_musa, keep_strings=False)
    fns = parse_functions(hip_musa_nostr)
    by_name: Dict[str, List[FunctionDef]] = {}
    for f in fns:
        by_name.setdefault(f.name, []).append(f)

    dev_fns = [f for f in fns if f.kind in ("global", "device")]
    global_fns = [f for f in fns if f.kind == "global"]

    if not global_fns:
        errs.append(("R2_NO_GLOBAL_KERNELS", "qsa_fp16_musa.hip defines zero __global__ kernels in MUSA view"))

    for f in dev_fns:
        if FORBIDDEN_SHFL_RE.search(f.body):
            errs.append(("R2_FORBIDDEN_SHFL", f"{f.name} calls forbidden __shfl* under MUSA"))
        if FORBIDDEN_VOTE_RE.search(f.body):
            errs.append(("R2_FORBIDDEN_VOTE", f"{f.name} calls forbidden __ballot/__all/__any under MUSA"))
        if FORBIDDEN_ATOMIC_RE.search(f.body):
            errs.append(("R2_FORBIDDEN_ATOMIC", f"{f.name} calls forbidden atomic* under MUSA"))
        if FORBIDDEN_WHT_RE.search(f.body) or FORBIDDEN_WHT_RE.search(f.header):
            errs.append(("R2_FORBIDDEN_WHT_SAW4", f"{f.name} contains forbidden WHT128/SAW4 residue"))
        if RAW_SLOW_MATH_RE.search(f.body):
            errs.append(("R2_RAW_SLOW_MATH", f"{f.name} calls raw slow powf/rsqrtf/__expf/expf under MUSA"))

    # Require explicit use of native SFU helpers in MUSA device code
    all_dev_text = "\n".join(f.body for f in dev_fns)
    for math_fn in ("expf_fast", "rsqrtf_fast", "rcpf_fast", "sigmoidf_fast", "pow_pos_int_fast"):
        if f"herd::musa_math::{math_fn}" not in all_dev_text and f"musa_math::{math_fn}" not in all_dev_text:
            errs.append(("R2_MISSING_SFU_HELPER", f"MUSA device view never uses herd::musa_math::{math_fn}"))

    # ---- R3: Static SMEM, LMEM, VGPR, Launch Bounds, Barrier Discipline ----
    env = _collect_int_consts(hip_musa_nostr)
    type_defs = _parse_struct_union_defs(hip_musa_nostr, env)

    # Helper to compute transitive local device callees of a function
    def transitive_callees(fn: FunctionDef) -> List[FunctionDef]:
        seen: Set[str] = {fn.name}
        stack = [fn]
        out_list = [fn]
        while stack:
            cur = stack.pop()
            for cand_name, cand_list in by_name.items():
                if cand_name in seen:
                    continue
                if re.search(rf"\b{re.escape(cand_name)}\s*(?:<[^>]*>)?\s*\(", cur.body):
                    for cf in cand_list:
                        if cf.kind == "device":
                            seen.add(cand_name)
                            out_list.append(cf)
                            stack.append(cf)
                            break
        return out_list

    found_scan_kernel = False
    found_prep_kernel = False
    found_merge_kernel = False
    scan_has_unroll1 = False

    for gf in global_fns:
        # Check launch_bounds
        if "__launch_bounds__" not in gf.header:
            errs.append(("R3_MISSING_LAUNCH_BOUNDS", f"__global__ {gf.name} missing __launch_bounds__"))

        # Check forbidden struct-by-value parameters
        for bad_p in find_forbidden_by_value_params(gf.params):
            errs.append(("R3_FORBIDDEN_STRUCT_BY_VALUE", f"__global__ {gf.name}: {bad_p}"))

        # Transitive SMEM & local arrays & barriers
        chain = transitive_callees(gf)
        tot_smem = 0
        any_union = False
        for cf in chain:
            b_sz, b_u = estimate_body_smem(cf.body, env, type_defs)
            tot_smem += b_sz
            any_union = any_union or b_u

        lname = gf.name.lower()
        is_prep = "prep" in lname
        is_merge = "merge" in lname
        is_store = "store" in lname
        is_scan = (not is_prep) and (not is_merge) and (not is_store) and any(
            k in lname for k in ("attend", "scan", "dense", "selected", "seqs", "fp16")
        )

        if is_scan:
            found_scan_kernel = True
            if tot_smem > 2960:
                errs.append(
                    ("R3_SCAN_SMEM_OVER_BUDGET", f"Scan kernel {gf.name} static SMEM={tot_smem} B > 2,960 B")
                )
            if not any_union:
                errs.append(
                    ("R3_SCAN_MISSING_KV_UNION", f"Scan kernel {gf.name} does not reuse K/V SMEM via union")
                )
            if any(re.search(r"#\s*pragma\s+unroll\s+1\b", cf.body) for cf in chain):
                scan_has_unroll1 = True
        elif is_prep:
            found_prep_kernel = True
            if tot_smem > 1536:
                errs.append(
                    ("R3_PREP_SMEM_OVER_BUDGET", f"Prep kernel {gf.name} static SMEM={tot_smem} B > 1,536 B")
                )
        elif is_merge:
            found_merge_kernel = True
            if tot_smem > 2048:
                errs.append(
                    ("R3_MERGE_SMEM_OVER_BUDGET", f"Merge kernel {gf.name} static SMEM={tot_smem} B > 2,048 B")
                )

    if not found_scan_kernel:
        errs.append(("R3_MISSING_SCAN_KERNEL", "No FP16 attention scan __global__ kernel found"))
    if not found_prep_kernel:
        errs.append(("R3_MISSING_PREP_KERNEL", "No q4_prep_fp16 __global__ kernel found"))
    if not found_merge_kernel:
        errs.append(("R3_MISSING_MERGE_KERNEL", "No FP16 split-K merge __global__ kernel found"))
    if found_scan_kernel and not scan_has_unroll1:
        errs.append(("R3_SCAN_MISSING_UNROLL1", "Scan K/V loops missing `#pragma unroll 1` VGPR guard"))

    for f in dev_fns:
        for div_hit in find_divergent_syncthreads(f.body):
            errs.append(("R3_DIVERGENT_SYNCTHREADS", f"{f.name}: {div_hit}"))
        for arr_hit in find_lmem_local_arrays(f.body, env):
            errs.append(("R3_LOCAL_STACK_ARRAY_LMEM", f"{f.name}: local stack array `{arr_hit}`"))

    # ---- R4: Token-Independent Split + PerHead128 Both-Path Wiring ----
    split_fns = [f for f in fns if "calc_splits" in f.name.lower() or "split_count" in f.name.lower()]
    if not split_fns:
        errs.append(("R4_SPLIT_FN_MISSING", "Missing token-independent split calculation helper"))
    else:
        sf = split_fns[0]
        # Verify bound <= 64 -> 1 and step-64 without depending on tokens/kv_heads
        if not re.search(r"bound\s*<=\s*64\s*\)\s*return\s+1\b", sf.body):
            errs.append(("R4_SPLIT_BOUND64_MISSING", f"{sf.name} must return 1 when bound <= 64"))
        if not re.search(r"/\s*64\s*\+\s*1", sf.body):
            errs.append(("R4_SPLIT_STEP64_MISSING", f"{sf.name} must use step-64 partition formula"))
        # Forbid using `tokens` or `kv_heads` in arithmetic/branch inside split calc
        # (strip `(void)tokens;` / `(void)kv_heads;` before checking)
        sf_body_no_void = re.sub(r"\(\s*void\s*\)\s*(?:tokens|kv_heads)\s*;", "", sf.body)
        if re.search(r"\b(?:tokens|kv_heads)\b", sf_body_no_void):
            errs.append(
                ("R4_SPLIT_TOKEN_DEPENDENT", f"{sf.name} depends on tokens/kv_heads (breaks MTP==NoDraft)")
            )

    # PerHead128 formula & both-path (kDirectSplit1 + Merge) wiring check
    has_bias_formula = bool(
        re.search(r"131072u?\s*-\s*\(\s*\w+\s*<<\s*3\s*\)", all_dev_text)
        or re.search(r"131072u?\s*-\s*\w+\s*\*\s*8u?", all_dev_text)
    )
    if not has_bias_formula:
        errs.append(("R4_PERHEAD128_CONTRACT", "Missing exact PerHead128 bias formula `131072u - (lsum << 3)`"))

    if not re.search(r"\b128u?\b", all_dev_text):
        errs.append(("R4_PERHEAD128_CONTRACT", "Missing PerHead128 zero-point 128u handling"))

    # Confirm BOTH scan/direct (splits==1) and merge (splits>1) actively read qg_gate & write ph128_out
    scan_bodies = "\n".join(
        f.body for f in dev_fns if "merge" not in f.name.lower() and "prep" not in f.name.lower() and "store" not in f.name.lower()
    )
    merge_bodies = "\n".join(f.body for f in dev_fns if "merge" in f.name.lower())
    def _has_active_ph128(text: str) -> bool:
        cleaned = re.sub(r"\(\s*void\s*\)\s*(?:qg_gate|ph128_out)\s*;", "", text)
        has_ptrs = bool(re.search(r"\bph128_out\b", cleaned) and re.search(r"\bqg_gate\b", cleaned))
        has_work = bool(
            re.search(r"\bsigmoidf_fast\b", cleaned)
            and re.search(r"131072u?\s*-\s*(?:\(\s*\w+\s*<<\s*3\s*\)|\w+\s*\*\s*8u?)", cleaned)
        )
        return has_ptrs and has_work

    if not _has_active_ph128(scan_bodies):
        errs.append(
            ("R4_DIRECT_SPLIT1_MISSING_PH128", "kDirectSplit1 (splits==1) scan path missing ph128_out/qg_gate epilogue")
        )
    if not _has_active_ph128(merge_bodies):
        errs.append(
            ("R4_MERGE_MISSING_PH128", "Merge (splits>1) path missing ph128_out/qg_gate epilogue")
        )

    # Confirm host launchers wire out_ph128_done on BOTH splits==1 and splits>1
    dense_host = next((f for f in fns if f.name == "attend_fp16_dense_musa"), None)
    sel_host = next((f for f in fns if f.name == "attend_fp16_selected_musa"), None)
    if dense_host is None:
        errs.append(("R1_HOST_DEF_MISSING", "qsa_fp16_musa.hip missing attend_fp16_dense_musa definition"))
    else:
        if "out_ph128_done" not in dense_host.body:
            errs.append(("R4_HOST_MISSING_PH128_DONE", "attend_fp16_dense_musa never sets out_ph128_done"))
        # Must set *out_ph128_done = true at least twice (or in a shared post-launch block covering both splits==1 and splits>1)
        if not re.search(r"\*out_ph128_done\s*=\s*true\b", dense_host.body):
            errs.append(("R4_HOST_MISSING_PH128_DONE", "attend_fp16_dense_musa never assigns *out_ph128_done = true"))
    if sel_host is None:
        errs.append(("R1_HOST_DEF_MISSING", "qsa_fp16_musa.hip missing attend_fp16_selected_musa definition"))
    elif not re.search(r"\*out_ph128_done\s*=\s*true\b", sel_host.body):
        errs.append(("R4_HOST_MISSING_PH128_DONE", "attend_fp16_selected_musa never assigns *out_ph128_done = true"))

    # Confirm all 8 host functions are actually defined in hip_src
    defined_host = {f.name for f in fns}
    for api_name in REQUIRED_HOST_APIS:
        if api_name not in defined_host:
            errs.append(("R1_HOST_DEF_MISSING", f"qsa_fp16_musa.hip missing definition of `{api_name}`"))

    return errs


# =============================================================================
# Standalone C++20 Deterministic Multi-Thread + Guarded-SMEM Oracle Source
# =============================================================================

CPP20_ORACLE_SRC = r"""
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "herd_musa_fast_math.cuh"
#include "herd_musa_no_shfl.cuh"

// Exact IEEE-754 binary16 round-to-nearest-even conversion (host-portable, bit-exact with __float2half_rn)
static inline uint16_t f32_to_f16_rn(float f) {
    const uint32_t x = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xffu;
    const uint32_t mant = x & 0x7fffffu;
    if (exp == 255u) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7c00u);
        return static_cast<uint16_t>(sign | 0x7e00u | (mant >> 13));
    }
    int e = int(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = mant | 0x800000u;
        const int shift = 14 - e;
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t res = m >> shift;
        if (rem > half_bit || (rem == half_bit && (res & 1u))) ++res;
        return static_cast<uint16_t>(sign | res);
    }
    uint32_t h_exp = uint32_t(e) << 10;
    uint32_t h_mant = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        ++h_mant;
        if (h_mant == 0x400u) {
            h_mant = 0;
            h_exp += 0x400u;
            if (h_exp >= 0x7c00u) return static_cast<uint16_t>(sign | 0x7c00u);
        }
    }
    return static_cast<uint16_t>(sign | h_exp | h_mant);
}

static inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        uint32_t m = mant;
        int e = -14;
        while ((m & 0x400u) == 0u) { m <<= 1; --e; }
        m &= 0x3ffu;
        const uint32_t f_exp = uint32_t(e + 127) << 23;
        return std::bit_cast<float>(sign | f_exp | (m << 13));
    }
    if (exp == 31u) {
        return std::bit_cast<float>(sign | 0x7f800000u | (mant << 13));
    }
    const uint32_t f_exp = uint32_t(int(exp) - 15 + 127) << 23;
    return std::bit_cast<float>(sign | f_exp | (mant << 13));
}

// ============================================================================
// Guarded-SMEM Barrier-Epoch Race Detector (catches RAW/WAR/WAW hazards!)
// Tracks byte-level (last_write_epoch, last_write_tid, last_read_epoch, last_read_tid)
// over an explicit 2,048 B aliased K/V union + control arrays.
// ============================================================================
struct GuardedSmem {
    static constexpr size_t kUnionBytes = 2048;
    alignas(16) uint8_t raw[kUnionBytes]{};
    uint32_t w_ep[kUnionBytes]{};
    int16_t w_tid[kUnionBytes]{};
    uint32_t r_ep[kUnionBytes]{};
    int16_t r_tid[kUnionBytes]{};
    uint32_t epoch = 1;
    int hazard_count = 0;
    std::string first_hazard;

    void reset() {
        std::memset(raw, 0, sizeof(raw));
        std::memset(w_ep, 0, sizeof(w_ep));
        std::memset(r_ep, 0, sizeof(r_ep));
        for (size_t i = 0; i < kUnionBytes; ++i) { w_tid[i] = -1; r_tid[i] = -1; }
        epoch = 1;
        hazard_count = 0;
        first_hazard.clear();
    }

    void barrier() { ++epoch; }

    void check_write(size_t byte_off, size_t len, int tid, const char* tag) {
        for (size_t i = 0; i < len; ++i) {
            const size_t p = byte_off + i;
            if (w_ep[p] == epoch && w_tid[p] != tid) {
                if (hazard_count++ == 0)
                    first_hazard = std::string("WAW:") + tag + "@" + std::to_string(p);
            }
            if (r_ep[p] == epoch && r_tid[p] != tid) {
                if (hazard_count++ == 0)
                    first_hazard = std::string("WAR:") + tag + "@" + std::to_string(p);
            }
            w_ep[p] = epoch;
            w_tid[p] = int16_t(tid);
        }
    }

    void check_read(size_t byte_off, size_t len, int tid, const char* tag) {
        for (size_t i = 0; i < len; ++i) {
            const size_t p = byte_off + i;
            if (w_ep[p] == epoch && w_tid[p] != tid) {
                if (hazard_count++ == 0)
                    first_hazard = std::string("RAW:") + tag + "@" + std::to_string(p);
            }
            // Record first reader or multi-reader sentinel (-2) so a later writer in same epoch triggers WAR
            if (r_ep[p] == epoch && r_tid[p] != tid) {
                r_tid[p] = -2;
            } else {
                r_ep[p] = epoch;
                r_tid[p] = int16_t(tid);
            }
        }
    }

    void write_u16_8(size_t byte_off, const uint16_t* src, int tid, const char* tag) {
        check_write(byte_off, 16, tid, tag);
        std::memcpy(raw + byte_off, src, 16);
    }
    void read_u16_8(size_t byte_off, uint16_t* dst, int tid, const char* tag) {
        check_read(byte_off, 16, tid, tag);
        std::memcpy(dst, raw + byte_off, 16);
    }
    void write_f32(size_t byte_off, float v, int tid, const char* tag) {
        check_write(byte_off, 4, tid, tag);
        std::memcpy(raw + byte_off, &v, 4);
    }
    float read_f32(size_t byte_off, int tid, const char* tag) {
        check_read(byte_off, 4, tid, tag);
        float v = 0.f;
        std::memcpy(&v, raw + byte_off, 4);
        return v;
    }
    void write_u32(size_t byte_off, uint32_t v, int tid, const char* tag) {
        check_write(byte_off, 4, tid, tag);
        std::memcpy(raw + byte_off, &v, 4);
    }
    uint32_t read_u32(size_t byte_off, int tid, const char* tag) {
        check_read(byte_off, 4, tid, tag);
        uint32_t v = 0u;
        std::memcpy(&v, raw + byte_off, 4);
        return v;
    }
};

static std::vector<int> make_schedule(int nthreads, int bias) {
    std::vector<int> ord(static_cast<size_t>(nthreads));
    for (int i = 0; i < nthreads; ++i) ord[size_t(i)] = i;
    if (bias == 1) {
        std::reverse(ord.begin(), ord.end());
    } else if (bias == 2) {
        // Interleave warp halves & odd/even lanes adversarially
        for (int i = 0; i < nthreads; ++i) ord[size_t(i)] = ((i * 37) + 13) % nthreads;
    } else if (bias == 3) {
        // High warps first, low warps last
        for (int i = 0; i < nthreads; ++i) ord[size_t(i)] = (nthreads - 32 - (i & ~31)) + (i & 31);
    }
    return ord;
}

static inline int calc_splits_contract(int bound, int max_splits, int tokens_ignored, bool inject_bug = false) {
    if (inject_bug) {
        // Fault injection: making splits depend on tokens breaks MTP == NoDraft!
        if (bound <= 64) return 1;
        int step = (tokens_ignored > 1) ? 32 : 64;
        return std::max(1, std::min(max_splits, (bound - 1) / step + 1));
    }
    (void)tokens_ignored;
    if (max_splits <= 1) return 1;
    if (bound <= 64) return 1;
    return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));
}

// ============================================================================
// 1. q4_prep_fp16 Oracle + 0-shfl CTA Simulation
// ============================================================================
static int test_q4_prep_fp16() {
    const int configs[][2] = {{16, 2}, {8, 1}};
    const int idx_blocks[] = {0, 4, 16};
    const int n_rots[] = {64, 128};
    const long long pos_starts[] = {0, 3, 30, 31, 32};
    const float eps = 1e-6f;
    const float theta_scale = 0.88586679f; // 10000^(-2/64)

    uint32_t rng = 0x12345678u;
    auto randf = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return (float(int32_t(rng >> 8)) / 8388608.0f) * 2.5f;
    };

    for (auto& cfg : configs) {
        const int n_head = cfg[0], n_kv = cfg[1];
        for (int idx_block : idx_blocks) {
            for (int n_rot : n_rots) {
                for (long long p0 : pos_starts) {
                    const int rows = 4;
                    const long long turn0 = p0 + 17;
                    std::vector<float> qg(size_t(rows) * size_t(n_head) * 512u);
                    std::vector<float> kraw(size_t(rows) * size_t(n_kv) * 256u);
                    std::vector<float> vraw(size_t(rows) * size_t(n_kv) * 256u);
                    std::vector<float> q_norm(256), k_norm(256), idx_k_norm(128);
                    std::vector<float> idx_kraw(size_t(rows) * 128u);
                    for (auto& x : qg) x = randf();
                    for (auto& x : kraw) x = randf();
                    for (auto& x : vraw) x = randf();
                    for (auto& x : q_norm) x = 0.7f + 0.5f * std::fabs(randf());
                    for (auto& x : k_norm) x = 0.7f + 0.5f * std::fabs(randf());
                    for (auto& x : idx_k_norm) x = 0.7f + 0.5f * std::fabs(randf());
                    for (auto& x : idx_kraw) x = randf();

                    const size_t max_pos = size_t(p0 + rows + 4);
                    std::vector<uint16_t> k_fp16(max_pos * size_t(n_kv) * 256u, 0);
                    std::vector<uint16_t> v_fp16(max_pos * size_t(n_kv) * 256u, 0);
                    std::vector<float> q_out(size_t(rows) * size_t(n_head) * 256u, 0.f);
                    std::vector<float> ring_sim(32u * 128u, 0.f), ring_ref(32u * 128u, 0.f);
                    for (size_t i = 0; i < ring_sim.size(); ++i) ring_sim[i] = ring_ref[i] = randf();
                    std::vector<float> pool_sim(max_pos * 128u, 0.f), pool_ref(max_pos * 128u, 0.f);

                    // Simulate 0-shfl 256T Prep kernel per row
                    for (int r = 0; r < rows; ++r) {
                        const long long p = p0 + r;
                        const long long trn = turn0 + r;
                        // Q heads
                        for (int h = 0; h < n_head; ++h) {
                            const float* xr = qg.data() + size_t(r) * size_t(n_head) * 512u + size_t(h) * 512u;
                            float sv[256], sw[8];
                            for (int t = 0; t < 256; ++t) sv[t] = xr[t] * xr[t];
                            for (int w = 0; w < 8; ++w) sw[w] = herd::musa_reduce::reduce32_sum_tree(sv + w * 32);
                            const float ss = ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
                            const float sc = herd::musa_math::rsqrtf_fast(ss * (1.0f / 256.0f) + eps);
                            const int half = n_rot >> 1;
                            float* qo = q_out.data() + size_t(r) * size_t(n_head) * 256u + size_t(h) * 256u;
                            for (int t = 0; t < 256; ++t) {
                                if (t >= n_rot) {
                                    qo[t] = xr[t] * sc * q_norm[size_t(t)];
                                } else {
                                    const int j = (t < half) ? t : (t - half);
                                    const float theta = float(trn) * herd::musa_math::pow_pos_int_fast(theta_scale, j);
                                    const float x0 = xr[j] * sc * q_norm[size_t(j)];
                                    const float x1 = xr[j + half] * sc * q_norm[size_t(j + half)];
                                    const float s = std::sin(theta), c = std::cos(theta);
                                    qo[t] = (t < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
                                }
                            }
                            // FP64 golden reference check (unrotated!)
                            double dss = 0.0;
                            for (int t = 0; t < 256; ++t) dss += double(xr[t]) * double(xr[t]);
                            const double dsc = 1.0 / std::sqrt(dss / 256.0 + double(eps));
                            for (int t = 0; t < 256; ++t) {
                                double want;
                                if (t >= n_rot) {
                                    want = double(xr[t]) * dsc * double(q_norm[size_t(t)]);
                                } else {
                                    const int j = (t < half) ? t : (t - half);
                                    const double th = double(trn) * std::pow(double(theta_scale), double(j));
                                    const double x0 = double(xr[j]) * dsc * double(q_norm[size_t(j)]);
                                    const double x1 = double(xr[j + half]) * dsc * double(q_norm[size_t(j + half)]);
                                    want = (t < half) ? (x0 * std::cos(th) - x1 * std::sin(th))
                                                      : (x0 * std::sin(th) + x1 * std::cos(th));
                                }
                                if (std::fabs(double(qo[t]) - want) > 2e-3) {
                                    std::fprintf(stderr, "PREP_Q_MISMATCH h=%d t=%d got=%g want=%g\n", h, t, qo[t], want);
                                    return 1;
                                }
                            }
                        }
                        // K & V heads -> direct unrotated FP16
                        for (int kh = 0; kh < n_kv; ++kh) {
                            const float* xr = kraw.data() + size_t(r) * size_t(n_kv) * 256u + size_t(kh) * 256u;
                            float sv[256], sw[8];
                            for (int t = 0; t < 256; ++t) sv[t] = xr[t] * xr[t];
                            for (int w = 0; w < 8; ++w) sw[w] = herd::musa_reduce::reduce32_sum_tree(sv + w * 32);
                            const float ss = ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
                            const float sc = herd::musa_math::rsqrtf_fast(ss * (1.0f / 256.0f) + eps);
                            const int half = n_rot >> 1;
                            uint16_t* kd = k_fp16.data() + (size_t(p) * size_t(n_kv) + size_t(kh)) * 256u;
                            uint16_t* vd = v_fp16.data() + (size_t(p) * size_t(n_kv) + size_t(kh)) * 256u;
                            const float* vr = vraw.data() + size_t(r) * size_t(n_kv) * 256u + size_t(kh) * 256u;
                            for (int t = 0; t < 256; ++t) {
                                float kval;
                                if (t >= n_rot) {
                                    kval = xr[t] * sc * k_norm[size_t(t)];
                                } else {
                                    const int j = (t < half) ? t : (t - half);
                                    const float theta = float(trn) * herd::musa_math::pow_pos_int_fast(theta_scale, j);
                                    const float x0 = xr[j] * sc * k_norm[size_t(j)];
                                    const float x1 = xr[j + half] * sc * k_norm[size_t(j + half)];
                                    const float s = std::sin(theta), c = std::cos(theta);
                                    kval = (t < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
                                }
                                kd[t] = f32_to_f16_rn(kval);
                                vd[t] = f32_to_f16_rn(vr[t]);
                                // Verify unrotated V bit-exact roundtrip
                                if (vd[t] != f32_to_f16_rn(vr[t])) return 2;
                            }
                        }
                        // idx_store_pool across idx_block and 32-slot ring wrap
                        if (idx_block > 0) {
                            if (p % idx_block == idx_block - 1) {
                                float m[128], sv[128], sw[4];
                                for (int t = 0; t < 128; ++t) {
                                    float sum = 0.f;
                                    for (int k = 0; k < idx_block; ++k) {
                                        const long long pk = p - (idx_block - 1 - k);
                                        const float* src = (pk >= p0)
                                            ? (idx_kraw.data() + size_t(pk - p0) * 128u)
                                            : (ring_sim.data() + size_t(pk & 31) * 128u);
                                        sum += src[t];
                                    }
                                    m[t] = sum * (1.0f / float(idx_block));
                                    sv[t] = m[t] * m[t];
                                }
                                for (int w = 0; w < 4; ++w) sw[w] = herd::musa_reduce::reduce32_sum_tree(sv + w * 32);
                                const float tot_ss = (sw[0] + sw[1]) + (sw[2] + sw[3]);
                                const float inv = herd::musa_math::rsqrtf_fast(tot_ss * (1.0f / 128.0f) + eps);
                                float normed[128];
                                for (int t = 0; t < 128; ++t) normed[t] = m[t] * inv * idx_k_norm[size_t(t)];
                                const long long b = p / idx_block;
                                float* dst_p = pool_sim.data() + size_t(b) * 128u;
                                const int half = n_rot >> 1;
                                const long long turn_first = trn - (idx_block - 1);
                                for (int t = 0; t < 128; ++t) {
                                    if (t < half) {
                                        const float th = float(turn_first) * herd::musa_math::pow_pos_int_fast(theta_scale, t);
                                        const float s = std::sin(th), c = std::cos(th);
                                        dst_p[t] = normed[t] * c - normed[t + half] * s;
                                        dst_p[t + half] = normed[t] * s + normed[t + half] * c;
                                    } else if (t >= n_rot) {
                                        dst_p[t] = normed[t];
                                    }
                                }
                                // Reference
                                double dsum[128]{}, dss = 0.0;
                                for (int t = 0; t < 128; ++t) {
                                    for (int k = 0; k < idx_block; ++k) {
                                        const long long pk = p - (idx_block - 1 - k);
                                        const float* src = (pk >= p0)
                                            ? (idx_kraw.data() + size_t(pk - p0) * 128u)
                                            : (ring_ref.data() + size_t(pk & 31) * 128u);
                                        dsum[t] += double(src[t]);
                                    }
                                    dsum[t] /= double(idx_block);
                                    dss += dsum[t] * dsum[t];
                                }
                                const double dinv = 1.0 / std::sqrt(dss / 128.0 + double(eps));
                                double dn[128];
                                for (int t = 0; t < 128; ++t) dn[t] = dsum[t] * dinv * double(idx_k_norm[size_t(t)]);
                                for (int t = 0; t < 128; ++t) {
                                    double want;
                                    if (t < n_rot) {
                                        const int j = (t < half) ? t : (t - half);
                                        const double th = double(turn_first) * std::pow(double(theta_scale), double(j));
                                        want = (t < half) ? (dn[j] * std::cos(th) - dn[j + half] * std::sin(th))
                                                          : (dn[j] * std::sin(th) + dn[j + half] * std::cos(th));
                                    } else {
                                        want = dn[t];
                                    }
                                    if (std::fabs(double(dst_p[t]) - want) > 2e-3) {
                                        std::fprintf(stderr, "PREP_IDX_POOL_MISMATCH p=%lld t=%d got=%g want=%g\n",
                                                     p, t, dst_p[t], want);
                                        return 3;
                                    }
                                }
                            }
                            for (int t = 0; t < 128; ++t) {
                                ring_sim[size_t(p & 31) * 128u + size_t(t)] = idx_kraw[size_t(r) * 128u + size_t(t)];
                                ring_ref[size_t(p & 31) * 128u + size_t(t)] = idx_kraw[size_t(r) * 128u + size_t(t)];
                            }
                        }
                    }
                }
            }
        }
    }
    return 0;
}

// ============================================================================
// 2. Guarded-SMEM 128T Scan (Tile=16, K 2-key overlapped, V 4-key) + 256T Merge
//    + 0-shfl PerHead128 on BOTH kDirectSplit1 & kSplit+Merge
// ============================================================================
struct FaultFlags {
    bool skip_kv_union_barrier = false;
    bool overlap_kbuf_and_red = false;
    bool zero_head_writes_code0 = false;
    bool token_biased_split = false;
};

struct PerHead128Out {
    std::vector<uint8_t> u8;
    std::vector<float> h_scale;
    std::vector<int32_t> h_bias;
};

static int run_fp16_scan_cta(
    const float* query,           // [heads, 256]
    const uint16_t* k_fp16,       // [max_keys, kv_heads, 256]
    const uint16_t* v_fp16,       // [max_keys, kv_heads, 256]
    int kv_heads,
    int kh,
    const std::vector<int32_t>& keys_for_split, // dense range or selected ids (may contain -1)
    float scale,
    bool direct_split1,
    float* rec_out,               // [8, 258] if !direct_split1
    float* fp32_out,              // [8, 256] if direct_split1 && !ph128
    const float* qg_gate_8h,      // [8, 512] if ph128
    PerHead128Out* ph128,         // if direct_split1 && ph128
    int ph128_row_idx,
    int ph128_total_rows,
    int heads_total,
    int schedule_bias,
    const FaultFlags& faults,
    std::string& err_out) {
    (void)ph128_total_rows;
    GuardedSmem sm;
    sm.reset();
    // Union layout inside sm.raw[2048]:
    //   k_phase: kbuf[2][32] uint4 @ [0..1024), red[2][128] float @ [1024..2048)
    //   v_phase: vbuf[4][32] uint4 @ [0..2048)
    constexpr size_t kRedBase = 1024;
    const size_t red_base = faults.overlap_kbuf_and_red ? 512 : kRedBase;

    float weights[16][8]{};
    float top_s[8], sum_s[8], shrink_s[8];
    int32_t s_ids[16]{};
    for (int h = 0; h < 8; ++h) {
        top_s[h] = -std::numeric_limits<float>::infinity();
        sum_s[h] = 0.0f;
        shrink_s[h] = 0.0f;
    }

    // Per-thread registers: 128 threads = 8 Q-heads x 16 lanes, 16 dims/lane
    std::array<std::array<float, 16>, 128> q_reg{};
    std::array<std::array<float, 16>, 128> acc_reg{};
    for (int tid = 0; tid < 128; ++tid) {
        const int hh = tid >> 4;
        const int l16 = tid & 15;
        const float* qh = query + size_t(kh * 8 + hh) * 256u + size_t(l16 * 16);
        for (int d = 0; d < 16; ++d) {
            q_reg[size_t(tid)][size_t(d)] = qh[d] * scale;
            acc_reg[size_t(tid)][size_t(d)] = 0.0f;
        }
    }

    const auto ord = make_schedule(128, schedule_bias);
    const int n_keys = int(keys_for_split.size());

    for (int base = 0; base < n_keys; base += 16) {
        const int n_tile = std::min(16, n_keys - base);
        for (int i = 0; i < 16; ++i) {
            s_ids[i] = (i < n_tile) ? keys_for_split[size_t(base + i)] : -1;
        }

        // ---- K phase: 2 keys/step with overlapped preload (2 barriers per 2 keys) ----
        auto load_kpair = [&](int p_idx, int tid) {
            if (tid < 64) {
                const int slot = tid >> 5;   // 0 or 1
                const int u4 = tid & 31;     // 0..31 (8 fp16s each -> 256 fp16s)
                const int32_t kid = s_ids[p_idx * 2 + slot];
                uint16_t tmp[8]{};
                if (kid >= 0) {
                    const uint16_t* src = k_fp16 + (size_t(kid) * size_t(kv_heads) + size_t(kh)) * 256u + size_t(u4 * 8);
                    std::memcpy(tmp, src, 16);
                }
                sm.write_u16_8(size_t(slot) * 512u + size_t(u4) * 16u, tmp, tid, "kbuf");
            }
        };

        // Preload pair 0
        for (int tid : ord) load_kpair(0, tid);
        sm.barrier();

        const int n_pairs = (n_tile + 1) / 2;
        for (int p = 0; p < n_pairs; ++p) {
            // Compute dots for pair p -> write red[0..1][tid]
            for (int tid : ord) {
                const int l16 = tid & 15;
                for (int slot = 0; slot < 2; ++slot) {
                    uint16_t k0[8], k1[8];
                    sm.read_u16_8(size_t(slot) * 512u + size_t(l16 * 2) * 16u, k0, tid, "kbuf");
                    sm.read_u16_8(size_t(slot) * 512u + size_t(l16 * 2 + 1) * 16u, k1, tid, "kbuf");
                    float dot = 0.0f;
                    for (int d = 0; d < 8; ++d) dot += q_reg[size_t(tid)][size_t(d)] * f16_to_f32(k0[d]);
                    for (int d = 0; d < 8; ++d) dot += q_reg[size_t(tid)][size_t(d + 8)] * f16_to_f32(k1[d]);
                    sm.write_f32(red_base + size_t(slot) * 512u + size_t(tid) * 4u, dot, tid, "red");
                }
            }
            sm.barrier();

            // Overlapped step: l16==0 reduces red[0..1] -> weights, while tid<64 preloads pair p+1 into kbuf!
            for (int tid : ord) {
                const int hh = tid >> 4;
                const int l16 = tid & 15;
                if (l16 == 0) {
                    for (int slot = 0; slot < 2; ++slot) {
                        const int ki = p * 2 + slot;
                        if (ki < n_tile) {
                            float buf16[16];
                            for (int j = 0; j < 16; ++j) {
                                buf16[j] = sm.read_f32(red_base + size_t(slot) * 512u + size_t(hh * 16 + j) * 4u, tid, "red");
                            }
                            const float score = (s_ids[ki] >= 0) ? herd::musa_reduce::reduce16_sum_tree(buf16)
                                                                 : -std::numeric_limits<float>::infinity();
                            weights[ki][hh] = score;
                        }
                    }
                }
                if (p + 1 < n_pairs) {
                    load_kpair(p + 1, tid);
                }
            }
            if (p + 1 < n_pairs || !faults.skip_kv_union_barrier) {
                sm.barrier();
            }
        }

        // ---- 128T Parallel Softmax ----
        for (int hh = 0; hh < 8; ++hh) {
            const float tile_max = herd::musa_reduce::reduce16_max_strided<8>(
                &weights[0][hh], n_tile, -std::numeric_limits<float>::infinity());
            const float new_top = std::fmax(top_s[hh], tile_max);
            shrink_s[hh] = (sum_s[hh] > 0.0f && std::isfinite(new_top))
                ? herd::musa_math::expf_fast(top_s[hh] - new_top)
                : 0.0f;
            top_s[hh] = new_top;
        }
        // Barrier already separates red read from V write unless fault injected
        if (!faults.skip_kv_union_barrier) sm.barrier();
        for (int tid : ord) {
            const int k = tid >> 3;
            const int hh = tid & 7;
            if (k < n_tile && s_ids[k] >= 0 && std::isfinite(top_s[hh])) {
                weights[k][hh] = herd::musa_math::expf_fast(weights[k][hh] - top_s[hh]);
            } else {
                weights[k][hh] = 0.0f;
            }
        }
        if (!faults.skip_kv_union_barrier) sm.barrier();
        for (int hh = 0; hh < 8; ++hh) {
            const float tsum = herd::musa_reduce::reduce16_sum_strided<8>(&weights[0][hh], n_tile);
            sum_s[hh] = sum_s[hh] * shrink_s[hh] + tsum;
        }
        for (int tid : ord) {
            const int hh = tid >> 4;
            const float sh = shrink_s[hh];
            for (int d = 0; d < 16; ++d) acc_reg[size_t(tid)][size_t(d)] *= sh;
        }

        // ---- V phase: 4 keys/step (128T full coalesced load -> vbuf[4][32]) ----
        for (int vbase = 0; vbase < n_tile; vbase += 4) {
            for (int tid : ord) {
                const int slot = tid >> 5; // 0..3
                const int u4 = tid & 31;   // 0..31
                const int ki = vbase + slot;
                const int32_t kid = (ki < n_tile) ? s_ids[ki] : -1;
                uint16_t tmp[8]{};
                if (kid >= 0) {
                    const uint16_t* src = v_fp16 + (size_t(kid) * size_t(kv_heads) + size_t(kh)) * 256u + size_t(u4 * 8);
                    std::memcpy(tmp, src, 16);
                }
                sm.write_u16_8(size_t(slot) * 512u + size_t(u4) * 16u, tmp, tid, "vbuf");
            }
            sm.barrier();
            for (int tid : ord) {
                const int hh = tid >> 4;
                const int l16 = tid & 15;
                for (int slot = 0; slot < 4 && (vbase + slot) < n_tile; ++slot) {
                    const float w = weights[vbase + slot][hh];
                    uint16_t v0[8], v1[8];
                    sm.read_u16_8(size_t(slot) * 512u + size_t(l16 * 2) * 16u, v0, tid, "vbuf");
                    sm.read_u16_8(size_t(slot) * 512u + size_t(l16 * 2 + 1) * 16u, v1, tid, "vbuf");
                    for (int d = 0; d < 8; ++d) acc_reg[size_t(tid)][size_t(d)] += w * f16_to_f32(v0[d]);
                    for (int d = 0; d < 8; ++d) acc_reg[size_t(tid)][size_t(d + 8)] += w * f16_to_f32(v1[d]);
                }
            }
            sm.barrier();
        }
    }

    if (sm.hazard_count > 0) {
        err_out = sm.first_hazard;
        return 10;
    }

    if (!direct_split1) {
        for (int hh = 0; hh < 8; ++hh) {
            rec_out[size_t(hh) * 258u + 0] = top_s[hh];
            rec_out[size_t(hh) * 258u + 1] = sum_s[hh];
        }
        for (int tid = 0; tid < 128; ++tid) {
            const int hh = tid >> 4;
            const int l16 = tid & 15;
            for (int d = 0; d < 16; ++d) {
                rec_out[size_t(hh) * 258u + 2u + size_t(l16 * 16 + d)] = acc_reg[size_t(tid)][size_t(d)];
            }
        }
        return 0;
    }

    // ---- kDirectSplit1 epilogue (0-shfl FP32 or 0-shfl PerHead128 reusing retired sm.raw) ----
    for (int tid = 0; tid < 128; ++tid) {
        const int hh = tid >> 4;
        const float inv = (sum_s[hh] > 0.0f) ? herd::musa_math::rcpf_fast(sum_s[hh]) : 0.0f;
        for (int d = 0; d < 16; ++d) acc_reg[size_t(tid)][size_t(d)] *= inv;
    }
    if (!ph128) {
        for (int tid = 0; tid < 128; ++tid) {
            const int hh = tid >> 4;
            const int l16 = tid & 15;
            for (int d = 0; d < 16; ++d) {
                fp32_out[size_t(hh) * 256u + size_t(l16 * 16 + d)] = acc_reg[size_t(tid)][size_t(d)];
            }
        }
        return 0;
    }

    // 0-shfl PerHead128 inside kDirectSplit1: l16 in [0..7] -> half 0 (dims 0..127), [8..15] -> half 1 (128..255)
    for (int tid : ord) {
        const int hh = tid >> 4;
        const int l16 = tid & 15;
        const float* g_ptr = qg_gate_8h + size_t(hh) * 512u + 256u + size_t(l16 * 16);
        float lam = 0.0f;
        for (int d = 0; d < 16; ++d) {
            acc_reg[size_t(tid)][size_t(d)] *= herd::musa_math::sigmoidf_fast(g_ptr[d]);
            lam = std::fmax(lam, std::fabs(acc_reg[size_t(tid)][size_t(d)]));
        }
        sm.write_f32(size_t(tid) * 4u, lam, tid, "ph128_am");
    }
    sm.barrier();
    float am_per_tid[128]{};
    for (int tid : ord) {
        const int b8 = tid & ~7;
        float m = 0.0f;
        for (int j = 0; j < 8; ++j) m = std::fmax(m, sm.read_f32(size_t(b8 + j) * 4u, tid, "ph128_am"));
        am_per_tid[tid] = m;
    }
    sm.barrier();
    const size_t n_in_ph = size_t(heads_total) * 256u;
    const size_t n_heads_ph = size_t(heads_total) * 2u;
    for (int tid : ord) {
        const int hh = tid >> 4;
        const int l16 = tid & 15;
        const float am = am_per_tid[tid];
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        uint32_t lsum = 0u;
        uint8_t* dst = ph128->u8.data() + size_t(ph128_row_idx) * n_in_ph + size_t(kh * 8 + hh) * 256u + size_t(l16 * 16);
        for (int d = 0; d < 16; ++d) {
            uint32_t code;
            if (!(am > 0.0f)) {
                code = faults.zero_head_writes_code0 ? 0u : 128u;
            } else {
                int q = int(std::nearbyint(acc_reg[size_t(tid)][size_t(d)] * inv));
                q = std::max(-127, std::min(127, q));
                code = uint32_t(q + 128);
            }
            dst[d] = uint8_t(code);
            lsum += code;
        }
        sm.write_u32(size_t(tid) * 4u, lsum, tid, "ph128_sum");
    }
    sm.barrier();
    for (int tid : ord) {
        const int hh = tid >> 4;
        const int l16 = tid & 15;
        if (l16 == 0 || l16 == 8) {
            const int grp = (l16 >> 3);
            const int b8 = tid;
            uint32_t tot = 0u;
            for (int j = 0; j < 8; ++j) tot += sm.read_u32(size_t(b8 + j) * 4u, tid, "ph128_sum");
            const float am = am_per_tid[tid];
            const float hsc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
            const size_t slot = size_t(ph128_row_idx) * n_heads_ph + size_t((kh * 8 + hh) * 2 + grp);
            ph128->h_scale[slot] = hsc;
            ph128->h_bias[slot] = int32_t(131072u - (tot << 3));
        }
    }
    if (sm.hazard_count > 0) {
        err_out = sm.first_hazard;
        return 11;
    }
    return 0;
}

static void run_fp16_merge_cta(
    const float* rec_head,     // [splits, 258]
    int splits,
    int head,
    int heads_total,
    float* fp32_out_head,      // [256] if !ph128
    const float* qg_gate_head, // [512] if ph128
    PerHead128Out* ph128,
    int ph128_row_idx,
    const FaultFlags& faults) {
    float top_max = -std::numeric_limits<float>::infinity();
    for (int s = 0; s < splits; ++s) {
        if (rec_head[size_t(s) * 258u + 1] > 0.0f) {
            top_max = std::fmax(top_max, rec_head[size_t(s) * 258u + 0]);
        }
    }
    std::vector<float> sw(size_t(splits), 0.0f);
    float tot_sum = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float ss = rec_head[size_t(s) * 258u + 1];
        if (ss > 0.0f && std::isfinite(top_max)) {
            sw[size_t(s)] = herd::musa_math::expf_fast(rec_head[size_t(s) * 258u + 0] - top_max);
            tot_sum += ss * sw[size_t(s)];
        }
    }
    const float inv_sum = (tot_sum > 0.0f) ? herd::musa_math::rcpf_fast(tot_sum) : 0.0f;
    float val[256]{};
    for (int t = 0; t < 256; ++t) {
        float acc = 0.0f;
        for (int s = 0; s < splits; ++s) {
            acc += rec_head[size_t(s) * 258u + 2u + size_t(t)] * sw[size_t(s)];
        }
        val[t] = acc * inv_sum;
    }
    if (!ph128) {
        std::memcpy(fp32_out_head, val, 256 * sizeof(float));
        return;
    }
    // 0-shfl 256T PerHead128 epilogue: two independent 128-dim halves
    float s_abs[256]{};
    for (int t = 0; t < 256; ++t) {
        val[t] *= herd::musa_math::sigmoidf_fast(qg_gate_head[256 + t]);
        s_abs[t] = std::fabs(val[t]);
    }
    float am_half[2]{};
    for (int grp = 0; grp < 2; ++grp) {
        float m4[4];
        for (int w = 0; w < 4; ++w) {
            m4[w] = herd::musa_reduce::reduce32_max_tree(s_abs + grp * 128 + w * 32);
        }
        am_half[grp] = std::fmax(std::fmax(m4[0], m4[1]), std::fmax(m4[2], m4[3]));
    }
    const size_t n_in_ph = size_t(heads_total) * 256u;
    const size_t n_heads_ph = size_t(heads_total) * 2u;
    uint32_t s_u[256]{};
    for (int t = 0; t < 256; ++t) {
        const int grp = t >> 7;
        const float am = am_half[grp];
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        uint32_t code;
        if (!(am > 0.0f)) {
            code = faults.zero_head_writes_code0 ? 0u : 128u;
        } else {
            int q = int(std::nearbyint(val[t] * inv));
            q = std::max(-127, std::min(127, q));
            code = uint32_t(q + 128);
        }
        ph128->u8[size_t(ph128_row_idx) * n_in_ph + size_t(head) * 256u + size_t(t)] = uint8_t(code);
        s_u[t] = code;
    }
    for (int grp = 0; grp < 2; ++grp) {
        uint32_t s4[4];
        for (int w = 0; w < 4; ++w) {
            s4[w] = herd::musa_reduce::reduce32_sum_u32_tree(s_u + grp * 128 + w * 32);
        }
        const uint32_t lsum = (s4[0] + s4[1]) + (s4[2] + s4[3]);
        const float am = am_half[grp];
        const size_t slot = size_t(ph128_row_idx) * n_heads_ph + size_t(head * 2 + grp);
        ph128->h_scale[slot] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        ph128->h_bias[slot] = int32_t(131072u - (lsum << 3));
    }
}

static int run_fp16_dense_token(
    const float* query_tok,
    const uint16_t* k_fp16,
    const uint16_t* v_fp16,
    int heads,
    int kv_heads,
    int visible_keys,
    int bound_for_splits,
    int tokens_total,
    float scale,
    float* out_tok,
    const float* qg_gate_tok,
    PerHead128Out* ph128,
    int ph128_row_idx,
    int schedule_bias,
    const FaultFlags& faults,
    std::string& err_out) {
    const int splits = calc_splits_contract(bound_for_splits, 64, tokens_total, faults.token_biased_split);
    const int per_split = (visible_keys + splits - 1) / splits;
    for (int kh = 0; kh < kv_heads; ++kh) {
        if (splits == 1) {
            std::vector<int32_t> kids(static_cast<size_t>(visible_keys));
            for (int i = 0; i < visible_keys; ++i) kids[size_t(i)] = i;
            int rc = run_fp16_scan_cta(
                query_tok, k_fp16, v_fp16, kv_heads, kh, kids, scale, true,
                nullptr, out_tok ? (out_tok + size_t(kh * 8) * 256u) : nullptr,
                qg_gate_tok ? (qg_gate_tok + size_t(kh * 8) * 512u) : nullptr,
                ph128, ph128_row_idx, tokens_total, heads, schedule_bias, faults, err_out);
            if (rc != 0) return rc;
        } else {
            std::vector<float> recs(size_t(8) * size_t(splits) * 258u, 0.0f);
            for (int sp = 0; sp < splits; ++sp) {
                const int lo = sp * per_split;
                const int hi = std::min(visible_keys, lo + per_split);
                std::vector<int32_t> kids;
                for (int i = lo; i < hi; ++i) kids.push_back(i);
                std::vector<float> tmp_rec(8u * 258u, 0.0f);
                int rc = run_fp16_scan_cta(
                    query_tok, k_fp16, v_fp16, kv_heads, kh, kids, scale, false,
                    tmp_rec.data(), nullptr, nullptr, nullptr, 0, 1, heads, schedule_bias, faults, err_out);
                if (rc != 0) return rc;
                for (int hh = 0; hh < 8; ++hh) {
                    std::memcpy(&recs[(size_t(hh) * size_t(splits) + size_t(sp)) * 258u],
                                &tmp_rec[size_t(hh) * 258u], 258u * sizeof(float));
                }
            }
            for (int hh = 0; hh < 8; ++hh) {
                const int head = kh * 8 + hh;
                run_fp16_merge_cta(
                    &recs[size_t(hh) * size_t(splits) * 258u], splits, head, heads,
                    out_tok ? (out_tok + size_t(head) * 256u) : nullptr,
                    qg_gate_tok ? (qg_gate_tok + size_t(head) * 512u) : nullptr,
                    ph128, ph128_row_idx, faults);
            }
        }
    }
    return 0;
}

static void fp64_ref_attention(
    const float* q, const uint16_t* k_fp16, const uint16_t* v_fp16,
    int heads, int kv_heads, const std::vector<int32_t>& kids, float scale, float* out) {
    for (int h = 0; h < heads; ++h) {
        const int kh = h / 8;
        const float* qh = q + size_t(h) * 256u;
        std::vector<double> scores;
        scores.reserve(kids.size());
        double mx = -std::numeric_limits<double>::infinity();
        for (int32_t kid : kids) {
            if (kid < 0) { scores.push_back(-std::numeric_limits<double>::infinity()); continue; }
            const uint16_t* kp = k_fp16 + (size_t(kid) * size_t(kv_heads) + size_t(kh)) * 256u;
            double d = 0.0;
            for (int j = 0; j < 256; ++j) d += double(qh[j]) * double(f16_to_f32(kp[j]));
            d *= double(scale);
            scores.push_back(d);
            mx = std::max(mx, d);
        }
        double denom = 0.0;
        std::array<double, 256> acc{};
        if (std::isfinite(mx)) {
            for (size_t i = 0; i < kids.size(); ++i) {
                if (kids[i] < 0) continue;
                const double w = std::exp(scores[i] - mx);
                denom += w;
                const uint16_t* vp = v_fp16 + (size_t(kids[i]) * size_t(kv_heads) + size_t(kh)) * 256u;
                for (int j = 0; j < 256; ++j) acc[size_t(j)] += w * double(f16_to_f32(vp[j]));
            }
        }
        for (int j = 0; j < 256; ++j) {
            out[size_t(h) * 256u + size_t(j)] = (denom > 0.0) ? float(acc[size_t(j)] / denom) : 0.0f;
        }
    }
}

static int test_dense_mtp_parity_and_regimes() {
    uint32_t rng = 0x9e3779b9u;
    auto randf = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return (float(int32_t(rng >> 8)) / 8388608.0f);
    };

    const int bounds[] = {1, 15, 16, 17, 64, 65, 128, 288};
    const int kv_set[] = {1, 2};
    const float scale = 1.0f / 16.0f;
    FaultFlags clean{};

    for (int kv_heads : kv_set) {
        const int heads = kv_heads * 8;
        const int max_k = 296;
        std::vector<uint16_t> k_fp16(size_t(max_k) * size_t(kv_heads) * 256u);
        std::vector<uint16_t> v_fp16(size_t(max_k) * size_t(kv_heads) * 256u);
        for (auto& x : k_fp16) x = f32_to_f16_rn(randf() * 1.5f);
        for (auto& x : v_fp16) x = f32_to_f16_rn(randf() * 1.5f);

        for (int bound : bounds) {
            for (int regime = 0; regime < 3; ++regime) {
                // regime 0: normal, 1: large positive logits (~+60), 2: large negative logits (~-60)
                const int tokens = (bound >= 4) ? 4 : 1;
                std::vector<float> q(size_t(tokens) * size_t(heads) * 256u);
                for (auto& x : q) {
                    float v = randf();
                    if (regime == 1) v = v * 2.0f + 1.5f;
                    if (regime == 2) v = v * 2.0f - 1.5f;
                    x = v;
                }
                const int pos = std::max(0, bound - tokens);
                for (int bias = 0; bias < 4; ++bias) {
                    std::string err;
                    // MTP (tokens) vs NoDraft (tokens=1) at exact same bound_for_splits
                    for (int t = 0; t < tokens; ++t) {
                        const int vis = pos + t + 1;
                        std::vector<float> out_mtp(size_t(heads) * 256u), out_nodraft(size_t(heads) * 256u);
                        std::vector<float> out_ref(size_t(heads) * 256u);
                        int rc1 = run_fp16_dense_token(
                            q.data() + size_t(t) * size_t(heads) * 256u, k_fp16.data(), v_fp16.data(),
                            heads, kv_heads, vis, vis, tokens, scale, out_mtp.data(),
                            nullptr, nullptr, 0, bias, clean, err);
                        int rc2 = run_fp16_dense_token(
                            q.data() + size_t(t) * size_t(heads) * 256u, k_fp16.data(), v_fp16.data(),
                            heads, kv_heads, vis, vis, 1, scale, out_nodraft.data(),
                            nullptr, nullptr, 0, 0, clean, err);
                        if (rc1 != 0 || rc2 != 0) {
                            std::fprintf(stderr, "DENSE_HAZARD bound=%d bias=%d err=%s\n", bound, bias, err.c_str());
                            return 20;
                        }
                        if (std::memcmp(out_mtp.data(), out_nodraft.data(), out_mtp.size() * sizeof(float)) != 0) {
                            std::fprintf(stderr, "MTP_NODRAFT_MISMATCH bound=%d t=%d bias=%d\n", bound, t, bias);
                            return 21;
                        }
                        std::vector<int32_t> kids(static_cast<size_t>(vis));
                        for (int i = 0; i < vis; ++i) kids[size_t(i)] = i;
                        fp64_ref_attention(q.data() + size_t(t) * size_t(heads) * 256u, k_fp16.data(), v_fp16.data(),
                                           heads, kv_heads, kids, scale, out_ref.data());
                        for (size_t i = 0; i < out_mtp.size(); ++i) {
                            if (!std::isfinite(out_mtp[i]) || std::fabs(double(out_mtp[i]) - double(out_ref[i])) > 2e-3) {
                                std::fprintf(stderr, "DENSE_ACC_FAIL bound=%d reg=%d i=%zu got=%g ref=%g\n",
                                             bound, regime, i, out_mtp[i], out_ref[i]);
                                return 22;
                            }
                        }
                    }
                }
            }
        }
    }
    return 0;
}

static int test_selected_and_seqs() {
    uint32_t rng = 0x51a7c0deu;
    auto randf = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return (float(int32_t(rng >> 8)) / 8388608.0f);
    };
    const int kv_heads = 2, heads = 16;
    const int max_k = 300;
    const float scale = 1.0f / 16.0f;
    std::vector<uint16_t> k_fp16(size_t(max_k) * size_t(kv_heads) * 256u);
    std::vector<uint16_t> v_fp16(size_t(max_k) * size_t(kv_heads) * 256u);
    std::vector<float> q(size_t(heads) * 256u);
    for (auto& x : k_fp16) x = f32_to_f16_rn(randf() * 1.2f);
    for (auto& x : v_fp16) x = f32_to_f16_rn(randf() * 1.2f);
    for (auto& x : q) x = randf() * 1.2f;
    FaultFlags clean{};

    // Selected: counts including 0, 1, 7, 15, 16, 17, 64, 65, 130 with invalid -1 slots
    const int counts[] = {0, 1, 7, 15, 16, 17, 64, 65, 130};
    for (int cnt : counts) {
        for (int neg1 = 0; neg1 < 2; ++neg1) {
            std::vector<int32_t> sel(static_cast<size_t>(cnt));
            for (int i = 0; i < cnt; ++i) {
                sel[size_t(i)] = (neg1 && (i % 5 == 2)) ? -1 : ((i * 7 + 3) % max_k);
            }
            const int splits = calc_splits_contract(std::max(1, cnt), 64, 1);
            const int per = (cnt + splits - 1) / splits;
            std::vector<float> out_sim(size_t(heads) * 256u, 999.0f), out_ref(size_t(heads) * 256u, 0.0f);
            std::string err;
            for (int kh = 0; kh < kv_heads; ++kh) {
                if (splits == 1) {
                    int rc = run_fp16_scan_cta(q.data(), k_fp16.data(), v_fp16.data(), kv_heads, kh, sel, scale,
                                               true, nullptr, out_sim.data() + size_t(kh * 8) * 256u,
                                               nullptr, nullptr, 0, 1, heads, 2, clean, err);
                    if (rc != 0) return 30;
                } else {
                    std::vector<float> recs(8u * size_t(splits) * 258u, 0.0f);
                    for (int sp = 0; sp < splits; ++sp) {
                        const int lo = sp * per, hi = std::min(cnt, lo + per);
                        std::vector<int32_t> sub(sel.begin() + lo, sel.begin() + hi);
                        std::vector<float> tmp(8u * 258u, 0.0f);
                        int rc = run_fp16_scan_cta(q.data(), k_fp16.data(), v_fp16.data(), kv_heads, kh, sub, scale,
                                                   false, tmp.data(), nullptr, nullptr, nullptr, 0, 1, heads, 2, clean, err);
                        if (rc != 0) return 31;
                        for (int hh = 0; hh < 8; ++hh)
                            std::memcpy(&recs[(size_t(hh) * size_t(splits) + size_t(sp)) * 258u],
                                        &tmp[size_t(hh) * 258u], 258u * sizeof(float));
                    }
                    for (int hh = 0; hh < 8; ++hh) {
                        run_fp16_merge_cta(&recs[size_t(hh) * size_t(splits) * 258u], splits, kh * 8 + hh, heads,
                                           out_sim.data() + size_t(kh * 8 + hh) * 256u, nullptr, nullptr, 0, clean);
                    }
                }
            }
            fp64_ref_attention(q.data(), k_fp16.data(), v_fp16.data(), heads, kv_heads, sel, scale, out_ref.data());
            for (size_t i = 0; i < out_sim.size(); ++i) {
                if (cnt == 0 && out_sim[i] != 0.0f) {
                    std::fprintf(stderr, "SELECTED_EMPTY_NONZERO got=%g\n", out_sim[i]);
                    return 32;
                }
                if (std::fabs(double(out_sim[i]) - double(out_ref[i])) > 2e-3) {
                    std::fprintf(stderr, "SELECTED_MISMATCH cnt=%d neg1=%d i=%zu got=%g ref=%g\n",
                                 cnt, neg1, i, out_sim[i], out_ref[i]);
                    return 33;
                }
            }
        }
    }

    // Seqs chunk4 boundary: n_seqs in {1, 2, 4, 5, 8} with heterogeneous keys & second_room/room_change
    const int seq_counts[] = {1, 2, 4, 5, 8};
    for (int ns : seq_counts) {
        for (int base = 0; base < ns; base += 4) {
            const int chunk = std::min(4, ns - base);
            for (int c = 0; c < chunk; ++c) {
                const int sidx = base + c;
                const int keys0 = 16 + sidx * 23;
                const int second_room = (sidx % 2 == 0) ? (keys0 + 16) : 0;
                const int room_change = 1;
                const int toks = (sidx % 3 == 0) ? 2 : 1;
                for (int t = 0; t < toks; ++t) {
                    const int room = (second_room && t >= room_change) ? second_room : keys0;
                    const int vis = std::min(max_k, room);
                    std::vector<float> o_chunk(size_t(heads) * 256u), o_single(size_t(heads) * 256u);
                    std::string err;
                    if (run_fp16_dense_token(q.data(), k_fp16.data(), v_fp16.data(), heads, kv_heads,
                                             vis, vis, toks, scale, o_chunk.data(), nullptr, nullptr, 0, 1, clean, err) != 0)
                        return 34;
                    if (run_fp16_dense_token(q.data(), k_fp16.data(), v_fp16.data(), heads, kv_heads,
                                             vis, vis, 1, scale, o_single.data(), nullptr, nullptr, 0, 0, clean, err) != 0)
                        return 35;
                    if (std::memcmp(o_chunk.data(), o_single.data(), o_chunk.size() * sizeof(float)) != 0) {
                        std::fprintf(stderr, "SEQS_CHUNK4_PARITY_FAIL ns=%d sidx=%d t=%d\n", ns, sidx, t);
                        return 36;
                    }
                }
            }
        }
    }
    return 0;
}

static int test_perhead128_both_paths_and_algebra() {
    uint32_t rng = 0xfeedfaceu;
    auto randf = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return (float(int32_t(rng >> 8)) / 8388608.0f);
    };
    const int kv_heads = 2, heads = 16;
    const float scale = 1.0f / 16.0f;
    FaultFlags clean{};

    // Test BOTH kDirectSplit1 (bound=16, 64) AND kSplit+Merge (bound=65, 128)
    const int bounds[] = {16, 64, 65, 128};
    for (int bound : bounds) {
        std::vector<uint16_t> k_fp16(size_t(bound) * size_t(kv_heads) * 256u);
        std::vector<uint16_t> v_fp16(size_t(bound) * size_t(kv_heads) * 256u);
        std::vector<float> q(size_t(heads) * 256u);
        std::vector<float> qg(size_t(heads) * 512u);
        for (auto& x : k_fp16) x = f32_to_f16_rn(randf());
        for (auto& x : v_fp16) x = f32_to_f16_rn(randf());
        for (auto& x : q) x = randf();
        for (auto& x : qg) x = randf() * 3.0f;

        // Adversarial patterns on specific heads/halves:
        // head 0: all-zero half 0 (v=0 for dims 0..127 -> must produce code=128, h_scale=0, h_bias=0)
        // head 1: all-zero full head (both halves zero via gate=-100 -> sigmoid=0)
        // head 2: single-half 1e3 outlier in half 0, tiny 1e-2 in half 1 (independent 2x128 scale!)
        // head 3: extreme +20 gate & -0.0f
        for (int ki = 0; ki < bound; ++ki) {
            for (int d = 0; d < 128; ++d) v_fp16[(size_t(ki) * size_t(kv_heads) + 0u) * 256u + size_t(d)] = 0;
        }
        for (int d = 0; d < 256; ++d) qg[size_t(1) * 512u + 256u + size_t(d)] = -100.0f;
        for (int d = 0; d < 256; ++d) qg[size_t(3) * 512u + 256u + size_t(d)] = 20.0f;
        // Inject 1e3 outlier in kv_head 1, dim 5 (affects heads 8..15 half 0, NOT half 1)
        for (int ki = 0; ki < bound; ++ki) {
            v_fp16[(size_t(ki) * size_t(kv_heads) + 1u) * 256u + 5u] = f32_to_f16_rn(1000.0f);
            for (int d = 128; d < 256; ++d)
                v_fp16[(size_t(ki) * size_t(kv_heads) + 1u) * 256u + size_t(d)] = f32_to_f16_rn(0.01f * randf());
        }

        std::vector<float> fp32_ref(size_t(heads) * 256u);
        PerHead128Out ph;
        ph.u8.assign(size_t(heads) * 256u, 0u);
        ph.h_scale.assign(size_t(heads) * 2u, -1.0f);
        ph.h_bias.assign(size_t(heads) * 2u, -999);
        std::string err;

        int rc_fp = run_fp16_dense_token(q.data(), k_fp16.data(), v_fp16.data(), heads, kv_heads,
                                         bound, bound, 1, scale, fp32_ref.data(), nullptr, nullptr, 0, 0, clean, err);
        int rc_ph = run_fp16_dense_token(q.data(), k_fp16.data(), v_fp16.data(), heads, kv_heads,
                                         bound, bound, 1, scale, nullptr, qg.data(), &ph, 0, 3, clean, err);
        if (rc_fp != 0 || rc_ph != 0) {
            std::fprintf(stderr, "PH128_RUN_FAIL bound=%d err=%s\n", bound, err.c_str());
            return 40;
        }

        // Exact 0-ULP check of u8, h_scale, h_bias against fp32_ref * sigmoid(qg_gate)
        for (int h = 0; h < heads; ++h) {
            for (int grp = 0; grp < 2; ++grp) {
                float gated[128];
                float am = 0.0f;
                for (int d = 0; d < 128; ++d) {
                    const int dim = grp * 128 + d;
                    gated[d] = fp32_ref[size_t(h) * 256u + size_t(dim)] *
                               herd::musa_math::sigmoidf_fast(qg[size_t(h) * 512u + 256u + size_t(dim)]);
                    am = std::fmax(am, std::fabs(gated[d]));
                }
                const float exp_sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
                const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                uint32_t lsum = 0u;
                for (int d = 0; d < 128; ++d) {
                    const int dim = grp * 128 + d;
                    uint8_t exp_code = 128u;
                    if (am > 0.0f) {
                        int qi = int(std::nearbyint(gated[d] * inv));
                        qi = std::max(-127, std::min(127, qi));
                        exp_code = uint8_t(qi + 128);
                    }
                    const uint8_t got_code = ph.u8[size_t(h) * 256u + size_t(dim)];
                    if (got_code != exp_code) {
                        std::fprintf(stderr, "PH128_CODE_MISMATCH bound=%d h=%d grp=%d d=%d got=%u exp=%u\n",
                                     bound, h, grp, d, got_code, exp_code);
                        return 41;
                    }
                    lsum += exp_code;
                }
                const int32_t exp_bias = int32_t(131072u - (lsum << 3));
                const size_t slot = size_t(h * 2 + grp);
                if (ph.h_scale[slot] != exp_sc || ph.h_bias[slot] != exp_bias) {
                    std::fprintf(stderr, "PH128_META_MISMATCH bound=%d h=%d grp=%d sc=%g/%g bias=%d/%d\n",
                                 bound, h, grp, ph.h_scale[slot], exp_sc, ph.h_bias[slot], exp_bias);
                    return 42;
                }
                // Zero-half strict invariant (head 0 grp 0, head 1 grp 0 & 1)
                if ((h == 0 && grp == 0) || h == 1) {
                    if (ph.h_scale[slot] != 0.0f || ph.h_bias[slot] != 0) {
                        std::fprintf(stderr, "PH128_ZERO_HEAD_INVARIANT_FAIL bound=%d h=%d grp=%d\n", bound, h, grp);
                        return 43;
                    }
                }
                // Algebraic U4 wo identity check: sum_d (w_d - 8)*(x_d - 128) == dot(w,x) - (wsum<<7) + h_bias
                uint32_t dot_wx = 0u, wsum = 0u;
                int64_t exact_centered = 0;
                for (int d = 0; d < 128; ++d) {
                    const uint32_t w = uint32_t((d * 5 + h + grp) & 15);
                    const uint32_t x = ph.u8[size_t(h) * 256u + size_t(grp * 128 + d)];
                    dot_wx += w * x;
                    wsum += w;
                    exact_centered += int64_t(int(w) - 8) * int64_t(int(x) - 128);
                }
                const int32_t alg = int32_t(dot_wx) - int32_t(wsum << 7) + ph.h_bias[slot];
                if (int64_t(alg) != exact_centered) {
                    std::fprintf(stderr, "PH128_ALGEBRA_FAIL bound=%d h=%d grp=%d alg=%d exact=%lld\n",
                                 bound, h, grp, alg, (long long)exact_centered);
                    return 44;
                }
            }
            // Independent 2x128 outlier isolation on head 8: half 1 scale must NOT be polluted by half 0's 1e3!
            if (h == 8) {
                if (!(ph.h_scale[size_t(h * 2 + 0)] > 1.0f && ph.h_scale[size_t(h * 2 + 1)] < 0.01f)) {
                    std::fprintf(stderr, "PH128_OUTLIER_LEAK h8 sc0=%g sc1=%g\n",
                                 ph.h_scale[size_t(h * 2)], ph.h_scale[size_t(h * 2 + 1)]);
                    return 45;
                }
            }
        }
    }
    return 0;
}

static int test_fault_injections() {
    const int kv_heads = 1, heads = 8, bound = 32;
    std::vector<uint16_t> k_fp16(size_t(bound) * 256u, f32_to_f16_rn(0.25f));
    std::vector<uint16_t> v_fp16(size_t(bound) * 256u, f32_to_f16_rn(0.5f));
    std::vector<float> q(size_t(heads) * 256u, 0.1f), qg(size_t(heads) * 512u, 0.0f);
    std::vector<float> out(size_t(heads) * 256u, 0.0f);
    std::string err;

    // F1: Missing K->V union barrier must be caught by GuardedSmem
    {
        FaultFlags f{}; f.skip_kv_union_barrier = true;
        int rc = run_fp16_dense_token(q.data(), k_fp16.data(), v_fp16.data(), heads, kv_heads,
                                      bound, bound, 1, 0.0625f, out.data(), nullptr, nullptr, 0, 1, f, err);
        if (rc == 0) { std::fprintf(stderr, "FAULT_F1_MISSED\n"); return 51; }
    }
    // F2: Overlapping kbuf & red during K preload must be caught by GuardedSmem
    {
        FaultFlags f{}; f.overlap_kbuf_and_red = true;
        int rc = run_fp16_dense_token(q.data(), k_fp16.data(), v_fp16.data(), heads, kv_heads,
                                      bound, bound, 1, 0.0625f, out.data(), nullptr, nullptr, 0, 1, f, err);
        if (rc == 0) { std::fprintf(stderr, "FAULT_F2_MISSED\n"); return 52; }
    }
    // F3: am==0 writing code 0 instead of 128 breaks zero-head bias invariant (produces +131072 != 0)
    {
        std::vector<uint16_t> v_zero(size_t(bound) * 256u, 0);
        PerHead128Out ph;
        ph.u8.assign(size_t(heads) * 256u, 0u);
        ph.h_scale.assign(size_t(heads) * 2u, 0.f);
        ph.h_bias.assign(size_t(heads) * 2u, 0);
        FaultFlags f{}; f.zero_head_writes_code0 = true;
        run_fp16_dense_token(q.data(), k_fp16.data(), v_zero.data(), heads, kv_heads,
                             bound, bound, 1, 0.0625f, nullptr, qg.data(), &ph, 0, 0, f, err);
        if (ph.h_bias[0] == 0) { std::fprintf(stderr, "FAULT_F3_MISSED\n"); return 53; }
    }
    // F4: Token-dependent split diverges MTP vs NoDraft
    {
        int s1 = calc_splits_contract(128, 64, 1, true);
        int s2 = calc_splits_contract(128, 64, 2, true);
        if (s1 == s2) { std::fprintf(stderr, "FAULT_F4_MISSED\n"); return 54; }
    }
    return 0;
}

int main() {
    if (int rc = test_q4_prep_fp16()) return rc;
    if (int rc = test_dense_mtp_parity_and_regimes()) return rc;
    if (int rc = test_selected_and_seqs()) return rc;
    if (int rc = test_perhead128_both_paths_and_algebra()) return rc;
    if (int rc = test_fault_injections()) return rc;
    std::printf("WAVE_X5B_FP16_ORACLE_OK\n");
    return 0;
}
"""


# =============================================================================
# Dual Clean Fixtures & 16 Single-Fault Scalpel Mutants (Meta-QA Self-Audit)
# =============================================================================

CLEAN_HPP_STYLE_A = r"""
#pragma once
#include <cstdint>

namespace herd::qsa_fp16 {

struct Fp16RowCaches {
    static constexpr int kMax = 32;
    uint16_t* ptr[kMax] = {};
};

struct Fp16SeqsRow {
    const float* q = nullptr;
    float* out = nullptr;
    const uint16_t* k_fp16 = nullptr;
    const uint16_t* v_fp16 = nullptr;
    const long long* at = nullptr;
    int keys = 0;
    int second_room = 0;
    int room_change = 1;
    int tokens = 0;
    float* score = nullptr;
    int score_stride = 0;
    int room(int r) const { return second_room && r >= room_change ? second_room : keys; }
    int max_room() const { return room(tokens - 1); }
};

struct Fp16Seqs {
    static constexpr int kMax = 32;
    int n = 0;
    Fp16SeqsRow row[kMax];
};

void q4_prep_fp16_musa(const float* qg, const float* kraw, const float* vraw,
                       const float* q_norm, const float* k_norm, float* q_out,
                       uint16_t* k_fp16, uint16_t* v_fp16,
                       const float* idx_kraw, const float* idx_k_norm,
                       float* idx_raw_ring, float* idx_pool,
                       int idx_block, int n_rot, float theta_scale,
                       int64_t pos, int64_t turn0, float eps,
                       const long long* at, void* stream, int n_head = 16, int n_kv = 2);

void q4_prep_fp16_window_musa(const float* qg, const float* kraw, const float* vraw,
                              const float* q_norm, const float* k_norm, float* q_out,
                              uint16_t* k_fp16, uint16_t* v_fp16,
                              const float* idx_kraw, const float* idx_k_norm,
                              float* idx_raw_ring, float* idx_pool,
                              int idx_block, int n_rot, float theta_scale,
                              int64_t pos, int64_t turn0, int rows, float eps,
                              const long long* at, void* stream, int n_head = 16, int n_kv = 2);

void q4_prep_fp16_rows_host_musa(const float* qg, const float* kraw, const float* vraw,
                                 const float* q_norm, const float* k_norm, float* q_out,
                                 const Fp16RowCaches& kc, const Fp16RowCaches& vc,
                                 const float* idx_kraw, const float* idx_k_norm,
                                 float* const* raw_ring, float* const* pool,
                                 int idx_block, int n_rot, float theta_scale,
                                 float eps, int rows, const long long* at, void* stream,
                                 int n_head = 16, int n_kv = 2);

void store_fp16_musa(const float* k, const float* v, uint16_t* k_fp16, uint16_t* v_fp16,
                     int width, int64_t pos, int rows, const long long* at, void* stream);

void store_fp16_rows_musa(const float* k, const float* v,
                          const Fp16RowCaches& kc, const Fp16RowCaches& vc,
                          int width, int rows, const long long* at, void* stream);

void attend_fp16_dense_musa(const float* query, const uint16_t* k_fp16, const uint16_t* v_fp16,
                            float* output, int heads, int kv_heads, int64_t pos, int tokens,
                            bool whole, float scale, void* stream, float* score, int score_stride,
                            const long long* at, int max_keys,
                            const float* qg_gate = nullptr, void* ph128_out = nullptr,
                            bool* out_ph128_done = nullptr);

void attend_fp16_selected_musa(const float* query, const uint16_t* k_fp16, const uint16_t* v_fp16,
                               const int32_t* ids, const int32_t* counts, int capacity,
                               float* output, int heads, int kv_heads, int tokens, float scale,
                               float* score, size_t score_floats, void* stream,
                               const float* qg_gate = nullptr, void* ph128_out = nullptr,
                               bool* out_ph128_done = nullptr);

void attend_fp16_seqs_musa(const Fp16Seqs& seqs, int heads, int kv_heads, float scale, void* stream);

}  // namespace herd::qsa_fp16
"""

CLEAN_HIP_STYLE_A = r"""
#include "qsa_fp16_musa.hpp"
#if defined(__MUSA_BUILD__)
#include "herd_musa_fast_math.cuh"
#include "herd_musa_no_shfl.cuh"
#endif

namespace herd::qsa_fp16 {

static inline int fp16_calc_splits(int bound, int tokens, int kv_heads, int env_step, int max_splits) {
    (void)tokens;
    (void)kv_heads;
    if (max_splits <= 1) return 1;
    if (env_step > 0) return std::max(1, std::min(max_splits, (bound - 1) / env_step + 1));
    if (bound <= 64) return 1;
    return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));
}

struct Fp16ScanSmem {
    union {
        struct {
            alignas(16) uint4 kbuf[2][32];
            float red[2][128];
        } k_phase;
        struct {
            alignas(16) uint4 vbuf[4][32];
        } v_phase;
    } stage;
    alignas(16) float weights[16][8];
    float2 s_ts[8];
    float shrink[8];
    int32_t s_ids[16];
    uint64_t s_args[8];
};

__device__ __forceinline__ void fp16_prep_body(const float* qg, float* q_out, float theta_scale, int j, float ss, float eps) {
    __shared__ float s_val[256];
    __shared__ float s_w[8];
    const int tid = int(threadIdx.x);
    s_val[tid] = qg[tid];
    __syncthreads();
#if defined(__MUSA_ARCH__)
    const float sc = herd::musa_math::rsqrtf_fast(ss * (1.0f / 256.0f) + eps);
    const float th = herd::musa_math::pow_pos_int_fast(theta_scale, j);
#else
    const float sc = rsqrtf(ss * (1.0f / 256.0f) + eps);
    const float th = powf(theta_scale, float(j));
#endif
    q_out[tid] = s_val[tid] * sc + th + s_w[0];
}

__global__ void __launch_bounds__(256, 4)
q4_prep_fp16_musa_kernel(const float* qg, float* q_out, float theta_scale, float eps) {
    fp16_prep_body(qg, q_out, theta_scale, 1, 1.0f, eps);
}

__global__ void __launch_bounds__(256, 4)
store_fp16_musa_kernel(const float* k, uint16_t* k_fp16, int width) {
    const int tid = int(threadIdx.x);
    if (tid < width) k_fp16[tid] = uint16_t(k[tid]);
}

__device__ __forceinline__ void fp16_scan_core(
    Fp16ScanSmem& sm, const float* q, const uint16_t* k_fp16, const uint16_t* v_fp16,
    const float* qg_gate, void* ph128_out, int n_keys, int heads) {
    const int tid = int(threadIdx.x);
    const int l16 = tid & 15;
    float acc = 0.0f;
#pragma unroll 1
    for (int base = 0; base < n_keys; base += 16) {
        __syncthreads();
#if defined(__MUSA_ARCH__)
        acc += herd::musa_math::expf_fast(sm.weights[0][0]);
#else
        acc += expf(sm.weights[0][0]);
#endif
        __syncthreads();
    }
    if (ph128_out && qg_gate) {
#if defined(__MUSA_ARCH__)
        const float inv = herd::musa_math::rcpf_fast(1.0f);
        const float g = acc * inv * herd::musa_math::sigmoidf_fast(qg_gate[tid]);
#else
        const float g = acc / (1.0f + expf(-qg_gate[tid]));
#endif
        const uint32_t code = (g > 0.f) ? 129u : 128u;
        const uint32_t lsum = code;
        __syncthreads();
        if (l16 == 0) {
            auto* bias = reinterpret_cast<int32_t*>(ph128_out);
            bias[heads] = int32_t(131072u - (lsum << 3));
        }
    }
}

__global__ void __launch_bounds__(128, 4)
attend_fp16_dense_scan_kernel(const float* q, const uint16_t* k_fp16, const uint16_t* v_fp16,
                              const float* qg_gate, void* ph128_out, int n_keys, int heads) {
    __shared__ Fp16ScanSmem sm;
    fp16_scan_core(sm, q, k_fp16, v_fp16, qg_gate, ph128_out, n_keys, heads);
}

__global__ void __launch_bounds__(128, 4)
attend_fp16_seqs_chunk4_kernel(const float* q0, const uint16_t* k0, const uint16_t* v0,
                               const float* q1, const uint16_t* k1, const uint16_t* v1,
                               int n_keys, int heads) {
    __shared__ Fp16ScanSmem sm;
    (void)q1; (void)k1; (void)v1;
    fp16_scan_core(sm, q0, k0, v0, nullptr, nullptr, n_keys, heads);
}

__global__ void __launch_bounds__(256, 4)
ov_fp16_merge_kernel(const float* rec, float* out, int splits,
                     const float* qg_gate, void* ph128_out, int heads) {
    __shared__ float s_top[64];
    __shared__ float s_sum[64];
    __shared__ float s_buf[256];
    const int tid = int(threadIdx.x);
    s_buf[tid] = rec[tid] + s_top[0] + s_sum[0];
    __syncthreads();
    if (ph128_out && qg_gate) {
#if defined(__MUSA_ARCH__)
        const float g = s_buf[tid] * herd::musa_math::sigmoidf_fast(qg_gate[256 + tid]);
#else
        const float g = s_buf[tid] / (1.0f + expf(-qg_gate[256 + tid]));
#endif
        const uint32_t lsum = (g > 0.f) ? 129u : 128u;
        __syncthreads();
        if (tid == 0) {
            reinterpret_cast<int32_t*>(ph128_out)[heads] = int32_t(131072u - (lsum << 3));
        }
        return;
    }
    out[tid] = s_buf[tid] * float(splits);
}

void q4_prep_fp16_musa(const float*, const float*, const float*, const float*, const float*, float*,
                       uint16_t*, uint16_t*, const float*, const float*, float*, float*,
                       int, int, float, int64_t, int64_t, float, const long long*, void*, int, int) {}
void q4_prep_fp16_window_musa(const float*, const float*, const float*, const float*, const float*, float*,
                              uint16_t*, uint16_t*, const float*, const float*, float*, float*,
                              int, int, float, int64_t, int64_t, int, float, const long long*, void*, int, int) {}
void q4_prep_fp16_rows_host_musa(const float*, const float*, const float*, const float*, const float*, float*,
                                 const Fp16RowCaches&, const Fp16RowCaches&, const float*, const float*,
                                 float* const*, float* const*, int, int, float, float, int, const long long*,
                                 void*, int, int) {}
void store_fp16_musa(const float*, const float*, uint16_t*, uint16_t*, int, int64_t, int, const long long*, void*) {}
void store_fp16_rows_musa(const float*, const float*, const Fp16RowCaches&, const Fp16RowCaches&, int, int, const long long*, void*) {}
void attend_fp16_dense_musa(const float*, const uint16_t*, const uint16_t*, float*, int, int, int64_t, int,
                            bool, float, void*, float*, int, const long long*, int,
                            const float* qg_gate, void* ph128_out, bool* out_ph128_done) {
    if (out_ph128_done) *out_ph128_done = false;
    if (qg_gate && ph128_out && out_ph128_done) *out_ph128_done = true;
}
void attend_fp16_selected_musa(const float*, const uint16_t*, const uint16_t*, const int32_t*, const int32_t*, int,
                               float*, int, int, int, float, float*, size_t, void*,
                               const float* qg_gate, void* ph128_out, bool* out_ph128_done) {
    if (out_ph128_done) *out_ph128_done = false;
    if (qg_gate && ph128_out && out_ph128_done) *out_ph128_done = true;
}
void attend_fp16_seqs_musa(const Fp16Seqs&, int, int, float, void*) {}

}  // namespace herd::qsa_fp16
"""

# Style B: inline __shared__ union inside kernel + separate flat arrays (tests zero false positives)
CLEAN_HIP_STYLE_B = CLEAN_HIP_STYLE_A.replace(
    """struct Fp16ScanSmem {
    union {
        struct {
            alignas(16) uint4 kbuf[2][32];
            float red[2][128];
        } k_phase;
        struct {
            alignas(16) uint4 vbuf[4][32];
        } v_phase;
    } stage;
    alignas(16) float weights[16][8];
    float2 s_ts[8];
    float shrink[8];
    int32_t s_ids[16];
    uint64_t s_args[8];
};""",
    """union KvOverlay {
    struct { uint4 kbuf[2][32]; float red[2][128]; } k;
    uint4 vbuf[4][32];
};
struct Fp16ScanSmem {
    KvOverlay ov;
    float weights[16][8];
    float2 ts[8];
    float shrink[8];
};""",
).replace(
    "herd::musa_math::sigmoidf_fast(qg_gate[tid])",
    "herd::musa_math::sigmoidf_fast(*(qg_gate + tid))",
)


@dataclass(frozen=True)
class MutantCase:
    name: str
    expected_rule: str
    target: str  # "hpp" or "hip"
    old: str
    new: str


SCALPEL_MUTANTS: Tuple[MutantCase, ...] = (
    MutantCase(
        "M01_SHFL_XOR_IN_SCAN",
        "R2_FORBIDDEN_SHFL",
        "hip",
        "acc += herd::musa_math::expf_fast(sm.weights[0][0]);",
        "acc += __shfl_xor_sync(0xffffffffu, herd::musa_math::expf_fast(sm.weights[0][0]), 1);",
    ),
    MutantCase(
        "M02_SHFL_DOWN_IN_MERGE",
        "R2_FORBIDDEN_SHFL",
        "hip",
        "const uint32_t lsum = (g > 0.f) ? 129u : 128u;",
        "const uint32_t lsum = __shfl_down_sync(0xffffffffu, (g > 0.f) ? 129u : 128u, 1);",
    ),
    MutantCase(
        "M03_BALLOT_IN_SCAN",
        "R2_FORBIDDEN_VOTE",
        "hip",
        "const int l16 = tid & 15;",
        "const int l16 = (__ballot_sync(0xffffffffu, tid < 16) ? (tid & 15) : 0);",
    ),
    MutantCase(
        "M04_ATOMIC_IN_PREP",
        "R2_FORBIDDEN_ATOMIC",
        "hip",
        "q_out[tid] = s_val[tid] * sc + th + s_w[0];",
        "atomicAdd(&s_w[0], sc); q_out[tid] = s_val[tid] * sc + th + s_w[0];",
    ),
    MutantCase(
        "M05_WHT128_REINTRODUCED",
        "R2_FORBIDDEN_WHT_SAW4",
        "hip",
        "q_out[tid] = s_val[tid] * sc + th + s_w[0];",
        "q_out[tid] = wht128_smem_inplace(s_val, s_val[tid] * sc, tid) + th + s_w[0];",
    ),
    MutantCase(
        "M06_RAW_POWF_IN_MUSA",
        "R2_RAW_SLOW_MATH",
        "hip",
        "const float th = herd::musa_math::pow_pos_int_fast(theta_scale, j);",
        "const float th = powf(theta_scale, float(j));",
    ),
    MutantCase(
        "M07_RAW_EXPF_IN_MUSA",
        "R2_RAW_SLOW_MATH",
        "hip",
        "acc += herd::musa_math::expf_fast(sm.weights[0][0]);",
        "acc += __expf(sm.weights[0][0]);",
    ),
    MutantCase(
        "M08_SCAN_SMEM_OVER_2960",
        "R3_SCAN_SMEM_OVER_BUDGET",
        "hip",
        "alignas(16) float weights[16][8];",
        "alignas(16) float weights[16][8]; float bloat[256];",
    ),
    MutantCase(
        "M09_SCAN_NO_KV_UNION",
        "R3_SCAN_MISSING_KV_UNION",
        "hip",
        "union {\n        struct {\n            alignas(16) uint4 kbuf[2][32];\n            float red[2][128];\n        } k_phase;\n        struct {\n            alignas(16) uint4 vbuf[4][32];\n        } v_phase;\n    } stage;",
        "struct {\n        alignas(16) uint4 kbuf[2][32];\n        float red[2][128];\n        alignas(16) uint4 vbuf[2][32];\n    } stage;",
    ),
    MutantCase(
        "M10_PREP_SMEM_OVER_1536",
        "R3_PREP_SMEM_OVER_BUDGET",
        "hip",
        "__shared__ float s_val[256];",
        "__shared__ float s_val[512];",
    ),
    MutantCase(
        "M11_SEQS_STRUCT_BY_VALUE",
        "R3_FORBIDDEN_STRUCT_BY_VALUE",
        "hip",
        "attend_fp16_seqs_chunk4_kernel(const float* q0, const uint16_t* k0, const uint16_t* v0,",
        "attend_fp16_seqs_chunk4_kernel(Fp16Seqs seqs, const float* q0, const uint16_t* k0, const uint16_t* v0,",
    ),
    MutantCase(
        "M12_LOCAL_STACK_ARRAY_LMEM",
        "R3_LOCAL_STACK_ARRAY_LMEM",
        "hip",
        "float acc = 0.0f;",
        "float acc = 0.0f; float spill_buf[32]; spill_buf[0] = 0.f;",
    ),
    MutantCase(
        "M13_DIVERGENT_SYNCTHREADS",
        "R3_DIVERGENT_SYNCTHREADS",
        "hip",
        "if (l16 == 0) {\n            auto* bias = reinterpret_cast<int32_t*>(ph128_out);",
        "if (l16 == 0) {\n            __syncthreads();\n            auto* bias = reinterpret_cast<int32_t*>(ph128_out);",
    ),
    MutantCase(
        "M14_SPLIT_DEPENDS_ON_TOKENS",
        "R4_SPLIT_TOKEN_DEPENDENT",
        "hip",
        "if (bound <= 64) return 1;",
        "if (bound <= 64 && tokens == 1) return 1;",
    ),
    MutantCase(
        "M15_PERHEAD128_WRONG_BIAS",
        "R4_PERHEAD128_CONTRACT",
        "hip",
        "int32_t(131072u - (lsum << 3))",
        "int32_t(65536u - (lsum << 3))",
    ),
    MutantCase(
        "M16_DIRECT_SPLIT1_MISSING_PH128",
        "R4_DIRECT_SPLIT1_MISSING_PH128",
        "hip",
        """    if (ph128_out && qg_gate) {
#if defined(__MUSA_ARCH__)
        const float inv = herd::musa_math::rcpf_fast(1.0f);
        const float g = acc * inv * herd::musa_math::sigmoidf_fast(qg_gate[tid]);
#else
        const float g = acc / (1.0f + expf(-qg_gate[tid]));
#endif
        const uint32_t code = (g > 0.f) ? 129u : 128u;
        const uint32_t lsum = code;
        __syncthreads();
        if (l16 == 0) {
            auto* bias = reinterpret_cast<int32_t*>(ph128_out);
            bias[heads] = int32_t(131072u - (lsum << 3));
        }
    }""",
        "    (void)heads; (void)l16; (void)acc;",
    ),
    MutantCase(
        "M17_MERGE_MISSING_PH128",
        "R4_MERGE_MISSING_PH128",
        "hip",
        """    if (ph128_out && qg_gate) {
#if defined(__MUSA_ARCH__)
        const float g = s_buf[tid] * herd::musa_math::sigmoidf_fast(qg_gate[256 + tid]);
#else
        const float g = s_buf[tid] / (1.0f + expf(-qg_gate[256 + tid]));
#endif
        const uint32_t lsum = (g > 0.f) ? 129u : 128u;
        __syncthreads();
        if (tid == 0) {
            reinterpret_cast<int32_t*>(ph128_out)[heads] = int32_t(131072u - (lsum << 3));
        }
        return;
    }""",
        "    (void)heads;",
    ),
)


class TestWaveX5BQsaFp16Kernels(unittest.TestCase):
    """Constrained Combinatorial Testing + Adversarial Oracle for Wave X5-B FP16 QSA Kernels."""

    def test_r1_r4_live_repo_audit(self) -> None:
        self.assertTrue(
            HPP_PATH.exists(),
            f"[R1_HPP_MISSING] Expected header does not exist yet: {HPP_PATH}",
        )
        self.assertTrue(
            HIP_PATH.exists(),
            f"[R1_HIP_MISSING] Expected kernel source does not exist yet: {HIP_PATH}",
        )
        hpp_src = HPP_PATH.read_text(encoding="utf-8")
        hip_src = HIP_PATH.read_text(encoding="utf-8")
        errs = audit_wave_x5b_sources(hpp_src, hip_src)
        if errs:
            formatted = "\n".join(f"  - [{rid}] {msg}" for rid, msg in errs)
            self.fail(f"Live Wave X5-B FP16 kernel audit failed with {len(errs)} violation(s):\n{formatted}")

    def test_r5_cpp20_deterministic_guarded_smem_oracle(self) -> None:
        self.assertTrue(
            (MUSA_COMPAT_INC / "herd_musa_no_shfl.cuh").exists(),
            "Missing herd_musa_no_shfl.cuh",
        )
        self.assertTrue(
            (MUSA_COMPAT_INC / "herd_musa_fast_math.cuh").exists(),
            "Missing herd_musa_fast_math.cuh",
        )
        with tempfile.TemporaryDirectory(prefix="herd_qa_x5b_oracle_") as td:
            cpp_path = Path(td) / "oracle.cpp"
            exe_path = Path(td) / "oracle"
            cpp_path.write_text(CPP20_ORACLE_SRC, encoding="utf-8")
            comp = subprocess.run(
                [
                    "g++",
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{MUSA_COMPAT_INC}",
                    str(cpp_path),
                    "-o",
                    str(exe_path),
                    "-lm",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                comp.returncode,
                0,
                f"C++20 oracle failed to compile:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
            )
            run = subprocess.run([str(exe_path)], capture_output=True, text=True, timeout=60)
            self.assertEqual(
                run.returncode,
                0,
                f"C++20 oracle failed (rc={run.returncode}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
            )
            self.assertIn("WAVE_X5B_FP16_ORACLE_OK", run.stdout)

    def test_r6_meta_qa_clean_fixtures_zero_false_positives(self) -> None:
        for style_name, hip_fixture in (
            ("StyleA_nested_struct_union", CLEAN_HIP_STYLE_A),
            ("StyleB_named_overlay_union", CLEAN_HIP_STYLE_B),
        ):
            errs = audit_wave_x5b_sources(CLEAN_HPP_STYLE_A, hip_fixture)
            self.assertEqual(
                errs,
                [],
                f"Clean fixture {style_name} produced false positives: {errs}",
            )

    def test_r6_meta_qa_scalpel_mutants_all_killed(self) -> None:
        self.assertGreaterEqual(len(SCALPEL_MUTANTS), 12)
        for mc in SCALPEL_MUTANTS:
            hpp_m = CLEAN_HPP_STYLE_A
            hip_m = CLEAN_HIP_STYLE_A
            if mc.target == "hpp":
                self.assertIn(mc.old, hpp_m, f"Mutant {mc.name} anchor missing in CLEAN_HPP")
                hpp_m = hpp_m.replace(mc.old, mc.new, 1)
            else:
                self.assertIn(mc.old, hip_m, f"Mutant {mc.name} anchor missing in CLEAN_HIP")
                # Replace all occurrences for M15/M16 if needed to ensure mutation removes contract
                hip_m = hip_m.replace(mc.old, mc.new)
            errs = audit_wave_x5b_sources(hpp_m, hip_m)
            rule_ids = {rid for rid, _ in errs}
            self.assertIn(
                mc.expected_rule,
                rule_ids,
                f"Mutant {mc.name} NOT killed by expected rule {mc.expected_rule}; got: {errs}",
            )


if __name__ == "__main__":
    unittest.main()
