#!/usr/bin/env python3
"""Wave M3 Slice 2 (M3-O04-QSA) Adversarial TDD & Constrained Combinatorial Testing (CCT) Suite.

Target under test:
  features/turboquant-kv/src/attention_overhaul.hip
    - ov_saw_regq_hottail_scan<Selected, Fused, QrSmem>
    - ov_saw_skinny_hot / ov_saw_skinny_window_hot / ov_saw_selected_hot
    - ov_musa_qsa_fuse_merge_enabled / ov_launch_saw4_hot_tail_musa

Hardware Laws (MTT S80 mp_21, MUSA 4.3.0, proven in Wave M2):
  1. 4-Cluster 3 KiB SMEM Occupancy Cliff:
       <= 3,072 B -> 32/32 CTAs (100% MP); 4 KiB -> 20-24 CTAs; 8 KiB -> 11-12 CTAs.
     Previous ov_saw_skinny_hot<*, false> used Tile=32, HotTile=8 + standalone s_fac/s_denom
     = 5,688 B. Target: Tile=16, HotTile=4 + sk/fuse storage reuse -> 2,796 B (<= 2,848 B).
  2. Static Global-Atomic Degrade Law:
       Any kernel with .global_atomic_count > 0 degrades ~3.65x even in a dead branch.
     Fused=false MUST have 0 atomicAdd; HERD_MUSA_QSA_FUSE_MERGE MUST default OFF (=1 opt-in).
  3. SLC Coherence & LD_VOLATILE_B32 Law:
       tid==0-only __musa_barrier_slc() misses tid 1..127 rec writes/reads (historical exact=False);
       const volatile float* forces DMA_CFI_FLUSHINV_SLC_NEW_ALLOC per load (+8.3 us/layer).
       Fix: all-128T release barrier -> __syncthreads() -> tid==0 atomicAdd -> __syncthreads()
            -> if (!s_is_last) return -> all-128T acquire barrier -> plain const float* read,
            with tid==0 done_cnt self-reset flushed to SLC.

Ordered Requirements (N = 9, error-prone first):
  R1  SMEM_TILE16_HOTTILE4          MUSA Tile==16, HotTile==4, Tile*128>=2048 (smem_v), HotTile*512<=Tile*128 (sh_hot).
  R2  SMEM_UNION_UNDER_3KB          QrSmem=false static SMEM <= 2,848 B (< 3,072 B cliff); s_fac/s_denom share sk
                                    storage (union or reinterpret_cast; no standalone __shared__ s_fac/s_denom); alignas(16).
  R3  WEIGHTS_LANE_OOB_GUARD        Under Tile==16, ALL 3 softmax loops (Cold, Hot, Selected) guard weights[lane][hh]
                                    with lane < count/Tile/HotTile (blocking lane 16..31 smashing shrink[8]!).
  R4  RELEASE_ALL128T_SLC           After rec/hdr writes (incl. empty split!), all-128T __musa_barrier_slc() OUTSIDE
                                    if (tid==0) -> __syncthreads() -> tid==0 atomicAdd -> __syncthreads() -> last gate.
  R5  ACQUIRE_ALL128T_SLC           After if (!s_is_last) return; and BEFORE first rec read, all-128T __musa_barrier_slc()
                                    OUTSIDE if (tid==0).
  R6  SELF_RESET_IDEMPOTENT         done_cnt[slot * kMusaQsaDoneStride] = 0u strictly AFTER last gate, inside tid==0,
                                    followed by >=1 __musa_barrier_slc() before kernel exit (Graph replay idempotency).
  R7  ZERO_VOLATILE_MERGE           ZERO `volatile` qualifiers in Fused merge path (kills +8.3 us/layer MIR storm).
  R8  ZERO_ATOMIC_NONFUSED_OPTIN    Zero atomicAdd outside if constexpr (Fused); HERD_MUSA_QSA_FUSE_MERGE explicit =1 opt-in;
                                    ov_launch_saw4_hot_tail_musa routes fuse_on=false && splits>=2 to Fused=false.
  R9  WINDOW_AND_SPLITS1_COHERENCE  Single (slot=kh), Window (slot=t*kv_heads+kh), Selected share scan core;
                                    splits==1 reuses sk (2048 B) as smem_v[2][256] and zeros out when n==0.
"""
from __future__ import annotations

import math
import pathlib
import random
import re
import sys
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[3]
ATTN_HIP = ROOT / "features/turboquant-kv/src/attention_overhaul.hip"

# Verbatim kernel constants
OV_SIGN1 = (0xE46A0359, 0x42F85949, 0xA4C63BBB, 0x49F250A9)
OV_SIGN2 = (0x16ACEE90, 0x3F628FDC, 0xB7A5357A, 0xBEA56562)
K_RECORD = 258
K_HEAD_DIM = 256
K_HEADS_PER_KV = 8
K_UNIT = 0.08838834764831845  # 1 / sqrt(128)
K_FUSE_MAX_SPLITS = 16
K_DONE_STRIDE = 16
SMEM_HARD_CLIFF = 3072
SMEM_TARGET_MAX = 2848


# ============================================================================
# Part 1: Comment/String Stripper, MUSA Preprocessor, Brace & SMEM Analyzers
# ============================================================================

def strip_comments_and_strings(code: str) -> str:
    """Strip C/C++ // and /* */ comments while preserving string/char literals and line count."""
    out: list[str] = []
    i = 0
    n = len(code)
    while i < n:
        c = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and code[i] != "\n":
                i += 1
        elif c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (code[i] == "*" and code[i + 1] == "/"):
                if code[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        elif c == '"':
            out.append('"')
            i += 1
            while i < n and code[i] != '"':
                if code[i] == "\\" and i + 1 < n:
                    out.append(code[i : i + 2])
                    i += 2
                else:
                    out.append(code[i])
                    i += 1
            if i < n:
                out.append('"')
                i += 1
        elif c == "'":
            out.append("'")
            i += 1
            while i < n and code[i] != "'":
                if code[i] == "\\" and i + 1 < n:
                    out.append(code[i : i + 2])
                    i += 2
                else:
                    out.append(code[i])
                    i += 1
            if i < n:
                out.append("'")
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def preprocess_musa_branch(code: str, musa_build: bool = True, musacc: bool = True) -> str:
    """Evaluate #if/#ifdef/#elif/#else/#endif directives for MUSA macro truth values.

    Preserves non-MUSA/unknown guards conservatively as active so unrelated conditionals stay visible,
    while accurately picking the active branch of __MUSA_BUILD__ and __MUSACC__ conditionals.
    """
    macros = {
        "__MUSA_BUILD__": 1 if musa_build else 0,
        "__MUSACC__": 1 if musacc else 0,
        "__HIPCC__": 1 if musacc else 0,
        "__CUDACC__": 0 if musacc else 1,
    }

    def eval_cond(expr: str) -> bool | None:
        e = expr.strip()
        # Only collapse expressions that exclusively reference our known macros / constants.
        tokens = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", e))
        allowed = set(macros) | {"defined"}
        if not tokens or not tokens.issubset(allowed):
            return None
        py_e = re.sub(r"defined\s*\(\s*([A-Za-z_]\w*)\s*\)", lambda m: str(macros[m.group(1)]), e)
        py_e = re.sub(r"defined\s+([A-Za-z_]\w*)", lambda m: str(macros[m.group(1)]), py_e)
        for k, v in macros.items():
            py_e = re.sub(rf"\b{k}\b", str(v), py_e)
        py_e = py_e.replace("&&", " and ").replace("||", " or ").replace("!", " not ")
        try:
            return bool(eval(py_e, {"__builtins__": {}}, {}))
        except Exception:
            return None

    # Stack entries: (known: bool, active_now: bool, any_taken: bool, parent_active: bool)
    stack: list[tuple[bool, bool, bool, bool]] = []
    out_lines: list[str] = []

    def cur_active() -> bool:
        return stack[-1][1] if stack else True

    for line in code.splitlines(keepends=True):
        s = line.lstrip()
        if s.startswith("#"):
            m_ifdef = re.match(r"#\s*(ifdef|ifndef)\s+([A-Za-z_]\w*)", s)
            m_if = re.match(r"#\s*if\b(.*)", s)
            m_elif = re.match(r"#\s*elif\b(.*)", s)
            m_else = re.match(r"#\s*else\b", s)
            m_endif = re.match(r"#\s*endif\b", s)
            if m_ifdef:
                parent = cur_active()
                name = m_ifdef.group(2)
                if name in macros:
                    val = bool(macros[name])
                    if m_ifdef.group(1) == "ifndef":
                        val = not val
                    stack.append((True, parent and val, val, parent))
                else:
                    stack.append((False, parent, True, parent))
                out_lines.append("\n")
                continue
            if m_if:
                parent = cur_active()
                val = eval_cond(m_if.group(1))
                if val is not None:
                    stack.append((True, parent and val, val, parent))
                else:
                    stack.append((False, parent, True, parent))
                out_lines.append("\n")
                continue
            if m_elif and stack:
                known, _act, any_taken, parent = stack.pop()
                val = eval_cond(m_elif.group(1))
                if known and val is not None:
                    take = (not any_taken) and val
                    stack.append((True, parent and take, any_taken or val, parent))
                else:
                    stack.append((False, parent, True, parent))
                out_lines.append("\n")
                continue
            if m_else and stack:
                known, _act, any_taken, parent = stack.pop()
                if known:
                    take = not any_taken
                    stack.append((True, parent and take, True, parent))
                else:
                    stack.append((False, parent, True, parent))
                out_lines.append("\n")
                continue
            if m_endif and stack:
                stack.pop()
                out_lines.append("\n")
                continue
        out_lines.append(line if cur_active() else "\n")
    return "".join(out_lines)


def extract_brace_block(code: str, open_brace_idx: int) -> tuple[str, int]:
    """Return (inner_text, close_brace_idx) for balanced '{ ... }' starting at open_brace_idx."""
    assert code[open_brace_idx] == "{"
    depth = 0
    for i in range(open_brace_idx, len(code)):
        ch = code[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return code[open_brace_idx + 1 : i], i
    raise ValueError("Unbalanced braces")


def extract_function_body(code: str, name: str) -> str | None:
    """Locate function definition `name(...) { ... }` and return its inner body."""
    for m in re.finditer(rf"\b{re.escape(name)}\s*\(", code):
        # Match balanced parameter list
        i = m.end() - 1
        depth = 0
        while i < len(code):
            if code[i] == "(":
                depth += 1
            elif code[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if depth != 0:
            continue
        j = i + 1
        while j < len(code) and code[j] in " \t\r\n":
            j += 1
        # Skip optional noexcept / const qualifiers before '{'
        m_tail = re.match(r"(?:(?:const|noexcept)\s*)*\{", code[j:])
        if m_tail:
            brace_idx = j + m_tail.end() - 1
            body, _ = extract_brace_block(code, brace_idx)
            return body
    return None


def eval_int_expr(expr: str, env: dict[str, int]) -> int:
    """Safely evaluate integer C++ constexpr / array bound expressions including ternary ?:."""
    e = expr.strip()
    # Replace C++ ternary `cond ? a : b` recursively (right-to-left simple)
    while "?" in e:
        m = re.search(r"([^?:()]+)\?\s*([^?:()]+)\s*:\s*([^?:()]+)", e)
        if not m:
            break
        cond_s, a_s, b_s = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
        cond_val = bool(eval_int_expr(cond_s, env))
        rep = a_s if cond_val else b_s
        e = e[: m.start()] + f"({rep})" + e[m.end() :]
    # Strip integer suffixes like 16u, 4UL
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    e = e.replace("&&", " and ").replace("||", " or ").replace("!", " not ")
    return int(eval(e, {"__builtins__": {}}, env))


BASE_TYPE_SIZES: dict[str, int] = {
    "uint8_t": 1, "int8_t": 1, "char": 1, "unsigned char": 1, "bool": 1,
    "uint16_t": 2, "int16_t": 2, "short": 2, "__half": 2, "half": 2,
    "uint32_t": 4, "int32_t": 4, "int": 4, "unsigned": 4, "unsigned int": 4, "float": 4,
    "uint64_t": 8, "int64_t": 8, "double": 8, "float2": 8, "uint2": 8, "int2": 8,
    "uint4": 16, "int4": 16, "float4": 16,
}


def compute_compound_size(kind: str, body: str, env: dict[str, int],
                          typedefs: dict[str, int]) -> tuple[int, list[str]]:
    """Compute exact bare byte size of a struct (sum) or union (max) body & collect member names."""
    sizes: list[int] = []
    members: list[str] = []
    i = 0
    n = len(body)
    while i < n:
        while i < n and body[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break
        # Optional alignas(...)
        m_al = re.match(r"alignas\s*\([^)]*\)\s*", body[i:])
        if m_al:
            i += m_al.end()
        # Nested struct / union
        m_agg = re.match(r"\b(struct|union)\b(?:\s+[A-Za-z_]\w*)?\s*\{", body[i:])
        if m_agg:
            sub_kind = m_agg.group(1)
            brace_pos = i + m_agg.end() - 1
            sub_body, close_pos = extract_brace_block(body, brace_pos)
            sub_sz, sub_mems = compute_compound_size(sub_kind, sub_body, env, typedefs)
            members.extend(sub_mems)
            semi = body.find(";", close_pos + 1)
            decl_tail = body[close_pos + 1 : semi].strip() if semi != -1 else ""
            # Optional array dims after aggregate declarator
            mul = 1
            for dm in re.finditer(r"\[([^\]]+)\]", decl_tail):
                mul *= eval_int_expr(dm.group(1), env)
            nm = re.match(r"([A-Za-z_]\w*)", decl_tail)
            if nm:
                members.append(nm.group(1))
            sizes.append(sub_sz * mul)
            i = (semi + 1) if semi != -1 else n
            continue
        # Regular field statement up to ';'
        semi = body.find(";", i)
        if semi == -1:
            break
        stmt = body[i:semi].strip()
        i = semi + 1
        if not stmt:
            continue
        sz, names = parse_var_decl_size(stmt, env, typedefs)
        sizes.append(sz)
        members.extend(names)
    if not sizes:
        return 0, members
    return (max(sizes) if kind == "union" else sum(sizes)), members


def parse_var_decl_size(decl: str, env: dict[str, int], typedefs: dict[str, int]) -> tuple[int, list[str]]:
    """Parse a single C++ variable declaration (e.g. `float weights[Tile][9]`) into (bytes, names)."""
    s = re.sub(r"\b(?:alignas\s*\([^)]*\)|__shared__|static|const|volatile)\b", " ", decl).strip()
    # Match longest type prefix
    type_names = sorted(list(BASE_TYPE_SIZES.keys()) + list(typedefs.keys()), key=len, reverse=True)
    base_sz = None
    rest = ""
    for tn in type_names:
        m = re.match(rf"^{re.escape(tn)}\b(.*)$", s, re.S)
        if m:
            base_sz = BASE_TYPE_SIZES.get(tn, typedefs.get(tn))
            rest = m.group(1).strip()
            break
    if base_sz is None:
        m_sq = re.match(r"^OvSmemSqStorage\s*<\s*([^>]+)\s*>\s*(.*)$", s, re.S)
        if m_sq:
            en = eval_int_expr(m_sq.group(1), env)
            base_sz = (8 * 256 * 4) if en else 1
            rest = m_sq.group(2).strip()
        else:
            raise ValueError(f"Unknown __shared__ type in declaration: {decl!r}")
    total = 0
    names: list[str] = []
    # Split comma-separated declarators at bracket depth 0
    parts: list[str] = []
    cur: list[str] = []
    bdepth = 0
    for ch in rest:
        if ch in "[(":
            bdepth += 1
        elif ch in "])":
            bdepth -= 1
        if ch == "," and bdepth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    for p in parts:
        if not p:
            continue
        nm = re.match(r"([A-Za-z_]\w*)", p)
        if nm:
            names.append(nm.group(1))
        mul = 1
        for dm in re.finditer(r"\[([^\]]+)\]", p):
            mul *= eval_int_expr(dm.group(1), env)
        total += base_sz * mul
    return total, names


@dataclass
class SmemSummary:
    bare_bytes: int
    aligned16_bytes: int
    top_level_decls: list[tuple[str, int, list[str]]]  # (kind, bytes, names)
    standalone_names: set[str]
    union_members: set[str]
    sk_align16: bool


def analyze_shared_memory(body: str, env: dict[str, int]) -> SmemSummary:
    """Accurately compute static __shared__ bytes (handling local structs/unions & ternary dims)."""
    typedefs: dict[str, int] = {}
    # Collect local named `union Foo { ... };` / `struct Foo { ... };` definitions (non-__shared__)
    for m in re.finditer(r"\b(struct|union)\s+([A-Za-z_]\w*)\s*\{", body):
        # Skip if immediately preceded by __shared__ (handled in pass 2)
        prefix = body[max(0, m.start() - 40) : m.start()]
        if "__shared__" in prefix.splitlines()[-1]:
            continue
        kind, tname = m.group(1), m.group(2)
        sub_body, _ = extract_brace_block(body, m.end() - 1)
        sz, _ = compute_compound_size(kind, sub_body, env, typedefs)
        typedefs[tname] = sz

    decls: list[tuple[str, int, list[str]]] = []
    standalone_names: set[str] = set()
    union_members: set[str] = set()
    sk_align16 = False

    i = 0
    n = len(body)
    while i < n:
        m = re.search(r"\b__shared__\b", body[i:])
        if not m:
            break
        pos = i + m.start()
        line_start = body.rfind("\n", 0, pos) + 1
        prefix = body[line_start:pos]
        has_align16 = bool(re.search(r"alignas\s*\(\s*16\s*\)", prefix))
        after = pos + len("__shared__")
        # Check optional alignas(16) after __shared__ too
        m_al = re.match(r"\s*alignas\s*\(\s*16\s*\)", body[after:])
        if m_al:
            has_align16 = True
            after += m_al.end()

        # Case A: inline `__shared__ union/struct ... { ... } var;`
        m_agg = re.match(r"\s*(struct|union)\b(?:\s+[A-Za-z_]\w*)?\s*\{", body[after:])
        if m_agg:
            kind = m_agg.group(1)
            brace_pos = after + m_agg.end() - 1
            sub_body, close_pos = extract_brace_block(body, brace_pos)
            sz, mems = compute_compound_size(kind, sub_body, env, typedefs)
            semi = body.find(";", close_pos + 1)
            tail = body[close_pos + 1 : semi].strip() if semi != -1 else ""
            mul = 1
            for dm in re.finditer(r"\[([^\]]+)\]", tail):
                mul *= eval_int_expr(dm.group(1), env)
            nm = re.match(r"([A-Za-z_]\w*)", tail)
            if nm:
                mems.append(nm.group(1))
            decls.append((kind, sz * mul, mems))
            if kind == "union":
                union_members.update(mems)
            if "sk" in mems and has_align16:
                sk_align16 = True
            i = (semi + 1) if semi != -1 else n
            continue

        # Case B: regular `__shared__ Type var[...];` (including named union typedef)
        semi = body.find(";", after)
        if semi == -1:
            break
        stmt = body[after:semi].strip()
        sz, names = parse_var_decl_size(stmt, env, typedefs)
        # Check if Type is a local named union
        type_tok = stmt.split()[0] if stmt.split() else ""
        is_named_union = bool(re.search(rf"\bunion\s+{re.escape(type_tok)}\s*\{{", body))
        if is_named_union:
            m_u = re.search(rf"\bunion\s+{re.escape(type_tok)}\s*\{{", body)
            if m_u:
                ubody, _ = extract_brace_block(body, m_u.end() - 1)
                _, umems = compute_compound_size("union", ubody, env, typedefs)
                union_members.update(umems)
                if "sk" in umems and has_align16:
                    sk_align16 = True
            decls.append(("union", sz, names))
        else:
            decls.append(("var", sz, names))
            standalone_names.update(names)
            if "sk" in names and has_align16:
                sk_align16 = True
        i = semi + 1

    bare = sum(sz for _, sz, _ in decls)
    aligned16 = sum((sz + 15) & ~15 for _, sz, _ in decls)
    return SmemSummary(
        bare_bytes=bare,
        aligned16_bytes=aligned16,
        top_level_decls=decls,
        standalone_names=standalone_names,
        union_members=union_members,
        sk_align16=sk_align16,
    )


_FUSED_IF_RE = r"\bif\s+constexpr\s*\(\s*(?:Fused|FuseMode\s*==\s*QsaFuseMode::kFusedMulti)\s*\)\s*\{"


def find_fused_merge_block(scan_body: str) -> str | None:
    """Locate the main `if constexpr (Fused)` / `kFusedMulti` block that performs atomicAdd/merge."""
    candidates: list[str] = []
    for m in re.finditer(_FUSED_IF_RE, scan_body):
        blk, _ = extract_brace_block(scan_body, m.end() - 1)
        candidates.append(blk)
    # Prefer the block containing atomicAdd or s_is_last; fallback to the last Fused block
    for blk in candidates:
        if "atomicAdd" in blk or "s_is_last" in blk:
            return blk
    return candidates[-1] if candidates else None


def find_nonfused_code(scan_body: str) -> str:
    """Remove all `if constexpr (Fused)` / `kFusedMulti` blocks from scan_body to inspect non-atomic code."""
    spans: list[tuple[int, int]] = []
    for m in re.finditer(_FUSED_IF_RE, scan_body):
        _, end_idx = extract_brace_block(scan_body, m.end() - 1)
        spans.append((m.start(), end_idx + 1))
    if not spans:
        return scan_body
    out: list[str] = []
    last = 0
    for s, e in spans:
        if s >= last:
            out.append(scan_body[last:s])
            last = e
    out.append(scan_body[last:])
    return "".join(out)


def extract_fused_events(fuse_blk: str) -> list[tuple[str, str]]:
    """Parse `if constexpr (Fused)` merge block into ordered (event, scope) pairs.

    Scopes:
      ALL_128T  - top-level within merge block (executed by all 128 threads)
      TID0      - strictly inside `if (tid == 0)` (single-thread only)
      SUB_GUARD - inside another conditional (e.g., `if (group == 0)`, `if (lane < splits)`)

    Events:
      BAR, SYNC, ATOMIC, LAST_GATE, RESET, REC_READ
    """
    events: list[tuple[str, str]] = []

    def scan_segment(seg: str, scope: str) -> None:
        i = 0
        n = len(seg)
        while i < n:
            # Skip whitespace
            if seg[i] in " \t\r\n;":
                i += 1
                continue
            # Check `if (...)`
            m_if = re.match(r"\bif\s*\(", seg[i:])
            if m_if:
                # Extract balanced condition
                p = i + m_if.end() - 1
                depth = 0
                while p < n:
                    if seg[p] == "(":
                        depth += 1
                    elif seg[p] == ")":
                        depth -= 1
                        if depth == 0:
                            break
                    p += 1
                cond = seg[i + m_if.end() : p].strip()
                j = p + 1
                while j < n and seg[j] in " \t\r\n":
                    j += 1
                # Determine statement body (block or single statement)
                if j < n and seg[j] == "{":
                    inner, end_pos = extract_brace_block(seg, j)
                    next_i = end_pos + 1
                else:
                    semi = seg.find(";", j)
                    if semi == -1:
                        inner = seg[j:]
                        next_i = n
                    else:
                        inner = seg[j : semi + 1]
                        next_i = semi + 1
                # Detect `if (!s_is_last) return;` gate at top-level
                if re.search(r"!\s*s_is_last|s_is_last\s*==\s*0", cond) and re.search(r"\breturn\b", inner):
                    events.append(("LAST_GATE", scope))
                    i = next_i
                    continue
                is_tid0 = bool(re.fullmatch(r"\(?\s*(?:tid\s*==\s*0|0\s*==\s*tid)\s*\)?", cond))
                child_scope = "TID0" if (is_tid0 and scope == "ALL_128T") else (
                    scope if scope == "TID0" else "SUB_GUARD"
                )
                scan_segment(inner, child_scope)
                i = next_i
                continue

            # Check `for (...) { ... }` — descend keeping ALL_128T for loop body (all 128T execute loop)
            m_for = re.match(r"\bfor\s*\(", seg[i:])
            if m_for:
                p = i + m_for.end() - 1
                depth = 0
                while p < n:
                    if seg[p] == "(":
                        depth += 1
                    elif seg[p] == ")":
                        depth -= 1
                        if depth == 0:
                            break
                    p += 1
                j = p + 1
                while j < n and seg[j] in " \t\r\n":
                    j += 1
                if j < n and seg[j] == "{":
                    inner, end_pos = extract_brace_block(seg, j)
                    scan_segment(inner, scope)
                    i = end_pos + 1
                    continue
                else:
                    semi = seg.find(";", j)
                    inner = seg[j : semi + 1] if semi != -1 else seg[j:]
                    scan_segment(inner, scope)
                    i = (semi + 1) if semi != -1 else n
                    continue

            # Regular single statement up to ';' or '{'
            semi = seg.find(";", i)
            brace = seg.find("{", i)
            if brace != -1 and (semi == -1 or brace < semi):
                inner, end_pos = extract_brace_block(seg, brace)
                scan_segment(inner, scope)
                i = end_pos + 1
                continue
            stmt = seg[i : semi + 1] if semi != -1 else seg[i:]
            i = (semi + 1) if semi != -1 else n

            if "__musa_barrier_slc" in stmt or "__threadfence" in stmt:
                events.append(("BAR", scope))
            if "__syncthreads" in stmt:
                events.append(("SYNC", scope))
            if "atomicAdd" in stmt and "done_cnt" in stmt:
                events.append(("ATOMIC", scope))
            if re.search(r"done_cnt\s*\[[^\]]+\]\s*=\s*0[uU]?\b", stmt):
                events.append(("RESET", scope))
            # Detect record buffer read: pointer init from `rec +` or indexed load from `rec` / `vrec` / `rrec` / `src`
            if (re.search(r"\b(?:rec|vrec|rrec|prec)\s*\+", stmt) and "const" in stmt) or \
               re.search(r"\b(?:vrec|rrec|prec|rec)\s*\[", stmt):
                events.append(("REC_READ", scope))

    scan_segment(fuse_blk, "ALL_128T")
    return events


def audit_weights_lane_writes(scan_body: str, tile_val: int) -> list[str]:
    """Verify every `weights[lane][...]` write is guarded against OOB when Tile < 32."""
    errs: list[str] = []
    matches = list(re.finditer(r"\bweights\s*\[\s*lane\s*\]\s*\[[^\]]+\]\s*=", scan_body))
    if len(matches) < 3:
        errs.append(f"Expected >=3 weights[lane][hh] softmax stores (Cold/Hot/Selected), found {len(matches)}")
        return errs
    if tile_val >= 32:
        return errs
    for idx, m in enumerate(matches):
        # Inspect immediate preceding context (same statement or enclosing `if (...) { ... }`)
        line_start = scan_body.rfind("\n", 0, m.start()) + 1
        same_line_prefix = scan_body[line_start : m.start()]
        # Also inspect up to 160 chars before (to cover multi-line `if (lane < count) {\n weights[lane][hh] = z;\n}`)
        win = scan_body[max(0, m.start() - 160) : m.start()]
        guarded_inline = bool(re.search(
            r"\bif\s*\([^)]*\blane\s*<\s*(?:count|Tile|HotTile|16)\b[^)]*\)\s*\{?\s*(?:[A-Za-z_][A-Za-z0-9_]*\.)*$",
            same_line_prefix,
        ))
        guarded_block = bool(re.search(
            r"\bif\s*\([^)]*\blane\s*<\s*(?:count|Tile|HotTile|16)\b[^)]*\)\s*\{[^{}]*$",
            win,
            re.S,
        ))
        if not (guarded_inline or guarded_block):
            snippet = scan_body[line_start : scan_body.find("\n", m.start())].strip()
            errs.append(
                f"weights[lane] write #{idx + 1} unguarded under Tile={tile_val} (lane 16..31 smashes shrink[8]!): {snippet}"
            )
    return errs


def audit_source(raw_src: str) -> dict[str, list[str]]:
    """Run all R1..R9 source/dataflow contract audits on attention_overhaul.hip text."""
    results: dict[str, list[str]] = {f"R{i}": [] for i in range(1, 10)}
    stripped = strip_comments_and_strings(raw_src)
    musa_src = preprocess_musa_branch(stripped, musa_build=True, musacc=True)

    scan_body = extract_function_body(musa_src, "ov_saw_regq_hottail_scan")
    if scan_body is None:
        results["R1"].append("ov_saw_regq_hottail_scan not found under MUSA active branch")
        return results

    # --- R1: Tile==16, HotTile==4, capacity invariants ---
    m_tile = re.search(r"\bconstexpr\s+int\s+Tile\s*=\s*([^;]+);", scan_body)
    m_hot = re.search(r"\bconstexpr\s+int\s+HotTile\s*=\s*([^;]+);", scan_body)
    if not m_tile or not m_hot:
        results["R1"].append("Missing constexpr int Tile / HotTile in ov_saw_regq_hottail_scan")
        return results
    tile_val = eval_int_expr(m_tile.group(1), {})
    hot_val = eval_int_expr(m_hot.group(1), {})
    if tile_val != 16:
        results["R1"].append(f"MUSA Tile must be 16 (got {tile_val})")
    if hot_val != 4:
        results["R1"].append(f"MUSA HotTile must be 4 (got {hot_val})")
    if tile_val * 8 * 16 < 2048:
        results["R1"].append(
            f"sizeof(sk)={tile_val * 128} B < 2048 B: splits==1 smem_v[2][256] (2048 B) overflows sk!"
        )
    if hot_val * 256 * 2 > tile_val * 8 * 16:
        results["R1"].append(
            f"sh_hot needs {hot_val * 512} B > sizeof(sk)={tile_val * 128} B: hot-tail buffer overflows sk!"
        )

    # --- R2: Static SMEM <= 2,848 B (< 3,072 B cliff) & sk/fuse reuse ---
    env_q0 = {
        "Tile": tile_val,
        "HotTile": hot_val,
        "kMusaQsaFuseMaxSplits": K_FUSE_MAX_SPLITS,
        "QrSmem": 0,
        "Selected": 0,
        "Fused": 1,
    }
    try:
        smem = analyze_shared_memory(scan_body, env_q0)
    except Exception as exc:
        results["R2"].append(f"SMEM parser failed: {exc}")
        smem = None

    if smem is not None:
        if smem.bare_bytes > SMEM_TARGET_MAX:
            results["R2"].append(
                f"Static SMEM bare_bytes={smem.bare_bytes} B > target {SMEM_TARGET_MAX} B "
                f"(cliff={SMEM_HARD_CLIFF} B; decls={smem.top_level_decls})"
            )
        if smem.aligned16_bytes >= SMEM_HARD_CLIFF:
            results["R2"].append(
                f"Static SMEM 16B-aligned={smem.aligned16_bytes} B >= {SMEM_HARD_CLIFF} B 4-Cluster cliff!"
            )
        if "s_fac" in smem.standalone_names or "s_denom" in smem.standalone_names:
            results["R2"].append(
                "s_fac / s_denom must share storage with sk (union or reinterpret_cast), "
                f"not standalone __shared__ (standalone={sorted(smem.standalone_names)})"
            )
        if not smem.sk_align16:
            results["R2"].append("sk (or its enclosing union) must retain alignas(16) for uint4/float2 access")

    # --- R3: weights[lane][hh] OOB guard across Cold, Hot, Selected + tile pair guards ---
    results["R3"].extend(audit_weights_lane_writes(scan_body, tile_val))
    # Also ensure `sk[i0 + 16]` (if present) is guarded by `pair` or `Tile > 16`
    for m_p in re.finditer(r"\bsk\s*\[\s*i0\s*\+\s*16\s*\]", scan_body):
        line_start = scan_body.rfind("\n", 0, m_p.start()) + 1
        line_txt = scan_body[line_start : scan_body.find("\n", m_p.start())]
        if "if (pair)" not in line_txt and "Tile > 16" not in scan_body[max(0, m_p.start() - 200) : m_p.start()]:
            results["R3"].append(f"Unguarded sk[i0 + 16] write: {line_txt.strip()}")

    # --- R4, R5, R6, R7: Fused Last-Arriver SLC coherence, self-reset, zero-volatile ---
    fuse_blk = find_fused_merge_block(scan_body)
    if fuse_blk is None:
        results["R4"].append("Missing `if constexpr (Fused)` merge block")
    else:
        events = extract_fused_events(fuse_blk)
        # Locate anchor indices
        idx_atomic = next((i for i, (ev, sc) in enumerate(events) if ev == "ATOMIC"), None)
        idx_gate = next((i for i, (ev, sc) in enumerate(events) if ev == "LAST_GATE"), None)
        idx_first_read = next((i for i, (ev, sc) in enumerate(events) if ev == "REC_READ"), None)
        resets = [(i, sc) for i, (ev, sc) in enumerate(events) if ev == "RESET"]

        # R4: Release all-128T barrier -> __syncthreads() -> tid==0 atomicAdd -> __syncthreads() -> last gate
        if idx_atomic is None:
            results["R4"].append("Missing atomicAdd on done_cnt in Fused merge block")
        else:
            if events[idx_atomic][1] != "TID0":
                results["R4"].append(f"atomicAdd must be inside if (tid == 0), got scope={events[idx_atomic][1]}")
            pre_atomic = events[:idx_atomic]
            rel_bars_all = [i for i, (ev, sc) in enumerate(pre_atomic) if ev == "BAR" and sc == "ALL_128T"]
            rel_bars_tid0 = [i for i, (ev, sc) in enumerate(pre_atomic) if ev == "BAR" and sc == "TID0"]
            if not rel_bars_all:
                results["R4"].append(
                    "Missing all-128T release __musa_barrier_slc() BEFORE atomicAdd "
                    f"(tid0-only bars found: {len(rel_bars_tid0)}; events_pre={pre_atomic})"
                )
            else:
                last_rel = rel_bars_all[-1]
                sync_after_rel = any(ev == "SYNC" and sc == "ALL_128T" for ev, sc in pre_atomic[last_rel + 1 :])
                if not sync_after_rel:
                    results["R4"].append(
                        "Missing all-128T __syncthreads() BETWEEN release __musa_barrier_slc() and tid==0 atomicAdd "
                        "(warp 0 can race ahead and signal completion before warps 1..3 flush SLC!)"
                    )
            if idx_gate is None or idx_gate <= idx_atomic:
                results["R4"].append("Missing `if (!s_is_last) return;` gate after atomicAdd")
            else:
                sync_post_atom = any(
                    ev == "SYNC" and sc == "ALL_128T" for ev, sc in events[idx_atomic + 1 : idx_gate]
                )
                if not sync_post_atom:
                    results["R4"].append("Missing __syncthreads() between atomicAdd (s_is_last write) and last gate")

        # Empty-split must NOT return before Fused atomicAdd when done_cnt != nullptr
        m_empty = re.search(r"if\s*\(\s*begin\s*>=\s*end\s*\)\s*\{", scan_body)
        if not m_empty:
            results["R4"].append("Missing empty-split (begin >= end) fast path")
        else:
            eblk, _ = extract_brace_block(scan_body, m_empty.end() - 1)
            # Strip nested compile-time non-fused or splits==1 blocks before checking kFusedMulti exit
            eblk_wo_sp1 = re.sub(
                r"if\s+constexpr\s*\(\s*(?:Fused|FuseMode\s*==\s*QsaFuseMode::kDirectSplit1|FuseMode\s*!=\s*QsaFuseMode::kFusedMulti|FuseMode\s*==\s*QsaFuseMode::kSplit)\s*\)\s*\{(?:[^{}]*|\{[^{}]*\})*\}",
                "",
                eblk,
                flags=re.S,
            )
            if re.search(r"(?<!\)\s)\breturn\s*;", eblk_wo_sp1) and "if (!done_cnt) return;" not in eblk_wo_sp1:
                results["R4"].append(
                    "Empty-split fast path returns unconditionally, bypassing Fused done_cnt atomicAdd (deadlock!)"
                )

        # R5: All-128T acquire __musa_barrier_slc() strictly after LAST_GATE and before first REC_READ
        if idx_gate is None or idx_first_read is None:
            results["R5"].append(f"Cannot verify acquire barrier (idx_gate={idx_gate}, idx_first_read={idx_first_read})")
        else:
            between = events[idx_gate + 1 : idx_first_read]
            acq_all = [i for i, (ev, sc) in enumerate(between) if ev == "BAR" and sc == "ALL_128T"]
            acq_tid0 = [i for i, (ev, sc) in enumerate(between) if ev == "BAR" and sc == "TID0"]
            if not acq_all:
                results["R5"].append(
                    "Missing all-128T acquire __musa_barrier_slc() AFTER `if (!s_is_last) return;` and BEFORE rec read "
                    f"(tid0-only bars={len(acq_tid0)}; between={between})"
                )

        # R6: Self-reset idempotency: done_cnt[...] = 0u strictly after LAST_GATE, TID0, followed by >=1 BAR
        if not resets:
            results["R6"].append("Missing done_cnt[slot * kMusaQsaDoneStride] = 0u self-reset")
        else:
            for r_idx, r_scope in resets:
                if idx_gate is None or r_idx <= idx_gate:
                    results["R6"].append("done_cnt self-reset placed BEFORE `if (!s_is_last) return;` (race!)")
                if r_scope != "TID0":
                    results["R6"].append(f"done_cnt self-reset must be inside if (tid == 0), got scope={r_scope}")
                post_reset = events[r_idx + 1 :]
                if not any(ev == "BAR" for ev, _ in post_reset):
                    results["R6"].append(
                        "Missing __musa_barrier_slc() AFTER done_cnt = 0u self-reset (stale L1 breaks Graph replay!)"
                    )

        # R7: Zero `volatile` in Fused merge path
        if re.search(r"\bvolatile\b", fuse_blk):
            results["R7"].append(
                "`volatile` found in Fused merge block (triggers mp_21 LD_VOLATILE_B32 SLC flush storm +8.3 us/layer)"
            )

    # --- R8: Zero atomicAdd outside Fused + env opt-in default OFF + launcher routing ---
    nonfused = find_nonfused_code(scan_body)
    if "atomicAdd" in nonfused:
        results["R8"].append(
            "atomicAdd leaked outside `if constexpr (Fused)`! Violates mp_21 Static Global-Atomic Degrade Law (3.65x)."
        )
    env_body = extract_function_body(musa_src, "ov_musa_qsa_fuse_merge_enabled")
    if env_body is None:
        results["R8"].append("ov_musa_qsa_fuse_merge_enabled not found")
    else:
        # Must be explicit =1 opt-in (default OFF)
        has_optin = bool(re.search(r"return\s+v\s*&&\s*v\s*\[\s*0\s*\]\s*==\s*'1'\s*;", env_body))
        has_default_on = bool(re.search(r"!\s*\(\s*v\s*&&\s*v\s*\[\s*0\s*\]\s*==\s*'0'\s*\)|!=\s*'0'", env_body))
        if not has_optin or has_default_on:
            results["R8"].append(
                f"HERD_MUSA_QSA_FUSE_MERGE must default OFF (explicit `v && v[0] == '1'`), got: {env_body.strip()}"
            )
    launch_body = extract_function_body(musa_src, "ov_launch_saw4_hot_tail_musa")
    if launch_body is None:
        results["R8"].append("ov_launch_saw4_hot_tail_musa not found")
    else:
        has_single_nonfused = ("ov_saw_skinny_hot<false," in launch_body or "ov_saw_skinny_hot<QsaFuseMode::kSplit," in launch_body)
        has_win_nonfused = ("ov_saw_skinny_window_hot<false," in launch_body or "ov_saw_skinny_window_hot<QsaFuseMode::kSplit," in launch_body)
        if not has_single_nonfused or not has_win_nonfused:
            results["R8"].append("Launcher must keep 0-atomic Fused=false dispatch for both single and window paths")

    # --- R9: Single, Window, Selected entry points + splits==1 sk reuse & n==0 zero-out ---
    for kname, alts in (
        ("ov_saw_skinny_hot", ("ov_saw_regq_hottail_scan<false, Fused, QrSmem>", "ov_saw_regq_hottail_scan<false, FuseMode, QrSmem>", "ov_saw_regq_hottail_scan<false, FuseMode, QrSmem, ColdDp4a>")),
        ("ov_saw_skinny_window_hot", ("ov_saw_regq_hottail_scan<false, Fused, QrSmem>", "ov_saw_regq_hottail_scan<false, FuseMode, QrSmem>", "ov_saw_regq_hottail_scan<false, FuseMode, QrSmem, ColdDp4a>")),
        ("ov_saw_selected_hot", ("ov_saw_regq_hottail_scan<true>",)),
    ):
        kb = extract_function_body(musa_src, kname)
        if kb is None or not any(a in kb for a in alts):
            results["R9"].append(f"{kname} does not delegate to {alts[0]}")
    if "smem_v" not in scan_body or ("splits == 1" not in scan_body and "QsaFuseMode::kDirectSplit1" not in scan_body):
        results["R9"].append("splits == 1 direct WHT128 smem_v reuse path missing from ov_saw_regq_hottail_scan")

    return results


# ============================================================================
# Part 2: Exact Mathematical Oracle + Guarded SMEM + MP21 L1/SLC Simulator
# ============================================================================

def ov_signed(x: float, signs: tuple[int, int, int, int], i: int) -> float:
    return -x if ((signs[i >> 5] >> (i & 31)) & 1) else x


def ov_wht128_wave_sim(vec128: list[float]) -> list[float]:
    lanes = [[vec128[j * 32 + l] for j in range(4)] for l in range(32)]
    for off in (1, 2, 4, 8, 16):
        nxt = [[0.0] * 4 for _ in range(32)]
        for l in range(32):
            p = l ^ off
            flip = bool(l & off)
            for j in range(4):
                a, b = lanes[l][j], lanes[p][j]
                nxt[l][j] = (b - a) if flip else (a + b)
        lanes = nxt
    out = [0.0] * 128
    for l in range(32):
        x0, x1, x2, x3 = lanes[l]
        a0, a1 = x0 + x1, x0 - x1
        a2, a3 = x2 + x3, x2 - x3
        r = (a0 + a2, a1 + a3, a0 - a2, a1 - a3)
        for j in range(4):
            out[j * 32 + l] = r[j]
    return out


def inverse_h128_256(acc256: list[float], total: float) -> list[float]:
    denom = (K_UNIT / total) if total > 0.0 else 0.0
    out = [0.0] * K_HEAD_DIM
    for grp in (0, 1):
        base = grp * 128
        signed = [ov_signed(acc256[base + i], OV_SIGN2, i) for i in range(128)]
        wht = ov_wht128_wave_sim(signed)
        for i in range(128):
            out[base + i] = ov_signed(wht[i] * denom, OV_SIGN1, i)
    return out


def split_bounds(n: int, split: int, splits: int, tile: int) -> tuple[int, int]:
    tiles = (n - 1) // tile + 1 if n > 0 else 0
    first = (tiles * split) // splits
    last = (tiles * (split + 1)) // splits
    return first * tile, min(n, last * tile)


class SmemBoundsError(AssertionError):
    pass


class GuardedSmemLayout:
    """Byte-exact SMEM simulator catching OOB writes & union aliasing races under Tile/HotTile."""

    def __init__(self, tile: int = 16, hot_tile: int = 4, union_fuse: bool = True) -> None:
        self.tile = tile
        self.hot_tile = hot_tile
        self.sk_bytes = tile * 8 * 16          # uint4[Tile][8]
        self.sks_bytes = tile * 2 * 4          # float[Tile][2]
        self.weights_bytes = tile * 9 * 4      # float[Tile][9]
        self.shrink_bytes = 8 * 4              # float[8]
        self.valid_bytes = hot_tile            # uint8_t[HotTile]
        self.sq_bytes = 4                      # float[1][1]
        self.is_last_bytes = 4                 # int
        self.fuse_bytes = 2 * K_FUSE_MAX_SPLITS * 4 + 2 * 4  # 136 B
        self.total_bytes = (
            self.sk_bytes + self.sks_bytes + self.weights_bytes +
            self.shrink_bytes + self.valid_bytes + self.sq_bytes + self.is_last_bytes +
            (0 if union_fuse else self.fuse_bytes)
        )
        self.phase = "SCAN"
        self.shrink = [1.0] * 8
        self.weights = [[0.0] * 9 for _ in range(tile)]

    def write_sk_row(self, row: int) -> None:
        assert self.phase == "SCAN", "sk accessed during FUSED_MERGE union phase!"
        if not (0 <= row < self.tile):
            raise SmemBoundsError(f"sk[{row}] OOB for Tile={self.tile}!")

    def write_sh_hot_row(self, row: int) -> None:
        assert self.phase == "SCAN", "sh_hot accessed during FUSED_MERGE union phase!"
        byte_end = (row + 1) * 512
        if byte_end > self.sk_bytes:
            raise SmemBoundsError(f"sh_hot[{row}] ({byte_end} B) overflows sk ({self.sk_bytes} B)!")

    def write_smem_v_pair(self) -> None:
        if 2 * 256 * 4 > self.sk_bytes:
            raise SmemBoundsError(f"smem_v[2][256] (2048 B) overflows sk ({self.sk_bytes} B)!")

    def write_weight(self, lane: int, hh: int, val: float) -> None:
        if not (0 <= lane < self.tile):
            # Physically overflows into shrink[8] right behind weights[Tile][9]!
            raise SmemBoundsError(
                f"weights[{lane}][{hh}] OOB for Tile={self.tile} (smashes adjacent shrink[8]!)"
            )
        self.weights[lane][hh] = val

    def enter_fuse_merge(self) -> None:
        assert self.fuse_bytes <= self.sk_bytes
        self.phase = "FUSED_MERGE"


class Mp21SlcMemoryModel:
    """Faithful per-MP L1 + shared SLC memory model reproducing mp_21 stale-L1 bugs.

    - Each CTA runs on an assigned MP (`mp_id = split % 8`).
    - Each thread's global store lands ONLY in `(mp_id, tid)` L1 dirty map until THAT thread
      calls `barrier_slc(mp_id, tid)` (which flushes that thread's dirty lines to SLC AND
      invalidates that thread's L1 read cache).
    - Global loads check `(mp_id, tid)` L1 cache first (stale poison from prior Graph Replay
      rounds survives unless invalidated by `barrier_slc(mp_id, tid)`!).
    - `atomic_add` operates directly on SLC (hardware atomic unit).
    """

    def __init__(self, num_mps: int = 8) -> None:
        self.slc: dict[tuple[str, int], float] = {}
        self.done_slc: dict[int, int] = {}
        self.dirty_l1: dict[tuple[int, int], dict[tuple[str, int], float]] = {}
        self.done_dirty_l1: dict[tuple[int, int], dict[int, int]] = {}
        self.read_l1: dict[tuple[int, int], dict[tuple[str, int], float]] = {}
        self.num_mps = num_mps

    def seed_poison(self, addr_keys: list[tuple[str, int]], poison_val: float) -> None:
        """Simulate stale L1 lines lingering on all MPs/threads from an earlier Graph Replay."""
        for mp in range(self.num_mps):
            for tid in range(128):
                rc = self.read_l1.setdefault((mp, tid), {})
                for k in addr_keys:
                    rc[k] = poison_val

    def store(self, mp: int, tid: int, key: tuple[str, int], val: float) -> None:
        self.dirty_l1.setdefault((mp, tid), {})[key] = val
        self.read_l1.setdefault((mp, tid), {})[key] = val

    def store_done(self, mp: int, tid: int, slot: int, val: int) -> None:
        self.done_dirty_l1.setdefault((mp, tid), {})[slot] = val

    def release_slc(self, mp: int, tid: int) -> None:
        """Write-release to SLC: publishes this thread's dirty stores without invalidating future peers."""
        d = self.dirty_l1.pop((mp, tid), None)
        if d:
            self.slc.update(d)
        dd = self.done_dirty_l1.pop((mp, tid), None)
        if dd:
            self.done_slc.update(dd)

    def acquire_slc(self, mp: int, tid: int, *, flush_done: bool = True) -> None:
        """Read-acquire from SLC: invalidates this thread's stale L1 cache (and flushes done_cnt)."""
        if flush_done:
            dd = self.done_dirty_l1.pop((mp, tid), None)
            if dd:
                self.done_slc.update(dd)
        self.read_l1.pop((mp, tid), None)

    def load(self, mp: int, tid: int, key: tuple[str, int]) -> float:
        rc = self.read_l1.setdefault((mp, tid), {})
        if key in rc:
            return rc[key]
        val = self.slc.get(key, 0.0)
        rc[key] = val
        return val

    def atomic_add_done(self, slot: int, delta: int = 1) -> int:
        prev = self.done_slc.get(slot, 0)
        self.done_slc[slot] = prev + delta
        return prev


def reference_attention(q_heads: list[list[float]], k_rows: list[list[float]],
                        v_rows: list[list[float]], scale: float) -> list[list[float]]:
    """Exact full-sequence attention + inverse H128 oracle (0 approximations)."""
    n = len(k_rows)
    outs: list[list[float]] = []
    for hh in range(K_HEADS_PER_KV):
        if n == 0:
            outs.append([0.0] * K_HEAD_DIM)
            continue
        q = [x * scale for x in q_heads[hh]]
        dots = [sum(q[d] * k_rows[t][d] for d in range(K_HEAD_DIM)) for t in range(n)]
        m = max(dots)
        ws = [math.exp(d - m) for d in dots]
        s = sum(ws)
        acc = [0.0] * K_HEAD_DIM
        for t in range(n):
            w = ws[t]
            vt = v_rows[t]
            for d in range(K_HEAD_DIM):
                acc[d] += w * vt[d]
        outs.append(inverse_h128_256(acc, s))
    return outs


def simulate_fused_hottail_launch(
    mem: Mp21SlcMemoryModel,
    q_heads: list[list[float]],
    k_rows: list[list[float]],
    v_rows: list[list[float]],
    scale: float,
    splits: int,
    slot: int,
    arrival_order: list[int],
    *,
    tile: int = 16,
    hot_tile: int = 4,
    union_fuse: bool = True,
    guard_weights_lane: bool = True,
    all128_release_bar: bool = True,
    all128_acquire_bar: bool = True,
    empty_participates_atomic: bool = True,
    self_reset_done: bool = True,
    flush_reset_bar: bool = True,
) -> tuple[list[list[float]] | None, dict[str, int]]:
    """Simulate a full splits-CTA launch of ov_saw_regq_hottail_scan<false, true, false>."""
    n = len(k_rows)
    cold_end = n & ~63
    out: list[list[float]] | None = None
    stats = {
        "non_empty_splits": 0,
        "empty_splits": 0,
        "cold_rows_processed": 0,
        "hot_rows_processed": 0,
        "last_arriver_split": -1,
        "smem_bytes": GuardedSmemLayout(tile, hot_tile, union_fuse).total_bytes,
    }
    covered: list[int] = []

    for split in arrival_order:
        mp = split % mem.num_mps
        smem = GuardedSmemLayout(tile, hot_tile, union_fuse)
        begin, end = split_bounds(n, split, splits, tile)

        if begin >= end:
            stats["empty_splits"] += 1
            if splits == 1:
                out = [[0.0] * K_HEAD_DIM for _ in range(K_HEADS_PER_KV)]
                return out, stats
            # tid 0..7 write 64B header
            for hh in range(K_HEADS_PER_KV):
                mem.store(mp, hh, ("hdr0", hh * splits + split), float("-inf"))
                mem.store(mp, hh, ("hdr1", hh * splits + split), 0.0)
            if not empty_participates_atomic:
                continue
        else:
            stats["non_empty_splits"] += 1
            covered.extend(range(begin, end))
            cold_hi = min(end, cold_end)
            hot_lo = max(begin, cold_end)
            q_scaled = [[x * scale for x in q_heads[hh]] for hh in range(K_HEADS_PER_KV)]
            top = [float("-inf")] * K_HEADS_PER_KV
            s_sum = [0.0] * K_HEADS_PER_KV
            acc = [[0.0] * K_HEAD_DIM for _ in range(K_HEADS_PER_KV)]

            # Segment 1: Cold SAW4 [begin, cold_hi)
            for base in range(begin, cold_hi, tile):
                count = min(tile, cold_hi - base)
                stats["cold_rows_processed"] += count
                for i0 in range(16):
                    if i0 < count:
                        smem.write_sk_row(i0)
                        if i0 + 16 < count:
                            smem.write_sk_row(i0 + 16)
                dots = [[0.0] * count for _ in range(K_HEADS_PER_KV)]
                for i in range(count):
                    kr = k_rows[base + i]
                    for hh in range(K_HEADS_PER_KV):
                        dots[hh][i] = sum(q_scaled[hh][d] * kr[d] for d in range(K_HEAD_DIM))
                # Softmax reduction (all 32 lanes)
                for hh in range(K_HEADS_PER_KV):
                    peak = max([top[hh]] + dots[hh])
                    factor = 1.0 if peak == float("-inf") else math.exp(top[hh] - peak)
                    z_sum = 0.0
                    for lane in range(32):
                        dot = dots[hh][lane] if lane < count else float("-inf")
                        z = 0.0 if peak == float("-inf") else math.exp(dot - peak)
                        if (not guard_weights_lane) or (lane < count):
                            smem.write_weight(lane, hh, z)
                        z_sum += z
                    s_sum[hh] = s_sum[hh] * factor + z_sum
                    top[hh] = peak
                    smem.shrink[hh] = factor
                for hh in range(K_HEADS_PER_KV):
                    sh = smem.shrink[hh]
                    acc[hh] = [a * sh for a in acc[hh]]
                for j in range(count):
                    vr = v_rows[base + j]
                    for hh in range(K_HEADS_PER_KV):
                        w = smem.weights[j][hh]
                        for d in range(K_HEAD_DIM):
                            acc[hh][d] += w * vr[d]

            # Segment 2: Hot FP16 [hot_lo, end)
            for base in range(hot_lo, end, hot_tile):
                count = min(hot_tile, end - base)
                stats["hot_rows_processed"] += count
                for wave in range(4):
                    if wave < count:
                        smem.write_sh_hot_row(wave)
                    if wave + 4 < count:
                        smem.write_sh_hot_row(wave + 4)
                dots = [[0.0] * count for _ in range(K_HEADS_PER_KV)]
                for i in range(count):
                    kr = k_rows[base + i]
                    for hh in range(K_HEADS_PER_KV):
                        dots[hh][i] = sum(q_scaled[hh][d] * kr[d] for d in range(K_HEAD_DIM))
                for hh in range(K_HEADS_PER_KV):
                    peak = max([top[hh]] + dots[hh])
                    factor = 1.0 if peak == float("-inf") else math.exp(top[hh] - peak)
                    z_sum = 0.0
                    for lane in range(32):
                        dot = dots[hh][lane] if lane < count else float("-inf")
                        z = 0.0 if peak == float("-inf") else math.exp(dot - peak)
                        if (not guard_weights_lane) or (lane < count):
                            smem.write_weight(lane, hh, z)
                        z_sum += z
                    s_sum[hh] = s_sum[hh] * factor + z_sum
                    top[hh] = peak
                    smem.shrink[hh] = factor
                for hh in range(K_HEADS_PER_KV):
                    sh = smem.shrink[hh]
                    acc[hh] = [a * sh for a in acc[hh]]
                for j in range(count):
                    vr = v_rows[base + j]
                    for hh in range(K_HEADS_PER_KV):
                        w = smem.weights[j][hh]
                        for d in range(K_HEAD_DIM):
                            acc[hh][d] += w * vr[d]

            if splits == 1:
                smem.write_smem_v_pair()
                out = [inverse_h128_256(acc[hh], s_sum[hh]) for hh in range(K_HEADS_PER_KV)]
                return out, stats

            # Store rec: wave*32 (lane==0) writes hdr, all 128T write float2 acc[hh][2*tid..2*tid+1]
            for wave in range(4):
                tid_w = wave * 32
                for j in range(2):
                    hh = wave * 2 + j
                    mem.store(mp, tid_w, ("hdr0", hh * splits + split), top[hh])
                    mem.store(mp, tid_w, ("hdr1", hh * splits + split), s_sum[hh])
            for tid in range(128):
                for hh in range(K_HEADS_PER_KV):
                    mem.store(mp, tid, ("acc", (hh * splits + split) * 256 + 2 * tid), acc[hh][2 * tid])
                    mem.store(mp, tid, ("acc", (hh * splits + split) * 256 + 2 * tid + 1), acc[hh][2 * tid + 1])

        # --- Fused Last-Arriver release barrier + atomicAdd ---
        if all128_release_bar:
            for tid in range(128):
                mem.release_slc(mp, tid)
        else:
            # Historical bug: only tid == 0 flushes SLC!
            mem.release_slc(mp, 0)

        prev = mem.atomic_add_done(slot, 1)
        is_last = (prev + 1 == splits)
        if not is_last:
            continue

        stats["last_arriver_split"] = split
        smem.enter_fuse_merge()

        # Self-reset + acquire barrier
        if self_reset_done:
            mem.store_done(mp, 0, slot, 0)
        if all128_acquire_bar:
            for tid in range(128):
                mem.acquire_slc(mp, tid, flush_done=flush_reset_bar)
        else:
            mem.acquire_slc(mp, 0, flush_done=flush_reset_bar)

        # Last-arriver merges all 8 heads (4 passes x 2 heads, 64T/head)
        out = [[0.0] * K_HEAD_DIM for _ in range(K_HEADS_PER_KV)]
        for hb in range(0, 8, 2):
            for hid in (0, 1):
                hh = hb + hid
                # group 0, lane s reads hdr[s]
                tops = [0.0] * splits
                sums = [0.0] * splits
                for s in range(splits):
                    reader_tid = hid * 64 + s
                    tops[s] = mem.load(mp, reader_tid, ("hdr0", hh * splits + s))
                    sums[s] = mem.load(mp, reader_tid, ("hdr1", hh * splits + s))
                m_val = max((tops[s] for s in range(splits) if sums[s] > 0.0), default=float("-inf"))
                fac = [(math.exp(tops[s] - m_val) if sums[s] > 0.0 else 0.0) for s in range(splits)]
                total = sum(fac[s] * sums[s] for s in range(splits))
                merged = [0.0] * K_HEAD_DIM
                for grp in (0, 1):
                    for lane in range(32):
                        reader_tid = hid * 64 + grp * 32 + lane
                        for j in range(4):
                            d = grp * 128 + j * 32 + lane
                            v_acc = 0.0
                            for s in range(splits):
                                if fac[s] == 0.0:
                                    continue
                                v_acc += fac[s] * mem.load(mp, reader_tid, ("acc", (hh * splits + s) * 256 + d))
                            merged[d] = v_acc
                out[hh] = inverse_h128_256(merged, total)

    if splits > 1 and n > 0:
        assert sorted(covered) == list(range(n)), f"Partition mismatch: n={n}, splits={splits}, got {len(covered)}"
    return out, stats


@dataclass(frozen=True)
class CctCase:
    name: str
    n: int
    splits: int
    arrival: str  # "asc" | "desc" | "empty_last" | "rand"
    replays: int
    expect_empty: bool
    expect_zero_out: bool


# Compact table-driven CCT outcome matrix covering cold/hot straddles, empty splits, Graph Replay
CCT_CASES: tuple[CctCase, ...] = (
    CctCase("C01_zero_keys_sp1",         0,  1, "asc",        2, True,  True),
    CctCase("C02_zero_keys_sp4_fused",   0,  4, "desc",       3, True,  True),
    CctCase("C03_one_key_sp4_emptyLast", 1,  4, "empty_last", 4, True,  False),
    CctCase("C04_tile_minus1_sp2",      15,  2, "desc",       3, True,  False),
    CctCase("C05_exact_tile16_sp4",     16,  4, "empty_last", 3, True,  False),
    CctCase("C06_tile16_plus1_sp4",     17,  4, "empty_last", 4, True,  False),
    CctCase("C07_all_hot_63_sp2",       63,  2, "desc",       3, False, False),
    CctCase("C08_all_cold_64_sp4",      64,  4, "rand",       3, False, False),
    CctCase("C09_straddle_65_sp2",      65,  2, "desc",       4, False, False),
    CctCase("C10_straddle_65_sp8",      65,  8, "empty_last", 5, True,  False),
    CctCase("C11_all_cold_128_sp4",    128,  4, "rand",       3, False, False),
    CctCase("C12_straddle_129_sp16",   129, 16, "empty_last", 5, True,  False),
    CctCase("C13_gold_doc288_sp5",     288,  5, "rand",       5, False, False),
    CctCase("C14_long_1024_sp16",     1024, 16, "desc",       3, False, False),
)


def make_arrival_order(n: int, splits: int, mode: str, seed: int) -> list[int]:
    if mode == "asc":
        return list(range(splits))
    if mode == "desc":
        return list(range(splits - 1, -1, -1))
    if mode == "empty_last":
        empties = [s for s in range(splits) if split_bounds(n, s, splits, 16)[0] >= split_bounds(n, s, splits, 16)[1]]
        non_empties = [s for s in range(splits) if s not in empties]
        return non_empties + empties
    rng = random.Random(seed)
    arr = list(range(splits))
    rng.shuffle(arr)
    return arr


def run_cct_and_counterexamples() -> None:
    rng = random.Random(20261210)
    scale = 1.0 / math.sqrt(K_HEAD_DIM)

    # 1. Positive CCT table across 14 boundary & multi-replay signatures
    for ci, tc in enumerate(CCT_CASES):
        mem = Mp21SlcMemoryModel(num_mps=8)
        for rep in range(tc.replays):
            q_heads = [[rng.uniform(-0.8, 0.8) for _ in range(K_HEAD_DIM)] for _ in range(K_HEADS_PER_KV)]
            k_rows = [[rng.uniform(-0.8, 0.8) for _ in range(K_HEAD_DIM)] for _ in range(tc.n)]
            v_rows = [[rng.uniform(-0.8, 0.8) for _ in range(K_HEAD_DIM)] for _ in range(tc.n)]
            # Poison stale L1 read caches before each replay (tests acquire barrier!)
            if tc.splits >= 2:
                poison_keys = [
                    ("hdr0", hh * tc.splits + s) for hh in range(K_HEADS_PER_KV) for s in range(tc.splits)
                ] + [
                    ("hdr1", hh * tc.splits + s) for hh in range(K_HEADS_PER_KV) for s in range(tc.splits)
                ]
                mem.seed_poison(poison_keys, 777.0)

            order = make_arrival_order(tc.n, tc.splits, tc.arrival, seed=ci * 97 + rep)
            out, st = simulate_fused_hottail_launch(
                mem, q_heads, k_rows, v_rows, scale, tc.splits, slot=ci % 16, arrival_order=order
            )
            assert out is not None, f"{tc.name} replay {rep}: Last-Arriver never fired!"
            assert st["smem_bytes"] <= SMEM_TARGET_MAX, f"{tc.name}: SMEM {st['smem_bytes']} > {SMEM_TARGET_MAX}"
            assert (st["empty_splits"] > 0) == tc.expect_empty, (
                f"{tc.name}: empty_splits={st['empty_splits']} vs expect_empty={tc.expect_empty}"
            )
            assert st["cold_rows_processed"] == (tc.n & ~63), f"{tc.name}: cold_rows mismatch"
            assert st["hot_rows_processed"] == (tc.n - (tc.n & ~63)), f"{tc.name}: hot_rows mismatch"
            ref = reference_attention(q_heads, k_rows, v_rows, scale)
            for hh in range(K_HEADS_PER_KV):
                for d in range(K_HEAD_DIM):
                    if tc.expect_zero_out:
                        assert out[hh][d] == 0.0 and not math.isnan(out[hh][d]), f"{tc.name}: non-zero/NaN on n=0"
                    else:
                        err = abs(out[hh][d] - ref[hh][d])
                        assert err < 1e-4, f"{tc.name} rep={rep} h={hh} d={d}: err={err}"

    # 2. Explicit Adversarial Behavioral Counterexamples (prove every bug REALLY explodes!)
    q = [[rng.uniform(-0.8, 0.8) for _ in range(K_HEAD_DIM)] for _ in range(K_HEADS_PER_KV)]
    k = [[rng.uniform(-0.8, 0.8) for _ in range(K_HEAD_DIM)] for _ in range(65)]
    v = [[rng.uniform(-0.8, 0.8) for _ in range(K_HEAD_DIM)] for _ in range(65)]
    ref65 = reference_attention(q, k, v, scale)

    # CE1: Historical bug #1 (tid==0-only release barrier) -> tid 1..127 acc writes vanish from SLC!
    mem_ce1 = Mp21SlcMemoryModel()
    out_ce1, _ = simulate_fused_hottail_launch(
        mem_ce1, q, k, v, scale, splits=4, slot=0, arrival_order=[0, 1, 2, 3], all128_release_bar=False
    )
    assert out_ce1 is not None
    max_err_ce1 = max(abs(out_ce1[h][d] - ref65[h][d]) for h in range(8) for d in range(256))
    assert max_err_ce1 > 1e-2, f"CE1 failed to reproduce tid==0-only release corruption (err={max_err_ce1})"

    # CE2: Historical bug #2 (tid==0-only acquire barrier) -> stale L1 poison corrupts merged output!
    mem_ce2 = Mp21SlcMemoryModel()
    poison = [("hdr0", hh * 4 + s) for hh in range(8) for s in range(4)] + [
        ("hdr1", hh * 4 + s) for hh in range(8) for s in range(4)
    ]
    mem_ce2.seed_poison(poison, 100.0)
    out_ce2, _ = simulate_fused_hottail_launch(
        mem_ce2, q, k, v, scale, splits=4, slot=0, arrival_order=[0, 1, 2, 3], all128_acquire_bar=False
    )
    assert out_ce2 is not None
    max_err_ce2 = max(abs(out_ce2[h][d] - ref65[h][d]) for h in range(8) for d in range(256))
    assert max_err_ce2 > 1e-2, f"CE2 failed to reproduce tid==0-only acquire stale L1 bug (err={max_err_ce2})"

    # CE3: Tile=16 without `if (lane < count)` guard on weights[lane][hh] -> OOB smashes shrink[8]!
    caught_ce3 = False
    try:
        simulate_fused_hottail_launch(
            Mp21SlcMemoryModel(), q, k, v, scale, splits=2, slot=0, arrival_order=[0, 1],
            tile=16, hot_tile=4, guard_weights_lane=False
        )
    except SmemBoundsError:
        caught_ce3 = True
    assert caught_ce3, "CE3 failed to catch unguarded weights[lane][hh] OOB under Tile=16!"

    # CE4: Tile=16 paired with stale HotTile=8 -> sh_hot (4096 B) overflows sk (2048 B)!
    caught_ce4 = False
    try:
        k_hot = [[rng.uniform(-0.8, 0.8) for _ in range(K_HEAD_DIM)] for _ in range(72)]
        v_hot = [[rng.uniform(-0.8, 0.8) for _ in range(K_HEAD_DIM)] for _ in range(72)]
        simulate_fused_hottail_launch(
            Mp21SlcMemoryModel(), q, k_hot, v_hot, scale, splits=2, slot=0, arrival_order=[0, 1],
            tile=16, hot_tile=8
        )
    except SmemBoundsError:
        caught_ce4 = True
    assert caught_ce4, "CE4 failed to catch HotTile=8 overflowing Tile=16 sk buffer!"

    # CE5: Empty split skipping atomicAdd -> Last-Arriver deadlock (out is None)!
    out_ce5, _ = simulate_fused_hottail_launch(
        Mp21SlcMemoryModel(), q, k[:17], v[:17], scale, splits=4, slot=0,
        arrival_order=[0, 1, 2, 3], empty_participates_atomic=False
    )
    assert out_ce5 is None, "CE5 failed to reproduce empty-split atomicAdd deadlock!"

    # CE6: Missing self-reset (or unflushed reset) -> Replay #2 never fires Last-Arriver!
    for label, reset_flag, flush_flag in (("no_reset", False, True), ("unflushed_reset", True, False)):
        mem_ce6 = Mp21SlcMemoryModel()
        out_r1, _ = simulate_fused_hottail_launch(
            mem_ce6, q, k, v, scale, splits=4, slot=3, arrival_order=[0, 1, 2, 3],
            self_reset_done=reset_flag, flush_reset_bar=flush_flag
        )
        assert out_r1 is not None
        out_r2, _ = simulate_fused_hottail_launch(
            mem_ce6, q, k, v, scale, splits=4, slot=3, arrival_order=[0, 1, 2, 3],
            self_reset_done=reset_flag, flush_reset_bar=flush_flag
        )
        assert out_r2 is None, f"CE6 ({label}) failed to reproduce Replay #2 missed Last-Arriver!"


# ============================================================================
# Part 3: Meta-QA Self-Check (2 Golden Styles Zero-FP + 19 Single-Fault Mutants)
# ============================================================================

GOLDEN_A_UNION_EARLY_RESET = r"""
#if defined(__MUSA_BUILD__)
static constexpr int kMusaQsaFuseMaxSplits = 16;
static constexpr int kMusaQsaDoneStride = 16;

template<bool Selected = false, bool Fused = false, bool QrSmem = false>
__device__ __forceinline__ void ov_saw_regq_hottail_scan(
    const float* __restrict__ query, float* __restrict__ rec,
    int kv_heads, int splits, int stride, int kh, int split,
    float* __restrict__ out = nullptr, uint32_t* __restrict__ done_cnt = nullptr, int slot = 0) {
    constexpr int Tile = 16;
    constexpr int HotTile = 4;
    alignas(16) __shared__ union {
        uint4 sk[Tile][8];
        struct {
            float fac[2][kMusaQsaFuseMaxSplits];
            float denom[2];
        } fuse;
    } sm;
    auto& sk = sm.sk;
    __shared__ float sks[Tile][2];
    __shared__ float weights[Tile][9];
    __shared__ float shrink[8];
    __shared__ uint8_t valid[HotTile];
    alignas(16) __shared__ float sq[QrSmem ? 8 : 1][QrSmem ? 256 : 1];
    __shared__ int s_is_last;

    if constexpr (!Selected) {
        if (begin >= end) {
            if constexpr (Fused) {
                if (splits == 1) {
                    out[0] = 0.0f;
                    return;
                }
            }
            if (tid < 8) { hdr[0] = -INFINITY; hdr[1] = 0.0f; }
            if (!done_cnt) return;
        }
    }
    if (Selected || begin < end) {
        if constexpr (!Selected) {
            // Cold SAW4
            for (int base = begin; base < cold_hi; base += Tile) {
                if (i0 < count) {
                    sk[i0][sub] = key[row0 * 8 + sub];
                    if constexpr (Tile > 16) { if (pair) sk[i0 + 16][sub] = key[row1 * 8 + sub]; }
                }
                for (int j = 0; j < 2; ++j) {
                    if (lane < count) weights[lane][hh] = z;
                }
            }
            // Hot FP16
            for (int base = hot_lo; base < end; base += HotTile) {
                for (int j = 0; j < 2; ++j) {
                    if (lane < count) weights[lane][hh] = z;
                }
            }
        } else {
            // Selected
            for (int base = begin; base < end; base += HotTile) {
                for (int j = 0; j < 2; ++j) {
                    if (lane < count) weights[lane][hh] = z;
                }
            }
        }
        if constexpr (Fused) {
            if (splits == 1) {
                float (*smem_v)[256] = reinterpret_cast<float (*)[256]>(sk);
                return;
            }
        }
    }
    if constexpr (Fused) {
        __musa_barrier_slc();
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = atomicAdd(&done_cnt[slot * kMusaQsaDoneStride], 1u);
            s_is_last = (prev + 1u == static_cast<uint32_t>(splits)) ? 1 : 0;
        }
        __syncthreads();
        if (!s_is_last) return;
        if (tid == 0) {
            done_cnt[slot * kMusaQsaDoneStride] = 0u;
        }
        __musa_barrier_slc();
        __syncthreads();

        for (int hb = 0; hb < 8; hb += 2) {
            const float* rrec = rec + size_t(head) * size_t(stride);
            if (group == 0) {
                if (lane < splits) {
                    top_s = rrec[size_t(lane) * size_t(kRecord)];
                    sum_s = rrec[size_t(lane) * size_t(kRecord) + 1u];
                }
                if (lane < splits) sm.fuse.fac[hid][lane] = f;
                if (lane == 0) sm.fuse.denom[hid] = denom;
            }
            __syncthreads();
            for (int s = 0; s < splits; ++s) {
                const float f = sm.fuse.fac[hid][s];
                if (f == 0.f) continue;
                const float* src = rrec + size_t(s) * size_t(kRecord) + 2u;
                x[0] = fmaf(f, src[0], x[0]);
            }
            if (hb < 6) __syncthreads();
        }
    }
}

template<bool Fused = false, bool QrSmem = false>
__global__ void ov_saw_skinny_hot() {
    ov_saw_regq_hottail_scan<false, Fused, QrSmem>(nullptr, nullptr, 1, 1, 1, 0, 0);
}
template<bool Fused = false, bool QrSmem = false>
__global__ void ov_saw_skinny_window_hot() {
    ov_saw_regq_hottail_scan<false, Fused, QrSmem>(nullptr, nullptr, 1, 1, 1, 0, 0);
}
__global__ void ov_saw_selected_hot() {
    ov_saw_regq_hottail_scan<true>(nullptr, nullptr, 1, 1, 1, 0, 0);
}

static inline bool ov_musa_qsa_fuse_merge_enabled() {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_FUSE_MERGE");
        return v && v[0] == '1';
    }();
    return enabled;
}

static void ov_launch_saw4_hot_tail_musa() {
    if (false) {
        ov_saw_skinny_window_hot<false, false>();
        ov_saw_skinny_hot<false, false>();
    }
}
#endif
"""

GOLDEN_B_MACRO_REINTERP_TAIL_RESET = r"""
#if defined(__MUSA_BUILD__)
static constexpr int kMusaQsaFuseMaxSplits = 16;
static constexpr int kMusaQsaDoneStride = 16;

template<bool Selected = false, bool Fused = false, bool QrSmem = false>
__device__ __forceinline__ void ov_saw_regq_hottail_scan(
    const float* __restrict__ query, float* __restrict__ rec,
    int kv_heads, int splits, int stride, int kh, int split,
    float* __restrict__ out = nullptr, uint32_t* __restrict__ done_cnt = nullptr, int slot = 0) {
#if defined(__MUSA_BUILD__)
    constexpr int Tile = 16;
    constexpr int HotTile = 4;
#else
    constexpr int Tile = 32;
    constexpr int HotTile = 8;
#endif
    alignas(16) __shared__ uint4 sk[Tile][8];
    __shared__ float sks[Tile][2];
    __shared__ float weights[Tile][9];
    __shared__ float shrink[8];
    __shared__ uint8_t valid[HotTile];
    alignas(16) __shared__ float sq[QrSmem ? 8 : 1][QrSmem ? 256 : 1];
    __shared__ int s_is_last;

    if constexpr (!Selected) {
        if (begin >= end) {
            if constexpr (Fused) {
                if (splits == 1) { out[0] = 0.0f; return; }
            }
            if (tid < 8) { hdr[0] = -INFINITY; hdr[1] = 0.0f; }
            if (!done_cnt) return;
        }
    }
    if (Selected || begin < end) {
        if constexpr (!Selected) {
            for (int base = begin; base < cold_hi; base += Tile) {
                for (int j = 0; j < 2; ++j) {
                    if (lane < Tile) {
                        weights[lane][hh] = z;
                    }
                }
            }
            for (int base = hot_lo; base < end; base += HotTile) {
                for (int j = 0; j < 2; ++j) {
                    if (lane < HotTile) weights[lane][hh] = z;
                }
            }
        } else {
            for (int base = begin; base < end; base += HotTile) {
                for (int j = 0; j < 2; ++j) {
                    if (lane < count) weights[lane][hh] = z;
                }
            }
        }
        if constexpr (Fused) {
            if (splits == 1) {
                float (*smem_v)[256] = reinterpret_cast<float (*)[256]>(sk);
                return;
            }
        }
    }
    if constexpr (Fused) {
#if defined(__MUSACC__)
        __musa_barrier_slc();
#else
        __threadfence();
#endif
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = atomicAdd(&done_cnt[slot * kMusaQsaDoneStride], 1u);
            s_is_last = (prev + 1u == static_cast<uint32_t>(splits)) ? 1 : 0;
        }
        __syncthreads();
        if (!s_is_last) return;
#if defined(__MUSACC__)
        __musa_barrier_slc();
#else
        __threadfence();
#endif
        float (*s_fac)[kMusaQsaFuseMaxSplits] = reinterpret_cast<float (*)[kMusaQsaFuseMaxSplits]>(sk);
        float* s_denom = reinterpret_cast<float*>(sk) + 2 * kMusaQsaFuseMaxSplits;
        for (int hb = 0; hb < 8; hb += 2) {
            const float* rrec = rec + size_t(head) * size_t(stride);
            if (group == 0) {
                if (lane < splits) {
                    top_s = rrec[size_t(lane) * size_t(kRecord)];
                    sum_s = rrec[size_t(lane) * size_t(kRecord) + 1u];
                }
                if (lane < splits) s_fac[hid][lane] = f;
                if (lane == 0) s_denom[hid] = denom;
            }
            __syncthreads();
            for (int s = 0; s < splits; ++s) {
                const float f = s_fac[hid][s];
                if (f == 0.f) continue;
                const float* src = rrec + size_t(s) * size_t(kRecord) + 2u;
                x[0] = fmaf(f, src[0], x[0]);
            }
            if (hb < 6) __syncthreads();
        }
        __syncthreads();
        if (tid == 0) {
            done_cnt[slot * kMusaQsaDoneStride] = 0u;
#if defined(__MUSACC__)
            __musa_barrier_slc();
#else
            __threadfence();
#endif
        }
    }
}

template<bool Fused = false, bool QrSmem = false>
__global__ void ov_saw_skinny_hot() {
    ov_saw_regq_hottail_scan<false, Fused, QrSmem>(nullptr, nullptr, 1, 1, 1, 0, 0);
}
template<bool Fused = false, bool QrSmem = false>
__global__ void ov_saw_skinny_window_hot() {
    ov_saw_regq_hottail_scan<false, Fused, QrSmem>(nullptr, nullptr, 1, 1, 1, 0, 0);
}
__global__ void ov_saw_selected_hot() {
    ov_saw_regq_hottail_scan<true>(nullptr, nullptr, 1, 1, 1, 0, 0);
}

static inline bool ov_musa_qsa_fuse_merge_enabled() {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_FUSE_MERGE");
        return v && v[0] == '1';
    }();
    return enabled;
}

static void ov_launch_saw4_hot_tail_musa() {
    if (false) {
        ov_saw_skinny_window_hot<false, false>();
        ov_saw_skinny_hot<false, false>();
    }
}
#endif
"""


def replace_nth(text: str, old: str, new: str, nth: int) -> str:
    idx = -1
    for _ in range(nth + 1):
        idx = text.find(old, idx + 1)
        assert idx != -1, f"Occurrence #{nth} of {old!r} not found"
    return text[:idx] + new + text[idx + len(old) :]


def run_meta_qa_self_checks() -> int:
    # 1. Zero false positives on BOTH distinct legal Golden styles
    for gname, gsrc in (
        ("GOLDEN_A_UNION_EARLY_RESET", GOLDEN_A_UNION_EARLY_RESET),
        ("GOLDEN_B_MACRO_REINTERP_TAIL_RESET", GOLDEN_B_MACRO_REINTERP_TAIL_RESET),
    ):
        res = audit_source(gsrc)
        fails = {k: v for k, v in res.items() if v}
        assert not fails, f"FALSE POSITIVE on {gname}: {fails}"

    # 2. 19 adversarial single-fault mutants (each MUST trigger its exact expected requirement ID)
    mutants: list[tuple[str, str, str]] = [
        ("M01_keep_tile32_hottile8",
         GOLDEN_A_UNION_EARLY_RESET.replace("constexpr int Tile = 16;", "constexpr int Tile = 32;")
                                   .replace("constexpr int HotTile = 4;", "constexpr int HotTile = 8;"),
         "R1"),
        ("M02_tile16_but_hottile8_overflow",
         GOLDEN_A_UNION_EARLY_RESET.replace("constexpr int HotTile = 4;", "constexpr int HotTile = 8;"),
         "R1"),
        ("M03_tile8_breaks_smem_v",
         GOLDEN_A_UNION_EARLY_RESET.replace("constexpr int Tile = 16;", "constexpr int Tile = 8;"),
         "R1"),
        ("M04_no_union_standalone_sfac",
         GOLDEN_A_UNION_EARLY_RESET.replace(
             "    __shared__ int s_is_last;",
             "    __shared__ int s_is_last;\n    __shared__ float s_fac[2][kMusaQsaFuseMaxSplits];\n    __shared__ float s_denom[2];",
         ),
         "R2"),
        ("M05_drop_sk_align16",
         GOLDEN_A_UNION_EARLY_RESET.replace("alignas(16) __shared__ union", "__shared__ union"),
         "R2"),
        ("M06_cold_weights_lane_oob",
         replace_nth(GOLDEN_A_UNION_EARLY_RESET, "if (lane < count) weights[lane][hh] = z;", "weights[lane][hh] = z;", 0),
         "R3"),
        ("M07_hot_weights_lane_oob",
         replace_nth(GOLDEN_A_UNION_EARLY_RESET, "if (lane < count) weights[lane][hh] = z;", "weights[lane][hh] = z;", 1),
         "R3"),
        ("M08_selected_weights_lane_oob",
         replace_nth(GOLDEN_A_UNION_EARLY_RESET, "if (lane < count) weights[lane][hh] = z;", "weights[lane][hh] = z;", 2),
         "R3"),
        ("M09_release_barrier_inside_tid0",
         GOLDEN_A_UNION_EARLY_RESET.replace(
             "        __musa_barrier_slc();\n        __syncthreads();\n        if (tid == 0) {",
             "        __syncthreads();\n        if (tid == 0) {\n            __musa_barrier_slc();",
         ),
         "R4"),
        ("M10_drop_release_barrier_entirely",
         replace_nth(GOLDEN_A_UNION_EARLY_RESET, "__musa_barrier_slc();", "", 0),
         "R4"),
        ("M11_drop_syncthreads_before_atomic",
         GOLDEN_A_UNION_EARLY_RESET.replace(
             "        __musa_barrier_slc();\n        __syncthreads();\n        if (tid == 0) {",
             "        __musa_barrier_slc();\n        if (tid == 0) {",
         ),
         "R4"),
        ("M12_empty_split_early_return_skip_atomic",
         GOLDEN_A_UNION_EARLY_RESET.replace("if (!done_cnt) return;", "return;"),
         "R4"),
        ("M13_acquire_barrier_inside_tid0",
         GOLDEN_A_UNION_EARLY_RESET.replace(
             "        if (tid == 0) {\n            done_cnt[slot * kMusaQsaDoneStride] = 0u;\n        }\n        __musa_barrier_slc();",
             "        if (tid == 0) {\n            done_cnt[slot * kMusaQsaDoneStride] = 0u;\n            __musa_barrier_slc();\n        }",
         ),
         "R5"),
        ("M14_drop_acquire_barrier",
         replace_nth(GOLDEN_A_UNION_EARLY_RESET, "__musa_barrier_slc();", "", 1),
         "R5"),
        ("M15_drop_self_reset",
         GOLDEN_A_UNION_EARLY_RESET.replace("done_cnt[slot * kMusaQsaDoneStride] = 0u;", ""),
         "R6"),
        ("M16_reset_before_last_gate",
         GOLDEN_A_UNION_EARLY_RESET.replace(
             "        if (!s_is_last) return;\n        if (tid == 0) {\n            done_cnt[slot * kMusaQsaDoneStride] = 0u;\n        }",
             "        if (tid == 0) { done_cnt[slot * kMusaQsaDoneStride] = 0u; }\n        if (!s_is_last) return;",
         ),
         "R6"),
        ("M17_tail_reset_without_barrier",
         GOLDEN_B_MACRO_REINTERP_TAIL_RESET.replace(
             "            done_cnt[slot * kMusaQsaDoneStride] = 0u;\n#if defined(__MUSACC__)\n            __musa_barrier_slc();\n#else\n            __threadfence();\n#endif",
             "            done_cnt[slot * kMusaQsaDoneStride] = 0u;",
         ),
         "R6"),
        ("M18_keep_volatile_vrec",
         GOLDEN_A_UNION_EARLY_RESET.replace("const float* rrec =", "const volatile float* rrec ="),
         "R7"),
        ("M19_atomic_leaks_to_nonfused",
         GOLDEN_A_UNION_EARLY_RESET.replace(
             "    if constexpr (Fused) {\n        __musa_barrier_slc();",
             "    if (tid == 999) atomicAdd(done_cnt, 1u);\n    if constexpr (Fused) {\n        __musa_barrier_slc();",
         ),
         "R8"),
        ("M20_fuse_env_default_on",
         GOLDEN_A_UNION_EARLY_RESET.replace("return v && v[0] == '1';", "return !(v && v[0] == '0');"),
         "R8"),
    ]

    for mname, msrc, expected_req in mutants:
        res = audit_source(msrc)
        assert res[expected_req], (
            f"META-QA ESCAPE: mutant {mname} escaped {expected_req}! full_results={res}"
        )
    return len(mutants)


def main() -> int:
    run_cct_and_counterexamples()
    print(f"[PASS] Part 2 CCT ({len(CCT_CASES)} boundary/replay signatures) + 6 adversarial counterexamples")

    n_mutants = run_meta_qa_self_checks()
    print(f"[PASS] Part 3 Meta-QA self-checks (2 Golden styles 0-FP + {n_mutants}/{n_mutants} single-fault mutants killed)")

    assert ATTN_HIP.is_file(), f"Missing target file: {ATTN_HIP}"
    live_res = audit_source(ATTN_HIP.read_text(encoding="utf-8"))
    failed_reqs = {k: v for k, v in live_res.items() if v}

    print(f"\n=== Live Repo Audit: {ATTN_HIP.relative_to(ROOT)} ===")
    for req_id in sorted(live_res.keys()):
        errs = live_res[req_id]
        status = "PASS" if not errs else "FAIL"
        print(f"  [{status}] {req_id}" + ("" if not errs else f": {errs[0]}"))
        for extra in errs[1:]:
            print(f"           + {extra}")

    if failed_reqs:
        print(f"\n[RED] Wave M3 O-04 QSA SMEM<3KB contract audit: {len(failed_reqs)}/9 requirements failing")
        return 1
    print("\n[PASS] Wave M3 O-04 QSA SMEM<3KB contract audit: 9/9 requirements GREEN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
