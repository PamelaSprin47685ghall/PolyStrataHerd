#!/usr/bin/env python3
"""Wave X5-B adversarial QA suite: Unrotated FP16 QSA Fastpath (`HERD_MUSA_QSA_FP16_KV=1`)
runtime seam wiring, fail-closed mutexes, 7-entry unified domain closure & CMake build contract.

Ordered Requirements (N=10, preserving precedence & sequence):
  R1 (ENV_FAIL_CLOSED):
      `HERD_MUSA_QSA_FP16_KV` defaults OFF for unset / "" / "0"; enables ON only for exact "1"
      under `__MUSA_BUILD__`; any malformed value ("2", "true", " 1", "1 ", "-1", "1x", "01",
      "00", "yes") prints diagnostics and calls `std::abort()` (verified by compiling & running
      the live extracted C++20 parser function with g++).
  R2 (PREFLIGHT_AND_GEOM_MUTEX):
      When `HERD_MUSA_QSA_FP16_KV=1`, `preflight()` and `q4geometry()` fail closed against:
        - `HERD_TQ_KV=none` (`KvLayout::native`) or any non-`saw4k4v` layout
        - `HERD_HACHI=1`, `HERD_BFLA=1`, `HERD_QWEN4_HACHI_VMM=1`
        - `q4compressed(e)` geometry violating `head_dim_ == 256` or `q4_prep5in1_heads_ok`
      Never silently falls back to SAW4 or native KV when FP16 was explicitly requested.
  R3 (HOT_TAIL_BYPASS):
      When Qwen4 FP16 KV is active, `q4_hot_tail_init(e)` returns early without allocating
      hot-tail arena or inserting into `q4_hot_tail_map()`, so `q4_hot_tail_has(e) == false`.
  R4 (PLANES_ISOLATION_AND_ARCHIVE_TAG):
      - Shared `Planes planes(int width)` (used by Qwen35 / Lfm2Moe / Inkling2) MUST remain
        completely untouched by FP16 logic.
      - Qwen4 uses dedicated FP16 plane geometry `{kv_width * 2, 0, kv_width * 2, 0}`
        consistently across BOTH `q4alloc` and `q4planes` (thus `q4row_bytes`/`q4save`/`q4load`).
      - `q4save` and `q4load` use an isolated archive tag (`q4_archive_version | 0x80u`) distinct
        from `q4_archive_version | uint32_t(layout)` so SAW4 & FP16 archives reject each other.
  R5 (Q4STORE_DOMAIN_CLOSURE):
      Both `rows_of_` (multi-seq DRWB) and single-sequence branches of `q4store` route to
      `herd::qsa_fp16::store_fp16_rows_musa` and `herd::qsa_fp16::store_fp16_musa` respectively
      when FP16 KV is active, never falling through into `saw4::store_kv*`.
  R6 (Q4ATTN_DOMAIN_CLOSURE):
      `q4attn` blocks `herd_imma_qsa_mixed_prep_rN` (SAW4/WHT-only) under FP16 KV, dispatches
      `lin_mixed` + `q4_prep_fp16_musa` / `q4_prep_fp16_window_musa`, and forwards
      `&ph128_done` into `q4apply` to bypass `q4project_out` when PerHead128 fused.
  R7 (Q4APPLY_DOMAIN_CLOSURE):
      Under FP16 KV, `q4apply` NEVER calls `rotate_query_h128` / `rotate_query` (in dense OR
      sparse paths):
        - sparse: `q4_qsa_score_musa` + `q4_qsa_topk_musa` -> `attend_fp16_selected_musa`
          (with PerHead128 `qg_gate`/`q8_`/`ph_done` + `herd_imma_arm_pending_perhead128`);
        - prefill (`!at && n >= kStageRows`): MUST guard `e->awork_ != nullptr` before calling
          upstream `attend_batch(e->blas_, q, uint16_t* c.k, uint16_t* c.v, ...)` and fall back
          to `attend_fp16_dense_musa` when `awork_` is null;
        - decode: `attend_fp16_dense_musa` (with PerHead128 forwarding & arm).
  R8 (Q4ROWS_DOMAIN_CLOSURE):
      Under FP16 KV, `q4rows` closes BOTH the fast batched path (`q4_prep_fp16_rows_host_musa` +
      `attend_fp16_seqs_musa`) AND mixed `any_sparse`/fallback paths (`store_fp16_*` +
      `attend_fp16_seqs_musa` / `q4apply`), never leaking into `saw4::store_kv_rows`,
      `rotate_query_h128`, or `attend_seqs_turbo3`; `q4_row_floats` accounts for FP16 split layout.
  R9 (DRW2_BLK40_DOMAIN_CLOSURE):
      `herd_q4_drw2_prep_pair` allows `c.ks == nullptr && c.vs == nullptr` when FP16 KV is active
      (requiring `c.k && c.v`), calls `herd::qsa_fp16::q4_prep_fp16_window_musa` (never SAW4 prep),
      and keeps `herd_q4_drw2_attend_row1` consistent with unrotated FP16 `q4apply`.
  R10 (BUILD_AND_MODULE_HYGIENE):
      `features/turboquant-kv/CMakeLists.txt` lists `src/qsa_fp16_musa.hip` in BOTH `_tq_kernels`
      and the HIP `set_source_files_properties(... LANGUAGE HIP)` list; `seams_cuda.cpp` includes
      `<qsa_fp16_musa.hpp>`; global `-include` `herd_musa_postwrap.h` is untouched by `qsa_fp16`.

Algorithm G Coordinate Axes:
  - Axis A (`env_val`):      {UNSET, "", "0", "1", "2", "true", " 1", "1 ", "-1", "1x", "01", "00"}
  - Axis B (`build_target`): {MUSA (`-D__MUSA_BUILD__`), NON_MUSA}
  - Axis C (`kv_layout`):    {native, saw4k4v, turbo3v, turbo4k3v, turbo4v, q4kv}
  - Axis D (`ext_flags`):    {none, HACHI=1, BFLA=1, QWEN4_HACHI_VMM=1, HACHI+BFLA}
  - Axis E (`q4_geom`):      {(256,16,2), (256,8,1), (128,16,2), (256,32,4)}
  - Axis F (`entry_path`):   {alloc/planes/archive, store_single, store_rows, attn_1/win,
                              apply_sparse, apply_prefill_awork_ok, apply_prefill_awork_null,
                              apply_decode, rows_dense, rows_mixed_sparse, drw2_pair}

Meta-QA (C4):
  - 2 heterogeneous compliant fixtures (early-return style & inline-branch style) => 0 false positives.
  - 17 single-fault scalpel mutants => 100% killed by exact rule ID.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import tempfile
import textwrap
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
SEAMS_CUDA = REPO_ROOT / "features/turboquant-kv/src/seams_cuda.cpp"
TQ_CMAKE = REPO_ROOT / "features/turboquant-kv/CMakeLists.txt"
POSTWRAP_H = REPO_ROOT / "features/musa-compat/include/herd_musa_postwrap.h"
UPSTREAM_DIR = REPO_ROOT / "third_party/upstream"


# ---------------------------------------------------------------------------
# C++ / CMake Lexical & Block Extraction Helpers
# ---------------------------------------------------------------------------

def strip_cpp_comments(src: str) -> str:
    """Remove // and /* */ comments while preserving string literals and newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == '"' or ch == "'":
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif c == quote:
                    break
        elif ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _find_matching_brace(src: str, open_idx: int) -> int:
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        c = src[i]
        if c == '"' or c == "'":
            q = c
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                elif src[i] == q:
                    i += 1
                    break
                else:
                    i += 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function(clean_src: str, name: str, signature_hint: Optional[str] = None) -> Optional[str]:
    """Extract full C++ function definition (header + {...}) for `name`."""
    # Match function header ending with '{' (avoiding forward declarations ending in ';')
    pat = re.compile(
        rf"(?:^|\n)([^\n;{{}}]*\b{re.escape(name)}\s*\([^;{{}}]*\)\s*(?:const\s*)?(?:noexcept\s*)?\{{)",
        re.M,
    )
    for m in pat.finditer(clean_src):
        hdr = m.group(1)
        if signature_hint and signature_hint not in hdr:
            continue
        # Reject call-sites inside control statements like `if (foo(...)) {`
        stripped = hdr.lstrip()
        if re.match(r"^(?:if|else\s+if|while|for|switch|return)\b", stripped):
            continue
        open_idx = m.end() - 1
        close_idx = _find_matching_brace(clean_src, open_idx)
        if close_idx != -1:
            return clean_src[m.start(1): close_idx + 1]
    return None


def extract_positive_fp16_if_block(body: str) -> Optional[str]:
    """Extract the first POSITIVE FP16-guarded `if (...fp16...) { ... }` block (ignoring `!fp16` guards)."""
    for m in re.finditer(r"\bif\s*\(([^;{}]*)\)\s*\{", body):
        cond = m.group(1)
        if not re.search(r"fp16", cond, re.I):
            continue
        if re.search(r"!\s*\(?\s*\w*fp16", cond, re.I):
            continue
        open_idx = m.end() - 1
        close_idx = _find_matching_brace(body, open_idx)
        if close_idx != -1:
            return body[m.start(): close_idx + 1]
    return None


def extract_env_parser_function(clean_src: str) -> Optional[Tuple[str, str]]:
    """Locate the C++ function that reads `HERD_MUSA_QSA_FP16_KV` via std::getenv.

    Returns (func_name, full_func_source) or None.
    """
    m_env = re.search(r'std::getenv\s*\(\s*"HERD_MUSA_QSA_FP16_KV"\s*\)', clean_src)
    if not m_env:
        return None
    pos = m_env.start()
    # Walk backwards to enclosing top-level function header
    prefix = clean_src[:pos]
    candidates = list(
        re.finditer(
            r"(?:^|\n)((?:static\s+|inline\s+)*bool\s+([A-Za-z_]\w*)\s*\(\s*\)\s*(?:noexcept\s*)?\{)",
            prefix,
            re.M,
        )
    )
    for m in reversed(candidates):
        open_idx = m.end() - 1
        close_idx = _find_matching_brace(clean_src, open_idx)
        if close_idx != -1 and close_idx > pos:
            return m.group(2), clean_src[m.start(1): close_idx + 1]
    return None


def strip_cmake_comments(src: str) -> str:
    return "\n".join(re.sub(r"#.*$", "", line) for line in src.splitlines())


# ---------------------------------------------------------------------------
# Rule-Based Audit Engine (returns list of (rule_id, message))
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Violation:
    rule: str
    detail: str


def audit_seams_and_cmake(
    seams_src: str,
    cmake_src: str,
    postwrap_src: Optional[str] = None,
) -> List[Violation]:
    """Static + control-flow audit of seams_cuda.cpp and CMakeLists.txt for Wave X5-B."""
    viols: List[Violation] = []
    clean = strip_cpp_comments(seams_src)

    # ------------------------------------------------------------------
    # C3: Header include & CMake build wiring & global header hygiene
    # ------------------------------------------------------------------
    if not re.search(r'#\s*include\s*[<"]qsa_fp16_musa\.hpp[>"]', clean):
        viols.append(Violation("C3_SEAMS_INCLUDE_HEADER", "seams_cuda.cpp missing `#include <qsa_fp16_musa.hpp>`"))

    cmake_clean = strip_cmake_comments(cmake_src)
    m_kernels = re.search(r"set\s*\(\s*_tq_kernels\b([^)]*)\)", cmake_clean, re.S)
    if not m_kernels or "src/qsa_fp16_musa.hip" not in m_kernels.group(1):
        viols.append(Violation("C3_CMAKE_TQ_KERNELS", "CMakeLists.txt `_tq_kernels` missing `src/qsa_fp16_musa.hip`"))

    m_hip_lang = re.search(
        r"set_source_files_properties\s*\(([^)]*PROPERTIES\s+LANGUAGE\s+HIP)\s*\)",
        cmake_clean,
        re.S,
    )
    if not m_hip_lang or "src/qsa_fp16_musa.hip" not in m_hip_lang.group(1):
        viols.append(
            Violation(
                "C3_CMAKE_HIP_LANGUAGE",
                "CMakeLists.txt HIP branch `set_source_files_properties(... PROPERTIES LANGUAGE HIP)` "
                "missing `src/qsa_fp16_musa.hip`",
            )
        )

    if postwrap_src is not None and "qsa_fp16" in postwrap_src:
        viols.append(
            Violation(
                "C3_GLOBAL_POSTWRAP_POLLUTED",
                "herd_musa_postwrap.h must NOT reference qsa_fp16 (triggers 18-min iq_kernels.cu rebuild)",
            )
        )

    # ------------------------------------------------------------------
    # C1: Env parser presence, fail-closed abort, preflight & geometry mutex, hot-tail skip
    # ------------------------------------------------------------------
    env_parsed = extract_env_parser_function(clean)
    if env_parsed is None:
        viols.append(
            Violation(
                "C1_ENV_FAIL_CLOSED",
                "seams_cuda.cpp missing `bool ...()` parser reading `HERD_MUSA_QSA_FP16_KV`",
            )
        )
    else:
        env_fn_name, env_fn_src = env_parsed
        if "std::abort()" not in env_fn_src and "abort()" not in env_fn_src:
            viols.append(
                Violation(
                    "C1_ENV_FAIL_CLOSED",
                    f"`{env_fn_name}` does not call std::abort() on invalid HERD_MUSA_QSA_FP16_KV values",
                )
            )
        if re.search(r"\b(?:std::)?atoi\s*\(", env_fn_src):
            viols.append(
                Violation(
                    "C1_ENV_FAIL_CLOSED",
                    f"`{env_fn_name}` must not use atoi() (silently accepts trailing garbage / maps non-digits to 0)",
                )
            )

    fn_preflight = extract_function(clean, "preflight")
    fn_q4geom = extract_function(clean, "q4geometry")
    if not fn_preflight or not fn_q4geom:
        viols.append(Violation("C1_MUTEX_LAYOUT", "missing preflight() or q4geometry() in seams_cuda.cpp"))
    else:
        combined_boot = fn_preflight + "\n" + fn_q4geom
        # Must check layout / saw() mutex when FP16 KV is enabled
        has_fp16_in_preflight = bool(re.search(r"fp16", fn_preflight, re.I))
        has_layout_reject = bool(
            re.search(r"(?:layout\s*==\s*KvLayout::native|layout\s*!=\s*KvLayout::saw4k4v|!saw\s*\(\s*\))", fn_preflight)
            and re.search(r"fp16", fn_preflight, re.I)
            and re.search(r"\b(?:fail|std::abort|abort)\s*\(", fn_preflight)
        )
        if not (has_fp16_in_preflight and has_layout_reject):
            viols.append(
                Violation(
                    "C1_MUTEX_LAYOUT",
                    "preflight() must fail-closed when HERD_MUSA_QSA_FP16_KV=1 with native or non-saw4k4v HERD_TQ_KV",
                )
            )

        # Must reject HACHI / BFLA / QWEN4_HACHI_VMM when FP16 KV is enabled
        # Look for an fp16-guarded check referencing extensions_active() or providers[0]/[1] and q4_vmm
        has_ext_reject = bool(
            re.search(
                r"fp16[^{};]*(?:\n[^{};]*){0,4}(?:extensions_active\s*\(\s*\)|providers\s*\[\s*[01]\s*\])"
                r"|(?:extensions_active\s*\(\s*\)|providers\s*\[\s*[01]\s*\])[^{};]*(?:\n[^{};]*){0,4}fp16",
                combined_boot,
                re.I,
            )
        )
        has_vmm_reject = bool(
            re.search(
                r"fp16[^{};]*(?:\n[^{};]*){0,4}q4_vmm|q4_vmm[^{};]*(?:\n[^{};]*){0,4}fp16",
                combined_boot,
                re.I,
            )
        )
        if not (has_ext_reject and has_vmm_reject):
            viols.append(
                Violation(
                    "C1_MUTEX_HACHI_BFLA",
                    "preflight()/q4geometry() must fail-closed when HERD_MUSA_QSA_FP16_KV=1 with "
                    "HERD_HACHI=1 / HERD_BFLA=1 / HERD_QWEN4_HACHI_VMM=1",
                )
            )

        # q4geometry() must fail-closed when head_dim_ != 256 or !q4_prep5in1_heads_ok under FP16 KV
        has_geom_check = bool(
            re.search(r"fp16", fn_q4geom, re.I)
            and re.search(r"q4_prep5in1_heads_ok", fn_q4geom)
            and re.search(r"\bfail\s*\(", fn_q4geom)
        )
        if not has_geom_check:
            viols.append(
                Violation(
                    "C1_MUTEX_GEOMETRY",
                    "q4geometry() must fail-closed when HERD_MUSA_QSA_FP16_KV=1 and geometry violates "
                    "head_dim_==256 or q4_prep5in1_heads_ok(n_head_, n_kv_)",
                )
            )

    fn_hot_init = extract_function(clean, "q4_hot_tail_init")
    if not fn_hot_init:
        viols.append(Violation("C1_HOT_TAIL_SKIP", "missing q4_hot_tail_init() in seams_cuda.cpp"))
    else:
        # Must early-return before cudaMalloc when FP16 KV is active
        malloc_pos = fn_hot_init.find("cudaMalloc")
        prefix_hot = fn_hot_init[:malloc_pos] if malloc_pos != -1 else fn_hot_init
        if not re.search(r"fp16[^{};]*return\s*;", prefix_hot, re.I | re.S):
            viols.append(
                Violation(
                    "C1_HOT_TAIL_SKIP",
                    "q4_hot_tail_init(e) must return early before cudaMalloc when FP16 KV is active",
                )
            )

    # ------------------------------------------------------------------
    # C2.1: Shared planes() purity, q4alloc & q4planes consistency, isolated archive tag
    # ------------------------------------------------------------------
    fn_shared_planes = extract_function(clean, "planes", signature_hint="int width")
    if not fn_shared_planes:
        viols.append(Violation("C2_SHARED_PLANES_PURE", "missing shared `Planes planes(int width)`"))
    elif re.search(r"fp16|HERD_MUSA_QSA_FP16_KV", fn_shared_planes, re.I):
        viols.append(
            Violation(
                "C2_SHARED_PLANES_PURE",
                "Shared `Planes planes(int width)` MUST NOT be modified for Qwen4 FP16 KV "
                "(would corrupt Qwen35 / Lfm2Moe / Inkling2)",
            )
        )

    # Dedicated Qwen4 planes helper returning {width * sizeof(uint16_t), 0, width * sizeof(uint16_t), 0}
    m_q4p_helper = re.search(
        r"Planes\s+([A-Za-z_]\w*)\s*\(\s*const\s+Qwen4\s*\*\s*\w+\s*\)[^{]*\{",
        clean,
    )
    q4_planes_helper_name: Optional[str] = None
    if m_q4p_helper:
        q4_planes_helper_name = m_q4p_helper.group(1)
        end_idx = _find_matching_brace(clean, m_q4p_helper.end() - 1)
        q4p_body = clean[m_q4p_helper.start(): end_idx + 1] if end_idx != -1 else ""
        # Verify returns 0 scales and width*2 (or sizeof(uint16_t)) bytes for K and V
        has_fp16_dims = bool(
            re.search(r"fp16", q4p_body, re.I)
            and re.search(r"sizeof\s*\(\s*uint16_t\s*\)|\*\s*2u?\b|2u?\s*\*", q4p_body)
            and re.search(r",\s*0u?\s*,[^;]*,\s*0u?\s*\}", q4p_body)
        )
        if not has_fp16_dims:
            viols.append(
                Violation(
                    "C2_Q4_PLANES_LAYOUT",
                    f"`{q4_planes_helper_name}` must return {{kv_width * 2, 0, kv_width * 2, 0}} under FP16 KV",
                )
            )
    else:
        viols.append(
            Violation(
                "C2_Q4_PLANES_LAYOUT",
                "missing dedicated `Planes <name>(const Qwen4* e)` helper for Qwen4 FP16 KV layout",
            )
        )

    fn_q4alloc = extract_function(clean, "q4alloc")
    fn_q4planes = extract_function(clean, "q4planes")
    if not fn_q4alloc or not fn_q4planes:
        viols.append(Violation("C2_Q4_PLANES_CONSISTENCY", "missing q4alloc() or q4planes()"))
    elif q4_planes_helper_name:
        if not re.search(rf"\b{re.escape(q4_planes_helper_name)}\s*\(", fn_q4alloc):
            viols.append(
                Violation(
                    "C2_Q4_PLANES_CONSISTENCY",
                    f"q4alloc() must call `{q4_planes_helper_name}(e)` instead of shared `planes(...)`",
                )
            )
        if not re.search(rf"\b{re.escape(q4_planes_helper_name)}\s*\(", fn_q4planes):
            viols.append(
                Violation(
                    "C2_Q4_PLANES_CONSISTENCY",
                    f"q4planes() (used by q4row_bytes/q4save/q4load) must call `{q4_planes_helper_name}(e)` "
                    "to stay byte-consistent with q4alloc()",
                )
            )

    fn_q4save = extract_function(clean, "q4save")
    fn_q4load = extract_function(clean, "q4load")
    if not fn_q4save or not fn_q4load:
        viols.append(Violation("C2_ARCHIVE_TAG_ISOLATED", "missing q4save() or q4load()"))
    else:
        # Either via dedicated q4_archive_tag(e) helper or inline `q4_archive_version | 0x80u` in both
        tag_helper = re.search(r"uint32_t\s+([A-Za-z_]\w*tag\w*)\s*\(\s*const\s+Qwen4\s*\*", clean, re.I)
        if tag_helper:
            tname = tag_helper.group(1)
            tend = _find_matching_brace(clean, clean.find("{", tag_helper.start()))
            tbody = clean[tag_helper.start(): tend + 1] if tend != -1 else ""
            tag_has_0x80 = bool(
                re.search(r"fp16", tbody, re.I)
                and re.search(r"q4_archive_version\s*\|\s*0x80u?", tbody)
            )
            used_both = (
                bool(re.search(rf"\b{re.escape(tname)}\s*\(", fn_q4save))
                and bool(re.search(rf"\b{re.escape(tname)}\s*\(", fn_q4load))
            )
            if not (tag_has_0x80 and used_both):
                viols.append(
                    Violation(
                        "C2_ARCHIVE_TAG_ISOLATED",
                        f"`{tname}` must emit `q4_archive_version | 0x80u` under FP16 KV and be used in BOTH q4save and q4load",
                    )
                )
        else:
            save_ok = bool(re.search(r"q4_archive_version\s*\|\s*0x80u?", fn_q4save))
            load_ok = bool(re.search(r"q4_archive_version\s*\|\s*0x80u?", fn_q4load))
            if not (save_ok and load_ok):
                viols.append(
                    Violation(
                        "C2_ARCHIVE_TAG_ISOLATED",
                        "BOTH q4save() and q4load() must use isolated tag `q4_archive_version | 0x80u` under FP16 KV",
                    )
                )

    # ------------------------------------------------------------------
    # C2.2: q4store domain closure (both rows_of_ and single-seq)
    # ------------------------------------------------------------------
    fn_q4store = extract_function(clean, "q4store")
    if not fn_q4store:
        viols.append(Violation("C2_Q4STORE_CLOSURE", "missing q4store()"))
    else:
        has_rows_fp16 = bool(re.search(r"herd::qsa_fp16::store_fp16_rows_musa\s*\(", fn_q4store))
        has_single_fp16 = bool(re.search(r"herd::qsa_fp16::store_fp16_musa\s*\(", fn_q4store))
        if not (has_rows_fp16 and has_single_fp16):
            viols.append(
                Violation(
                    "C2_Q4STORE_CLOSURE",
                    "q4store() must dispatch BOTH `store_fp16_rows_musa` (rows_of_) and `store_fp16_musa` (single-seq) under FP16 KV",
                )
            )
        # Ensure single-seq store_fp16_musa runs BEFORE fallback SAW4 `store(q4cache(...)` and returns/skips it
        m_sf = re.search(r"herd::qsa_fp16::store_fp16_musa\s*\(", fn_q4store)
        m_saw = re.search(r"\bstore\s*\(\s*q4cache\s*\(", fn_q4store)
        if m_sf and m_saw and m_sf.start() > m_saw.start():
            # Allow if store(...) is inside an explicit `else` branch after fp16 check
            between = fn_q4store[m_saw.start(): m_sf.start()]
            if "else" not in between:
                viols.append(
                    Violation(
                        "C2_Q4STORE_CLOSURE",
                        "q4store() must guard SAW4 `store(q4cache(...))` so FP16 mode never executes SAW4 store",
                    )
                )

    # ------------------------------------------------------------------
    # C2.3: q4attn domain closure (block mixed_prep, call q4_prep_fp16[_window], forward ph128)
    # ------------------------------------------------------------------
    fn_q4attn = extract_function(clean, "q4attn")
    if not fn_q4attn:
        viols.append(Violation("C2_Q4ATTN_CLOSURE", "missing q4attn()"))
    else:
        # Check herd_imma_qsa_mixed_prep_rN is blocked when FP16 KV is active
        m_mix = re.search(r"\bherd_imma_qsa_mixed_prep_rN\b", fn_q4attn)
        if m_mix:
            # Find enclosing if(...) right before herd_imma_qsa_mixed_prep_rN or check !fp16 guard
            pre_mix = fn_q4attn[: m_mix.start()]
            if not re.search(r"!\s*\w*fp16\w*", pre_mix, re.I):
                viols.append(
                    Violation(
                        "C2_Q4ATTN_MIXED_PREP_BLOCKED",
                        "q4attn() must block `herd_imma_qsa_mixed_prep_rN` (SAW4/WHT-only) when FP16 KV is active",
                    )
                )

        has_p1 = bool(re.search(r"herd::qsa_fp16::q4_prep_fp16_musa\s*\(", fn_q4attn))
        has_pw = bool(re.search(r"herd::qsa_fp16::q4_prep_fp16_window_musa\s*\(", fn_q4attn))
        if not (has_p1 and has_pw):
            viols.append(
                Violation(
                    "C2_Q4ATTN_CLOSURE",
                    "q4attn() must call `q4_prep_fp16_musa` (n==1) and `q4_prep_fp16_window_musa` (n>1) under FP16 KV",
                )
            )
        # Ensure FP16 prep branch passes q_rotated=false (not true) and &ph128_done to q4apply
        if has_p1:
            after_p1 = fn_q4attn[fn_q4attn.find("q4_prep_fp16_musa"):]
            m_apply = re.search(r"q4apply\s*\(([^;]*)\)\s*;", after_p1, re.S)
            if not m_apply or "&ph128_done" not in m_apply.group(1):
                viols.append(
                    Violation(
                        "C2_Q4ATTN_CLOSURE",
                        "q4attn() FP16 path must forward `&ph128_done` into q4apply() and short-circuit q4project_out",
                    )
                )

    # ------------------------------------------------------------------
    # C2.4: q4apply domain closure (NO rotate_query_h128, awork_ guard, sparse/prefill/decode + ph128)
    # ------------------------------------------------------------------
    fn_q4apply = extract_function(clean, "q4apply")
    if not fn_q4apply:
        viols.append(Violation("C2_Q4APPLY_CLOSURE", "missing q4apply()"))
    else:
        # Check for dedicated early-return FP16 block OR guarded non-rotation in sparse/decode
        fp16_block = extract_positive_fp16_if_block(fn_q4apply)
        if fp16_block:
            # Verify early FP16 block handles sparse, prefill(with awork_ guard), decode, and NEVER rotates Q
            if re.search(r"\brotate_query(?:_h128)?\s*\(", fp16_block):
                viols.append(
                    Violation(
                        "C2_Q4APPLY_NO_ROTATE",
                        "q4apply() FP16 path MUST NOT call rotate_query_h128() / rotate_query()",
                    )
                )
            if not re.search(r"herd::qsa_fp16::attend_fp16_selected_musa\s*\(", fp16_block):
                viols.append(
                    Violation(
                        "C2_Q4APPLY_CLOSURE",
                        "q4apply() FP16 sparse path missing `attend_fp16_selected_musa`",
                    )
                )
            if not (
                re.search(r"herd::saw4::q4_qsa_score_musa\s*\(", fp16_block)
                and re.search(r"herd::saw4::q4_qsa_topk_musa\s*\(", fp16_block)
            ):
                viols.append(
                    Violation(
                        "C2_Q4APPLY_CLOSURE",
                        "q4apply() FP16 sparse path must reuse 0-ballot `q4_qsa_score_musa` + `q4_qsa_topk_musa`",
                    )
                )
            if not re.search(r"herd::qsa_fp16::attend_fp16_dense_musa\s*\(", fp16_block):
                viols.append(
                    Violation(
                        "C2_Q4APPLY_CLOSURE",
                        "q4apply() FP16 decode path missing `attend_fp16_dense_musa`",
                    )
                )
            # Prefill attend_batch MUST be guarded by e->awork_ != nullptr
            if not re.search(r"\battend_batch\s*\(", fp16_block):
                viols.append(
                    Violation(
                        "C2_Q4APPLY_AWORK_GUARD",
                        "q4apply() FP16 prefill path missing upstream `attend_batch(...)`",
                    )
                )
            else:
                m_ab = re.search(r"\battend_batch\s*\(", fp16_block)
                pre_ab = fp16_block[: m_ab.start()]
                if not re.search(r"e->awork_\s*(?:!=\s*nullptr)?", pre_ab):
                    viols.append(
                        Violation(
                            "C2_Q4APPLY_AWORK_GUARD",
                            "q4apply() FP16 prefill `attend_batch` MUST guard `e->awork_ != nullptr` "
                            "(q4alloc does not allocate awork_; only ensure_prompt does for buf_rows_>=kStageRows)",
                        )
                    )
            # PerHead128 arming must be present in BOTH sparse and dense FP16 branches
            arm_hits = len(re.findall(r"\bherd_imma_arm_pending_perhead128\s*\(", fp16_block))
            if arm_hits < 2:
                viols.append(
                    Violation(
                        "C2_Q4APPLY_PH128",
                        f"q4apply() FP16 path must wire PerHead128 (`herd_imma_arm_pending_perhead128`) "
                        f"for BOTH sparse selected and dense decode (found {arm_hits} site(s))",
                    )
                )
            if "return;" not in fp16_block:
                viols.append(
                    Violation(
                        "C2_Q4APPLY_NO_ROTATE",
                        "q4apply() FP16 block must `return;` so control cannot fall through into SAW4 rotate/decode",
                    )
                )
        else:
            # Inline-branch style fallback audit: verify sparse/prefill/decode individually
            m_rot = re.search(r"\brotate_query_h128\s*\(", fn_q4apply)
            if m_rot:
                # Must be guarded by !fp16
                ctx_before = fn_q4apply[max(0, m_rot.start() - 200): m_rot.start()]
                if not re.search(r"!\s*\w*fp16\w*", ctx_before, re.I):
                    viols.append(
                        Violation(
                            "C2_Q4APPLY_NO_ROTATE",
                            "q4apply() calls `rotate_query_h128` without guarding against FP16 KV mode",
                        )
                    )
            if not (
                re.search(r"herd::qsa_fp16::attend_fp16_selected_musa\s*\(", fn_q4apply)
                and re.search(r"herd::qsa_fp16::attend_fp16_dense_musa\s*\(", fn_q4apply)
            ):
                viols.append(
                    Violation(
                        "C2_Q4APPLY_CLOSURE",
                        "q4apply() missing `attend_fp16_selected_musa` and/or `attend_fp16_dense_musa`",
                    )
                )
            m_ab = re.search(r"\battend_batch\s*\(", fn_q4apply)
            if not m_ab:
                viols.append(Violation("C2_Q4APPLY_AWORK_GUARD", "q4apply() missing FP16 prefill `attend_batch`"))
            else:
                pre_ab = fn_q4apply[max(0, m_ab.start() - 260): m_ab.start()]
                if not re.search(r"e->awork_", pre_ab):
                    viols.append(
                        Violation(
                            "C2_Q4APPLY_AWORK_GUARD",
                            "q4apply() FP16 prefill `attend_batch` missing `e->awork_` non-null guard",
                        )
                    )

    # ------------------------------------------------------------------
    # C2.5: q4rows domain closure + q4_row_floats sizing
    # ------------------------------------------------------------------
    fn_q4rows = extract_function(clean, "q4rows")
    if not fn_q4rows:
        viols.append(Violation("C2_Q4ROWS_CLOSURE", "missing q4rows()"))
    else:
        has_rows_prep = bool(re.search(r"herd::qsa_fp16::q4_prep_fp16_rows_host_musa\s*\(", fn_q4rows))
        has_rows_seqs = bool(re.search(r"herd::qsa_fp16::attend_fp16_seqs_musa\s*\(", fn_q4rows))
        has_rows_store = bool(
            re.search(r"herd::qsa_fp16::store_fp16_rows_musa\s*\(", fn_q4rows)
            or re.search(r"herd::qsa_fp16::store_fp16_musa\s*\(", fn_q4rows)
        )
        if not (has_rows_prep and has_rows_seqs and has_rows_store):
            viols.append(
                Violation(
                    "C2_Q4ROWS_CLOSURE",
                    "q4rows() must close BOTH fast batched path (`q4_prep_fp16_rows_host_musa` + "
                    "`attend_fp16_seqs_musa`) AND mixed/sparse/fallback paths (`store_fp16_*` + `q4apply`)",
                )
            )
        # Ensure FP16 block in q4rows returns before SAW4 store_kv_rows / rotate_query_h128 / attend_seqs_turbo3
        fp16_rows_blk = extract_positive_fp16_if_block(fn_q4rows)
        if fp16_rows_blk:
            if re.search(r"saw4::store_kv_rows|rotate_query_h128|attend_seqs_turbo3|\bstore\s*\(\s*c\s*,", fp16_rows_blk):
                viols.append(
                    Violation(
                        "C2_Q4ROWS_CLOSURE",
                        "q4rows() FP16 block leaks SAW4 store/rotate/attend_seqs_turbo3 calls",
                    )
                )
            if "return;" not in fp16_rows_blk:
                viols.append(
                    Violation(
                        "C2_Q4ROWS_CLOSURE",
                        "q4rows() FP16 block must `return;` so control cannot fall through into SAW4 q4rows",
                    )
                )
        else:
            # Inline-branch style: verify SAW4 fallback sites are guarded away from FP16
            for forbidden in ("saw4::store_kv_rows", "attend_seqs_turbo3"):
                for m_f in re.finditer(re.escape(forbidden), fn_q4rows):
                    ctx = fn_q4rows[max(0, m_f.start() - 320): m_f.start()]
                    if not re.search(r"!\s*\w*fp16\w*|else", ctx, re.I):
                        viols.append(
                            Violation(
                                "C2_Q4ROWS_CLOSURE",
                                f"q4rows() calls `{forbidden}` without guarding against FP16 KV mode",
                            )
                        )

    fn_q4rf = extract_function(clean, "q4_row_floats")
    if fn_q4rf and not re.search(r"saw\s*\(\s*\)", fn_q4rf):
        viols.append(Violation("C2_Q4ROWS_CLOSURE", "q4_row_floats() unexpectedly lost saw() split-record sizing"))

    # ------------------------------------------------------------------
    # C2.6: herd_q4_drw2_prep_pair & herd_q4_drw2_attend_row1
    # ------------------------------------------------------------------
    fn_drw2_prep = extract_function(clean, "herd_q4_drw2_prep_pair")
    fn_drw2_att = extract_function(clean, "herd_q4_drw2_attend_row1")
    if not fn_drw2_prep or not fn_drw2_att:
        viols.append(Violation("C2_DRW2_NULL_SCALES_ALLOWED", "missing herd_q4_drw2_prep_pair or herd_q4_drw2_attend_row1"))
    else:
        # Unconditional `if (!c.k || !c.ks || !c.v || !c.vs) return false;` breaks FP16 KV (ks==vs==nullptr)!
        if re.search(r"(?<!else\s)\bif\s*\(\s*!c\.k\s*\|\|\s*!c\.ks\s*\|\|\s*!c\.v\s*\|\|\s*!c\.vs\s*\)\s*return\s+false\s*;", fn_drw2_prep):
            # Only legal if preceded by an fp16 branch or guarded by `!fp16`
            m_chk = re.search(r"\bif\s*\(\s*!c\.k\s*\|\|\s*!c\.ks\s*\|\|\s*!c\.v\s*\|\|\s*!c\.vs\s*\)\s*return\s+false\s*;", fn_drw2_prep)
            pre = fn_drw2_prep[: m_chk.start()]
            # If `!fp16` isn't guarding this check in an enclosing if/else, reject!
            if not re.search(r"fp16", pre, re.I):
                viols.append(
                    Violation(
                        "C2_DRW2_NULL_SCALES_ALLOWED",
                        "herd_q4_drw2_prep_pair() unconditionally requires `c.ks && c.vs`, "
                        "which fails closed under FP16 KV where scales are nullptr",
                    )
                )
        if not re.search(r"herd::qsa_fp16::q4_prep_fp16_window_musa\s*\(", fn_drw2_prep):
            viols.append(
                Violation(
                    "C2_DRW2_CALLS_FP16_PREP",
                    "herd_q4_drw2_prep_pair() must call `herd::qsa_fp16::q4_prep_fp16_window_musa` under FP16 KV",
                )
            )
        # Verify drw2_prep does not fall through to saw4 prep when FP16 is active
        m_fp16_w = re.search(r"herd::qsa_fp16::q4_prep_fp16_window_musa\s*\(", fn_drw2_prep)
        m_saw4_w = re.search(r"herd::saw4::q4_prep_5in1_window_musa\s*\(", fn_drw2_prep)
        if m_fp16_w and m_saw4_w:
            lo, hi = sorted((m_fp16_w.start(), m_saw4_w.start()))
            if "else" not in fn_drw2_prep[lo:hi] and "return" not in fn_drw2_prep[lo:hi]:
                viols.append(
                    Violation(
                        "C2_DRW2_CALLS_FP16_PREP",
                        "herd_q4_drw2_prep_pair() must mutually exclude q4_prep_fp16_window_musa and q4_prep_5in1_window_musa",
                    )
                )

    return viols


# ---------------------------------------------------------------------------
# C++20 Compiled Behavioral Oracle for Live Env Parser + Mutex Matrix
# ---------------------------------------------------------------------------

# Algorithm G coordinate table for HERD_MUSA_QSA_FP16_KV env parser:
#   (env_value_or_None, expected_musa_status, expected_musa_bool)
#   expected_musa_status in {"ok", "abort"}
ENV_TEST_CASES: Sequence[Tuple[Optional[str], str, Optional[int]]] = (
    (None, "ok", 0),       # unset -> default OFF
    ("", "ok", 0),         # empty -> default OFF
    ("0", "ok", 0),        # explicit OFF
    ("1", "ok", 1),        # explicit ON
    ("2", "abort", None),  # out-of-range integer -> fail-closed abort
    ("true", "abort", None),
    ("false", "abort", None),
    ("yes", "abort", None),
    (" 1", "abort", None),   # leading space -> fail-closed
    ("1 ", "abort", None),   # trailing space -> fail-closed
    ("-1", "abort", None),   # negative -> fail-closed
    ("1x", "abort", None),   # trailing garbage -> catches atoi("1x")==1!
    ("01", "abort", None),   # multi-char zero-padded -> fail-closed
    ("00", "abort", None),   # multi-char zero -> fail-closed
)


def run_live_env_parser_oracle(seams_src: str) -> List[Violation]:
    """Extract the real HERD_MUSA_QSA_FP16_KV parser from seams_cuda.cpp, compile with g++ -std=c++20
    (both with and without -D__MUSA_BUILD__), and execute every Algorithm G env coordinate."""
    clean = strip_cpp_comments(seams_src)
    parsed = extract_env_parser_function(clean)
    if parsed is None:
        return [Violation("C1_ENV_FAIL_CLOSED", "Cannot extract HERD_MUSA_QSA_FP16_KV parser function for C++20 execution")]
    fn_name, fn_src = parsed

    harness_cpp = textwrap.dedent(
        f"""\
        #include <cstdio>
        #include <cstdlib>
        #include <cstring>

        {fn_src}

        int main() {{
            const bool v = {fn_name}();
            std::printf("VAL=%d\\n", v ? 1 : 0);
            return 0;
        }}
        """
    )

    viols: List[Violation] = []
    with tempfile.TemporaryDirectory(prefix="herd_qa_x5b_env_") as td:
        cpp_path = Path(td) / "env_oracle.cpp"
        cpp_path.write_text(harness_cpp)
        exe_musa = Path(td) / "env_musa"
        exe_nonmusa = Path(td) / "env_nonmusa"

        # 1. Compile with -D__MUSA_BUILD__
        cp_m = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-D__MUSA_BUILD__", str(cpp_path), "-o", str(exe_musa)],
            capture_output=True,
            text=True,
        )
        if cp_m.returncode != 0:
            viols.append(Violation("C1_ENV_COMPILE", f"Failed to compile extracted `{fn_name}` under -D__MUSA_BUILD__: {cp_m.stderr.strip()}"))
            return viols

        for env_val, exp_status, exp_bool in ENV_TEST_CASES:
            env = {k: v for k, v in os.environ.items() if k != "HERD_MUSA_QSA_FP16_KV"}
            if env_val is not None:
                env["HERD_MUSA_QSA_FP16_KV"] = env_val
            res = subprocess.run([str(exe_musa)], env=env, capture_output=True, text=True, timeout=10)
            if exp_status == "abort":
                aborted = (res.returncode != 0) and (
                    res.returncode == -signal.SIGABRT or res.returncode == 128 + signal.SIGABRT or res.returncode < 0
                )
                if not aborted:
                    viols.append(
                        Violation(
                            "C1_ENV_FAIL_CLOSED",
                            f"ENV={env_val!r} under __MUSA_BUILD__: expected SIGABRT, got rc={res.returncode} stdout={res.stdout!r}",
                        )
                    )
            else:
                if res.returncode != 0 or f"VAL={exp_bool}" not in res.stdout:
                    viols.append(
                        Violation(
                            "C1_ENV_FAIL_CLOSED",
                            f"ENV={env_val!r} under __MUSA_BUILD__: expected rc=0 VAL={exp_bool}, "
                            f"got rc={res.returncode} stdout={res.stdout!r} stderr={res.stderr!r}",
                        )
                    )

        # 2. Check non-MUSA behavior if function compiles without __MUSA_BUILD__
        #    (if the function is guarded inside #if defined(__MUSA_BUILD__), compiling without it
        #     still succeeds if the function itself has an #else return false; or may be MUSA-only).
        cp_nm = subprocess.run(
            ["g++", "-std=c++20", "-O2", str(cpp_path), "-o", str(exe_nonmusa)],
            capture_output=True,
            text=True,
        )
        if cp_nm.returncode == 0:
            # Verify whether the function definition itself lives inside `#if defined(__MUSA_BUILD__)` in seams_cuda.cpp
            fn_pos = clean.find(fn_src)
            pre_lines = clean[:fn_pos].splitlines()
            musa_depth = 0
            stack: List[bool] = []
            for ln in pre_lines:
                s = ln.strip()
                if s.startswith("#if"):
                    is_m = "__MUSA_BUILD__" in s
                    stack.append(is_m)
                    if is_m:
                        musa_depth += 1
                elif s.startswith("#else") or s.startswith("#elif"):
                    if stack and stack[-1]:
                        musa_depth -= 1
                        stack[-1] = False
                elif s.startswith("#endif"):
                    if stack:
                        if stack.pop():
                            musa_depth -= 1
            if musa_depth == 0:
                # Function is exposed outside #if defined(__MUSA_BUILD__); must return false on non-MUSA!
                env = {k: v for k, v in os.environ.items() if k != "HERD_MUSA_QSA_FP16_KV"}
                env["HERD_MUSA_QSA_FP16_KV"] = "1"
                res_nm = subprocess.run([str(exe_nonmusa)], env=env, capture_output=True, text=True, timeout=10)
                if res_nm.returncode != 0 or "VAL=0" not in res_nm.stdout:
                    viols.append(
                        Violation(
                            "C1_ENV_NON_MUSA_OFF",
                            f"Outside __MUSA_BUILD__, `{fn_name}` must remain OFF (0) even with ENV='1', "
                            f"got rc={res_nm.returncode} stdout={res_nm.stdout!r}",
                        )
                    )

    return viols


def run_live_q4_planes_oracle(seams_src: str) -> List[Violation]:
    """Extract shared `planes(int width)` and Qwen4-dedicated `Planes <fn>(const Qwen4* e)`
    from seams_cuda.cpp, compile with g++ -std=c++20 -D__MUSA_BUILD__, and verify exact byte
    widths across (fp16_on x n_kv in {2, 1} x q4compressed in {true, false})."""
    clean = strip_cpp_comments(seams_src)
    fn_shared = extract_function(clean, "planes", signature_hint="int width")
    m_q4p = re.search(r"Planes\s+([A-Za-z_]\w*)\s*\(\s*const\s+Qwen4\s*\*\s*\w+\s*\)[^{]*\{", clean)
    if not fn_shared or not m_q4p:
        return [Violation("C2_Q4_PLANES_LAYOUT", "Cannot extract shared `planes(int)` and dedicated `Planes <fn>(const Qwen4*)` for C++20 verification")]
    q4p_name = m_q4p.group(1)
    q4p_end = _find_matching_brace(clean, m_q4p.end() - 1)
    fn_q4p = clean[m_q4p.start(): q4p_end + 1]

    # Collect any helper boolean function referenced by fn_q4p (e.g., q4_fp16_kv_active / q4_fp16_kv_enabled)
    called_fp16_fns = sorted(set(re.findall(r"\b([A-Za-z_]\w*fp16\w*)\s*\(", fn_q4p, re.I)))
    stub_decls: List[str] = []
    for cf in called_fp16_fns:
        if re.search(rf"\b{re.escape(cf)}\s*\(\s*\w+\s*\)", fn_q4p):
            stub_decls.append(f"bool {cf}(const Qwen4* e) noexcept {{ return g_fp16_on && e && q4compressed(e); }}")
        else:
            stub_decls.append(f"bool {cf}() noexcept {{ return g_fp16_on; }}")

    harness_cpp = textwrap.dedent(
        f"""\
        #include <cstddef>
        #include <cstdint>
        #include <cstdio>

        enum class KvLayout {{ native, turbo3v, turbo4k3v, saw4k4v, q4kv, turbo4v }};
        struct Planes {{ size_t key_codes, key_scales, value_codes, value_scales; }};
        struct Qwen4 {{ int n_kv_; int head_dim_; bool compressed_; }};

        KvLayout layout = KvLayout::saw4k4v;
        bool g_fp16_on = false;
        bool saw() {{ return layout == KvLayout::saw4k4v; }}
        bool turbo4() {{ return layout == KvLayout::turbo4k3v; }}
        bool q4compressed(const Qwen4* e) {{ return e && e->compressed_; }}
        {chr(10).join(stub_decls)}

        {fn_shared}

        {fn_q4p}

        int main() {{
            auto check = [](const char* tag, Planes got, Planes exp) -> int {{
                if (got.key_codes != exp.key_codes || got.key_scales != exp.key_scales ||
                    got.value_codes != exp.value_codes || got.value_scales != exp.value_scales) {{
                    std::fprintf(stderr, "FAIL %s: got={{%zu,%zu,%zu,%zu}} exp={{%zu,%zu,%zu,%zu}}\\n",
                                 tag, got.key_codes, got.key_scales, got.value_codes, got.value_scales,
                                 exp.key_codes, exp.key_scales, exp.value_codes, exp.value_scales);
                    return 1;
                }}
                return 0;
            }};
            int err = 0;
            Qwen4 q2{{2, 256, true}}, q1{{1, 256, true}};
            // FP16 OFF: SAW4 geometry = {{64*groups, 2*groups, 64*groups, 2*groups}}
            g_fp16_on = false;
            err |= check("shared_saw4_512", planes(512), {{256, 8, 256, 8}});
            err |= check("q4_off_nkv2", {q4p_name}(&q2), {{256, 8, 256, 8}});
            err |= check("q4_off_nkv1", {q4p_name}(&q1), {{128, 4, 128, 4}});
            // FP16 ON: shared planes() MUST stay SAW4 (Qwen35 protection!), q4_planes() MUST be {{width*2, 0, width*2, 0}}
            g_fp16_on = true;
            err |= check("shared_still_saw4_when_fp16_on", planes(512), {{256, 8, 256, 8}});
            err |= check("q4_on_nkv2", {q4p_name}(&q2), {{1024, 0, 1024, 0}});
            err |= check("q4_on_nkv1", {q4p_name}(&q1), {{512, 0, 512, 0}});
            return err;
        }}
        """
    )

    with tempfile.TemporaryDirectory(prefix="herd_qa_x5b_planes_") as td:
        cpp = Path(td) / "planes_oracle.cpp"
        exe = Path(td) / "planes_oracle"
        cpp.write_text(harness_cpp)
        cp = subprocess.run(["g++", "-std=c++20", "-O2", "-D__MUSA_BUILD__", str(cpp), "-o", str(exe)], capture_output=True, text=True)
        if cp.returncode != 0:
            return [Violation("C2_Q4_PLANES_LAYOUT", f"Failed to compile extracted planes oracle: {cp.stderr.strip()}")]
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10)
        if run.returncode != 0:
            return [Violation("C2_Q4_PLANES_LAYOUT", f"Planes byte-geometry oracle failed:\n{run.stderr.strip()}")]
    return []


# ---------------------------------------------------------------------------
# Constrained Combinatorial Contract Oracle (Preflight + Geometry + Domain Matrix)
# ---------------------------------------------------------------------------

def contract_boot_verdict(
    fp16_env: bool,
    kv_layout: str,
    hachi: bool,
    bfla: bool,
    q4_vmm: bool,
    q4_compressed: bool,
    head_dim: int,
    n_head: int,
    n_kv: int,
) -> Tuple[str, bool, bool]:
    """Spec-derived ground-truth oracle for (boot_status, fp16_active, hot_tail_allowed)."""
    if not fp16_env:
        return ("ok", False, kv_layout == "saw4k4v" and q4_compressed and head_dim == 256 and (n_head, n_kv) in ((16, 2), (8, 1)))
    # R2: Fail-closed preflight mutexes
    if kv_layout != "saw4k4v":
        return ("reject_layout", False, False)
    if hachi or bfla or q4_vmm:
        return ("reject_extension", False, False)
    if not q4_compressed:
        return ("ok", False, False)
    if head_dim != 256 or (n_head, n_kv) not in ((16, 2), (8, 1)):
        return ("reject_geometry", False, False)
    # R3: FP16 active => hot_tail MUST be bypassed
    return ("ok", True, False)


# ---------------------------------------------------------------------------
# Synthetic Heterogeneous Compliant Fixtures & 16 Scalpel Mutants (Meta-QA)
# ---------------------------------------------------------------------------

COMPLIANT_CMAKE = textwrap.dedent(
    """\
    set(_tq_kernels src/turbo3.hip src/turbo4.hip src/attention.hip
        src/attention_overhaul.hip src/saw4.hip src/qsa_fp16_musa.hip src/vmm_kv_plane.hip)
    if(HERD_FEATURE_TURBOQUANT_KV_ENABLED AND STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906)
        set_source_files_properties(${_tq_kernels} PROPERTIES LANGUAGE CUDA)
    elseif(HERD_FEATURE_TURBOQUANT_KV_ENABLED)
        set_source_files_properties(src/turbo3.hip src/turbo4.hip src/attention.hip
        src/attention_overhaul.hip src/saw4.hip src/qsa_fp16_musa.hip src/bfla_prefill.hip src/hachi_attention.hip
        src/vmm_kv_plane.hip PROPERTIES LANGUAGE HIP)
    endif()
    """
)

COMPLIANT_SEAMS_STYLE_A = textwrap.dedent(
    """\
    #include <saw4_gpu.hpp>
    #include <qsa_fp16_musa.hpp>

    #if defined(__MUSA_BUILD__)
    bool q4_fp16_kv_enabled() noexcept {
        static const bool enabled = []() noexcept -> bool {
            const char* v = std::getenv("HERD_MUSA_QSA_FP16_KV");
            if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;
            if (v[0] == '1' && v[1] == '\\0') return true;
            std::fprintf(stderr, "invalid HERD_MUSA_QSA_FP16_KV='%s'\\n", v);
            std::abort();
        }();
        return enabled;
    }
    bool q4_fp16_kv_active(const Qwen4* e) noexcept {
        return q4_fp16_kv_enabled() && e && q4compressed(e) && saw() &&
               e->head_dim_ == 256 && q4_prep5in1_heads_ok(e->n_head_, e->n_kv_);
    }
    #else
    bool q4_fp16_kv_enabled() noexcept { return false; }
    bool q4_fp16_kv_active(const Qwen4*) noexcept { return false; }
    #endif

    void preflight() {
        layout_name = std::getenv("HERD_TQ_KV");
        if (q4_fp16_kv_enabled()) {
            if (layout == KvLayout::native || layout != KvLayout::saw4k4v)
                fail("HERD_MUSA_QSA_FP16_KV=1 requires HERD_TQ_KV=saw4k4v");
            if (q4_vmm || extensions_active())
                fail("HERD_MUSA_QSA_FP16_KV=1 is incompatible with HERD_HACHI/HERD_BFLA/HERD_QWEN4_HACHI_VMM");
        }
    }

    Planes planes(int width) {
        const size_t groups = width / 128;
        if (saw()) return {64 * groups, 2 * groups, 64 * groups, 2 * groups};
        return {size_t(width), 8 * groups, 50 * groups, 0};
    }

    Planes q4_planes(const Qwen4* e) {
        const int width = e->n_kv_ * e->head_dim_;
        if (q4_fp16_kv_active(e)) {
            const size_t bytes = size_t(width) * sizeof(uint16_t);
            return {bytes, 0, bytes, 0};
        }
        return planes(width);
    }

    uint32_t q4_archive_tag(const Qwen4* e) noexcept {
        return q4_fp16_kv_active(e) ? (q4_archive_version | 0x80u) : (q4_archive_version | uint32_t(layout));
    }

    void q4geometry(Qwen4* e) {
        original_q4geometry(e);
        if (q4_fp16_kv_enabled()) {
            if (q4_vmm || extensions_active()) fail("FP16 KV forbids Hachi/BFLA/VMM");
            if (q4compressed(e) && (e->head_dim_ != 256 || !q4_prep5in1_heads_ok(e->n_head_, e->n_kv_)))
                fail("FP16 KV requires 256-dim and 16:2 or 8:1 heads");
        }
    }

    void q4_hot_tail_init(Qwen4* e) {
        if (q4_fp16_kv_active(e)) return;
        if (!q4_hot_tail_enabled() || !saw()) return;
        cudaMalloc(&base, total_bytes);
    }

    void q4alloc(Qwen4* e) {
        if (!q4compressed(e)) return;
        const auto p = q4_planes(e);
        (void)p;
        q4_hot_tail_init(e);
    }

    void q4store(Qwen4* e, Qwen4::Block& b, int64_t pos, int n, bool projected) {
        if (!q4compressed(e)) return original_q4store(e, b, pos, n, projected);
        if (q4_fp16_kv_active(e)) {
            if (e->rows_of_ && e->n_rows_of_ == n && n > 1 && n <= herd::qsa_fp16::Fp16RowCaches::kMax && e->at_) {
                herd::qsa_fp16::store_fp16_rows_musa(e->k_, e->v_, kc, vc, kv_width, n, e->at_, e->st_);
                return;
            }
            herd::qsa_fp16::store_fp16_musa(e->k_, e->v_, kc_u16, vc_u16, kv_width, pos, n, at, e->st_);
            return;
        }
        store(q4cache(e, b, e->bound()), e->k_, e->v_, e->n_kv_ * e->head_dim_, pos, n, at, e->st_);
    }

    void q4apply(Qwen4* e, const Qwen4::Block& b, Cache c, int seq, int il, int row, int64_t pos, int n,
                 const long long* at, int room, const float* idx_pool, bool sparse, bool batch, bool q_rotated = false,
                 const uint16_t* hot_k = nullptr, const uint16_t* hot_v = nullptr, bool* out_ph128_done = nullptr) {
        if (out_ph128_done) *out_ph128_done = false;
        if (q4_fp16_kv_active(e)) {
            if (sparse) {
                herd::saw4::q4_qsa_score_musa(e->idx_q_, idx_pool, e->score_, max_blocks, max_blocks,
                                              e->idx_heads_, e->idx_dim_, b.idx_block, pos, n, at, e->st_);
                herd::saw4::q4_qsa_topk_musa(e->score_, max_blocks, e->qsa_sel_ids_, e->qsa_sel_cap_, e->qsa_sel_count_,
                                             top_k, b.idx_block, pos, n, at, e->st_);
                herd::qsa_fp16::attend_fp16_selected_musa(q, k16, v16, e->qsa_sel_ids_, e->qsa_sel_count_, e->qsa_sel_cap_,
                                                          out, heads, kv, n, e->attn_scale_, e->score_, e->score_floats_, e->st_,
                                                          try_ph ? e->qg_ : nullptr, try_ph ? e->q8_ : nullptr, try_ph ? &ph_done : nullptr);
                if (ph_done) { herd_imma_arm_pending_perhead128(e->att_, e->q8_, int(b.wo.n_in), n, e->st_); *out_ph128_done = true; }
                return;
            }
            if (!at && n >= kStageRows && e->awork_ != nullptr) {
                attend_batch(e->blas_, q, reinterpret_cast<const uint16_t*>(c.k), reinterpret_cast<const uint16_t*>(c.v),
                             pos, n, e->score_, e->score_floats_, e->awork_, out, dim, heads, kv, e->attn_scale_, e->st_);
                return;
            }
            herd::qsa_fp16::attend_fp16_dense_musa(q, k16, v16, out, heads, kv, pos, n, false, e->attn_scale_, e->st_,
                                                   e->score_, int(e->score_floats_ / heads), at, room,
                                                   try_ph ? e->qg_ : nullptr, try_ph ? e->q8_ : nullptr, try_ph ? &ph_done : nullptr);
            if (ph_done) { herd_imma_arm_pending_perhead128(e->att_, e->q8_, int(b.wo.n_in), n, e->st_); *out_ph128_done = true; }
            return;
        }
        if (sparse) {
            if (!q_rotated && saw()) herd::saw4::rotate_query_h128(q, int(hq), n, e->st_);
        }
    }

    size_t q4_row_floats(const Qwen4* e, int m, int keys) {
        if (saw() && e->n_head_ == e->n_kv_ * 8) return size_t(m) * size_t(e->n_head_) * herd::turbo3::saw_record_floats(keys);
        return 0;
    }

    void q4rows(Qwen4* e, Qwen4::Block& b, int il, int n) {
        if (q4_fp16_kv_active(e)) {
            if (!any_sparse && pair_only && at && n >= 2 && n <= 8 && dense_rows == n && !any_images && score_need <= score_floats) {
                herd::qsa_fp16::q4_prep_fp16_rows_host_musa(e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                                                            fkc, fvc, idx_kraw, idx_kn, idx_rows, b.idx_block, e->n_rot_,
                                                            e->theta_scale_, e->rms_eps_, n, at, e->st_, e->n_head_, e->n_kv_);
                herd::qsa_fp16::attend_fp16_seqs_musa(fseqs, dim, e->n_head_, e->n_kv_, scale, e->st_);
                q4project_out(e, b, n);
                return;
            }
            herd::qsa_fp16::store_fp16_rows_musa(e->k_, e->v_, fkc, fvc, kv, n, at, e->st_);
            if (fseqs.n) herd::qsa_fp16::attend_fp16_seqs_musa(fseqs, dim, e->n_head_, e->n_kv_, scale, e->st_);
            q4project_out(e, b, n);
            return;
        }
        herd::saw4::store_kv_rows(e->k_, e->v_, skc, svc, int(kv), n, at, e->st_);
        herd::saw4::rotate_query_h128(e->q_, int(hq), n, e->st_);
        herd::turbo3::attend_seqs_turbo3(seqs, dim, e->n_head_, e->n_kv_, scale, e->st_);
    }

    void q4attn(Qwen4* e, Qwen4::Block& b, int il, int64_t pos, int n) {
        const bool fp16_kv = q4_fp16_kv_active(e);
        if (!fp16_kv && saw() && qsa_5in1_single_on) {
            if (herd_imma_qsa_mixed_prep_rN) return;
        }
        if (fp16_kv && !axes && n >= 1 && n <= 8) {
            if (n == 1) herd::qsa_fp16::q4_prep_fp16_musa(e->qg_, e->kraw_, e->v_, qn, kn, e->q_, k16, v16, ik, ikn, rr, pl, ib, nr, ts, pos, first, eps, at, e->st_, nh, nk);
            else herd::qsa_fp16::q4_prep_fp16_window_musa(e->qg_, e->kraw_, e->v_, qn, kn, e->q_, k16, v16, ik, ikn, rr, pl, ib, nr, ts, pos, first, n, eps, at, e->st_, nh, nk);
            bool ph128_done = false;
            q4apply(e, b, c, e->bound(), il, 0, pos, n, at, room, b.idx_pool, sparse, false, false, nullptr, nullptr, &ph128_done);
            if (ph128_done) e->lin(b.wo, e->att_, e->ao_, n);
            else q4project_out(e, b, n);
            return;
        }
    }

    template<class Fn> void q4planes(const Qwen4* e, Fn&& fn) {
        const auto p = q4_planes(e);
        (void)p;
    }

    void q4save(Qwen4* e, int64_t first, int64_t n, uint8_t* dst) {
        const uint32_t tag = q4_archive_tag(e);
        (void)tag;
    }

    void q4load(Qwen4* e, const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
        const uint32_t expected_tag = q4_archive_tag(e);
        if (tag != expected_tag) fail("mismatch");
    }

    extern "C" bool herd_q4_drw2_prep_pair(void* engine_ptr, int il, int64_t pos_keep) noexcept {
        const bool fp16_kv = q4_fp16_kv_active(e);
        if (fp16_kv) {
            if (!c.k || !c.v) return false;
        } else {
            if (!c.k || !c.ks || !c.v || !c.vs) return false;
        }
        if (fp16_kv) {
            herd::qsa_fp16::q4_prep_fp16_window_musa(e->qg_, e->kraw_, e->v_, qn, kn, e->q_, k16, v16, ik, ikn, rr, pl, ib, nr, ts, pos_keep, first0, 2, eps, at, e->st_, nh, nk);
        } else {
            herd::saw4::q4_prep_5in1_window_musa(e->qg_, e->kraw_, e->v_, qn, kn, e->q_, c.k, c.ks, c.v, c.vs, ik, ikn, rr, pl, ib, nr, ts, pos_keep, first0, 2, eps, at, e->st_, nullptr, nullptr, nh, nk);
        }
        return true;
    }

    extern "C" void herd_q4_drw2_attend_row1(void* engine_ptr, int il, int64_t pos_next) {
        q4apply(e, b, c, e->bound(), il, 0, pos_next, 1, at, room, b.idx_pool, sparse, false, !q4_fp16_kv_active(e), nullptr, nullptr);
        q4project_out(e, b, 1);
    }
    """
)

# Heterogeneous Style B: inline tag, different helper names (`q4_musa_fp16_env`, `q4_layout_planes`),
# inline `else` guards instead of early-return in q4store/drw2.
COMPLIANT_SEAMS_STYLE_B = textwrap.dedent(
    """\
    #include "qsa_fp16_musa.hpp"

    static inline bool q4_musa_fp16_env() noexcept {
    #if defined(__MUSA_BUILD__)
        static const bool on = []() noexcept -> bool {
            const char* s = std::getenv("HERD_MUSA_QSA_FP16_KV");
            if (!s || s[0] == '\\0' || std::strcmp(s, "0") == 0) return false;
            if (std::strcmp(s, "1") == 0) return true;
            std::fprintf(stderr, "bad HERD_MUSA_QSA_FP16_KV=%s\\n", s);
            std::abort();
        }();
        return on;
    #else
        return false;
    #endif
    }

    void preflight() {
        if (q4_musa_fp16_env()) {
            if (!saw()) fail("FP16 requires saw4k4v");
            if (q4_vmm || providers[0] || providers[1]) fail("FP16 forbids Hachi/BFLA/VMM");
        }
    }

    Planes planes(int width) {
        const size_t groups = width / 128;
        if (saw()) return {64 * groups, 2 * groups, 64 * groups, 2 * groups};
        return {size_t(width), 8 * groups, 50 * groups, 0};
    }

    Planes q4_layout_planes(const Qwen4* e) {
        const int w = e->n_kv_ * e->head_dim_;
        if (q4_musa_fp16_env() && q4compressed(e)) return {size_t(w) * 2u, 0u, size_t(w) * 2u, 0u};
        return planes(w);
    }

    void q4geometry(Qwen4* e) {
        original_q4geometry(e);
        if (q4_musa_fp16_env() && q4compressed(e)) {
            if (e->head_dim_ != 256 || !q4_prep5in1_heads_ok(e->n_head_, e->n_kv_)) fail("bad fp16 geom");
        }
    }

    void q4_hot_tail_init(Qwen4* e) {
        if (!q4_hot_tail_enabled() || q4_musa_fp16_env()) return;
        cudaMalloc(&base, total_bytes);
    }

    void q4alloc(Qwen4* e) {
        const auto p = q4_layout_planes(e);
        (void)p;
    }

    void q4store(Qwen4* e, Qwen4::Block& b, int64_t pos, int n, bool projected) {
        if (q4_musa_fp16_env() && e->rows_of_) {
            herd::qsa_fp16::store_fp16_rows_musa(e->k_, e->v_, kc, vc, w, n, e->at_, e->st_);
            return;
        }
        if (q4_musa_fp16_env()) {
            herd::qsa_fp16::store_fp16_musa(e->k_, e->v_, k16, v16, w, pos, n, at, e->st_);
        } else {
            store(q4cache(e, b, e->bound()), e->k_, e->v_, w, pos, n, at, e->st_);
        }
    }

    void q4apply(Qwen4* e, const Qwen4::Block& b, Cache c, int seq, int il, int row, int64_t pos, int n,
                 const long long* at, int room, const float* idx_pool, bool sparse, bool batch, bool q_rotated = false,
                 const uint16_t* hot_k = nullptr, const uint16_t* hot_v = nullptr, bool* out_ph128_done = nullptr) {
        if (!q4_musa_fp16_env() && !q_rotated && !sparse && extensions_active()) {
            return;
        }
        if (q4_musa_fp16_env()) {
            if (sparse) {
                herd::saw4::q4_qsa_score_musa(a, b, c, d, f, g, h, i, j, k, l, m);
                herd::saw4::q4_qsa_topk_musa(a, b, c, d, f, g, h, i, j, k, l);
                herd::qsa_fp16::attend_fp16_selected_musa(q, k16, v16, ids, cnt, cap, out, heads, kv, n, sc, scr, sf, st, qg, q8, &done);
                if (done) herd_imma_arm_pending_perhead128(e->att_, e->q8_, w, n, st);
            } else if (!at && n >= kStageRows && e->awork_) {
                attend_batch(e->blas_, q, k16, v16, pos, n, e->score_, e->score_floats_, e->awork_, out, dim, heads, kv, sc, st);
            } else {
                herd::qsa_fp16::attend_fp16_dense_musa(q, k16, v16, out, heads, kv, pos, n, false, sc, st, scr, ss, at, room, qg, q8, &done);
                if (done) herd_imma_arm_pending_perhead128(e->att_, e->q8_, w, n, st);
            }
            return;
        }
        if (sparse && !q_rotated && saw()) herd::saw4::rotate_query_h128(q, hq, n, e->st_);
    }

    size_t q4_row_floats(const Qwen4* e, int m, int keys) {
        if (saw() && e->n_head_ == e->n_kv_ * 8) return size_t(m) * size_t(e->n_head_) * herd::turbo3::saw_record_floats(keys);
        return 0;
    }

    void q4rows(Qwen4* e, Qwen4::Block& b, int il, int n) {
        if (q4_musa_fp16_env()) {
            herd::qsa_fp16::q4_prep_fp16_rows_host_musa(a, b, c, d, f, g, h, i, j, k, l, m, n1, o, p, q1, r, s, t, u);
            herd::qsa_fp16::store_fp16_musa(a, b, c, d, f, g, h, i, j);
            herd::qsa_fp16::attend_fp16_seqs_musa(seqs, dim, nh, nk, sc, st);
            return;
        }
        herd::saw4::store_kv_rows(a, b, c, d, f, g, h, i);
        herd::turbo3::attend_seqs_turbo3(a, b, c, d, f, g);
    }

    void q4attn(Qwen4* e, Qwen4::Block& b, int il, int64_t pos, int n) {
        if (!q4_musa_fp16_env() && saw()) {
            if (herd_imma_qsa_mixed_prep_rN) return;
        }
        if (q4_musa_fp16_env()) {
            if (n == 1) herd::qsa_fp16::q4_prep_fp16_musa(a);
            else herd::qsa_fp16::q4_prep_fp16_window_musa(a);
            bool ph128_done = false;
            q4apply(e, b, c, seq, il, 0, pos, n, at, room, pool, sparse, false, false, nullptr, nullptr, &ph128_done);
            return;
        }
    }

    template<class Fn> void q4planes(const Qwen4* e, Fn&& fn) {
        const auto p = q4_layout_planes(e);
        (void)p;
    }

    void q4save(Qwen4* e, int64_t first, int64_t n, uint8_t* dst) {
        const uint32_t tag = q4_musa_fp16_env() ? (q4_archive_version | 0x80u) : (q4_archive_version | uint32_t(layout));
        (void)tag;
    }

    void q4load(Qwen4* e, const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
        const uint32_t expect = q4_musa_fp16_env() ? (q4_archive_version | 0x80u) : (q4_archive_version | uint32_t(layout));
        if (tag != expect) fail("mismatch");
    }

    extern "C" bool herd_q4_drw2_prep_pair(void* engine_ptr, int il, int64_t pos_keep) noexcept {
        if (q4_musa_fp16_env()) {
            if (!c.k || !c.v) return false;
            herd::qsa_fp16::q4_prep_fp16_window_musa(a);
            return true;
        }
        if (!c.k || !c.ks || !c.v || !c.vs) return false;
        herd::saw4::q4_prep_5in1_window_musa(a);
        return true;
    }

    extern "C" void herd_q4_drw2_attend_row1(void* engine_ptr, int il, int64_t pos_next) {
        q4apply(e, b, c, seq, il, 0, pos_next, 1, at, room, pool, sparse, false, false, nullptr, nullptr);
    }
    """
)


@dataclass(frozen=True)
class MutantSpec:
    name: str
    expected_rule: str
    mutate_seams: Optional[Callable[[str], str]] = None
    mutate_cmake: Optional[Callable[[str], str]] = None
    run_env_oracle: bool = False


SCALPEL_MUTANTS: Sequence[MutantSpec] = (
    MutantSpec(
        "M01_ENV_ATOI_SILENT",
        "C1_ENV_FAIL_CLOSED",
        mutate_seams=lambda s: s.replace(
            'if (v[0] == \'1\' && v[1] == \'\\0\') return true;\n        std::fprintf(stderr, "invalid HERD_MUSA_QSA_FP16_KV=\'%s\'\\n", v);\n        std::abort();',
            "return std::atoi(v) == 1;",
        ),
        run_env_oracle=True,
    ),
    MutantSpec(
        "M02_ENV_DEFAULT_ON",
        "C1_ENV_FAIL_CLOSED",
        mutate_seams=lambda s: s.replace(
            "if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;",
            "if (!v || !*v) return true;\n        if (v[0] == '0' && v[1] == '\\0') return false;",
        ),
        run_env_oracle=True,
    ),
    MutantSpec(
        "M03_ALLOW_HACHI_MUTEX",
        "C1_MUTEX_HACHI_BFLA",
        mutate_seams=lambda s: s.replace("if (q4_vmm || extensions_active())", "if (false)"),
    ),
    MutantSpec(
        "M04_ALLOW_NATIVE_OR_NON_SAW",
        "C1_MUTEX_LAYOUT",
        mutate_seams=lambda s: s.replace(
            'if (layout == KvLayout::native || layout != KvLayout::saw4k4v)\n            fail("HERD_MUSA_QSA_FP16_KV=1 requires HERD_TQ_KV=saw4k4v");',
            "// removed layout mutex",
        ),
    ),
    MutantSpec(
        "M05_FORGET_SKIP_HOT_TAIL",
        "C1_HOT_TAIL_SKIP",
        mutate_seams=lambda s: s.replace("if (q4_fp16_kv_active(e)) return;", "// forgot hot-tail bypass"),
    ),
    MutantSpec(
        "M06_POLLUTE_SHARED_PLANES",
        "C2_SHARED_PLANES_PURE",
        mutate_seams=lambda s: s.replace(
            "if (saw()) return {64 * groups, 2 * groups, 64 * groups, 2 * groups};",
            "if (q4_fp16_kv_enabled()) return {size_t(width) * 2, 0, size_t(width) * 2, 0};\n    if (saw()) return {64 * groups, 2 * groups, 64 * groups, 2 * groups};",
        ),
    ),
    MutantSpec(
        "M07_REUSE_SAW4_ARCHIVE_TAG",
        "C2_ARCHIVE_TAG_ISOLATED",
        mutate_seams=lambda s: s.replace(
            "return q4_fp16_kv_active(e) ? (q4_archive_version | 0x80u) : (q4_archive_version | uint32_t(layout));",
            "return q4_archive_version | uint32_t(layout);",
        ),
    ),
    MutantSpec(
        "M08_Q4STORE_MISSING_ROWS_FP16",
        "C2_Q4STORE_CLOSURE",
        mutate_seams=lambda s: s.replace(
            "herd::qsa_fp16::store_fp16_rows_musa(e->k_, e->v_, kc, vc, kv_width, n, e->at_, e->st_);",
            "herd::saw4::store_kv_rows(e->k_, e->v_, skc, svc, kv_width, n, e->at_, e->st_);",
        ),
    ),
    MutantSpec(
        "M09_Q4ATTN_LEAK_MIXED_PREP",
        "C2_Q4ATTN_MIXED_PREP_BLOCKED",
        mutate_seams=lambda s: s.replace(
            "if (!fp16_kv && saw() && qsa_5in1_single_on)",
            "if (saw() && qsa_5in1_single_on)",
        ),
    ),
    MutantSpec(
        "M10_Q4APPLY_SPARSE_ROTATE_LEAK",
        "C2_Q4APPLY_NO_ROTATE",
        mutate_seams=lambda s: s.replace(
            "if (q4_fp16_kv_active(e)) {\n        if (sparse) {",
            "if (q4_fp16_kv_active(e)) {\n        if (sparse) {\n            herd::saw4::rotate_query_h128(q, int(hq), n, e->st_);",
        ),
    ),
    MutantSpec(
        "M11_Q4APPLY_PREFILL_NO_AWORK_GUARD",
        "C2_Q4APPLY_AWORK_GUARD",
        mutate_seams=lambda s: s.replace(
            "if (!at && n >= kStageRows && e->awork_ != nullptr) {",
            "if (!at && n >= kStageRows) {",
        ),
    ),
    MutantSpec(
        "M12_Q4ROWS_FALLBACK_SAW4_LEAK",
        "C2_Q4ROWS_CLOSURE",
        mutate_seams=lambda s: s.replace(
            "herd::qsa_fp16::store_fp16_rows_musa(e->k_, e->v_, fkc, fvc, kv, n, at, e->st_);",
            "herd::saw4::store_kv_rows(e->k_, e->v_, skc, svc, kv, n, at, e->st_);",
        ),
    ),
    MutantSpec(
        "M13_DRW2_REQUIRE_KS_VS_NONNULL",
        "C2_DRW2_NULL_SCALES_ALLOWED",
        mutate_seams=lambda s: s.replace(
            "const bool fp16_kv = q4_fp16_kv_active(e);\n    if (fp16_kv) {\n        if (!c.k || !c.v) return false;\n    } else {\n        if (!c.k || !c.ks || !c.v || !c.vs) return false;\n    }",
            "if (!c.k || !c.ks || !c.v || !c.vs) return false;\n    const bool fp16_kv = q4_fp16_kv_active(e);",
        ),
    ),
    MutantSpec(
        "M14_CMAKE_MISSING_HIP_PROP",
        "C3_CMAKE_HIP_LANGUAGE",
        mutate_cmake=lambda c: c.replace(
            "src/attention_overhaul.hip src/saw4.hip src/qsa_fp16_musa.hip src/bfla_prefill.hip",
            "src/attention_overhaul.hip src/saw4.hip src/bfla_prefill.hip",
        ),
    ),
    MutantSpec(
        "M15_Q4PLANES_STALE_SHARED",
        "C2_Q4_PLANES_CONSISTENCY",
        mutate_seams=lambda s: s.replace(
            "template<class Fn> void q4planes(const Qwen4* e, Fn&& fn) {\n    const auto p = q4_planes(e);",
            "template<class Fn> void q4planes(const Qwen4* e, Fn&& fn) {\n    const auto p = planes(e->n_kv_ * e->head_dim_);",
        ),
    ),
    MutantSpec(
        "M16_DRW2_CALLS_SAW4_PREP",
        "C2_DRW2_CALLS_FP16_PREP",
        mutate_seams=lambda s: s.replace(
            "herd::qsa_fp16::q4_prep_fp16_window_musa(e->qg_, e->kraw_, e->v_, qn, kn, e->q_, k16, v16, ik, ikn, rr, pl, ib, nr, ts, pos_keep, first0, 2, eps, at, e->st_, nh, nk);",
            "herd::saw4::q4_prep_5in1_window_musa(e->qg_, e->kraw_, e->v_, qn, kn, e->q_, c.k, c.ks, c.v, c.vs, ik, ikn, rr, pl, ib, nr, ts, pos_keep, first0, 2, eps, at, e->st_, nullptr, nullptr, nh, nk);",
        ),
    ),
    MutantSpec(
        "M17_Q4_PLANES_WRONG_BYTES",
        "C2_Q4_PLANES_LAYOUT",
        mutate_seams=lambda s: s.replace(
            "const size_t bytes = size_t(width) * sizeof(uint16_t);",
            "const size_t bytes = size_t(width) * sizeof(uint8_t);",
        ),
    ),
)


# ---------------------------------------------------------------------------
# UnitTest Suite
# ---------------------------------------------------------------------------

class TestWaveX5BQsaFp16SeamsContract(unittest.TestCase):
    def test_c1_c2_c3_live_seams_and_cmake_audit(self) -> None:
        """Live repo seams_cuda.cpp, CMakeLists.txt, and global postwrap header must satisfy R1..R10."""
        seams_src = SEAMS_CUDA.read_text()
        cmake_src = TQ_CMAKE.read_text()
        postwrap_src = POSTWRAP_H.read_text() if POSTWRAP_H.exists() else None
        viols = audit_seams_and_cmake(seams_src, cmake_src, postwrap_src)
        if viols:
            msg = "\n".join(f"  - [{v.rule}] {v.detail}" for v in viols)
            self.fail(f"Wave X5-B seams/CMake contract failed with {len(viols)} violation(s):\n{msg}")

    def test_c1_live_env_parser_compiled_cpp20_matrix(self) -> None:
        """Compile & execute live extracted HERD_MUSA_QSA_FP16_KV parser across all 14 Algorithm G env values."""
        seams_src = SEAMS_CUDA.read_text()
        viols = run_live_env_parser_oracle(seams_src)
        if viols:
            msg = "\n".join(f"  - [{v.rule}] {v.detail}" for v in viols)
            self.fail(f"Live C++20 env parser oracle failed ({len(viols)} violation(s)):\n{msg}")

    def test_c2_live_q4_planes_compiled_cpp20_geometry(self) -> None:
        """Compile & execute live extracted planes() & q4_planes() to prove Qwen4 FP16=2*width and Qwen35 purity."""
        seams_src = SEAMS_CUDA.read_text()
        viols = run_live_q4_planes_oracle(seams_src)
        if viols:
            msg = "\n".join(f"  - [{v.rule}] {v.detail}" for v in viols)
            self.fail(f"Live C++20 q4_planes geometry oracle failed ({len(viols)} violation(s)):\n{msg}")

    def test_c1_combinatorial_mutex_oracle_table(self) -> None:
        """Verify constrained combinatorial truth table over (fp16_env x layout x extensions x geom)."""
        # Table of physically distinct Algorithm G witnesses covering multi-requirement interactions
        rows = [
            # (fp16, layout, hachi, bfla, vmm, q4c, dim, nh, nk) -> (verdict, active, hot_tail)
            (False, "saw4k4v", False, False, False, True, 256, 16, 2, ("ok", False, True)),
            (False, "saw4k4v", True, False, False, True, 256, 16, 2, ("ok", False, True)),
            (True, "saw4k4v", False, False, False, True, 256, 16, 2, ("ok", True, False)),
            (True, "saw4k4v", False, False, False, True, 256, 8, 1, ("ok", True, False)),
            (True, "native", False, False, False, True, 256, 16, 2, ("reject_layout", False, False)),
            (True, "turbo3v", False, False, False, True, 256, 16, 2, ("reject_layout", False, False)),
            (True, "turbo4k3v", False, False, False, True, 256, 16, 2, ("reject_layout", False, False)),
            (True, "turbo4v", False, False, False, True, 256, 16, 2, ("reject_layout", False, False)),
            (True, "q4kv", False, False, False, True, 256, 16, 2, ("reject_layout", False, False)),
            (True, "saw4k4v", True, False, False, True, 256, 16, 2, ("reject_extension", False, False)),
            (True, "saw4k4v", False, True, False, True, 256, 16, 2, ("reject_extension", False, False)),
            (True, "saw4k4v", False, False, True, True, 256, 16, 2, ("reject_extension", False, False)),
            (True, "saw4k4v", True, True, False, True, 256, 16, 2, ("reject_extension", False, False)),
            (True, "saw4k4v", False, False, False, True, 128, 16, 2, ("reject_geometry", False, False)),
            (True, "saw4k4v", False, False, False, True, 256, 32, 4, ("reject_geometry", False, False)),
            (True, "saw4k4v", False, False, False, False, 256, 16, 2, ("ok", False, False)),
        ]
        for fp16, lay, ha, bf, vmm, q4c, dim, nh, nk, expected in rows:
            got = contract_boot_verdict(fp16, lay, ha, bf, vmm, q4c, dim, nh, nk)
            self.assertEqual(
                got,
                expected,
                f"Mismatch for ({fp16}, {lay}, hachi={ha}, bfla={bf}, vmm={vmm}, q4c={q4c}, {dim}, {nh}:{nk})",
            )

    def test_c4_meta_qa_heterogeneous_compliant_fixtures_zero_false_positives(self) -> None:
        """Two distinct compliant implementation styles must produce 0 violations (both static & C++20 env)."""
        for label, src in (("STYLE_A", COMPLIANT_SEAMS_STYLE_A), ("STYLE_B", COMPLIANT_SEAMS_STYLE_B)):
            viols = audit_seams_and_cmake(src, COMPLIANT_CMAKE, postwrap_src="// clean")
            self.assertEqual(viols, [], f"{label} produced unexpected false positive(s): {viols}")
            env_viols = run_live_env_parser_oracle(src)
            self.assertEqual(env_viols, [], f"{label} C++20 env oracle false positive(s): {env_viols}")
            planes_viols = run_live_q4_planes_oracle(src)
            self.assertEqual(planes_viols, [], f"{label} C++20 planes oracle false positive(s): {planes_viols}")

    def test_c4_meta_qa_17_scalpel_mutants_killed(self) -> None:
        """All 17 single-fault scalpel mutants must be killed by their exact target rule ID."""
        self.assertGreaterEqual(len(SCALPEL_MUTANTS), 10)
        for m in SCALPEL_MUTANTS:
            seams = COMPLIANT_SEAMS_STYLE_A
            cmake = COMPLIANT_CMAKE
            if m.mutate_seams is not None:
                mutated = m.mutate_seams(seams)
                self.assertNotEqual(mutated, seams, f"Mutant {m.name} failed to modify seams fixture!")
                seams = mutated
            if m.mutate_cmake is not None:
                mutated = m.mutate_cmake(cmake)
                self.assertNotEqual(mutated, cmake, f"Mutant {m.name} failed to modify cmake fixture!")
                cmake = mutated

            viols = audit_seams_and_cmake(seams, cmake, postwrap_src="// clean")
            if m.run_env_oracle:
                viols.extend(run_live_env_parser_oracle(seams))
            if m.name == "M17_Q4_PLANES_WRONG_BYTES":
                viols.extend(run_live_q4_planes_oracle(seams))
            hit_rules = {v.rule for v in viols}
            self.assertIn(
                m.expected_rule,
                hit_rules,
                f"Mutant {m.name} SURVIVED (expected rule {m.expected_rule}, got {sorted(hit_rules)})",
            )

    def test_c3_upstream_remains_clean(self) -> None:
        """Wave X5-B must make zero edits inside third_party/upstream/."""
        res = subprocess.run(
            ["git", "-C", str(UPSTREAM_DIR), "status", "--porcelain"],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            self.assertEqual(res.stdout.strip(), "", f"third_party/upstream dirty:\n{res.stdout}")


if __name__ == "__main__":
    unittest.main()
