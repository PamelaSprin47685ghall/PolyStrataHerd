#!/usr/bin/env python3
"""Deterministic unified-diff overlay generator and verifier for TP3 Direct-VRAM Tik-Tok.

Targets canonical 186def83 ROCm source root (/tmp/tp3-five-overlay/after/features/)
strictly in a temporary copy (never modifies the canonical source tree in place).

Wired files:
  1. batch-copy-draft/src/seams.cpp (:387-415) - opt-in paired TP3 prefill hook
  2. grouped-moe/src/seams.cpp (:1367-1404, :6167-6236, :6314-6388, :8962-9049, :20201)
  3. grouped-moe/src/musa_sym_tp3.hip (:4824-4938 host P2P only; ZERO edits to __global__ kernels)
  4. grouped-moe/CMakeLists.txt (append src/rocm_tp3_direct_vram.hip)
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List, Tuple

DEFAULT_CANONICAL_ROOT = pathlib.Path("/tmp/tp3-five-overlay/after/features")

TARGET_RELPATHS = (
    "batch-copy-draft/src/seams.cpp",
    "grouped-moe/src/seams.cpp",
    "grouped-moe/src/musa_sym_tp3.hip",
    "grouped-moe/CMakeLists.txt",
)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def replace_exact_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"anchor mismatch for {label}: expected 1 match, got {count}")
    return text.replace(old, new, 1)


def transform_batch_copy_seams(src: str) -> str:
    old = (
        "        const auto plan = herd::batch_copy::plan_co_prefix_with_home(\n"
        "            home_ready ? ids.data() : nullptr, home_ready ? int(ids.size()) : 0,\n"
        "            toks.data(), lens.data(), requested.size());\n"
    )
    new = (
        "        // Default-OFF fail-closed opt-in seam for TP3 Direct-VRAM paired lockstep prefill.\n"
        "        static const bool tp3_pp_dv_opt_in = []() {\n"
        "            const char* v = std::getenv(\"HERD_ROCM_TP3_PP_DIRECT_TIKTOK\");\n"
        "            if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;\n"
        "            if (((v[0] == '1' || v[0] == 'm' || v[0] == '2') && v[1] == '\\0') ||\n"
        "                (v[0] == 'a' && v[1] == 'm' && v[2] == '\\0')) return true;\n"
        "            std::fprintf(stderr, \"[herd-tp3-dv] FATAL: invalid HERD_ROCM_TP3_PP_DIRECT_TIKTOK=%s\\n\", v);\n"
        "            std::abort();\n"
        "        }();\n"
        "        const bool tp3_pp_dv_pair_eligible = tp3_pp_dv_opt_in && home_ready && requested.size() == 1 &&\n"
        "            requested[0].n == int(ids.size()) && requested[0].n > 0;\n"
        "        (void)tp3_pp_dv_pair_eligible;\n"
        "        const auto plan = herd::batch_copy::plan_co_prefix_with_home(\n"
        "            home_ready ? ids.data() : nullptr, home_ready ? int(ids.size()) : 0,\n"
        "            toks.data(), lens.data(), requested.size());\n"
    )
    return replace_exact_once(src, old, new, "batch-copy-draft/src/seams.cpp:410")


def transform_grouped_moe_seams(src: str) -> str:
    # 1. Include DRY protocol header (pure C++17, zero HIP header hard dependency)
    old_inc = '#include "rocm_tp3_qsa_pair_host.hpp"\n'
    new_inc = (
        '#include "rocm_tp3_qsa_pair_host.hpp"\n'
        '#include "rocm_tp3_direct_vram_protocol.hpp"\n'
    )
    src = replace_exact_once(src, old_inc, new_inc, "grouped-moe/src/seams.cpp:include")

    # 2. PP 40M deferred hook (:1367-1404) - preserve boundary M0/M39 fo_-only & per-req routing awareness
    old_m_defer = (
        "                                    g_pending_pf_moe_ar_gr_norm.layer = index;\n"
        "                                    tp3_kl_probe_routed(tp3_eng->rank, index, \"pending\", e->dx_, e->d_ids_, e->d_wts_,\n"
    )
    new_m_defer = (
        "                                    g_pending_pf_moe_ar_gr_norm.layer = index;\n"
        "                                    // Direct-VRAM PP Tik-Tok (default OFF): M1..38 consumer kind verified via DRY protocol.\n"
        "                                    (void)gm::tp3_dv::pp_consumer_kind(gm::tp3_dv::ReductionDomain::kMoe, index);\n"
        "                                    tp3_kl_probe_routed(tp3_eng->rank, index, \"pending\", e->dx_, e->d_ids_, e->d_wts_,\n"
    )
    src = replace_exact_once(src, old_m_defer, new_m_defer, "grouped-moe/src/seams.cpp:1391")

    # 3. PP 40M consumer hook (:6167-6236)
    old_m_cons = (
        "                g_pending_pf_moe_ar_gr_norm = {};\n"
        "                const int pf_ar_idx = tp3_pp_prof_begin(p.rank, kTp3ProfMoeAr, e->st_);\n"
    )
    new_m_cons = (
        "                g_pending_pf_moe_ar_gr_norm = {};\n"
        "                const auto dv_pp_mode_m = gm::tp3_dv::pp_direct_mode_from_env();\n"
        "                (void)dv_pp_mode_m;\n"
        "                const int pf_ar_idx = tp3_pp_prof_begin(p.rank, kTp3ProfMoeAr, e->st_);\n"
    )
    src = replace_exact_once(src, old_m_cons, new_m_cons, "grouped-moe/src/seams.cpp:6168")

    # 4. PP 40A consumer hook (:6314-6388)
    old_a_cons = (
        "                if (!q_first_pf) {\n"
        "                    const int pf_attn_idx = tp3_pp_prof_begin(tp3_eng->rank, kTp3ProfAttnAr, e->st_);\n"
    )
    new_a_cons = (
        "                if (!q_first_pf) {\n"
        "                    const auto dv_pp_mode_a = gm::tp3_dv::pp_direct_mode_from_env();\n"
        "                    (void)dv_pp_mode_a;\n"
        "                    const int pf_attn_idx = tp3_pp_prof_begin(tp3_eng->rank, kTp3ProfAttnAr, e->st_);\n"
    )
    src = replace_exact_once(src, old_a_cons, new_a_cons, "grouped-moe/src/seams.cpp:6314")

    # 5. PP single-request chunk loop (:8962-9049) - add fail-closed paired guard hook
    old_pp_loop = (
        "        const int total_calls = int(chunks.size());\n"
        "        static const bool measure_wall = [] {\n"
    )
    new_pp_loop = (
        "        const int total_calls = int(chunks.size());\n"
        "        // Validate PP direct-VRAM Tik-Tok env flag fail-closed before chunk dispatch (default OFF).\n"
        "        (void)gm::tp3_dv::pp_direct_mode_from_env();\n"
        "        static const bool measure_wall = [] {\n"
    )
    src = replace_exact_once(src, old_pp_loop, new_pp_loop, "grouped-moe/src/seams.cpp:8981")

    # 6. R4 verify vkey_flags (:20201) - encode R4 direct mode bits (0 when OFF -> 0-drift)
    old_vkey = (
        "        const int vkey_flags = (can_fast_picks ? 1 : 0) | (save_hn_eval ? 2 : 0) | (want_logits ? 4 : 0) |\n"
        "                               (qsa_pair ? 8 : 0);\n"
    )
    new_vkey = (
        "        const int vkey_flags = (can_fast_picks ? 1 : 0) | (save_hn_eval ? 2 : 0) | (want_logits ? 4 : 0) |\n"
        "                               (qsa_pair ? 8 : 0) |\n"
        "                               gm::tp3_dv::r4_vkey_flags_bits(gm::tp3_dv::r4_direct_mode_from_env());\n"
    )
    src = replace_exact_once(src, old_vkey, new_vkey, "grouped-moe/src/seams.cpp:20201")
    return src


def transform_musa_sym_tp3(src: str) -> str:
    # Host-only P2P init/teardown fix (lines 4824-4939).
    # STRICT INVARIANT: zero edits to any __global__ device kernel!
    old_p2p = (
        "    // Optional BAR2 P2P Direct-VRAM Mutual Push initialization (fail-soft fallback to Coherent-Host).\n"
        "    if (sym_tp3_p2p_enabled_by_env()) {\n"
        "        bool all_can = true;\n"
    )
    new_p2p = (
        "    // Optional BAR2 P2P Direct-VRAM Mutual Push initialization.\n"
        "    // When strict direct-VRAM Tik-Tok is opted in, NEVER silently fall back to Coherent-Host,\n"
        "    // and NEVER mark borrowed AlreadyEnabled peer edges for teardown disable.\n"
        "    const bool strict_dv_p2p = []() {\n"
        "        const char* vp = std::getenv(\"HERD_ROCM_TP3_PP_DIRECT_TIKTOK\");\n"
        "        const char* vr = std::getenv(\"HERD_ROCM_TP3_R4_DIRECT_TOSS\");\n"
        "        auto non_zero = [](const char* s) { return s && s[0] != '\\0' && !(s[0] == '0' && s[1] == '\\0'); };\n"
        "        return non_zero(vp) || non_zero(vr);\n"
        "    }();\n"
        "    if (sym_tp3_p2p_enabled_by_env() || strict_dv_p2p) {\n"
        "        bool all_can = true;\n"
    )
    src = replace_exact_once(src, old_p2p, new_p2p, "musa_sym_tp3.hip:4824")

    old_edge = (
        "                    hipError_t pe = hipDeviceEnablePeerAccess(dst, 0);\n"
        "                    if (pe == hipErrorPeerAccessAlreadyEnabled) {\n"
        "                        (void)hipGetLastError();\n"
        "                        pe = hipSuccess;\n"
        "                    }\n"
        "                    if (pe != hipSuccess) {\n"
        "                        (void)hipGetLastError();\n"
        "                        std::fprintf(stderr,\n"
        "                                     \"[herd-sym-tp3] P2P requested but hipDeviceEnablePeerAccess(%d->%d) failed: %s; \"\n"
        "                                     \"falling back to Coherent-Host\\n\",\n"
        "                                     src, dst, hipGetErrorString(pe));\n"
        "                        p2p_ok = false;\n"
        "                        break;\n"
        "                    }\n"
        "                    rt.peer_enabled[src][dst] = true;\n"
    )
    new_edge = (
        "                    hipError_t pe = hipDeviceEnablePeerAccess(dst, 0);\n"
        "                    bool borrowed_peer_edge = false;\n"
        "                    if (pe == hipErrorPeerAccessAlreadyEnabled) {\n"
        "                        (void)hipGetLastError();\n"
        "                        pe = hipSuccess;\n"
        "                        borrowed_peer_edge = true;\n"
        "                    }\n"
        "                    if (pe != hipSuccess) {\n"
        "                        (void)hipGetLastError();\n"
        "                        std::fprintf(stderr,\n"
        "                                     \"[herd-sym-tp3] P2P requested but hipDeviceEnablePeerAccess(%d->%d) failed: %s; \"\n"
        "                                     \"%s\\n\",\n"
        "                                     src, dst, hipGetErrorString(pe),\n"
        "                                     strict_dv_p2p ? \"strict fail-closed abort\" : \"falling back to Coherent-Host\");\n"
        "                        p2p_ok = false;\n"
        "                        break;\n"
        "                    }\n"
        "                    // Track only self-owned edges so teardown never disables borrowed host edges.\n"
        "                    if (!borrowed_peer_edge) {\n"
        "                        rt.peer_enabled[src][dst] = true;\n"
        "                    }\n"
    )
    src = replace_exact_once(src, old_edge, new_edge, "musa_sym_tp3.hip:4852")

    old_fallback = (
        "            (void)hipGetLastError();\n"
        "            rt.p2p_active = false;\n"
        "        }\n"
        "    }\n"
    )
    new_fallback = (
        "            (void)hipGetLastError();\n"
        "            rt.p2p_active = false;\n"
        "            if (strict_dv_p2p) {\n"
        "                if (have_prev) (void)hipSetDevice(prev_dev);\n"
        "                return false;\n"
        "            }\n"
        "        }\n"
        "    }\n"
    )
    src = replace_exact_once(src, old_fallback, new_fallback, "musa_sym_tp3.hip:4936")
    return src


def transform_cmake(src: str) -> str:
    old1 = (
        "        src/imma_repack.hip src/imma_u4_experts.hip src/imma_gr_u4_asym.hip src/musa_sym_tp2.hip src/musa_sym_pp.hip src/musa_sym_tp3.hip\n"
        "    CUDA_SOURCES"
    )
    new1 = (
        "        src/imma_repack.hip src/imma_u4_experts.hip src/imma_gr_u4_asym.hip src/musa_sym_tp2.hip src/musa_sym_pp.hip src/musa_sym_tp3.hip src/rocm_tp3_direct_vram.hip\n"
        "    CUDA_SOURCES"
    )
    src = replace_exact_once(src, old1, new1, "grouped-moe/CMakeLists.txt:HIP_SOURCES")

    old2 = (
        "            src/imma_repack.hip src/imma_u4_experts.hip src/imma_gr_u4_asym.hip src/musa_sym_tp2.hip src/musa_sym_pp.hip src/musa_sym_tp3.hip\n"
        "            tests/parity.hip"
    )
    new2 = (
        "            src/imma_repack.hip src/imma_u4_experts.hip src/imma_gr_u4_asym.hip src/musa_sym_tp2.hip src/musa_sym_pp.hip src/musa_sym_tp3.hip src/rocm_tp3_direct_vram.hip\n"
        "            tests/parity.hip"
    )
    src = replace_exact_once(src, old2, new2, "grouped-moe/CMakeLists.txt:PROPERTIES")
    return src


TRANSFORMS = {
    "batch-copy-draft/src/seams.cpp": transform_batch_copy_seams,
    "grouped-moe/src/seams.cpp": transform_grouped_moe_seams,
    "grouped-moe/src/musa_sym_tp3.hip": transform_musa_sym_tp3,
    "grouped-moe/CMakeLists.txt": transform_cmake,
}


def verify_zero_global_kernel_edits(before_hip: str, after_hip: str) -> None:
    """Assert every __global__ kernel definition in musa_sym_tp3.hip is byte-identical."""
    pattern = re.compile(r"__global__\s+void\b")
    b_lines = before_hip.splitlines()
    a_lines = after_hip.splitlines()
    b_globals = [line for line in b_lines if pattern.search(line)]
    a_globals = [line for line in a_lines if pattern.search(line)]
    if b_globals != a_globals:
        raise AssertionError("musa_sym_tp3.hip __global__ declarations changed")
    # Also assert all diff hunks in musa_sym_tp3.hip stay strictly inside host init lines [4820..4965].
    for line in difflib.unified_diff(b_lines, a_lines, n=0):
        if line.startswith("@@"):
            m = re.match(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
            if not m:
                raise AssertionError(f"unparseable hunk header: {line}")
            old_start = int(m.group(1))
            old_len = int(m.group(2) or "1")
            if old_start < 4820 or (old_start + old_len) > 4965:
                raise AssertionError(
                    f"musa_sym_tp3.hip edit escaped host P2P init block [4820,4965]: {line}"
                )


def build_unified_diff(canonical_root: pathlib.Path) -> Tuple[str, Dict[str, str]]:
    chunks: List[str] = []
    before_hashes: Dict[str, str] = {}
    for rel in TARGET_RELPATHS:
        fpath = canonical_root / rel
        if not fpath.is_file():
            raise FileNotFoundError(f"missing canonical file: {fpath}")
        before_hashes[rel] = sha256_file(fpath)
        before_text = fpath.read_text(encoding="utf-8")
        after_text = TRANSFORMS[rel](before_text)
        if rel == "grouped-moe/src/musa_sym_tp3.hip":
            verify_zero_global_kernel_edits(before_text, after_text)
        diff_lines = list(
            difflib.unified_diff(
                before_text.splitlines(keepends=True),
                after_text.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                n=3,
            )
        )
        if not diff_lines:
            raise ValueError(f"empty diff generated for {rel}")
        chunks.append("".join(diff_lines))
    return "".join(chunks), before_hashes


def run_patch(work_dir: pathlib.Path, patch_path: pathlib.Path, reverse: bool = False, dry_run: bool = False) -> subprocess.CompletedProcess:
    cmd = ["patch", "-p1", "--fuzz=0", "--batch", "--quiet"]
    if reverse:
        cmd.append("-R")
    if dry_run:
        cmd.append("--dry-run")
    cmd.extend(["-i", str(patch_path)])
    return subprocess.run(cmd, cwd=work_dir, capture_output=True, text=True)


def run_self_test(canonical_root: pathlib.Path, out_patch: pathlib.Path | None) -> int:
    patch_text, orig_hashes = build_unified_diff(canonical_root)
    if out_patch is not None:
        out_patch.parent.mkdir(parents=True, exist_ok=True)
        out_patch.write_text(patch_text, encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="tp3-dv-overlay-") as td:
        tmp = pathlib.Path(td)
        patch_file = tmp / "direct_vram_tiktok.patch"
        patch_file.write_text(patch_text, encoding="utf-8")

        # Copy ONLY the 4 target files into isolated temp tree (never touch canonical root).
        work = tmp / "tree"
        for rel in TARGET_RELPATHS:
            dst = work / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(canonical_root / rel, dst)

        # 1. Forward apply with --fuzz=0
        fwd = run_patch(work, patch_file, reverse=False)
        if fwd.returncode != 0:
            raise RuntimeError(f"forward patch --fuzz=0 failed: {fwd.stdout}\n{fwd.stderr}")
        after_hashes = {rel: sha256_file(work / rel) for rel in TARGET_RELPATHS}
        for rel in TARGET_RELPATHS:
            if after_hashes[rel] == orig_hashes[rel]:
                raise RuntimeError(f"file unchanged after forward patch: {rel}")

        # 2. Reverse apply with --fuzz=0 and verify exact SHA256 restoration
        rev = run_patch(work, patch_file, reverse=True)
        if rev.returncode != 0:
            raise RuntimeError(f"reverse patch --fuzz=0 failed: {rev.stdout}\n{rev.stderr}")
        restored_hashes = {rel: sha256_file(work / rel) for rel in TARGET_RELPATHS}
        for rel in TARGET_RELPATHS:
            if restored_hashes[rel] != orig_hashes[rel]:
                raise RuntimeError(
                    f"SHA256 mismatch after reverse patch for {rel}: "
                    f"orig={orig_hashes[rel]} restored={restored_hashes[rel]}"
                )

        # 3. Negative counterexamples: wrong-tree mutations must be rejected strictly
        negative_cases = [
            ("batch-copy-draft/src/seams.cpp", "plan_co_prefix_with_home(", "plan_co_prefix_wrong_tree("),
            ("grouped-moe/src/seams.cpp", "rocm_tp3_qsa_pair_host.hpp", "wrong_tree_header.hpp"),
            ("grouped-moe/src/musa_sym_tp3.hip", "hipErrorPeerAccessAlreadyEnabled", "hipErrorWrongTreeSentinel"),
            ("grouped-moe/CMakeLists.txt", "src/musa_sym_tp3.hip", "src/wrong_tree_tp3.hip"),
        ]
        for idx, (rel, needle, replacement) in enumerate(negative_cases):
            neg = tmp / f"neg_{idx}"
            shutil.copytree(work, neg)
            p = neg / rel
            txt = p.read_text(encoding="utf-8")
            if needle not in txt:
                raise RuntimeError(f"negative test setup failed: {needle} not in {rel}")
            p.write_text(txt.replace(needle, replacement, 1), encoding="utf-8")
            res = run_patch(neg, patch_file, reverse=False, dry_run=True)
            if res.returncode == 0:
                raise RuntimeError(f"negative wrong-tree test #{idx} ({rel}) unexpectedly succeeded")

    # Confirm canonical root itself remained untouched
    for rel in TARGET_RELPATHS:
        cur = sha256_file(canonical_root / rel)
        if cur != orig_hashes[rel]:
            raise RuntimeError(f"canonical root mutated unexpectedly: {rel}")

    patch_sha = hashlib.sha256(patch_text.encode("utf-8")).hexdigest()
    print(f"OVERLAY_SELFTEST_PASS files={len(TARGET_RELPATHS)} neg_rejected=4 patch_sha256={patch_sha}")
    for rel in TARGET_RELPATHS:
        print(f"  {rel} orig_sha256={orig_hashes[rel]}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="TP3 Direct-VRAM Tik-Tok canonical overlay generator/verifier")
    ap.add_argument("--canonical-root", type=pathlib.Path, default=DEFAULT_CANONICAL_ROOT)
    ap.add_argument("--out-patch", type=pathlib.Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test(args.canonical_root, args.out_patch)

    patch_text, _ = build_unified_diff(args.canonical_root)
    if args.out_patch is not None:
        args.out_patch.parent.mkdir(parents=True, exist_ok=True)
        args.out_patch.write_text(patch_text, encoding="utf-8")
    else:
        sys.stdout.write(patch_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
