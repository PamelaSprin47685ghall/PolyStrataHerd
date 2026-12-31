#!/usr/bin/env python3
"""Static contract & archive integrity verifier for branchless HACHI fast_r32
and grouped-moe MUSA mp_21 cutover.

Verifies:
  R1. MUSA mp_21 discipline on surviving winning kernels:
      - hachi_decode_skinny_factor_r32 and hachi_decode_batched_factor_r32 in
        features/turboquant-kv/src/hachi_attention.hip: ZERO bare __shfl_*,
        ZERO __ballot*/__all_sync/__any_sync, ZERO atomics, static SMEM <= 28672 B,
        and branchless fast_r32 dispatch present.
      - fast_quant_compact_u8_0shfl_kernel in features/grouped-moe/src/imma_repack.hip:
        accepts d_ids_skip parameter + early-return guard with ZERO bare __shfl_*.
  R2. Zero stale production references to the 12 empirically regressed switches
      collapsed and archived into materials/stripped-perf-variants/.
  R3. materials/stripped-perf-variants/manifest.json integrity:
      every whole_files, inline_bundles, and retired_tests SHA256, byte count,
      and line count matches disk; summary totals and action_breakdown match;
      all 12 collapsed switches are recorded with valid archive_paths.
  R4. No forbidden external URLs and clean third_party/upstream git working tree.
  R5. Self-verifying adversarial mutant checks on the static analyzer.
"""

from __future__ import annotations
import sys as _s; _s.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]/"grouped-moe"/"tests")); from seams_loader import expand_local_includes

import hashlib
import json
import os
import re
import subprocess
import sys
import unittest
from collections import Counter
from typing import List, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))

HACHI_HIP = os.path.join(REPO_ROOT, "features", "turboquant-kv", "src", "hachi_attention.hip")
SEAMS_CPP = os.path.join(REPO_ROOT, "features", "turboquant-kv", "src", "seams_cuda.cpp")
IMMA_REPACK_HIP = os.path.join(REPO_ROOT, "features", "grouped-moe", "src", "imma_repack.hip")
MANIFEST_JSON = os.path.join(REPO_ROOT, "materials", "stripped-perf-variants", "manifest.json")
UPSTREAM_DIR = os.path.join(REPO_ROOT, "third_party", "upstream")

MP21_STATIC_SMEM_CAP = 28672

COLLAPSED_12_SWITCHES = [
    "HERD_HACHI_AGGRESSIVE",
    "HERD_HACHI_PREFILL_SEGMENT",
    "HERD_HACHI_PREFILL_TAIL",
    "HERD_QWEN4_VMM_PROD",
    "HERD_QSA_COMPRESS_IDX",
    "HERD_QSA_COMPRESS_KV",
    "HERD_QSA_COMPRESS_SEGMENT",
    "HERD_QSA_COMPRESS_TAIL",
    "HERD_QSA_IDX_NOPE_RANK",
    "HERD_QSA_IDX_RANK",
    "HERD_QSA_KV_RANK_K",
    "HERD_QSA_KV_RANK_V",
]

FORBIDDEN_MUSA_PATTERNS = [
    ("bare_shfl", re.compile(r"\b__shfl(?:_down|_up|_xor)?(?:_sync)?\s*\(")),
    ("ballot", re.compile(r"\b__ballot(?:_sync)?\s*\(")),
    ("vote_sync", re.compile(r"\b__(?:all|any)_sync\s*\(")),
    ("atomic", re.compile(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(")),
]

TYPE_SIZES = {
    "float": 4,
    "int": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "unsigned": 4,
    "unsigned int": 4,
    "short": 2,
    "int16_t": 2,
    "uint16_t": 2,
    "__half": 2,
    "half": 2,
    "char": 1,
    "int8_t": 1,
    "uint8_t": 1,
    "unsigned char": 1,
    "double": 8,
    "int64_t": 8,
    "uint64_t": 8,
}


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def strip_comments(src: str) -> str:
    out = []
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
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    i += 1
                    out.append(src[i])
                elif c == quote:
                    i += 1
                    break
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def preprocess_musa_active(src: str) -> str:
    lines = strip_comments(src).splitlines(keepends=True)
    out = []
    stack: List[Tuple[bool, bool, str]] = []

    def currently_active() -> bool:
        return all(a for a, _, _ in stack)

    for line in lines:
        s = line.strip()
        if s.startswith("#"):
            m_if = re.match(r"#\s*(ifdef|ifndef|if)\b(.*)", s)
            m_elif = re.match(r"#\s*elif\b(.*)", s)
            m_else = re.match(r"#\s*else\b", s)
            m_endif = re.match(r"#\s*endif\b", s)
            if m_if:
                kind, expr = m_if.group(1), m_if.group(2).strip()
                parent = currently_active()
                if kind == "ifdef":
                    if "__MUSA_BUILD__" in expr or "__MUSA_ARCH__" in expr:
                        val = True
                        tag = "musa"
                    elif "__HIP_PLATFORM_AMD__" in expr or "__CUDA_ARCH__" in expr:
                        val = False
                        tag = "other"
                    else:
                        val = True
                        tag = "unknown"
                elif kind == "ifndef":
                    if "__MUSA_BUILD__" in expr:
                        val = False
                        tag = "not_musa"
                    else:
                        val = True
                        tag = "unknown"
                else:
                    if re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr):
                        val = False
                        tag = "not_musa"
                    elif re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", expr):
                        val = True
                        tag = "musa"
                    elif re.search(r"defined\s*\(\s*__HIP_PLATFORM_AMD__\s*\)", expr) and "__MUSA_BUILD__" not in expr:
                        val = False
                        tag = "other"
                    else:
                        val = True
                        tag = "unknown"
                active = parent and val
                stack.append((active, val, tag))
                continue
            if m_elif and stack:
                expr = m_elif.group(1).strip()
                _, taken, tag = stack.pop()
                parent = currently_active()
                if taken:
                    val = False
                elif re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", expr):
                    val = True
                elif re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr):
                    val = False
                else:
                    val = True
                stack.append((parent and val, taken or val, tag))
                continue
            if m_else and stack:
                _, taken, tag = stack.pop()
                parent = currently_active()
                val = (not taken) if tag in ("musa", "not_musa", "other") else True
                stack.append((parent and val, True, tag))
                continue
            if m_endif and stack:
                stack.pop()
                continue
        if currently_active():
            out.append(line)
    return "".join(out)


def extract_global_kernels(src: str) -> List[Tuple[str, str]]:
    active = preprocess_musa_active(src)
    kernels: List[Tuple[str, str]] = []
    pat = re.compile(
        r"__global__\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?(?:static\s+)?void\s+([A-Za-z_]\w*)\s*\("
    )
    for m in pat.finditer(active):
        name = m.group(1)
        pos = m.end() - 1
        depth = 0
        while pos < len(active):
            if active[pos] == "(":
                depth += 1
            elif active[pos] == ")":
                depth -= 1
                if depth == 0:
                    pos += 1
                    break
            pos += 1
        while pos < len(active) and active[pos] not in "{;":
            pos += 1
        if pos >= len(active) or active[pos] != "{":
            continue
        start = pos
        bdepth = 0
        while pos < len(active):
            if active[pos] == "{":
                bdepth += 1
            elif active[pos] == "}":
                bdepth -= 1
                if bdepth == 0:
                    kernels.append((name, active[start : pos + 1]))
                    break
            pos += 1
    return kernels


def estimate_static_smem_bytes(body: str) -> int:
    consts = {"kRank32": 32, "kFastRoPE": 64, "tile": 32, "value_words": 8, "key_words": 8, "rope_words": 16}
    for cm in re.finditer(r"constexpr\s+int\s+(\w+)\s*=\s*(\d+)\s*;", body):
        consts[cm.group(1)] = int(cm.group(2))
    total = 0
    for sm in re.finditer(r"__shared__\s+([A-Za-z_][\w\s]*?)\s+[A-Za-z_]\w*\s*((?:\[[^\]]+\])+)\s*;", body):
        ty = " ".join(sm.group(1).split())
        if ty not in TYPE_SIZES:
            continue
        dims = re.findall(r"\[([^\]]+)\]", sm.group(2))
        elems = 1
        ok = True
        for d in dims:
            expr = d.strip()
            for k, v in consts.items():
                expr = re.sub(rf"\b{k}\b", str(v), expr)
            if not re.fullmatch(r"[\d\s+\-*/()]+", expr):
                ok = False
                break
            elems *= int(eval(expr, {"__builtins__": {}}, {}))
        if ok:
            total += elems * TYPE_SIZES[ty]
    return total


def scan_musa_forbidden_ops(src: str) -> List[str]:
    active = preprocess_musa_active(src)
    violations: List[str] = []
    for label, rx in FORBIDDEN_MUSA_PATTERNS:
        for m in rx.finditer(active):
            line_no = active[: m.start()].count("\n") + 1
            violations.append(f"{label} at active line {line_no}: {m.group(0)}")
    return violations


class CutoverContractTest(unittest.TestCase):
    def test_r1_fast_r32_kernels_musa_hygiene(self) -> None:
        hachi_src = expand_local_includes(HACHI_HIP)
        kernels = dict(extract_global_kernels(hachi_src))
        for kname in ("hachi_decode_skinny_factor_r32", "hachi_decode_batched_factor_r32"):
            self.assertIn(kname, kernels, f"Missing surviving winner kernel {kname}")
            body = kernels[kname]
            for label, rx in FORBIDDEN_MUSA_PATTERNS:
                self.assertIsNone(rx.search(body), f"{kname} contains forbidden MUSA op {label}")
            smem = estimate_static_smem_bytes(body)
            self.assertLessEqual(smem, MP21_STATIC_SMEM_CAP, f"{kname} static SMEM {smem}B > {MP21_STATIC_SMEM_CAP}B")
        self.assertIn("fast_r32", hachi_src, "Branchless fast_r32 dispatch must remain active in hachi_attention.hip")

    def test_r1_grouped_moe_mp21_skip_guard(self) -> None:
        src = expand_local_includes(IMMA_REPACK_HIP)
        m = re.search(r"fast_quant_compact_u8_0shfl_kernel\s*\(([^)]*)\)\s*\{", src, re.S)
        self.assertIsNotNone(m, "Missing fast_quant_compact_u8_0shfl_kernel in imma_repack.hip")
        self.assertIn("d_ids_skip", m.group(1), "fast_quant_compact_u8_0shfl_kernel must accept d_ids_skip")
        kernels = dict(extract_global_kernels(src))
        if "fast_quant_compact_u8_0shfl_kernel" in kernels:
            body = kernels["fast_quant_compact_u8_0shfl_kernel"]
            self.assertIn("d_ids_skip[r] < 0", body, "fast_quant_compact_u8_0shfl_kernel must guard d_ids_skip[r] < 0")
            for label, rx in FORBIDDEN_MUSA_PATTERNS:
                self.assertIsNone(rx.search(body), f"fast_quant_compact_u8_0shfl_kernel has forbidden {label}")

    def test_r2_zero_stale_collapsed_switches_in_production(self) -> None:
        prod_dirs = [
            os.path.join(REPO_ROOT, "features", "turboquant-kv", "include"),
            os.path.join(REPO_ROOT, "features", "turboquant-kv", "src"),
        ]
        for d in prod_dirs:
            for root, _, files in os.walk(d):
                for fn in files:
                    path = os.path.join(root, fn)
                    txt = expand_local_includes(path)
                    for var in COLLAPSED_12_SWITCHES:
                        self.assertNotIn(var, txt, f"Collapsed switch {var} still referenced in production file {path}")

    def test_r3_stripped_variants_manifest_integrity(self) -> None:
        self.assertTrue(os.path.isfile(MANIFEST_JSON), f"Missing {MANIFEST_JSON}")
        with open(MANIFEST_JSON, "r", encoding="utf-8") as fh:
            m = json.load(fh)
        items = m["whole_files"] + m["inline_bundles"] + m["retired_tests"]
        for x in items:
            p = os.path.join(REPO_ROOT, x["archive_path"])
            self.assertTrue(os.path.isfile(p), f"Missing archive file {x['archive_path']}")
            with open(p, "rb") as _fh:
                raw = _fh.read()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), x["sha256"], f"SHA256 mismatch: {x['archive_path']}")
            self.assertEqual(len(raw), x["bytes"], f"Bytes mismatch: {x['archive_path']}")
            self.assertEqual(len(raw.decode("utf-8").splitlines()), x["lines"], f"Lines mismatch: {x['archive_path']}")
        collapsed_map = {c["env_var"]: c for c in m["collapsed_switches"]}
        for var in COLLAPSED_12_SWITCHES:
            self.assertIn(var, collapsed_map, f"{var} missing from manifest collapsed_switches")
            for ap in collapsed_map[var]["archive_paths"]:
                self.assertTrue(os.path.isfile(os.path.join(REPO_ROOT, ap)), f"Missing archive_path {ap} for {var}")
        ab = Counter(x["action"] for x in m["collapsed_switches"]) + Counter(x["action"] for x in m["retained_switches"])
        self.assertEqual(dict(ab), m["summary"]["action_breakdown"])
        self.assertEqual(len(m["collapsed_switches"]), m["summary"]["collapsed_env_vars"])
        self.assertEqual(len(m["whole_files"]), m["summary"]["whole_files_archived"])
        self.assertEqual(len(m["retired_tests"]), m["summary"]["retired_tests_archived"])

    def test_r4_no_forbidden_urls_and_upstream_clean(self) -> None:
        for path in (HACHI_HIP, SEAMS_CPP, IMMA_REPACK_HIP, MANIFEST_JSON):
            self.assertNotIn("google.com", read_text(path), f"Forbidden URL in {path}")
        if os.path.exists(os.path.join(UPSTREAM_DIR, ".git")):
            res = subprocess.run(
                ["git", "-C", UPSTREAM_DIR, "status", "--porcelain"],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(res.stdout.strip(), "", f"third_party/upstream must remain clean:\n{res.stdout}")

    def test_r5_adversarial_mutants_caught(self) -> None:
        clean = "__global__ void ok_k() { __shared__ float sm[256]; sm[0] = 1.0f; }\n"
        self.assertEqual(scan_musa_forbidden_ops(clean), [])
        self.assertLessEqual(estimate_static_smem_bytes(extract_global_kernels(clean)[0][1]), MP21_STATIC_SMEM_CAP)
        mut_shfl = "__global__ void bad_shfl() { float x = __shfl_down_sync(0xffffffffu, 1.0f, 1); }\n"
        self.assertTrue(len(scan_musa_forbidden_ops(mut_shfl)) > 0)
        mut_atom = "__global__ void bad_atom(int* p) { atomicOr(p, 1); }\n"
        self.assertTrue(len(scan_musa_forbidden_ops(mut_atom)) > 0)
        mut_smem = "__global__ void bad_smem() { __shared__ float big[8192]; big[0] = 0.0f; }\n"
        self.assertGreater(estimate_static_smem_bytes(extract_global_kernels(mut_smem)[0][1]), MP21_STATIC_SMEM_CAP)


if __name__ == "__main__":
    unittest.main()
