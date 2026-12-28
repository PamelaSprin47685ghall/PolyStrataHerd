#!/usr/bin/env python3
"""Adversarial TDD & Constrained Combinatorial Testing (CCT) suite for Wave N5-A
(O-08: crush the 1-Cluster QSA prep / GR-combine kernels into <=64 VGPR 2-Cluster).

Target files audited (read-only by QA):
  - features/grouped-moe/src/imma_repack.hip
  - features/grouped-moe/src/imma_repack.hpp
  - features/grouped-moe/src/seams.cpp

Ordered requirements (N = 5, preserving precedence & invariants):
  R1: imma_qsa_mixed_prep_rN keeps its host entry + seams C ABI signatures bit-exact,
      eliminates the 5-role single-kernel runtime `n_blk` union (role split kernels
      OR an explicit NBLK template parameter), every QSA prep kernel is declared
      __launch_bounds__(256, 2), and no single __shared__ array exceeds 2540 B
      (ELF smem <= 3072 B is enforced by R4).
  R2: USE_HOT 63-row archive 0-ULP contract (Wave M10-R4B Bug #3 must never recur):
      when R==2 && ri==1 && (target_pos & 63)==63 && contiguous, archive row 62 is
      sourced from the same-kernel prev_hbits register (or an equivalent SMEM stash,
      NEVER a same-kernel global read-back of d.hot_k/d.hot_v), and row 63 is encoded
      directly from the hbits register.  Violating either half is killed by mutants.
  R3: imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel is declared
      __launch_bounds__(256, 2), severs the f0/f1 vs d0/d1 live overlap (SMEM
      s_sgv/s_gw precompute + memory sever), preserves the exact 16-warp RMSNorm
      reduction order (0-ULP), and stays free of __shfl_down_sync / "+r".
  R4: Remote ELF `.note` hard gate (--elf-json): every *qsa_prep* kernel and the
      GR combine r2 kernel must have priv==0, atom==0, smem<=3072, vgpr<=64.
    Both kernel families and all resource fields must be present.
      The auditor is self-tested against the wm10v 1-Cluster baseline
      (qsa_prep 75/67/90/88 VGPR, gr combine r2 73 VGPR) and must kill it.
  R5: third_party/upstream untouched.

Standalone run:
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v \
      features/grouped-moe/tests/musa_wave_n5a_o08_qsa_prep_vgpr64_test.py
With real remote ELF audit JSON:
  PYTHONDONTWRITEBYTECODE=1 python3 \
      features/grouped-moe/tests/musa_wave_n5a_o08_qsa_prep_vgpr64_test.py \
      --elf-json /path/to/elf_audit.json
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
IMMA_REPACK_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
IMMA_REPACK_HPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hpp"
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

MP21_SMEM_CLIFF = 3072
MP21_STATIC_SMEM_BUDGET = 2540
ELF_JSON_PATH: Optional[str] = os.environ.get("HERD_WAVE_N5A_ELF_JSON") or None


# =============================================================================
# 1. Length-preserving comment stripper & function/kernel extractors
#    (comment bodies become spaces, newlines preserved: len(clean) == len(src),
#     so indices into clean are valid indices into src -- see Slice 2A QA bug.)
# =============================================================================

def strip_cpp_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch in ('"', "'"):
            q = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                    continue
                if c == q:
                    break
            continue
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def find_matching(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i, n = open_idx, len(text)
    while i < n:
        ch = text[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                c = text[i]
                i += 1
                if c == "\\" and i < n:
                    i += 1
                    continue
                if c == q:
                    break
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise AssertionError(f"Unmatched {open_ch!r} at offset {open_idx}")


@dataclass
class FuncDef:
    name: str
    params: str
    body: str
    start: int
    end: int


def extract_func_def(clean_src: str, name: str) -> FuncDef:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean_src):
        lparen = m.end() - 1
        rparen = find_matching(clean_src, lparen, "(", ")")
        j = rparen + 1
        while j < len(clean_src) and clean_src[j] in " \t\r\n":
            j += 1
        while clean_src.startswith("noexcept", j) or clean_src.startswith("const", j):
            j += len("noexcept") if clean_src.startswith("noexcept", j) else len("const")
            while j < len(clean_src) and clean_src[j] in " \t\r\n":
                j += 1
        if j < len(clean_src) and clean_src[j] == "{":
            rbrace = find_matching(clean_src, j, "{", "}")
            return FuncDef(name=name, params=clean_src[lparen + 1:rparen],
                           body=clean_src[j + 1:rbrace], start=m.start(), end=rbrace + 1)
    raise AssertionError(f"Function definition not found: {name}")


def find_global_kernels(clean_src: str) -> List[Tuple[str, int, int, int]]:
    """Return (name, min_blocks, start, lbrace) for every __launch_bounds__ kernel."""
    out: List[Tuple[str, int, int, int]] = []
    pat = re.compile(
        r"__global__\s+void\s+__launch_bounds__\(\s*256\s*,\s*(\d+)\s*\)\s*([A-Za-z_]\w*)")
    for m in pat.finditer(clean_src):
        # Skip launch_bounds(...) -> kernel name -> parameter list -> body brace.
        lb_rparen = find_matching(clean_src, clean_src.find("(", m.start()), "(", ")")
        plparen = clean_src.find("(", lb_rparen)
        if plparen < 0:
            continue
        prparen = find_matching(clean_src, plparen, "(", ")")
        j = prparen + 1
        while j < len(clean_src) and clean_src[j] in " \t\r\n":
            j += 1
        while clean_src.startswith("noexcept", j) or clean_src.startswith("const", j):
            j += len("noexcept") if clean_src.startswith("noexcept", j) else len("const")
            while j < len(clean_src) and clean_src[j] in " \t\r\n":
                j += 1
        if j < len(clean_src) and clean_src[j] == "{":
            out.append((m.group(2), int(m.group(1)), m.start(), j))
    return out


def kernel_body(clean_src: str, name: str) -> str:
    for kname, _mb, _start, lbrace in find_global_kernels(clean_src):
        if kname == name:
            return clean_src[lbrace + 1:find_matching(clean_src, lbrace, "{", "}")]
    raise AssertionError(f"Kernel definition not found: {name}")


# =============================================================================
# 2. R2 simulator: USE_HOT 63-row archive (Algorithm G axes, table-driven)
#    Axes: R {1,2} x residue {0,62,63} x contiguity {contig,noncontig}
#          x finiteness {finite,bad}  -> 24 feasible rows, full product.
#    Oracle: every archived row must encode its TRUE hbits.
#    Fault knobs: mutant_prev (row62 read back stale global),
#                 mutant_direct (row63 read back stale global instead of register).
# =============================================================================

def _true_hbits(pos: int, bad: bool) -> int:
    if bad:
        return 0x7C00
    return ((pos * 2654435761) >> 16) & 0x7FFF | 0x4000


@dataclass
class ArchiveResult:
    triggered: bool
    mismatches: int
    encoded: Dict[int, int]


def simulate_hot_archive(R: int, target_pos: int, contiguous: bool, bad_current: bool,
                         mutant: Optional[str] = None) -> ArchiveResult:
    """Faithful model of the K-role (blk<2) USE_HOT archive in imma_qsa_mixed_prep_rN.

    Rows of this launch: R==1 -> [target_pos]; R==2 -> [p0, target_pos] with
    p0 = target_pos-1 (contiguous) or target_pos-100 (non-contiguous).
    Historical rows (< p0) are already globally visible (true); the stale lap
    value at any position p is true_hbits(p-128).  Rows written by THIS launch
    are not guaranteed visible to a same-kernel global read-back -- that is
    exactly Wave M10-R4B Bug #3 -- hence row62/row63 must come from registers.
    """
    if R == 1:
        rows = [target_pos]
        bads = [bad_current]
    else:
        p0 = target_pos - 1 if contiguous else target_pos - 100
        rows = [p0, target_pos]
        bads = [False, bad_current]
    true_h = {p: _true_hbits(p, b) for p, b in zip(rows, bads)}
    stale_h = {p: _true_hbits(p - 128, False) for p in rows}
    prev_hbits = 0
    encoded: Dict[int, int] = {}
    triggered = False
    for ri, (pos, bad) in enumerate(zip(rows, bads)):
        hbits = true_h[pos]
        triggered = (pos & 63) == 63
        if triggered:
            blk_start = pos - 63
            for i in range(63):
                rp = blk_start + i
                if rp in true_h and rp != pos:
                    oracle = true_h[rp]
                else:
                    oracle = _true_hbits(rp, False)
                if mutant == "prev" and R == 2 and ri == 1 and i == 62 and contiguous:
                    used = stale_h.get(rp, _true_hbits(rp - 128, False))
                elif R == 2 and ri == 1 and i == 62 and contiguous and rp == rows[0]:
                    used = prev_hbits
                elif rp in rows[:ri]:
                    # Same-launch earlier row read back through global: NOT visible.
                    used = stale_h.get(rp, _true_hbits(rp - 128, False))
                else:
                    used = oracle
                encoded[rp] = used
            encoded[pos] = stale_h.get(pos, _true_hbits(pos - 128, False)) if mutant == "direct" else hbits
        if R == 2 and ri == 0:
            prev_hbits = hbits
    mismatches = 0
    if triggered:
        blk_start = target_pos - 63
        for p in range(blk_start, target_pos):
            oracle = true_h.get(p, _true_hbits(p, False))
            if encoded.get(p) != oracle:
                mismatches += 1
        if encoded.get(target_pos) != true_h[target_pos]:
            mismatches += 1
    return ArchiveResult(triggered=triggered, mismatches=mismatches, encoded=encoded)


# =============================================================================
# 3. R4 ELF auditor
# =============================================================================

def _elf_num(kernel: dict, keys: Tuple[str, ...]) -> int:
    values = set()
    for key in keys:
        if key not in kernel:
            continue
        value = kernel[key]
        if isinstance(value, str) and value.isdecimal():
            value = int(value)
        if type(value) is not int or value < 0:
            raise ValueError(f"invalid {key}={value!r}")
        values.add(value)
    if not values:
        raise ValueError(f"missing {' / '.join(keys)}")
    if len(values) != 1:
        raise ValueError(f"conflicting {' / '.join(keys)}")
    return values.pop()


def audit_wave_n5a_elf(elf_data: dict) -> List[str]:
    decode = elf_data.get("decode") if isinstance(elf_data, dict) else None
    kernels = decode.get("kernels") if isinstance(decode, dict) else None
    if not isinstance(kernels, list) or not kernels:
        return ["ELF_SCHEMA: expected a nonempty `decode.kernels` list"]

    resources = (
        (("priv", "private_memory_size"), 0, "GLOBAL_LMEM_VIOLATION"),
        (("atom", "global_atomic_count", "atomics"), 0, "HOT_ATOMIC"),
        (("smem", "shared_memory_size", "shared_mem"), MP21_SMEM_CLIFF, "SMEM_CLIFF"),
        (("vgpr", "temp_reg_count", "vgprs"), 64, "VGPR_2CLUSTER"),
    )
    errs: List[str] = []
    qsa_seen = gr_seen = False
    for k in kernels:
        name = k.get("name") if isinstance(k, dict) else None
        if not isinstance(name, str) or not name.strip():
            errs.append("ELF_SCHEMA: decode kernel is missing its name")
            continue
        low = name.lower()
        is_qsa_prep = "qsa" in low and "prep" in low
        is_gr_r2 = "imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel" in name
        if not (is_qsa_prep or is_gr_r2):
            continue
        qsa_seen |= is_qsa_prep
        gr_seen |= is_gr_r2
        for keys, upper, violation in resources:
            try:
                value = _elf_num(k, keys)
            except ValueError as exc:
                errs.append(f"ELF_SCHEMA: {name}: {exc}")
                continue
            if value > upper:
                errs.append(f"{violation}: {name} {keys[0]}={value} > {upper}")

    if not qsa_seen:
        errs.append("ELF_COVERAGE: no QSA prep kernel")
    if not gr_seen:
        errs.append("ELF_COVERAGE: no GR combine r2 kernel")
    return errs


# =============================================================================
# 4. Adversarial TDD suite
# =============================================================================

class WaveN5aO08QsaPrepVgpr64Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hip_raw = IMMA_REPACK_HIP.read_text(encoding="utf-8")
        cls.hpp_raw = IMMA_REPACK_HPP.read_text(encoding="utf-8")
        cls.seams_raw = SEAMS_CPP.read_text(encoding="utf-8")
        cls.hip = strip_cpp_comments(cls.hip_raw)
        cls.hpp = strip_cpp_comments(cls.hpp_raw)
        cls.seams = strip_cpp_comments(cls.seams_raw)
        # Length-preservation invariant (regression for the Slice 2A parser bug).
        assert len(cls.hip) == len(cls.hip_raw)
        assert len(cls.seams) == len(cls.seams_raw)

    # ------------------------------------------------------------------ R1
    def test_r1_host_and_cabi_signatures_unchanged(self) -> None:
        """Host entry imma_qsa_mixed_prep_rN(ImmaQsaMixedPrepDesc&, void*) and the
        seams C ABI herd_imma_qsa_mixed_prep_rN(...) noexcept keep exact signatures."""
        self.assertRegex(
            self.hpp,
            r"bool\s+imma_qsa_mixed_prep_rN\s*\(\s*const\s+ImmaQsaMixedPrepDesc\s*&\s*\w+\s*,\s*void\s*\*\s*\w+\s*\)\s*;",
            "imma_repack.hpp host entry signature drifted!")
        fn = extract_func_def(self.seams, "herd_imma_qsa_mixed_prep_rN")
        for tok in ("wq_p", "wk_p", "wv_p", "widx_p", "wq_scale", "wk_scale", "wv_scale",
                    "widx_scale", "const float* x", "float* qg_out", "float* q_out",
                    "q_norm", "k_norm", "k_codes", "k_scales", "v_codes", "v_scales",
                    "idx_k_norm", "idx_raw_ring", "idx_pool", "idx_block", "n_rot",
                    "theta_scale", "turn0", "rows", "eps", "hot_k", "hot_v", "stream"):
            self.assertIn(tok, fn.params, f"herd_imma_qsa_mixed_prep_rN param `{tok}` missing/drifted!")
        self.assertIn("HERD_MUSA_QSA_FUSE_MIXED4_PREP", fn.body,
                      "opt-in env HERD_MUSA_QSA_FUSE_MIXED4_PREP gate must be preserved!")
        host = extract_func_def(self.hip, "imma_qsa_mixed_prep_rN")
        self.assertIn("ImmaQsaMixedPrepDesc", host.params)
        self.assertIn("void*", host.params)

    def test_r1_role_split_or_nblk_template_and_launch_bounds_2(self) -> None:
        """The 5-role union must be broken: either >=2 dedicated QSA prep kernels or
        an explicit NBLK template parameter; no runtime `int n_blk =` accumulator
        union may remain; every QSA prep kernel is __launch_bounds__(256, 2)."""
        kernels = [(n, mb) for (n, mb, _s, _b) in find_global_kernels(self.hip)
                   if "qsa" in n.lower() and "prep" in n.lower()]
        self.assertTrue(kernels, "No QSA prep kernel (__global__ + __launch_bounds__) found!")
        has_nblk = re.search(r"template\s*<[^>\n]*\bNBLK\b", self.hip) is not None
        self.assertTrue(
            len(kernels) >= 2 or has_nblk,
            f"5-role union not split: found {len(kernels)} QSA prep kernel(s) {kernels} "
            f"and no NBLK template parameter -- runtime n_blk role union still inflates VGPR!")
        for name, mb in kernels:
            self.assertGreaterEqual(
                mb, 2,
                f"{name} must be at least __launch_bounds__(256, 2) (2-Cluster target), got (256, {mb})!")
            body = kernel_body(self.hip, name)
            self.assertIsNone(
                re.search(r"\bint\s+n_blk\s*=", body),
                f"{name} still declares runtime `int n_blk =`: role union live-range not eliminated!")
            # No single __shared__ array may exceed the 2540 B static budget.
            for m in re.finditer(
                    r"__shared__\s+(uint32_t|float|int32_t|uint64_t|long long|uint16_t|uint8_t)\s+"
                    r"(\w+)\s*\[\s*(\d+)\s*\]", body):
                esz = {"uint64_t": 8, "long long": 8, "uint16_t": 2, "uint8_t": 1}.get(m.group(1), 4)
                nbytes = esz * int(m.group(3))
                self.assertLessEqual(
                    nbytes, MP21_STATIC_SMEM_BUDGET,
                    f"{name}: __shared__ {m.group(2)}[{m.group(3)}] = {nbytes} B > 2540 B budget!")

    def test_projection_reads_only_its_weight_blocks(self) -> None:
        """Run the actual CTA selection and GEMV schedule with checked weight reads.

        Only lane 0 is needed: the selection depends on the CTA, not the lane.
        Quantization and device reductions are outside the host witness.
        """
        fn = extract_func_def(self.hip, "imma_qsa_mixed_prep_rN_kernel")
        start = fn.body.index("const int blk")
        quant = fn.body.index("uint32_t q0_hi", start)
        quant_loop = fn.body.index("{", quant)
        quant_end = find_matching(fn.body, quant_loop, "{", "}") + 1
        end = fn.body.index("auto ballot_bad_128", quant_end)
        schedule = fn.body[start:quant] + fn.body[quant_end:end]
        constants = "\n".join(re.findall(r"^constexpr int kQsaPrep(?:Kq|Rest)Ctas\s*=\s*\d+;", self.hip, re.M))
        probe = r'''
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>

struct { int x; } blockIdx, threadIdx;
struct alignas(16) uint4 {};
struct alignas(16) Weights {
    int id, blocks;
    float scales[8192]{};
    uint32_t sums[8192]{};
};
struct QsaMatSlim {
    const void* base;
    uint32_t scales_off, wsums_off;
    float out_scale;
    uint32_t is_u4;
};
struct Args {
    QsaMatSlim wq, wk, wv, widx;
    uint32_t cfg;
    float* qg_out;
};
static void __syncthreads() {}
static int shuffles;
static uint32_t __shfl_xor_sync(uint32_t, uint32_t, int) { ++shuffles; return 0; }
static float qsa_finish_c64_val(bool, uint32_t, uint32_t, uint32_t, float, float) { return 0; }
template<int R>
void qsa_c64_accum_one_pass(bool u4, const uint4* raw, int tile, int pass,
                           uint32_t*, int, int, uint32_t&, uint32_t&) {
    const auto& weights = *reinterpret_cast<const Weights*>(raw);
    if (tile < 0 || tile >= weights.blocks) {
        std::cerr << "CTA " << blockIdx.x << ": matrix " << weights.id
                  << " requested tile " << tile << " outside [0," << weights.blocks << ")\n";
        std::exit(1);
    }
    std::cout << ' ' << weights.id << ':' << int(u4) << ':' << pass << ':' << tile;
}
''' + constants + r'''
template<int R, int ROLE, int NBLK>
void projection(Args d) {
    struct { uint32_t sx[512]{}; float f256[2][256]{}; } sm;
    uint32_t q0_hi = 0, q1_hi = 0, s_xsu[2]{};
    float s_xsc[2]{};
''' + schedule + r'''
}
template<int R>
void run() {
    static const Weights wq{0, 128}, wk{1, 8}, wv{2, 8}, widx{3, 2};
    static float gate[2 * 8192];
    for (uint32_t u4 = 0; u4 <= 1; ++u4) {
        auto mat = [&](const Weights& w) -> QsaMatSlim {
            return {&w, offsetof(Weights, scales), offsetof(Weights, sums), 1.0f, u4};
        };
        for (uint32_t idx = 0; idx <= 1; ++idx) {
            Args d{mat(wq), mat(wk), mat(wv), mat(widx), idx, gate};
            for (int role = 1; role >= 0; --role) {
                for (int b = role == 0 ? 17 : 67 + int(idx); b >= 0; --b) {
                    blockIdx.x = b;
                    shuffles = 0;
                    std::cout << R << ' ' << u4 << ' ' << idx << ' ' << role << ' ' << b;
                    if (role == 0) projection<R, 0, 4>(d);
                    else projection<R, 1, 2>(d);
                    std::cout << ' ' << shuffles << '\n';
                }
            }
        }
    }
}
int main() { run<1>(); run<2>(); }
'''
        with tempfile.TemporaryDirectory() as work:
            exe = pathlib.Path(work) / "qsa-projection"
            build = subprocess.run(["c++", "-std=c++17", "-x", "c++", "-", "-o", str(exe)],
                                   input=probe, capture_output=True, text=True, timeout=20)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([exe], capture_output=True, text=True, timeout=5)
        self.assertEqual(run.returncode, 0, run.stderr)

        # Independent oracle: each 8-tile Q head alternates four Q tiles with four gate tiles.
        kq = [(1, range(0, 4)), (1, range(4, 8))] + [(0, range(b, b + 4)) for b in range(0, 128, 8)]
        rest = [(0, (b,)) for b in range(128) if b % 8 >= 4]
        rest += [(2, range(b, b + 2)) for b in range(0, 8, 2)]
        expected = []
        for rows in (1, 2):
            for u4 in (0, 1):
                for idx in (0, 1):
                    for role, cases in ((1, rest + ([(3, (0, 1))] if idx else [])), (0, kq)):
                        for b in reversed(range(len(cases))):
                            matrix, tiles = cases[b]
                            reads = [f"{matrix}:{u4}:{p}:{tile}" for p in (0, 1) for tile in tiles]
                            expected.append(" ".join([str(rows), str(u4), str(idx), str(role), str(b),
                                                      *reads, str(2 * rows * len(tiles))]))
        self.assertEqual(run.stdout.splitlines(), expected)

    # ------------------------------------------------------------------ R2
    def test_r2_cct_24row_archive_oracle_and_mutant_kills(self) -> None:
        """Algorithm G / CCT full product R{1,2} x residue{0,62,63} x contig{2} x finite{2}:
        faithful model has 0 mismatches everywhere; mutants prev/direct are killed
        loudly on every triggering row."""
        rows = []
        for R in (1, 2):
            for residue in (0, 62, 63):
                for contig in (True, False):
                    for bad in (False, True):
                        target = 6400 - residue + residue  # base aligned then offset below
                        target = 6400 + residue if residue else 6400
                        # target&63 == residue for residue in {0,62,63} (6400 % 64 == 0)
                        assert target & 63 == residue
                        rows.append((R, target, contig, bad))
        self.assertEqual(len(rows), 24)
        for (R, target, contig, bad) in rows:
            with self.subTest(R=R, residue=target & 63, contig=contig, bad=bad):
                faithful = simulate_hot_archive(R, target, contig, bad, mutant=None)
                self.assertEqual(faithful.mismatches, 0,
                                 f"faithful archive corrupted rows (R={R},pos={target},contig={contig},bad={bad})")
                self.assertEqual(faithful.triggered, (target & 63) == 63)
                if (target & 63) != 63:
                    continue
                m_prev = simulate_hot_archive(R, target, contig, bad, mutant="prev")
                m_direct = simulate_hot_archive(R, target, contig, bad, mutant="direct")
                self.assertGreaterEqual(m_direct.mismatches, 1,
                                        "mutant_direct (row63 read-back instead of hbits register) survived!")
                if R == 2 and contig:
                    self.assertGreaterEqual(m_prev.mismatches, 1,
                                            "mutant_prev (row62 global read-back, no prev_hbits) survived!")
                else:
                    self.assertEqual(m_prev.mismatches, 0,
                                     "mutant_prev must be inert off the R==2/contiguous corner")

    def test_r2_source_prev_hbits_and_direct_hbits_contract(self) -> None:
        """Source must keep BOTH halves of Bug #3 fix in K and V roles:
        (a) row62 ternary on (R==2 && ri==1 && i==62 && p0==target_pos-1) -> prev_hbits
            (or an equivalent SMEM stash), (b) row63 encoded from hbits register."""
        self.assertGreaterEqual(len(re.findall(r"\bprev_hbits\b", self.hip)), 6,
                                "prev_hbits register stash disappeared (Bug #3 regression)!")
        cond = re.findall(
            r"\(\s*R\s*==\s*2\s*&&\s*ri\s*==\s*1\s*&&\s*i\s*==\s*62\s*&&\s*"
            r"(?:p0\s*==\s*target_pos\s*-\s*1|[\w\s&|()!.*-]*target_pos\s*-\s*1)", self.hip)
        smem_stash = re.search(r"(__shared__|sm\.saw|smem_u)[^\n;]*prev_hbits", self.hip) is not None
        self.assertTrue(len(cond) >= 2 or smem_stash,
                        "row62 must source prev_hbits (K and V roles) or an SMEM stash!")
        legacy_row63 = (
            len(re.findall(r"\bhy63\b", self.hip)) >= 2
            and len(re.findall(r"__ushort_as_half\s*\(\s*hbits\s*\)", self.hip)) >= 2
        )
        unified_row63 = (
            len(re.findall(r"\(\s*i\s*==\s*63\s*\)\s*\?\s*hbits\b", self.hip)) >= 2
            and len(re.findall(r"__ushort_as_half\s*\(\s*bits\s*\)", self.hip)) >= 2
        )
        self.assertTrue(
            legacy_row63 or unified_row63,
            "row63 must encode directly from the hbits register in both K and V roles, not a global read-back!",
        )
        self.assertGreaterEqual(
            len(re.findall(r"if\s*\(\s*ri\s*==\s*0\s*\)\s*prev_hbits\s*=\s*hbits", self.hip)), 2,
            "prev_hbits must be latched on ri==0 in both K and V roles!")

    # ------------------------------------------------------------------ R3
    def test_r3_gr_combine_r2_launch_bounds_sever_and_0ulp_order(self) -> None:
        """imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel:
        __launch_bounds__(256, 2); s_sgv/s_gw SMEM sever present; exact 16-warp
        RMSNorm sum order preserved; no __shfl_down_sync / "+r" in the kernel."""
        kernels = {n: mb for (n, mb, _s, _b) in find_global_kernels(self.hip)}
        name = "imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel"
        self.assertIn(name, kernels, f"{name} not found as a __launch_bounds__ kernel!")
        self.assertEqual(kernels[name], 2,
                         f"{name} must be __launch_bounds__(256, 2) (2-Cluster), got (256, {kernels[name]})!")
        body = kernel_body(self.hip, name)
        self.assertIn("s_sgv", body, "sgv must be precomputed into SMEM (sever expf from f0/f1 live range)!")
        self.assertIn("s_gw", body, "gw must be precomputed into SMEM (sever expf from f0/f1 live range)!")
        self.assertRegex(body, r"asm\s+volatile\s*\(\s*\"\"\s*:::\s*\"memory\"\s*\)",
                         "memory sever barrier after expert accumulation missing!")
        # 0-ULP: exact sequential 16-entry warp-sum order and the canonical scale expr.
        self.assertRegex(body, r"for\s*\(\s*int\s+i\s*=\s*1\s*;\s*i\s*<\s*16\s*;\s*\+\+i\s*\)\s*ss_tot\s*\+=",
                         "16-warp RMSNorm sequential sum order drifted (0-ULP broken)!")
        self.assertRegex(body, r"rsqrtf\s*\(\s*ss_tot\s*\*\s*\(\s*1\.0f\s*/\s*2048\.0f\s*\)\s*\+\s*(?:post\.)?eps\s*\)",
                         "RMSNorm scale expression drifted!")
        self.assertEqual(body.count("1.0f / (1.0f + expf(-sg["), 1,
                         "sgv precompute must compute expf exactly once per row in SMEM phase!")
        self.assertNotIn("__shfl_down_sync", body, "forbidden __shfl_down_sync (+512 B hidden SMEM)!")
        self.assertIsNone(re.search(r'"\+r"', body), "forbidden lowercase '\"+r\"' inline-asm constraint!")

    # ------------------------------------------------------------------ R4
    def test_r4_elf_auditor_kills_wm10v_baseline_and_mutants(self) -> None:
        good = {"decode": {"kernels": [
            {"name": "imma_qsa_mixed_prep_k_kernel<1, true>", "vgpr": 62, "smem": 2096, "priv": 0, "atom": 0},
            {"name": "imma_qsa_mixed_prep_q_kernel<2, false>", "vgpr": 64, "smem": 2540, "priv": 0, "atom": 0},
            {"name": "imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel<true>",
             "vgpr": 64, "smem": 2716, "priv": 0, "atom": 0},
        ]}}
        self.assertEqual(audit_wave_n5a_elf(good), [])

        baseline = {"decode": {"kernels": [
            {"name": "imma_qsa_mixed_prep_rN_kernel<1, true>", "vgpr": 75, "smem": 2820, "priv": 0, "atom": 0},
            {"name": "imma_qsa_mixed_prep_rN_kernel<1, false>", "vgpr": 67, "smem": 2820, "priv": 0, "atom": 0},
            {"name": "imma_qsa_mixed_prep_rN_kernel<2, true>", "vgpr": 90, "smem": 2820, "priv": 0, "atom": 0},
            {"name": "imma_qsa_mixed_prep_rN_kernel<2, false>", "vgpr": 88, "smem": 2820, "priv": 0, "atom": 0},
            {"name": "imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel<false>",
             "vgpr": 73, "smem": 2716, "priv": 0, "atom": 0},
        ]}}
        errs = audit_wave_n5a_elf(baseline)
        self.assertEqual(len([e for e in errs if "VGPR_2CLUSTER" in e]), 5,
                         f"wm10v 1-Cluster baseline must be killed on all 5 kernels, got: {errs}")

        for mut, needle in (
            ({"priv": 24}, "GLOBAL_LMEM_VIOLATION"),
            ({"smem": 3328}, "SMEM_CLIFF"),
            ({"atom": 1}, "HOT_ATOMIC"),
            ({"vgpr": 65}, "VGPR_2CLUSTER"),
        ):
            bad = json.loads(json.dumps(good))
            bad["decode"]["kernels"][0].update(mut)
            self.assertTrue(any(needle in e for e in audit_wave_n5a_elf(bad)),
                            f"mutant {mut} must trigger {needle}!")

    def test_r4_rejects_incomplete_elf_evidence(self) -> None:
        qsa = {"name": "imma_qsa_mixed_prep_rN_kernel<2, 1, 2>",
               "temp_reg_count": 64, "shared_memory_size": 3072,
               "private_memory_size": 0, "global_atomic_count": 0}
        gr = {"name": "imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel<true>",
              "vgpr": 64, "smem": 2716, "priv": 0, "atom": 0}

        def audit(*kernels: dict) -> List[str]:
            return audit_wave_n5a_elf({"decode": {"kernels": list(kernels)}})

        self.assertEqual(audit(qsa, gr), [])
        for kernels, missing in (((), "decode.kernels"), ((gr,), "QSA prep"), ((qsa,), "GR combine r2")):
            with self.subTest(missing=missing):
                self.assertIn(missing, "\n".join(audit(*kernels)))

        for field in ("temp_reg_count", "shared_memory_size", "private_memory_size", "global_atomic_count"):
            with self.subTest(field=field):
                incomplete = {key: value for key, value in qsa.items() if key != field}
                self.assertIn(field, "\n".join(audit(incomplete, gr)))
        self.assertIn("invalid private_memory_size", "\n".join(audit(dict(qsa, private_memory_size=-1), gr)))
        self.assertIn("conflicting priv", "\n".join(audit(dict(qsa, priv=24), gr)))

    def test_r4_real_remote_elf_gate_if_provided(self) -> None:
        if not ELF_JSON_PATH:
            self.skipTest("Pass --elf-json <path> or set HERD_WAVE_N5A_ELF_JSON for real remote ELF hard gate")
        data = json.loads(pathlib.Path(ELF_JSON_PATH).read_text(encoding="utf-8"))
        errs = audit_wave_n5a_elf(data)
        self.assertEqual(errs, [], "Remote Wave N5-A ELF audit FAILED:\n" + "\n".join(errs))

    # ------------------------------------------------------------------ R5
    def test_r5_upstream_untouched(self) -> None:
        res = subprocess.run(
            ["git", "-C", str(REPO_ROOT / "third_party" / "upstream"), "status", "--porcelain"],
            check=True, capture_output=True, text=True)
        self.assertEqual(res.stdout.strip(), "", f"third_party/upstream modified!\n{res.stdout}")


def main() -> int:
    global ELF_JSON_PATH
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--elf-json", default=None)
    ns, _rest = parser.parse_known_args(sys.argv[1:])
    if ns.elf_json:
        ELF_JSON_PATH = ns.elf_json
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(WaveN5aO08QsaPrepVgpr64Tests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
