#!/usr/bin/env python3
"""Run the SAW4 cold query scorer with 16-bit queries and two U8 dot products.

The host warp checks signed 256-component scores with independent 128-component
scales, then tests 1280-key softmax and V projections. HERD_WAVE_N2_ELF_JSON
supplies the separate hardware gate; the host checks cannot prove occupancy.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import runpy
import struct
import tempfile
import subprocess
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
OVERHAUL_HIP = REPO_ROOT / "features/turboquant-kv/src/attention_overhaul.hip"
UPSTREAM_DIR = REPO_ROOT / "third_party/upstream"

_F32 = struct.Struct("<f")
_F16 = struct.Struct("<e")

CLI_ELF_JSON: Optional[str] = None


def f32(x: float) -> float:
    return _F32.unpack(_F32.pack(float(x)))[0]


def f16_round(x: float) -> float:
    return float(_F16.unpack(_F16.pack(float(x)))[0])


CTA = REPO_ROOT / "features/grouped-moe/tests/musa_wave_n9b_down_single_tile_test.py"

# One warp contains two independent heads. Give them opposite signs to catch
# reductions that silently cross a half (8 lanes) or a head (16 lanes).
HOST = r'''
struct alignas(16) float4 { float x, y, z, w; };
static float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static void record_u4(const uint4*) {}
static int dot_calls[32];
static uint32_t counted_dot(uint32_t a, uint32_t b, uint32_t c) {
    ++dot_calls[threadIdx.x];
    return __dp4a(a, b, c);
}
static int checked_round(float x) {
    require(std::isfinite(x), "non-finite query code");
    return __float2int_rn(x);
}
#define __dp4a counted_dot
#define __float2int_rn checked_round
'''

PROBE = r'''
#undef __dp4a
#undef __float2int_rn
static constexpr float alpha = 1.f / 16.f;
static float4 values[2][64];
static OvSawQ16 codes[32];
static int8_t keys[256];
static uint32_t words[32], ksum[2];
static float key_scale[2];
static float result[32];
static std::string fault;

static void quantize() {
    const int t = threadIdx.x;
    float4* row = values[t / 16] + (t % 16) * 4;
    codes[t] = ov_saw_quant_q128_u16_pair(row, alpha);
    if (fault == "low") codes[t].lo = uint4{0, 0, 0, 0};
    if (fault == "swap") std::swap(codes[t].lo, codes[t].hi);
    if (fault == "linear") std::swap(codes[t].lo.y, codes[t].lo.z);
}

static void score() {
    const int t = threadIdx.x, i = (t % 16) * 2, h = (t / 8) % 2;
    dot_calls[t] = 0;
    result[t] = ov_saw_dot_u4_dp4a_half(words[i], words[i + 1], codes[t], ksum[h], key_scale[h]);
    require(dot_calls[t] == 8, "expected two four-byte planes and no per-head key sums");
}

static int nearest_even(float x) {
    const float lower = std::floor(x);
    const float f = x - lower;
    return int(lower) + (f > .5f || (f == .5f && (int(lower) & 1)));
}

static int signed_q[256];
static float qscale[2];
static void check_query(const float* q) {
    for (int i = 0; i < 256; i += 4) {
        values[0][i / 4] = {q[i], q[i+1], q[i+2], q[i+3]};
        values[1][i / 4] = {-q[i], -q[i+1], -q[i+2], -q[i+3]};
    }
    execute(quantize);
    for (int h = 0; h < 2; ++h) {
        float am = 0.f;
        for (int i = h*128; i < (h+1)*128; ++i) am = std::max(am, std::abs(q[i]));
        // Evaluate the reciprocal outside binary32's overflow range using
        // an independent power-of-two normalization; keep RNE at each step.
        int exp = 0;
        const float frac = std::frexp(am, &exp);
        const float inv = am == 0 ? 0.f : 32767.f / frac;
        qscale[h] = (am * (1.f / 32767.f)) * alpha;
        int sum = 0;
        for (int i = h*128; i < (h+1)*128; ++i) {
            signed_q[i] = std::clamp(nearest_even(std::ldexp(q[i], -exp) * inv), -32767, 32767);
            sum += signed_q[i];
        }
        for (int head = 0; head < 2; ++head) for (int lane = 0; lane < 8; ++lane) {
            const int sign = head ? -1 : 1;
            const auto& got = codes[16*head + 8*h + lane];
            require(got.scale == qscale[h], "per-half scale differs");
            require(got.sum == uint32_t(128*32768 + sign*sum), "per-half Q sum differs");
            const uint32_t lo[] = {got.lo.x, got.lo.y, got.lo.z, got.lo.w};
            const uint32_t hi[] = {got.hi.x, got.hi.y, got.hi.z, got.hi.w};
            for (int j = 0; j < 16; ++j) {
                const int word = 2 * (j / 8) + (j % 2), shift = 8 * ((j / 2) % 4);
                const int code = ((lo[word] >> shift) & 255) + 256 * ((hi[word] >> shift) & 255);
                require(code == 32768 + sign * signed_q[h*128 + lane*16 + j], "query plane or lane differs");
            }
        }
    }
    if (fault == "one-scale") for (int t = 0; t < 32; ++t) if (t & 8) codes[t].scale = codes[t ^ 8].scale;
}

static void check_dot() {
    static_assert(128LL * 15 * 65535 < INT32_MAX);
    float expected = 0.f;
    for (int h = 0; h < 2; ++h) {
        ksum[h] = 0;
        int64_t dot = 0;
        for (int i = h*128; i < (h+1)*128; i += 32) {
            uint32_t packed[4]{};
            unsigned sum = 0;
            for (int j = 0; j < 32; ++j) {
                const int v = keys[i+j];
                packed[j / 8] |= uint32_t(v & 15) << ((j % 8) * 4);
                sum += v + 8;
                dot += int64_t(v) * signed_q[i+j];
            }
            uint4 tile{packed[0], packed[1], packed[2], packed[3]};
            const unsigned ks = ov_saw_xor_and_sum_u4(tile);
            require(sum == ks, "shared key sum differs");
            ksum[h] += ks;
            const uint32_t shifted[] = {tile.x, tile.y, tile.z, tile.w};
            for (int w = 0; w < 4; ++w)
                words[i/8 + w] = fault == "xor" ? packed[w] : shifted[w];
        }
        expected += float(dot) * (qscale[h] * key_scale[h]);
        if (fault == "bias") ++ksum[h];
    }
    execute(score);
    for (int t = 0; t < 32; ++t)
        require(result[t] == (t < 16 ? expected : -expected), "signed dot differs");
    std::cout.write(reinterpret_cast<const char*>(result), sizeof(float));
}

int main(int argc, char** argv) {
    try {
        fault = argc > 1 ? argv[1] : "";
        auto ctx = std::make_unique<Cta>(); cta = ctx.get();
        float query[256];
        require(bool(std::cin.read(reinterpret_cast<char*>(query), sizeof(query))), "missing query");
        check_query(query);
        while (std::cin.read(reinterpret_cast<char*>(keys), sizeof(keys))) {
            require(bool(std::cin.read(reinterpret_cast<char*>(key_scale), sizeof(key_scale))), "missing scales");
            check_dot();
        }
    } catch (const std::exception& e) { std::cerr << e.what(); return 1; }
    return 0;
}
'''


def compile_probe(src: str, dest: Path) -> None:
    cta = runpy.run_path(str(CTA))
    host = cta["HOST"].split("\nstatic void record_u4(const uint4* src) {", 1)[0]
    host = host.replace("constexpr int threads = 256,", "constexpr int threads = 32,")
    names = ("OvSawQ16", "ov_saw_pack4_u16", "ov_saw_quant_q128_u16_pair",
             "ov_saw_xor_and_sum_u4", "ov_saw_dot_u4_dp4a_half")
    body = "\n".join(cta["definition"](src, n) for n in names)
    compiled = subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-ffp-contract=off",
                               "-fno-fast-math", "-x", "c++", "-", "-o", dest],
                              input="\n".join((host, HOST, body, PROBE)), text=True, capture_output=True, timeout=20)
    if compiled.returncode:
        raise AssertionError(compiled.stderr)


# =============================================================================
# Part 2: C++/HIP Structural Parser Helpers
# =============================================================================


def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == '"' or ch == "'":
            q = ch
            out.append(ch)
            i += 1
            while i < n:
                c2 = src[i]
                out.append(c2)
                if c2 == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if c2 == q:
                    break
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def find_matching(text: str, start: int, open_ch: str, close_ch: str) -> int:
    assert text[start] == open_ch
    depth = 0
    for i in range(start, len(text)):
        if text[i] == open_ch:
            depth += 1
        elif text[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(f"Unmatched {open_ch} at offset {start}")


@dataclass
class FuncSlice:
    name: str
    template_hdr: str
    params: str
    body: str
    start: int
    end: int


def extract_func_def(clean_src: str, func_name: str) -> FuncSlice:
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(clean_src):
        p_open = m.end() - 1
        p_close = find_matching(clean_src, p_open, "(", ")")
        j = p_close + 1
        while j < len(clean_src) and clean_src[j] in " \t\r\n":
            j += 1
        for kw in ("noexcept", "const"):
            if clean_src[j:].startswith(kw):
                j += len(kw)
                while j < len(clean_src) and clean_src[j] in " \t\r\n":
                    j += 1
        if j < len(clean_src) and clean_src[j] == "{":
            b_end = find_matching(clean_src, j, "{", "}")
            # Look backwards for optional template<...> header
            hdr_start = max(0, m.start() - 320)
            prefix = clean_src[hdr_start : m.start()]
            tmpl = ""
            tm = list(re.finditer(r"template\s*<[^>]*>", prefix))
            if tm:
                tmpl = tm[-1].group(0)
            return FuncSlice(
                name=func_name,
                template_hdr=tmpl,
                params=clean_src[p_open + 1 : p_close],
                body=clean_src[j + 1 : b_end],
                start=m.start(),
                end=b_end + 1,
            )
    raise AssertionError(f"Function definition not found: {func_name}")


# =============================================================================
# Part 3: Remote ELF .note Hardware Gate Auditor (with Mutation Self-Test)
# =============================================================================


def audit_wave_n2_elf(elf_data: Dict[str, Any]) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Validate Wave N2 ColdDp4a ELF `.note` hardware invariants.

    Returns (violations, matched_dp4a_kernels).
    """
    violations: List[str] = []
    matched: List[Dict[str, Any]] = []

    attn_unit = elf_data.get("attn")
    if not isinstance(attn_unit, dict) or not isinstance(attn_unit.get("kernels"), list):
        # Fallback: scan all units if layout is keyed differently
        all_kernels: List[Dict[str, Any]] = []
        for uval in elf_data.values():
            if isinstance(uval, dict) and isinstance(uval.get("kernels"), list):
                all_kernels.extend(uval["kernels"])
    else:
        all_kernels = attn_unit["kernels"]

    if not all_kernels:
        violations.append("ELF_NO_KERNELS: ELF JSON contains 0 kernels")
        return violations, matched

    # Match all ColdDp4a=true instantiations across the 4 covered kernel families:
    #   ov_saw_skinny_hot<..., true>
    #   ov_saw_skinny_window_hot<..., true>
    #   ov_saw_skinny_window2_hot<true>
    #   ov_saw_skinny<..., true> / ov_saw_skinny_seqs<..., true> (or dedicated *dp4a* names)
    dp4a_family_pats = {
        "hot": re.compile(
            r"ov_saw_skinny_hot\s*<[^>]*(?:,\s*true\s*>|dp4a)|ov_saw_skinny_hot.*dp4a",
            re.IGNORECASE,
        ),
        "window_hot": re.compile(
            r"ov_saw_skinny_window_hot\s*<[^>]*(?:,\s*true\s*>|dp4a)|ov_saw_skinny_window_hot.*dp4a",
            re.IGNORECASE,
        ),
        "window2_hot": re.compile(
            r"ov_saw_skinny_window2_hot\s*<\s*true\s*>|ov_saw_skinny_window2_hot.*dp4a",
            re.IGNORECASE,
        ),
        "regq_scan": re.compile(
            r"ov_saw_skinny(?:_seqs)?\s*<[^>]*(?:,\s*true\s*>|dp4a)|ov_saw_regq.*dp4a",
            re.IGNORECASE,
        ),
    }

    found_families: Dict[str, List[Dict[str, Any]]] = {k: [] for k in dp4a_family_pats}
    for k in all_kernels:
        name = str(k.get("name", ""))
        for fam, pat in dp4a_family_pats.items():
            if pat.search(name):
                # Exclude `ov_saw_skinny_hot<..., QrSmem=true>` when ColdDp4a is absent (2 template args only):
                # In the old 2-arg form `<FuseMode, QrSmem>`, QrSmem=true has only 1 comma.
                # With 3-arg `<FuseMode, QrSmem, ColdDp4a>`, ColdDp4a=true has >= 2 commas or explicit dp4a name.
                if fam in ("hot", "window_hot") and "dp4a" not in name.lower():
                    m_args = re.search(r"<([^>]*)>", name)
                    if not m_args or m_args.group(1).count(",") < 2:
                        continue
                found_families[fam].append(k)
                matched.append(k)

    for fam, ks in found_families.items():
        if not ks:
            violations.append(f"ELF_MISSING_FAMILY_{fam.upper()}: no ColdDp4a=true kernel found for {fam}")

    for k in matched:
        name = str(k.get("name", ""))
        priv = int(k.get("priv", k.get("private_memory_size", 0)))
        atom = int(k.get("atom", k.get("global_atomic_count", 0)))
        smem = int(k.get("smem", k.get("shared_memory_size", 0)))
        vgpr = int(k.get("vgpr", k.get("temp_reg_count", 0)))
        if priv != 0:
            violations.append(f"ELF_PRIV_NONZERO: {name} priv={priv} (must be 0)")
        if atom != 0:
            violations.append(f"ELF_ATOM_NONZERO: {name} atom={atom} (must be 0)")
        if smem > 3072:
            violations.append(f"ELF_SMEM_CLIFF: {name} smem={smem} > 3072 B")
        if "window2_hot" in name and vgpr > 64:
            violations.append(f"ELF_WINDOW2_VGPR_CLIFF: {name} vgpr={vgpr} > 64 (256T 1-Cluster!)")

    return violations, matched


# =============================================================================
# Part 4: Adversarial Test Suite (CCT + Algorithm G Coordinates)
# =============================================================================


class WaveN2QsaColdDp4aTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_hip = OVERHAUL_HIP.read_text(encoding="utf-8")
        cls.clean_hip = strip_comments(cls.raw_hip)
        cls.work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.work.cleanup)
        cls.program = Path(cls.work.name) / "q16"
        compile_probe(cls.clean_hip, cls.program)

    def score_keys(self, query, keys, scales, fault="", reason=""):
        request = bytearray(struct.pack("=256f", *query))
        for k, s in zip(keys, scales, strict=True):
            request.extend(struct.pack("=256b2f", *k, *s))
        result = subprocess.run([self.program, fault], input=request,
                                capture_output=True, timeout=15)
        if reason:
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn(reason, result.stderr.decode())
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        return struct.unpack(f"={len(keys)}f", result.stdout)

    def test_signed_bias_and_two_independent_heads(self):
        rng = random.Random(2026121101)
        # Every signed nibble occupies every position, including the word joins.
        keys = [[(i + j) % 15 - 7 for i in range(256)] for j in range(15)]
        keys += [[k] * 256 for k in (-7, 0, 7)]
        keys += [[7, -7] * 128, [7] * 128 + [-7] * 128,
                 [7 if i in (17, 200) else 0 for i in range(256)]]
        keys += [[rng.randint(-7, 7) for _ in range(256)] for _ in range(128)]
        cases = {
            "zero": [0.] * 256,
            "max_du": [1.] * 256,
            "negative": [-1.] * 256,
            "checkerboard": [1., -1.] * 128,
            "opposing_halves": [1.] * 128 + [-1.] * 128,
            "odd_spike": [50. if i == 17 else .01 if i == 200 else 0. for i in range(256)],
            # The reciprocal 32767 / am can overflow even with normal inputs.
            "tiny": [0., 2.**-114, -2.**-115, 2.**-119] * 64,
            "subnormal": [0., 2.**-149, -2.**-149, 0.] * 64,
            "large": [0., 2.**110, -2.**105, 2.**108] * 64,
            "wide_scale": [rng.gauss(0., 50.) for _ in range(128)] + [rng.gauss(0., 1.) for _ in range(128)],
            # Unit quantization step: ties include carries between the byte planes.
            "ties": [32767., -32767., 0.5, 1.5, 2.5, -0.5, -1.5, -2.5,
                     127.5, 128.5, 255.5, 256.5, -127.5, -128.5, -255.5, -256.5] * 16,
        }
        for label, q in cases.items():
            with self.subTest(case=label):
                y = self.score_keys(q, keys, [(0.25, 0.25)] * len(keys))
                self.assertTrue(all(map(math.isfinite, y)))
                self.assertEqual(y[16], 0.)
                if label == "zero":
                    self.assertTrue(all(d == 0. for d in y))
                if label in ("max_du", "opposing_halves"):
                    self.assertEqual(y[19], 0. if label == "max_du" else 28.)

    def test_distinct_faults_corrupt_the_score_or_query(self):
        q = [(i % 43 - 21) * (50. if i < 128 else 1.) for i in range(256)]
        keys = [[7 if i % 2 == 0 else -7 for i in range(256)], [0] * 128 + [7] * 128]
        for fault in ("low", "swap", "linear", "xor", "bias", "one-scale"):
            with self.subTest(fault=fault):
                self.score_keys(q, keys, [(0.125, 0.5)] * 2, fault,
                                "query plane or lane differs" if fault in ("low", "swap", "linear")
                                else "signed dot differs")

    def test_r3_end_to_end_1280key_accuracy_and_zero_query_edges(self):
        rng = random.Random(2026121103)
        n_keys = 1280
        keys, keys_s, vals_f = [], [], []
        for _ in range(n_keys):
            keys.append([rng.randint(-7, 7) for _ in range(256)])
            keys_s.append((f16_round(rng.uniform(0.05, 0.35)), f16_round(rng.uniform(0.05, 0.35))))
            vals_f.append([rng.gauss(0., 1.) for _ in range(16)])

        def softmax(xs):
            m = max(xs)
            ex = [math.exp(x - m) for x in xs]
            s = sum(ex)
            return [v / s for v in ex]

        q_gauss = [rng.gauss(0.0, 1.0) for _ in range(256)]
        peaked = keys.copy()
        for idx in (37, 401, 912, 1205):
            peaked[idx] = [min(7, max(-7, round(f32(v * 2.5)))) for v in q_gauss]

        q_profiles = [
            ("uniform_unit", [rng.uniform(-1.0, 1.0) for _ in range(256)], keys),
            ("gaussian_unit", q_gauss, keys),
            ("peaked_semantic_1280", q_gauss, peaked),
            ("half_scale_50x", [rng.gauss(0.0, 50.0) for _ in range(128)] + [rng.gauss(0.0, 1.0) for _ in range(128)], keys),
            ("half0_zero_half1_active", [0.0] * 128 + [rng.gauss(0.0, 1.5) for _ in range(128)], keys),
            ("all_zero_q_amax0", [0.0] * 256, keys),
        ]
        for label, values, table in q_profiles:
            with self.subTest(q_profile=label):
                q = list(map(f32, values))
                dd = self.score_keys(q, table, keys_s)
                rd = [math.fsum(k * x * scale[j // 128] for j, (k, x) in enumerate(zip(key, q))) / 16.
                      for key, scale in zip(table, keys_s)]
                self.assertTrue(all(map(math.isfinite, dd)))
                if label == "all_zero_q_amax0":
                    self.assertTrue(all(x == 0.0 for x in dd))
                    continue
                dot_gate, out_gate = 1.e-4, 5.e-3
                err_l2 = math.sqrt(sum((a - b) ** 2 for a, b in zip(rd, dd)))
                ref_l2 = math.sqrt(sum(a ** 2 for a in rd))
                rel_dots = err_l2 / max(ref_l2, 1e-12)
                self.assertLess(rel_dots, dot_gate, f"{label}: dot rel_l2={rel_dots:.6f} >= {dot_gate}")

                pr = softmax(rd)
                pd = softmax(dd)
                kl = sum(p * math.log(max(p, 1e-30) / max(q, 1e-30)) for p, q in zip(pr, pd) if p > 1e-30)
                self.assertLess(kl, 1e-4, f"{label}: softmax KL={kl:.8f} >= 1e-4")

                out_r = [sum(pr[k] * vals_f[k][d] for k in range(n_keys)) for d in range(16)]
                out_d = [sum(pd[k] * vals_f[k][d] for k in range(n_keys)) for d in range(16)]
                o_err = math.sqrt(sum((a - b) ** 2 for a, b in zip(out_r, out_d)))
                o_ref = math.sqrt(sum(a ** 2 for a in out_r))
                rel_out = o_err / max(o_ref, 1e-12)
                self.assertLess(rel_out, out_gate, f"{label}: weighted V out rel_l2={rel_out:.6f} >= {out_gate}")

    # -------------------------------------------------------------------------
    # R4: HERD_MUSA_QSA_COLD_DP4A Env Gate (Default OFF) & 4-Path Routing
    # -------------------------------------------------------------------------
    def test_r4_env_gate_default_off_and_four_path_routing(self) -> None:
        """Verify HERD_MUSA_QSA_COLD_DP4A gate exists, defaults strictly to OFF (only '1' enables),
        and routes all 4 required QSA paths while preserving ColdDp4a=false untouched."""
        self.assertIn(
            "HERD_MUSA_QSA_COLD_DP4A",
            self.clean_hip,
            "Missing HERD_MUSA_QSA_COLD_DP4A env gate in attention_overhaul.hip!",
        )
        env_fn: Optional[FuncSlice] = None
        for m in re.finditer(r"\b(\w*cold_dp4a\w*)\s*\(\s*\)\s*\{", self.clean_hip):
            cand = extract_func_def(self.clean_hip, m.group(1))
            if "HERD_MUSA_QSA_COLD_DP4A" in cand.body:
                env_fn = cand
                break
        self.assertIsNotNone(
            env_fn,
            "Expected a helper function (e.g. ov_musa_qsa_cold_dp4a_enabled()) reading HERD_MUSA_QSA_COLD_DP4A",
        )
        assert env_fn is not None

        # Strictly default OFF: must require v && v[0] == '1' && v[1] == '\0' (or strcmp(v, "1") == 0)
        # and MUST NOT default to true when unset!
        self.assertNotRegex(
            env_fn.body,
            r"if\s*\(\s*!\s*v\b[^;]*\)\s*return\s+true\s*;",
            f"{env_fn.name} MUST default to false (OFF) when HERD_MUSA_QSA_COLD_DP4A is unset!",
        )
        self.assertRegex(
            env_fn.body,
            r"""(?:v\s*&&\s*v\[0\]\s*==\s*'1'(?:\s*&&\s*v\[1\]\s*==\s*'\\0')?|strcmp\s*\(\s*v\s*,\s*"1"\s*\)\s*==\s*0)""",
            f"{env_fn.name} must enable ColdDp4a ONLY when HERD_MUSA_QSA_COLD_DP4A == '1'",
        )

        # Verify all 4 target kernels/device functions carry ColdDp4a support:
        for fn_name in (
            "ov_saw_regq_scan",
            "ov_saw_regq_hottail_scan",
            "ov_saw_skinny_hot",
            "ov_saw_skinny_window_hot",
            "ov_saw_skinny_window2_hot",
        ):
            fn = extract_func_def(self.clean_hip, fn_name)
            self.assertRegex(
                fn.template_hdr,
                r"bool\s+ColdDp4a\s*=\s*false",
                f"{fn_name} must declare `bool ColdDp4a = false` default template parameter (0-ULP default preservation)!",
            )

        # Verify host launchers consult the env gate and instantiate both <..., true> and <..., false>:
        for launcher in ("ov_try_launch_saw4_window2_hot", "ov_launch_saw4_hot_tail_musa"):
            lfn = extract_func_def(self.clean_hip, launcher)
            self.assertIn(
                env_fn.name,
                lfn.body,
                f"Host launcher {launcher} never queries {env_fn.name}!",
            )

        # Check regq_scan host dispatch (blk.40 ov_saw_skinny / ov_saw_skinny_seqs) also routes ColdDp4a:
        env_calls = len(re.findall(rf"\b{re.escape(env_fn.name)}\s*\(", self.clean_hip))
        self.assertGreaterEqual(
            env_calls,
            3,
            f"{env_fn.name} called only {env_calls} time(s); expected >=3 (hot_tail, window2_hot, and blk.40/seqs regq_scan)!",
        )
        self.assertRegex(
            self.clean_hip,
            r"ov_saw_skinny_window2_hot\s*<\s*true\s*>\s*<<<",
            "Missing `ov_saw_skinny_window2_hot<true><<<` launch!",
        )
        self.assertRegex(
            self.clean_hip,
            r"ov_saw_skinny_window_hot\s*<[^>]+,\s*true\s*>\s*<<<",
            "Missing `ov_saw_skinny_window_hot<..., true><<<` launch!",
        )
        self.assertRegex(
            self.clean_hip,
            r"ov_saw_skinny_hot\s*<[^>]+,\s*true\s*>\s*<<<",
            "Missing `ov_saw_skinny_hot<..., true><<<` launch!",
        )

    # -------------------------------------------------------------------------
    # R5: XOR Preload, Shared sk_ksum, Unsigned __dp4a, Cold/Hot Disjoint Regs
    # -------------------------------------------------------------------------
    def test_r5_xor_preload_shared_ksum_unsigned_dp4a_and_disjoint_lifetimes(self) -> None:
        """Keep the shared cold key sums out of the per-query loop."""
        for name in ("ov_saw_pack4_u16", "ov_saw_quant_q128_u16_pair",
                     "ov_saw_xor_and_sum_u4", "ov_saw_dot_u4_dp4a_half"):
            body = extract_func_def(self.clean_hip, name).body
            self.assertNotIn("__byte_perm", body)
            self.assertNotIn("__shfl_down", body)
            self.assertNotRegex(body, r"__dp4a\s*\(\s*(?:static_cast\s*<\s*int\b|\(\s*int\s*\))")

        # Check all 3 core scan bodies invoke these helpers properly with disjoint Cold/Hot Q lifetimes:
        for scan_name in ("ov_saw_regq_hottail_scan", "ov_saw_skinny_window2_hot", "ov_saw_regq_scan"):
            fn = extract_func_def(self.clean_hip, scan_name)
            with self.subTest(kernel=scan_name):
                self.assertIn("ColdDp4a", fn.body, f"{scan_name} body never checks `ColdDp4a`!")
                self.assertIn("sk_ksum", fn.body, f"{scan_name}: must store/read shared sk_ksum in SMEM!")
                self.assertTrue(
                    ("ov_saw_xor_and_sum_u4" in fn.body) or ("0x88888888u" in fn.body),
                    f"{scan_name}: cold K load must apply XOR 0x88888888u + ksum precompute!",
                )
                self.assertTrue(
                    "ov_saw_quant_q128_u16_pair" in fn.body,
                    f"{scan_name}: missing ColdDp4a 128-dim Q16 quantization!",
                )
                # Locate the per-key scoring loop (the one reading w01 / calling ov_saw_dot_u4_dp4a_half).
                m_score_loop = re.search(r"for\s*\(\s*int\s+i\s*=\s*0\s*;\s*i\s*<\s*(?:scnt|my_scnt)\s*;\s*\+\+i\s*\)\s*\{", fn.body)
                self.assertIsNotNone(m_score_loop, f"{scan_name}: per-key cold scoring loop not found")
                assert m_score_loop is not None
                loop_end = find_matching(fn.body, m_score_loop.end() - 1, "{", "}")
                score_loop_body = fn.body[m_score_loop.end() : loop_end]
                self.assertNotIn(
                    "0x01010101u",
                    score_loop_body,
                    f"{scan_name}: LAZY BUG — recomputing ksum with 0x01010101u inside per-key scoring loop!",
                )
                self.assertNotIn(
                    "ov_saw_xor_and_sum_u4",
                    score_loop_body,
                    f"{scan_name}: LAZY BUG — calling XOR/ksum loader helper inside per-key scoring loop!",
                )
                self.assertTrue(
                    ("ov_saw_dot_u4_dp4a_half" in score_loop_body) or ("__dp4a" in score_loop_body),
                    f"{scan_name}: per-key scoring loop must invoke unsigned dp4a scorer!",
                )
                self.assertIn(
                    "sk_ksum",
                    score_loop_body,
                    f"{scan_name}: per-key scoring loop must read precomputed shared sk_ksum from SMEM!",
                )

                if scan_name != "ov_saw_regq_scan":
                    self.assertLess(fn.body.index("ov_saw_xor_and_sum_u4"), fn.body.index("ov_saw_dot_f16x8"))

        # Verify static_assert SMEM guards remain <= 2540 B for mp_21 3 KiB cliff:
        w2 = extract_func_def(self.clean_hip, "ov_saw_skinny_window2_hot")
        self.assertRegex(
            w2.body,
            r"static_assert\s*\([^;]*<=\s*2540u?\s*,",
            "ov_saw_skinny_window2_hot lost its <= 2540 B static SMEM cliff static_assert!",
        )

    # -------------------------------------------------------------------------
    # R6: mp_21 Hardware Hygiene & Clean third_party/upstream
    # -------------------------------------------------------------------------
    def test_r6_mp21_hardware_hygiene_and_upstream_clean(self) -> None:
        """Enforce mp_21 redlines on all ColdDp4a kernels & verify upstream zero-edit rule."""
        for fn_name in (
            "ov_saw_regq_hottail_scan",
            "ov_saw_skinny_window2_hot",
            "ov_saw_regq_scan",
            "ov_saw_skinny_hot",
            "ov_saw_skinny_window_hot",
        ):
            fn = extract_func_def(self.clean_hip, fn_name)
            with self.subTest(kernel=fn_name):
                self.assertNotIn("__byte_perm", fn.body, f"{fn_name}: forbidden __byte_perm (528B soft-emu on mp_21)!")
                self.assertNotIn("__shfl_down_sync", fn.body, f"{fn_name}: forbidden __shfl_down_sync (+512B hidden SMEM)!")
                self.assertNotIn("__shfl_down(", fn.body, f"{fn_name}: forbidden __shfl_down (+512B hidden SMEM)!")
                self.assertIsNone(
                    re.search(r'"\+r"', fn.body),
                    f"{fn_name}: forbidden lowercase '\"+r\"' inline asm constraint (mtgpu requires '\"+R\"')!",
                )
                if fn_name != "ov_saw_regq_hottail_scan":
                    # kFusedMulti in hottail_scan has opt-in atomicAdd; window2_hot & regq_scan must have ZERO atomicAdd!
                    self.assertNotIn("atomicAdd", fn.body, f"{fn_name}: forbidden atomicAdd in hot attention kernel!")

        # Check third_party/upstream untouched
        res = subprocess.run(
            ["git", "-C", str(UPSTREAM_DIR), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res.stdout.strip(), "", f"third_party/upstream modified:\n{res.stdout}")

    # -------------------------------------------------------------------------
    # R7: Remote Real ELF Gate + Adversarial Auditor Mutation Self-Test
    # -------------------------------------------------------------------------
    def test_r7_elf_auditor_mutation_self_test(self) -> None:
        """Prove the ELF auditor accepts a healthy Wave N2 ELF and catches all 5 failure modes."""
        good_elf = {
            "attn": {
                "kernels": [
                    {"name": "ov_saw_skinny_hot<(QsaFuseMode)0, false, true>", "vgpr": 60, "smem": 2812, "priv": 0, "atom": 0},
                    {"name": "ov_saw_skinny_window_hot<(QsaFuseMode)0, false, true>", "vgpr": 62, "smem": 2812, "priv": 0, "atom": 0},
                    {"name": "ov_saw_skinny_window2_hot<true>", "vgpr": 64, "smem": 2976, "priv": 0, "atom": 0},
                    {"name": "ov_saw_skinny<false, true>", "vgpr": 56, "smem": 2760, "priv": 0, "atom": 0},
                ]
            }
        }
        v_ok, matched = audit_wave_n2_elf(good_elf)
        self.assertEqual(v_ok, [], f"False positive on golden Wave N2 ELF: {v_ok}")
        self.assertEqual(len(matched), 4)

        mutants = [
            ("priv_spill", lambda d: d["attn"]["kernels"][0].__setitem__("priv", 16), "ELF_PRIV_NONZERO"),
            ("global_atom", lambda d: d["attn"]["kernels"][1].__setitem__("atom", 1), "ELF_ATOM_NONZERO"),
            ("smem_cliff", lambda d: d["attn"]["kernels"][2].__setitem__("smem", 3136), "ELF_SMEM_CLIFF"),
            ("window2_vgpr_65", lambda d: d["attn"]["kernels"][2].__setitem__("vgpr", 65), "ELF_WINDOW2_VGPR_CLIFF"),
            ("missing_window2", lambda d: d["attn"]["kernels"].pop(2), "ELF_MISSING_FAMILY_WINDOW2_HOT"),
            ("old_2arg_qrsmem_not_dp4a", lambda d: d["attn"]["kernels"][0].__setitem__("name", "ov_saw_skinny_hot<(QsaFuseMode)0, true>"), "ELF_MISSING_FAMILY_HOT"),
        ]
        for mname, mut_fn, expect_tag in mutants:
            with self.subTest(mutant=mname):
                clone = json.loads(json.dumps(good_elf))
                mut_fn(clone)
                v_mut, _ = audit_wave_n2_elf(clone)
                self.assertTrue(
                    any(expect_tag in msg for msg in v_mut),
                    f"Mutant {mname} escaped! Expected {expect_tag}, got {v_mut}",
                )

    def test_r7_real_remote_elf_gate_if_provided(self) -> None:
        """Real remote ELF `.note` gate when invoked with `--elf-json <path>` or `HERD_WAVE_N2_ELF_JSON`."""
        elf_path = CLI_ELF_JSON or os.environ.get("HERD_WAVE_N2_ELF_JSON")
        if not elf_path:
            self.skipTest("Pass --elf-json <path> or set HERD_WAVE_N2_ELF_JSON for real remote ELF hard gate")
        data = json.loads(Path(elf_path).read_text(encoding="utf-8"))
        violations, matched = audit_wave_n2_elf(data)
        print("\n=== Wave N2 ColdDp4a ELF Audit Summary ===", file=sys.stderr)
        for k in matched:
            print(
                f"  vgpr={k.get('vgpr', -1):3d} smem={k.get('smem', -1):5d} "
                f"priv={k.get('priv', -1):3d} atom={k.get('atom', -1):2d}  {k.get('name', '')}",
                file=sys.stderr,
            )
        self.assertEqual(violations, [], "Wave N2 real remote ELF gate FAILED:\n  " + "\n  ".join(violations))


def main() -> None:
    global CLI_ELF_JSON
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--elf-json", default=None)
    args, remaining = parser.parse_known_args()
    CLI_ELF_JSON = args.elf_json
    unittest.main(argv=[sys.argv[0]] + remaining, verbosity=2)


if __name__ == "__main__":
    main()
