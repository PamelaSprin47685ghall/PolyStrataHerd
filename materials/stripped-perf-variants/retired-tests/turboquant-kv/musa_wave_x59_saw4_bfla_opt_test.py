"""Wave X59 adversarial RED unit tests: 4-SOTA P2 (SAW4K4V 0-atomic s_bad) + P3 (BFLA float BlockRank).

Scope (read-only against production sources):
  - R1 (P2 SAW4K4V): features/turboquant-kv/src/saw4.hip must eliminate all atomicOr calls
        on s_bad (replacing one-way flag updates with plain `= 1`), while preserving
        `0x7c00u` and `__float2int_rn` required by musa_wave_g_mega_test.py.
  - R2 (P3 BFLA): features/turboquant-kv/src/bfla_prefill.hip must define `BlockRank` using
        `float` (not `double`) and compute `select_rows` rank accumulation with `float` / `expf`
        (eliminating MUSA FP64 emulation and 115..117 VGPR pressure).
  - R3 (Oracle + Adversarial Mutants): Pure-Python numerical equivalence oracle for one-way
        flag writes and float32 vs float64 BlockRank top-K selection, plus 100% mutant kill.
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import re
import struct
import unittest

REPO_ROOT = Path(__file__).resolve().parents[3]
SAW4_PATH = REPO_ROOT / "features/turboquant-kv/src/saw4.hip"
BFLA_PATH = REPO_ROOT / "features/turboquant-kv/src/bfla_prefill.hip"

def strip_comments(src: str) -> str:
    """Remove C/C++ line and block comments while preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == '"':
            out.append(c)
            i += 1
            while i < n:
                out.append(src[i])
                if src[i] == '\\' and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                if src[i] == '"':
                    i += 1
                    break
                i += 1
        elif c == "'":
            out.append(c)
            i += 1
            while i < n:
                out.append(src[i])
                if src[i] == '\\' and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                if src[i] == "'":
                    i += 1
                    break
                i += 1
        elif c == '/' and i + 1 < n and src[i + 1] == '/':
            i += 2
            while i < n and src[i] != '\n':
                i += 1
        elif c == '/' and i + 1 < n and src[i + 1] == '*':
            i += 2
            while i + 1 < n and not (src[i] == '*' and src[i + 1] == '/'):
                if src[i] == '\n':
                    out.append('\n')
                i += 1
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)

def extract_function_body(src: str, func_name: str) -> str | None:
    m = re.search(rf"\b{re.escape(func_name)}\s*\(", src)
    if not m:
        return None
    brace = src.find("{", m.end())
    if brace == -1:
        return None
    semi = src.find(";", m.end(), brace)
    if semi != -1:
        return None
    depth = 0
    for i in range(brace, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[m.start() : i + 1]
    return None

def check_r1_saw4_zero_atomic_sbad(saw4_src: str) -> list[str]:
    """Verify saw4.hip has zero atomicOr on s_bad while keeping required sentinels."""
    code = strip_comments(saw4_src)
    errs: list[str] = []
    if re.search(r"\batomicOr\s*\([^;]*s_bad", code):
        errs.append("saw4.hip still contains atomicOr on s_bad (must use plain one-way write `= 1`)")
    if "0x7c00u" not in code:
        errs.append("saw4.hip lost FP16 +Inf sentinel 0x7c00u required by musa_wave_g_mega_test.py")
    if "__float2int_rn" not in code:
        errs.append("saw4.hip lost __float2int_rn required by musa_wave_g_mega_test.py")
    if not re.search(r"s_bad(?:\[[^\]]+\])?\s*=\s*1\s*;", code):
        errs.append("saw4.hip missing plain one-way `s_bad[...] = 1;` write")
    return errs

def check_r2_bfla_float_blockrank(bfla_src: str) -> list[str]:
    """Verify BlockRank and select_rows in bfla_prefill.hip use float instead of double."""
    code = strip_comments(bfla_src)
    errs: list[str] = []
    m = re.search(r"struct\s+BlockRank\s*\{([^}]*)\}", code)
    if not m:
        errs.append("bfla_prefill.hip missing struct BlockRank definition")
        return errs
    br_body = m.group(1)
    if re.search(r"\bdouble\b", br_body):
        errs.append("struct BlockRank still uses double fields (must use float to avoid MUSA FP64 emulation)")
    if not re.search(r"\bfloat\b", br_body):
        errs.append("struct BlockRank must declare float fields")
    sel_body = extract_function_body(code, "select_rows")
    if not sel_body:
        errs.append("bfla_prefill.hip missing select_rows function body")
        return errs
    if re.search(r"\bdouble\b", sel_body):
        errs.append("select_rows still uses double arithmetic/variables (causes MUSA VGPR=115..117)")
    return errs

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]

def rank_blocks_f64(scores: list[list[float]], lse: list[float]) -> list[tuple[float, float, float, int]]:
    heads = len(scores)
    blocks = len(scores[0])
    ranks = []
    for b in range(blocks):
        mx = -math.inf
        sp = 0.0
        slp = 0.0
        for h in range(heads):
            lp = float(scores[h][b]) - lse[h]
            if lp > mx:
                mx = lp
            sp += math.exp(lp)
            slp += lp
        ranks.append((mx, sp, slp, b))
    ranks.sort(key=lambda r: (-r[0], -r[1], -r[2], r[3]))
    return ranks

def rank_blocks_f32(scores: list[list[float]], lse: list[float]) -> list[tuple[float, float, float, int]]:
    heads = len(scores)
    blocks = len(scores[0])
    ranks = []
    for b in range(blocks):
        mx = -math.inf
        sp = f32(0.0)
        slp = f32(0.0)
        for h in range(heads):
            lp = f32(f32(scores[h][b]) - f32(lse[h]))
            if lp > mx:
                mx = lp
            sp = f32(sp + f32(math.exp(lp)))
            slp = f32(slp + lp)
        ranks.append((mx, sp, slp, b))
    ranks.sort(key=lambda r: (-r[0], -r[1], -r[2], r[3]))
    return ranks

class TestWaveX59Saw4BflaRed(unittest.TestCase):
    """R1-R2 contract tests (expected RED before implementation)."""

    def test_r1_saw4_zero_atomic_sbad(self) -> None:
        src = SAW4_PATH.read_text(encoding="utf-8")
        errs = check_r1_saw4_zero_atomic_sbad(src)
        self.assertEqual(errs, [], f"R1 RED: {errs}")

    def test_r2_bfla_float_blockrank(self) -> None:
        src = BFLA_PATH.read_text(encoding="utf-8")
        errs = check_r2_bfla_float_blockrank(src)
        self.assertEqual(errs, [], f"R2 RED: {errs}")

class TestWaveX59Saw4BflaOracle(unittest.TestCase):
    """R3 numerical oracle and adversarial mutant checks (must PASS now)."""

    def test_r3_oneway_sbad_flag_equivalence(self) -> None:
        rng = random.Random(20261220)
        for _ in range(100):
            lanes = [rng.gauss(0.0, 1.0) for _ in range(128)]
            if rng.random() < 0.5:
                for idx in rng.sample(range(128), rng.randint(1, 8)):
                    lanes[idx] = rng.choice([float("nan"), float("inf"), float("-inf")])
            # Reference atomicOr model
            s_bad_atomic = 0
            for v in lanes:
                if not math.isfinite(v):
                    s_bad_atomic |= 1
            # Plain one-way write under arbitrary thread interleaving order
            order = list(range(128))
            rng.shuffle(order)
            s_bad_plain = 0
            for idx in order:
                if not math.isfinite(lanes[idx]):
                    s_bad_plain = 1
            self.assertEqual(s_bad_plain, s_bad_atomic)

    def test_r3_blockrank_f32_vs_f64_topk_equivalence(self) -> None:
        rng = random.Random(595959)
        heads = 8
        blocks = 64
        top_k = 16
        scores = [[rng.gauss(-2.0, 3.0) for _ in range(blocks)] for _ in range(heads)]
        lse = []
        for h in range(heads):
            mx = max(scores[h])
            lse.append(mx + math.log(sum(math.exp(x - mx) for x in scores[h])))
        r64 = [r[3] for r in rank_blocks_f64(scores, lse)[:top_k]]
        r32 = [r[3] for r in rank_blocks_f32(scores, lse)[:top_k]]
        self.assertEqual(r32, r64, f"float32 BlockRank top-{top_k} diverged from float64")

    def test_r3_static_mutants_killed(self) -> None:
        good_saw4 = """
        __device__ void f(float raw, int& s_bad) {
            if (!isfinite(raw)) s_bad = 1;
            uint16_t s = 0x7c00u;
            int q = __float2int_rn(raw);
        }
        """
        self.assertEqual(check_r1_saw4_zero_atomic_sbad(good_saw4), [])
        for bad_saw4 in (
            good_saw4.replace("s_bad = 1;", "atomicOr(&s_bad, 1);"),
            good_saw4.replace("0x7c00u", "0x7bffu"),
            good_saw4.replace("__float2int_rn", "int"),
        ):
            self.assertNotEqual(check_r1_saw4_zero_atomic_sbad(bad_saw4), [])

        good_bfla = """
        struct BlockRank { float max_logp, sum_p, sum_logp; };
        __global__ void select_rows(const float* scores, BlockRank* ranks) {
            BlockRank rank{-INFINITY, 0.f, 0.f};
            float lp = scores[0];
            rank.max_logp = fmaxf(rank.max_logp, lp);
            rank.sum_p += expf(lp);
            rank.sum_logp += lp;
            ranks[0] = rank;
        }
        """
        self.assertEqual(check_r2_bfla_float_blockrank(good_bfla), [])
        for bad_bfla in (
            good_bfla.replace("float max_logp", "double max_logp"),
            good_bfla.replace("float lp = scores[0];", "double lp = double(scores[0]);"),
        ):
            self.assertNotEqual(check_r2_bfla_float_blockrank(bad_bfla), [])

if __name__ == "__main__":
    unittest.main()
