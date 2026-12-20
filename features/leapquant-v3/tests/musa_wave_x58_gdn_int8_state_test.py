"""Wave X58 Lever B adversarial RED unit tests: GDN 128x128 INT8 + per-row FP16 scale state compression.

Scope (read-only against production sources):
  - R1: HERD_MUSA_GDN_INT8_STATE env gate in features/leapquant-v3/src/seams_qwen4.cpp
        must exist, default OFF (opt-in strictly on '1'), and fail-closed on invalid values.
  - R2: features/leapquant-v3/src/gdn_leap.hip must implement 128x128 INT8 + per-row FP16 scale
        layout (16640 B/head: [0,16384) int8 + [16384,16640) 128x fp16) and helpers
        raw_int8_dot8_decay / raw_int8_update8_dotq with 0-shfl, 0-ballot, 0-atomic under
        __MUSA_BUILD__ / __MUSA_ARCH__, reusing s_out with no extra static __shared__ buffer.
  - R3: Prefill/restore round-trip conversion kernels must support INT8 state layout
        (either extended leap_gdn_raw_fp16_to_fp32/fp32_to_raw_fp16 or dedicated
        leap_gdn_int8_to_fp32/fp32_to_int8 kernels).
  - R4: Pure-Python numerical oracle for 128x128 symmetric per-row INT8 + FP16 scale
        (byte layout, zero-row & NaN safety, 32-step GDN recurrence error bound) + mutants.
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import re
import struct
import unittest

REPO_ROOT = Path(__file__).resolve().parents[3]
GDN_LEAP_PATH = REPO_ROOT / "features/leapquant-v3/src/gdn_leap.hip"
SEAMS_PATH = REPO_ROOT / "features/leapquant-v3/src/seams_qwen4.cpp"

HEAD_DIM = 128
INT8_MATRIX_BYTES = HEAD_DIM * HEAD_DIM  # 16384
ROW_SCALE_BYTES = HEAD_DIM * 2  # 256 (128 x fp16)
INT8_HEAD_BYTES = INT8_MATRIX_BYTES + ROW_SCALE_BYTES  # 16640
RAW_FP16_HEAD_BYTES = HEAD_DIM * HEAD_DIM * 2  # 32768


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
    """Return the body (including braces) of the first definition matching func_name."""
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


def check_r1_env_gate(seams_src: str) -> list[str]:
    """Validate HERD_MUSA_GDN_INT8_STATE gate contract in seams_qwen4.cpp."""
    code = strip_comments(seams_src)
    errs: list[str] = []
    if '"HERD_MUSA_GDN_INT8_STATE"' not in code:
        errs.append("missing HERD_MUSA_GDN_INT8_STATE getenv lookup")
        return errs
    # Extract surrounding helper function if present.
    m = re.search(r"[a-zA-Z0-9_]*int8[a-zA-Z0-9_]*\s*\([^)]*\)\s*\{", code, re.IGNORECASE)
    if not m:
        errs.append("missing helper function gating HERD_MUSA_GDN_INT8_STATE")
        return errs
    body = extract_function_body(code, m.group(0).split("(")[0].strip())
    if not body:
        errs.append("unable to extract helper function body for HERD_MUSA_GDN_INT8_STATE")
        return errs
    # Default OFF: must not default to true when env is null/unset.
    if re.search(r"!\s*\(\s*[a-zA-Z_]\w*\s*&&\s*[a-zA-Z_]\w*\s*\[0\]\s*==\s*'0'\s*\)", body):
        errs.append("HERD_MUSA_GDN_INT8_STATE appears default-ON instead of opt-in default-OFF")
    if not re.search(r"'1'|\"1\"", body):
        errs.append("HERD_MUSA_GDN_INT8_STATE must explicitly check for '1' to enable")
    # Fail-closed on invalid values: must abort/throw/fatal when encountering invalid input.
    if not re.search(r"abort\s*\(|throw\s+|\bFATAL\b|exit\s*\(", body):
        errs.append("HERD_MUSA_GDN_INT8_STATE gate must fail-closed on invalid env values")
    return errs


def check_r2_int8_helpers(hip_src: str) -> list[str]:
    """Validate INT8 layout helpers, 0-shfl/0-ballot/0-atomic, and SMEM reuse."""
    code = strip_comments(hip_src)
    errs: list[str] = []
    for name in ("raw_int8_dot8_decay", "raw_int8_update8_dotq_requant"):
        body = extract_function_body(code, name)
        if not body:
            errs.append(f"missing helper {name}")
            continue
        for forbidden, pat in (
            ("__shfl", r"\b__shfl\w*\s*\("),
            ("__ballot", r"\b__ballot\w*\s*\("),
            ("atomic", r"\batomic[A-Z]\w*\s*\("),
            ("extra_shared", r"\b__shared__\b"),
        ):
            if re.search(pat, body):
                errs.append(f"{name} contains forbidden {forbidden} primitive")
    has_layout_bytes = bool(
        re.search(r"\b16384\b", code) and re.search(r"\b16640\b", code)
    )
    has_scale_sym = bool(
        re.search(r"kRawInt8HeadBytes|kInt8StateBytes|kInt8RowScaleOffset", code)
    )
    if not (has_layout_bytes or has_scale_sym):
        errs.append("missing 16640 B/head ([0,16384) int8 + [16384,16640) fp16 scale) layout constants")
    if "s_out" not in code:
        errs.append("missing s_out shared buffer to reuse for row_amax reduction")
    return errs


def check_r3_roundtrip_kernels(hip_src: str) -> list[str]:
    """Validate prefill/restore INT8 round-trip conversion kernel support."""
    code = strip_comments(hip_src)
    errs: list[str] = []
    dedicated_in = extract_function_body(code, "leap_gdn_int8_to_fp32_musa_kernel")
    dedicated_out = extract_function_body(code, "leap_gdn_fp32_to_int8_musa_kernel")
    if dedicated_in and dedicated_out:
        for kname, kbody in (
            ("leap_gdn_int8_to_fp32_musa_kernel", dedicated_in),
            ("leap_gdn_fp32_to_int8_musa_kernel", dedicated_out),
        ):
            if re.search(r"\b__shfl\w*\s*\(|\b__ballot\w*\s*\(|\batomic[A-Z]\w*\s*\(", kbody):
                errs.append(f"{kname} contains forbidden warp/atomic primitive")
        return errs

    legacy_in = extract_function_body(code, "leap_gdn_raw_fp16_to_fp32_musa_kernel") or ""
    legacy_out = extract_function_body(code, "leap_gdn_fp32_to_raw_fp16_musa_kernel") or ""
    if not legacy_in or not legacy_out:
        errs.append("missing both dedicated INT8 conversion kernels and legacy raw_fp16 conversion kernels")
        return errs
    if not (re.search(r"int8_t", legacy_in) and re.search(r"int8_t", legacy_out)):
        errs.append(
            "missing INT8 layout support in leap_gdn_raw_fp16_to_fp32/fp32_to_raw_fp16 "
            "(and no dedicated leap_gdn_int8_to_fp32/fp32_to_int8 kernels)"
        )
    return errs


def f16_round(x: float) -> float:
    """Round float to IEEE-754 binary16 and back to Python float."""
    if math.isnan(x):
        return float("nan")
    if math.isinf(x):
        return math.copysign(float("inf"), x)
    try:
        b = struct.pack("<e", x)
    except OverflowError:
        return math.copysign(65504.0, x)
    return struct.unpack("<e", b)[0]


def quantize_row_int8_fp16scale(row: list[float], max_q: int = 127) -> tuple[list[int], float]:
    """Symmetric per-row INT8 quantization with FP16 scale; zero/NaN safe."""
    amax = 0.0
    for v in row:
        if math.isfinite(v):
            av = abs(v)
            if av > amax:
                amax = av
    if amax == 0.0:
        return [0] * len(row), 0.0
    scale = f16_round(amax / float(max_q))
    if scale <= 0.0 or not math.isfinite(scale):
        return [0] * len(row), 0.0
    inv = 1.0 / scale
    qs: list[int] = []
    for v in row:
        if not math.isfinite(v):
            qs.append(0)
        else:
            q = int(round(v * inv))
            if q > max_q:
                q = max_q
            elif q < -max_q:
                q = -max_q
            qs.append(q)
    return qs, scale


def dequantize_row_int8_fp16scale(qs: list[int], scale: float) -> list[float]:
    return [float(q) * scale for q in qs]


def quantize_state_per_row(state: list[list[float]], max_q: int = 127) -> tuple[list[list[int]], list[float]]:
    q_rows: list[list[int]] = []
    scales: list[float] = []
    for r in state:
        qs, sc = quantize_row_int8_fp16scale(r, max_q=max_q)
        q_rows.append(qs)
        scales.append(sc)
    return q_rows, scales


def quantize_state_per_tensor(state: list[list[float]]) -> tuple[list[list[int]], float]:
    amax = 0.0
    for r in state:
        for v in r:
            if math.isfinite(v) and abs(v) > amax:
                amax = abs(v)
    scale = f16_round(amax / 127.0) if amax > 0.0 else 0.0
    if scale == 0.0:
        return [[0] * len(r) for r in state], 0.0
    inv = 1.0 / scale
    q_rows = [
        [max(-127, min(127, int(round(v * inv)))) if math.isfinite(v) else 0 for v in r]
        for r in state
    ]
    return q_rows, scale


def rel_l2(a: list[float], b: list[float]) -> float:
    num = 0.0
    den = 0.0
    for x, y in zip(a, b):
        d = x - y
        num += d * d
        den += y * y
    if den == 0.0:
        return 0.0 if num == 0.0 else float("inf")
    return math.sqrt(num / den)


def cosine_sim(a: list[float], b: list[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / math.sqrt(na * nb)


def unit_vec(rng: random.Random, dim: int) -> list[float]:
    v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def gdn_step_fp32(state: list[list[float]], k: list[float], q: list[float], v: list[float], dc: float, beta: float) -> list[float]:
    out = [0.0] * len(state)
    for i, row in enumerate(state):
        pred = 0.0
        for j in range(len(row)):
            row[j] *= dc
            pred += row[j] * k[j]
        delta = beta * (v[i] - pred)
        o_acc = 0.0
        for j in range(len(row)):
            nv = row[j] + delta * k[j]
            row[j] = nv
            o_acc += nv * q[j]
        out[i] = o_acc
    return out


def gdn_step_int8_per_row(
    q_state: list[list[int]],
    scales: list[float],
    k: list[float],
    q: list[float],
    v: list[float],
    dc: float,
    beta: float,
    update_scale: bool = True,
    max_q: int = 127,
) -> list[float]:
    out = [0.0] * len(q_state)
    for i in range(len(q_state)):
        row_f = dequantize_row_int8_fp16scale(q_state[i], scales[i])
        pred = 0.0
        for j in range(len(row_f)):
            row_f[j] *= dc
            pred += row_f[j] * k[j]
        delta = beta * (v[i] - pred)
        o_acc = 0.0
        for j in range(len(row_f)):
            nv = row_f[j] + delta * k[j]
            row_f[j] = nv
            o_acc += nv * q[j]
        out[i] = o_acc
        if update_scale:
            nq, ns = quantize_row_int8_fp16scale(row_f, max_q=max_q)
        else:
            sc = scales[i]
            if sc <= 0.0:
                nq = [0] * len(row_f)
                ns = 0.0
            else:
                inv = 1.0 / sc
                nq = [max(-max_q, min(max_q, int(round(x * inv)))) for x in row_f]
                ns = sc
        q_state[i] = nq
        scales[i] = ns
    return out


class TestWaveX58GdnInt8StateRed(unittest.TestCase):
    """R1-R3 contract tests (expected RED before implementation)."""

    def test_r1_env_gate_contract(self) -> None:
        src = SEAMS_PATH.read_text(encoding="utf-8")
        errs = check_r1_env_gate(src)
        self.assertEqual(errs, [], f"R1 RED: {errs}")

    def test_r2_int8_helpers_and_layout(self) -> None:
        src = GDN_LEAP_PATH.read_text(encoding="utf-8")
        errs = check_r2_int8_helpers(src)
        self.assertEqual(errs, [], f"R2 RED: {errs}")

    def test_r3_roundtrip_conversion_kernels(self) -> None:
        src = GDN_LEAP_PATH.read_text(encoding="utf-8")
        errs = check_r3_roundtrip_kernels(src)
        self.assertEqual(errs, [], f"R3 RED: {errs}")


class TestWaveX58GdnInt8StateOracle(unittest.TestCase):
    """R4 numerical precision oracle and adversarial mutant checks (must PASS now)."""

    def test_r4_byte_layout_and_bandwidth_reduction(self) -> None:
        self.assertEqual(INT8_MATRIX_BYTES, 16384)
        self.assertEqual(ROW_SCALE_BYTES, 256)
        self.assertEqual(INT8_HEAD_BYTES, 16640)
        reduction = (RAW_FP16_HEAD_BYTES - INT8_HEAD_BYTES) / RAW_FP16_HEAD_BYTES
        self.assertAlmostEqual(reduction, 0.4921875, places=6)
        self.assertGreater(reduction, 0.49)

    def test_r4_zero_row_and_nan_safety(self) -> None:
        zero_qs, zero_sc = quantize_row_int8_fp16scale([0.0] * HEAD_DIM)
        self.assertEqual(zero_sc, 0.0)
        self.assertEqual(zero_qs, [0] * HEAD_DIM)
        self.assertTrue(all(math.isfinite(x) for x in dequantize_row_int8_fp16scale(zero_qs, zero_sc)))

        dirty = [0.0] * HEAD_DIM
        dirty[0] = float("nan")
        dirty[1] = float("inf")
        dirty[2] = float("-inf")
        dirty[3] = 2.0
        qs, sc = quantize_row_int8_fp16scale(dirty)
        self.assertTrue(math.isfinite(sc) and sc > 0.0)
        self.assertEqual(qs[0], 0)
        self.assertEqual(qs[1], 0)
        self.assertEqual(qs[2], 0)
        self.assertEqual(qs[3], 127)

    def test_r4_128x128_roundtrip_error_bound(self) -> None:
        rng = random.Random(20261220)
        state = [[rng.gauss(0.0, 0.2 * (1.0 + (r % 8))) for _ in range(HEAD_DIM)] for r in range(HEAD_DIM)]
        q_rows, scales = quantize_state_per_row(state)
        recon = [dequantize_row_int8_fp16scale(q_rows[i], scales[i]) for i in range(HEAD_DIM)]
        flat_ref = [x for r in state for x in r]
        flat_rec = [x for r in recon for x in r]
        err = rel_l2(flat_rec, flat_ref)
        self.assertLess(err, 0.015, f"per-row INT8 round-trip rel L2 too high: {err:.5f}")

    def test_r4_32step_recurrence_error_bound(self) -> None:
        rng = random.Random(585858)
        dim = HEAD_DIM
        state_ref = [[rng.gauss(0.0, 0.05) for _ in range(dim)] for _ in range(dim)]
        q_state, scales = quantize_state_per_row(state_ref)
        max_out_rel = 0.0
        min_cos = 1.0
        for _ in range(32):
            k = unit_vec(rng, dim)
            q = unit_vec(rng, dim)
            v = [rng.gauss(0.0, 0.5) for _ in range(dim)]
            dc = rng.uniform(0.85, 0.99)
            beta = rng.uniform(0.2, 0.8)
            o_ref = gdn_step_fp32(state_ref, k, q, v, dc, beta)
            o_i8 = gdn_step_int8_per_row(q_state, scales, k, q, v, dc, beta, update_scale=True)
            max_out_rel = max(max_out_rel, rel_l2(o_i8, o_ref))
            min_cos = min(min_cos, cosine_sim(o_i8, o_ref))
        flat_ref = [x for r in state_ref for x in r]
        flat_i8 = [x for i in range(dim) for x in dequantize_row_int8_fp16scale(q_state[i], scales[i])]
        state_rel = rel_l2(flat_i8, flat_ref)
        self.assertLess(state_rel, 0.05, f"32-step state rel L2 exceeded bound: {state_rel:.5f}")
        self.assertLess(max_out_rel, 0.05, f"32-step max output rel L2 exceeded bound: {max_out_rel:.5f}")
        self.assertGreater(min_cos, 0.999, f"32-step min output cosine too low: {min_cos:.6f}")

    def test_r4_mutants_numerical(self) -> None:
        rng = random.Random(999111)
        # Mutant 1: per-tensor quantization loses accuracy badly on wide row scales.
        wide_state = [
            [rng.gauss(0.0, 1000.0 if r == 0 else 1.0) for _ in range(HEAD_DIM)]
            for r in range(HEAD_DIM)
        ]
        q_pr, sc_pr = quantize_state_per_row(wide_state)
        q_pt, sc_pt = quantize_state_per_tensor(wide_state)
        small_ref = [x for r in wide_state[1:] for x in r]
        small_pr = [x for i in range(1, HEAD_DIM) for x in dequantize_row_int8_fp16scale(q_pr[i], sc_pr[i])]
        small_pt = [x for r in q_pt[1:] for x in dequantize_row_int8_fp16scale(r, sc_pt)]
        self.assertLess(rel_l2(small_pr, small_ref), 0.02)
        self.assertGreater(rel_l2(small_pt, small_ref), 0.50)

        # Mutant 2: stale scale (skipping per-row scale update) diverges when input grows.
        dim = 64
        s_ref = [[0.01 * rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(dim)]
        q_good, sc_good = quantize_state_per_row(s_ref)
        q_stale, sc_stale = [list(r) for r in q_good], list(sc_good)
        for _ in range(16):
            k = unit_vec(rng, dim)
            q = unit_vec(rng, dim)
            v = [rng.gauss(0.0, 2.0) for _ in range(dim)]
            o_ref = gdn_step_fp32(s_ref, k, q, v, 0.98, 0.8)
            o_good = gdn_step_int8_per_row(q_good, sc_good, k, q, v, 0.98, 0.8, update_scale=True)
            o_stale = gdn_step_int8_per_row(q_stale, sc_stale, k, q, v, 0.98, 0.8, update_scale=False)
        self.assertLess(rel_l2(o_good, o_ref), 0.05)
        self.assertGreater(rel_l2(o_stale, o_ref), 0.25)

        # Mutant 3: truncated range (6-bit max_q=31) increases round-trip error clearly above 8-bit.
        state = [[rng.gauss(0.0, 1.0) for _ in range(HEAD_DIM)] for _ in range(HEAD_DIM)]
        q8, s8 = quantize_state_per_row(state, max_q=127)
        q6, s6 = quantize_state_per_row(state, max_q=31)
        flat_ref = [x for r in state for x in r]
        e8 = rel_l2([x for i in range(HEAD_DIM) for x in dequantize_row_int8_fp16scale(q8[i], s8[i])], flat_ref)
        e6 = rel_l2([x for i in range(HEAD_DIM) for x in dequantize_row_int8_fp16scale(q6[i], s6[i])], flat_ref)
        self.assertLess(e8, 0.015)
        self.assertGreater(e6, e8 * 3.0)

    def test_r4_mutants_static_checkers(self) -> None:
        good_seams = """
        static bool musa_gdn_int8_state_enabled() {
            const char* v = std::getenv("HERD_MUSA_GDN_INT8_STATE");
            if (!v || v[0] == '\\0') return false;
            if (v[0] == '0' && v[1] == '\\0') return false;
            if (v[0] == '1' && v[1] == '\\0') return true;
            std::abort();
        }
        """
        self.assertEqual(check_r1_env_gate(good_seams), [])
        bad_seams_default_on = """
        static bool musa_gdn_int8_state_enabled() {
            const char* v = std::getenv("HERD_MUSA_GDN_INT8_STATE");
            return !(v && v[0] == '0');
        }
        """
        self.assertNotEqual(check_r1_env_gate(bad_seams_default_on), [])

        good_hip = """
        static constexpr std::size_t kRawInt8HeadBytes = 16640;
        static constexpr std::size_t kInt8RowScaleOffset = 16384;
        __device__ float raw_int8_dot8_decay(uint4 w0, uint4 w1, float sc, float dc, const float* k8) { return 0.f; }
        __device__ void raw_int8_update8_dotq_requant(uint4 w0, uint4 w1, float sc, float dc, float d, const float* k8, const float* q8, float& o) {}
        __shared__ float s_out[128];
        __global__ void leap_gdn_int8_to_fp32_musa_kernel() {}
        __global__ void leap_gdn_fp32_to_int8_musa_kernel() {}
        """
        self.assertEqual(check_r2_int8_helpers(good_hip), [])
        self.assertEqual(check_r3_roundtrip_kernels(good_hip), [])

        for bad_hip in (
            good_hip.replace("return 0.f;", "return __shfl_xor_sync(0xffffffffu, 0.f, 1);"),
            good_hip.replace("return 0.f;", "return __ballot_sync(0xffffffffu, 1);"),
            good_hip.replace("return 0.f;", "return atomicAdd((float*)0, 1.f);"),
            good_hip.replace("return 0.f;", "__shared__ float extra[128]; return 0.f;"),
        ):
            self.assertNotEqual(check_r2_int8_helpers(bad_hip), [])


if __name__ == "__main__":
    unittest.main()
